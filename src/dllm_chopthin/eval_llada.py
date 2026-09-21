# Copyright 2025 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0
# Modified from LLaDA repos: https://github.com/ML-GSAI/LLaDA

'''
This file is inspired by the code from https://github.com/ML-GSAI/SMDM
'''
import accelerate
import torch
import re
from pathlib import Path
import random
import numpy as np
import torch.nn.functional as F
from datasets import Dataset
from lm_eval.__main__ import cli_evaluate
from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from tqdm import tqdm
import os
from transformers import AutoTokenizer, AutoModel, AutoConfig
from generate import generate, generate_with_prefix_cache, generate_with_dual_cache
from generate_smc import generate as generate_with_smc, generate_with_prefix_cache_smc
from generate_smc_v2 import generate_smc_v2, ETA_DEFAULT
from model.modeling_llada import LLaDAModelLM
import json
import time
def set_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@register_model("llada_dist")
class LLaDAEvalHarness(LM):
    def __init__(
        self,
        model_path='',
        mask_id=126336,
        max_length=4096,
        batch_size=32,
        mc_num=128,
        is_check_greedy=True,
        steps=1024,
        gen_length=1024,
        block_length=1024,
        remasking='low_confidence',
        temperature=1.0,
        device="cuda",
        use_cache=False,
        use_smc=False,
        num_particles=4,
        use_smc_v2=False,
        resampler='multinomial',
        force_resample=False,
        resample_start_block=0,
        resample_schedule=None,
        deficit_cap=None,
        pos_temperature=None,
        prm_guided=False,
        prm_beta=1.0,
        prm_weight_form='absolute',
        reset_w_at_open=False,
        chunk_size=3,
        base_seed=1234,
        rng_mode='per_particle',
        eta=None,
        alpha=1.0,
        alpha_ramp=False,
        debias_speed=False,
        dump_dir=None,
        threshold=None,
        factor=None,
        save_dir=None,
        show_speed=False,
        dual_cache=False,
        **kwargs,
    ):
        '''
        Args:
            model_path: LLaDA-8B-Base model path.
            mask_id: The token id of [MASK] is 126336.
            max_length: the max sequence length.
            batch_size: mini batch size.
            mc_num: Monte Carlo estimation iterations
            is_check_greedy: For certain metrics like LAMBADA, the evaluation requires the model to verify whether the answer 
                             is generated through greedy sampling conditioned on the prompt (note that this differs from conditional
                             generation). We implement this verification through the suffix_greedy_prediction() function, which 
                             returns a True/False judgment used for accuracy calculation. 
                             When is_check_greedy is set to True, the lm-evaluation-harness library automatically invokes this function. 
                             However, since none of the metrics in the LLaDA paper (https://arxiv.org/abs/2502.09992) require this functionality, 
                             we recommend setting is_check_greedy to False. This configuration causes suffix_greedy_prediction() to return False 
                             by default, significantly accelerating the evaluation process.
            cfg_scale: Unsupervised classifier-free guidance scale.
        '''
        super().__init__()

        accelerator = accelerate.Accelerator()
        if accelerator.num_processes > 1:
            self.accelerator = accelerator
        else:
            self.accelerator = None
        
        model_kwargs = {}
        if self.accelerator is not None:
            model_kwargs.update({'device_map': {'': f'{self.accelerator.device}'}})
        config = AutoConfig.from_pretrained(model_path)
        config.flash_attention = True
        self.model = LLaDAModelLM.from_pretrained(model_path, trust_remote_code=True, torch_dtype=torch.bfloat16, config=config, **model_kwargs)
        self.model.eval()

        self._device = torch.device(device)
        if self.accelerator is not None:
            self.model = self.accelerator.prepare(self.model)
            self._device = torch.device(f'{self.accelerator.device}')
            self._rank = self.accelerator.local_process_index
            self._world_size = self.accelerator.num_processes
        else: 
            self.model = self.model.to(device)

        self.mask_id = mask_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

        self.mc_num = mc_num
        self.batch_size = int(batch_size)
        assert mc_num % self.batch_size == 0
        self.sampling_eps = 0.
        self.max_length = max_length
        self.is_check_greedy = is_check_greedy

        self.steps = steps
        self.gen_length = gen_length
        self.block_length = block_length
        self.remasking = remasking
        self.temperature = temperature
        self.use_cache = use_cache
        self.use_smc = use_smc
        self.num_particles = num_particles
        self.use_smc_v2 = use_smc_v2
        self.resampler = resampler
        self.force_resample = force_resample
        self.resample_start_block = int(resample_start_block)
        self.resample_schedule = resample_schedule
        self.deficit_cap = (None if deficit_cap in (None, 'None', '') else float(deficit_cap))
        self.pos_temperature = (None if pos_temperature in (None, 'None', '') else float(pos_temperature))
        self.prm_guided = str(prm_guided).lower() in ('true', '1')
        self.prm_beta = float(prm_beta)
        self.prm_weight_form = str(prm_weight_form)
        assert self.prm_weight_form in ('absolute', 'difference'), \
            "prm_weight_form must be 'absolute' or 'difference', got %r" % (prm_weight_form,)
        self._prm_tk = None
        self._prm_md = None
        self._prm_sep = None
        self.reset_w_at_open = str(reset_w_at_open).lower() in ('true','1')
        self.chunk_size = chunk_size
        self.base_seed = base_seed
        self.rng_mode = rng_mode
        self.eta = eta if eta is not None else ETA_DEFAULT
        self.alpha = float(alpha)
        self.alpha_ramp = str(alpha_ramp).lower() in ("true", "1")
        self.debias_speed = str(debias_speed).lower() in ("true", "1")
        self.dump_dir = dump_dir
        self.threshold = threshold
        self.factor = factor
        self.is_instruct = True if 'instruct' in model_path.lower() else False
        self.save_dir = save_dir
        self.show_speed = show_speed
        self.dual_cache = dual_cache
    @property
    def rank(self):
        return self._rank
    
    @property
    def world_size(self):
        return self._world_size

    def _forward_process(self, batch, prompt_index):
        b, l = batch.shape

        target_len = (l - prompt_index.sum()).item()
        k = torch.randint(1, target_len + 1, (), device=batch.device)

        x = torch.round(torch.linspace(float(k), k + (b - 1) * (target_len / b), steps=b, device=batch.device)).long()
        x = ((x - 1) % target_len) + 1
        assert x.min() >= 1 and x.max() <= target_len

        indices = torch.arange(target_len, device=batch.device).repeat(b, 1)
        is_mask = indices < x.unsqueeze(1)

        for i in range(b):
            is_mask[i] = is_mask[i][torch.randperm(target_len)]

        is_mask = torch.cat((torch.zeros(b, prompt_index.sum(), dtype=torch.bool, device=batch.device), is_mask), dim=1)

        noisy_batch = torch.where(is_mask, self.mask_id, batch)

        return noisy_batch, (x / target_len).unsqueeze(1).repeat(1, l)

    @torch.no_grad()
    def get_logits(self, batch, prompt_index):
        if self.cfg > 0.:
            assert len(prompt_index) == batch.shape[1]
            prompt_index = prompt_index.unsqueeze(0).repeat(batch.shape[0], 1)
            un_batch = batch.clone()
            un_batch[prompt_index] = self.mask_id
            batch = torch.cat([batch, un_batch])

        logits = self.model(batch).logits

        if self.cfg > 0.:
            logits, un_logits = torch.chunk(logits, 2, dim=0)
            logits = un_logits + (self.cfg + 1) * (logits - un_logits)
        return logits[:, :batch.shape[1]]

    @torch.no_grad()
    def get_loglikelihood(self, prefix, target):
        seq = torch.concatenate([prefix, target])[None, :]
        seq = seq.repeat((self.batch_size, 1)).to(self.device)

        prompt_index = torch.arange(seq.shape[1], device=self.device) < len(prefix)

        loss_acc = []
        for _ in range(self.mc_num // self.batch_size):
            perturbed_seq, p_mask = self._forward_process(seq, prompt_index)

            mask_indices = perturbed_seq == self.mask_id

            logits = self.get_logits(perturbed_seq, prompt_index)

            loss = F.cross_entropy(logits[mask_indices], seq[mask_indices], reduction='none') / p_mask[mask_indices]
            loss = loss.sum() / self.batch_size
            loss_acc.append(loss.item())

        return - sum(loss_acc) / len(loss_acc)

    @torch.no_grad()
    def suffix_greedy_prediction(self, prefix, target):
        if not self.is_check_greedy:
            return False

        seq = torch.full((1, len(prefix) + len(target)), self.mask_id, device=self.device)
        prompt_index = torch.arange(seq.shape[1], device=self.device) < len(prefix)
        prefix, target = prefix.to(self.device), target.to(self.device)
        seq[0, :len(prefix)] = prefix

        for i in range(len(target)):
            mask_index = (seq == self.mask_id)
            logits = self.get_logits(seq, prompt_index)[mask_index]
            x0 = torch.argmax(logits, dim=-1)

            p = torch.softmax(logits.to(torch.float32), dim=-1)
            confidence = torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)).squeeze(dim=-1)
            _, index = torch.sort(confidence, descending=True)
            x0[index[1:]] = self.mask_id
            seq[mask_index] = x0.clone()
        correct = target == seq[0, len(prefix):]
        correct = torch.all(correct)
        return correct

    def _encode_pair(self, context, continuation):
        n_spaces = len(context) - len(context.rstrip())
        if n_spaces > 0:
            continuation = context[-n_spaces:] + continuation
            context = context[:-n_spaces]

        whole_enc = self.tokenizer(context + continuation)["input_ids"]
        context_enc = self.tokenizer(context)["input_ids"]

        context_enc_len = len(context_enc)
        continuation_enc = whole_enc[context_enc_len:]

        return context_enc, continuation_enc

    def loglikelihood(self, requests):
        def _tokenize(e):
            prefix, target = self._encode_pair(e["prefix"], e["target"])
            return {
                "prefix_text": e["prefix"],
                "target_text": e["target"],
                "prefix": prefix,
                "target": target,
            }

        ds = []
        ds = [{"prefix": req.args[0], "target": req.args[1]} for req in requests]
        ds = Dataset.from_list(ds)
        ds = ds.map(_tokenize)
        ds = ds.with_format("torch")
        prompt_len = [len(x["prefix"]) + len(x["target"]) for x in ds]

        assert max(prompt_len) <= 4096

        out = []
        with torch.no_grad():
            for elem in tqdm(ds, desc="Computing likelihood..."):
                prefix = elem["prefix"]
                target = elem["target"]

                ll = self.get_loglikelihood(prefix, target)

                is_target_greedy_dec = self.suffix_greedy_prediction(prefix, target)

                out.append((ll, 1.0 if is_target_greedy_dec else 0.0))
        torch.cuda.empty_cache()
        return out

    def loglikelihood_rolling(self, requests):
        raise NotImplementedError
    
    

    # ---------------- PRM-guided weighting ----------------
    PRM_SYS = "Please reason step by step, and put your final answer within \\boxed{}."

    def _load_prm(self):
        """Load Qwen2.5-Math-PRM-7B once, from the read-only shared snapshot."""
        if self._prm_md is not None:
            return
        import glob as _g
        import torch as _t
        from transformers import AutoModel as _AM, AutoTokenizer as _AT
        snap = sorted(_g.glob("/models/models--Qwen--Qwen2.5-Math-PRM-7B/snapshots/*/"))
        assert snap, "PRM snapshot not found under /models"
        self._prm_tk = _AT.from_pretrained(snap[0], trust_remote_code=True)
        # Put the PRM on a SECOND GPU when one is available. LLaDA-8B and the 7B PRM together
        # are ~31 GB of weights, which left only 2.8 GB for activations on a 48 GB card and
        # OOM'd on the float64 log_softmax at problem 4 (job 47697). Co-locating is not safe.
        _ngpu = _t.cuda.device_count()
        _prm_dev = "cuda:1" if _ngpu > 1 else self.device
        self._prm_md = _AM.from_pretrained(snap[0], device_map=_prm_dev,
                                           torch_dtype=_t.bfloat16,
                                           trust_remote_code=True).eval()
        self._prm_dev = _prm_dev
        ids = self._prm_tk.encode("<extra_0>")
        assert len(ids) == 1, "<extra_0> did not encode to one token: %r" % ids
        self._prm_sep = ids[0]
        print("[PRM] loaded from %s onto %s (%d GPUs visible)" % (snap[0], _prm_dev, _ngpu), flush=True)

    # (start marker, stop markers) per prompt family. The start marker is split on its LAST
    # occurrence so only the final shot -- the actual question -- survives.
    _PROMPT_FAMILIES = [
        ("Problem:", ("\nSolution:", "Solution:")),                      # MATH / minerva
        ("Question:", ("\nAnswer:", "Answer:")),                         # GSM8K
        ("You are an expert Python programmer, and here is your task:",   # MBPP
         ("[BEGIN]",)),
    ]

    @classmethod
    def _clean_problem(cls, prompt_text):
        """Strip the few-shot preamble so the PRM sees only the actual question.

        Falls back to the whole prompt when no family marker is present, which is correct for
        HumanEval (a bare function stub with no shots) and safe for anything unrecognised.
        """
        for start, stops in cls._PROMPT_FAMILIES:
            if start in prompt_text:
                tail = prompt_text.split(start)[-1]
                for stop in stops:
                    if stop in tail:
                        tail = tail.split(stop)[0]
                        break
                tail = tail.strip()
                # the marker must not survive, or a shot leaked through
                assert start not in tail, (
                    "few-shot leaked past _clean_problem for marker %r" % start)
                return tail
        return prompt_text.strip()

    def _make_prm_fn(self, req):
        import torch as _t
        import torch.nn.functional as _F
        self._load_prm()
        question = self._clean_problem(req.args[0])
        tk, md, sep = self._prm_tk, self._prm_md, self._prm_sep

        def prm_fn(committed_ids, block_index):
            out = []
            for row in range(committed_ids.shape[0]):
                sol = self.tokenizer.decode(committed_ids[row], skip_special_tokens=True)
                # No step cap: [:20] used to drop the tail of long answers, including the
                # final \\boxed{}. The [:4096] token truncation below is the real bound.
                steps = [x for x in sol.split("\n\n") if x.strip()]
                if not steps:
                    steps = [sol[:2000]] if sol.strip() else None
                if steps is None:
                    out.append(0.5); continue
                msg = [{"role": "system", "content": self.PRM_SYS},
                       {"role": "user", "content": question},
                       {"role": "assistant", "content": "<extra_0>".join(steps) + "<extra_0>"}]
                conv = tk.apply_chat_template(msg, tokenize=False)
                ids = tk.encode(conv, return_tensors="pt")[:, :4096].to(md.device)
                with _t.no_grad():
                    o = md(input_ids=ids)
                p = _F.softmax(o[0], dim=-1) * (ids == sep).unsqueeze(-1)
                pos = p[0][p[0] != 0].view(-1, 2)[:, 1]
                out.append(float(pos.mean()) if pos.numel() else 0.5)
            return out

        return prm_fn

    def _dump_v2_record(self, req, info, stop_tokens, prompt_len_tok):
        """One JSONL record per problem: all N particle answers + SMC instrumentation."""
        os.makedirs(self.dump_dir, exist_ok=True)
        answers = []
        for r, seq in enumerate(info["sequences"]):
            text = self.tokenizer.decode(seq, skip_special_tokens=False)
            for stop_seq in stop_tokens:
                if stop_seq in text:
                    text = text.split(stop_seq)[0]
            ids = self.tokenizer(text)["input_ids"]
            text = self.tokenizer.decode(ids, skip_special_tokens=True)
            answers.append({
                "particle": r, "text": text,
                "logp_sum": info["logp_sum"][r],
                "final_log_w": info["final_log_w"][r],
                "root": info["roots"][r],
            })
        doc = getattr(req, "doc", None) or {}
        rec = {
            "doc_id": getattr(req, "doc_id", None),
            "task": getattr(req, "task_name", None),
            "gold": doc.get("answer"),
            "test": doc.get("test"),
            "entry_point": doc.get("entry_point"),
            "test_list": doc.get("test_list"),
            "question": req.args[0],
            "prompt_sha256": info["prompt_sha256"],
            "prompt_len_tok": prompt_len_tok,
            "config": info["config"],
            "selected_particle": info["selected_particle"],
            "n_model_calls": info["n_model_calls"],
            "wall_time_s": info["wall_time_s"],
            "peak_mem_bytes": info.get("peak_mem_bytes"),
            "answers": answers,
            "blocks": info["blocks"],
        }
        with open(os.path.join(self.dump_dir, "records.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def generate_until(self, requests):
        output = []
        num_tokens = 0
        num_nfe = 0
        processed_count = 0
        if self.save_dir is not None:
            os.makedirs(self.save_dir, exist_ok=True)
            rank = self.rank
            save_path = os.path.join(self.save_dir, f'rank_{rank}.jsonl')
            print(f"save_path: {save_path}")
            if os.path.exists(save_path):
                print(f"load from {save_path}")
                with open(save_path, 'r', encoding='utf-8') as f:
                    output = [json.loads(line) for line in f]
                    processed_count = len(output)
                print(f"processed_count: {processed_count}")
        
        batched_requests = [[]]
        for i, req in enumerate(tqdm(requests, desc="Batching...")):
            if i < processed_count:
                continue
            batched_requests[-1].append(req)
            if len(batched_requests[-1]) == self.batch_size:
                batched_requests.append([])
        
        if len(batched_requests[-1]) == 0:
            batched_requests.pop()

        start_time = time.time()

        for batch in tqdm(batched_requests, desc="Generating..."):
            batched_input_ids = []
            max_len = 0
            pad_len = []
            for req in batch:
                question = req.args[0]
                if self.is_instruct:
                    m = [{"role": "user", "content": question}]
                    user_input = self.tokenizer.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
                    input_ids = self.tokenizer(user_input)['input_ids']
                else:
                    user_input = question
                    input_ids = self.tokenizer(user_input)['input_ids']
                batched_input_ids.append(input_ids)
                max_len = max(max_len, len(input_ids))
                pad_len.append(max_len - len(input_ids))
            
            # pad batched_input_ids to the same length
            batched_input_ids = [torch.cat([torch.full((1, max_len - len(input_ids)), self.tokenizer.pad_token_id, dtype=torch.long, device=self.device), torch.tensor(input_ids, dtype=torch.long, device=self.device).unsqueeze(0)], dim=1) for input_ids in batched_input_ids]
            batched_input_ids = torch.cat(batched_input_ids, dim=0)
            batched_input_ids = batched_input_ids.to(self.device)
            
            if self.batch_size == 1:
                attention_mask = None
            else:
                attention_mask = torch.zeros((batched_input_ids.shape[0], 1, max_len+self.gen_length, max_len+self.gen_length), device=self.device, dtype=torch.bool)
                for i in range(len(pad_len)):
                    attention_mask[i, :, pad_len[i]:, pad_len[i]:] = True


            stop_tokens = req.args[1]['until']
            input_ids = batched_input_ids
            if self.use_smc_v2:
                assert len(batch) == 1, "use_smc_v2 requires batch_size 1"
                generated_answer, nfe, v2_info = generate_smc_v2(
                    self.model, input_ids, steps=self.steps, gen_length=self.gen_length,
                    block_length=self.block_length, temperature=self.temperature,
                    remasking=self.remasking, mask_id=self.mask_id,
                    threshold=self.threshold, factor=self.factor,
                    num_particles=self.num_particles, chunk_size=self.chunk_size,
                    use_kv_cache=self.use_cache, resampler=self.resampler,
                    force_resample=self.force_resample, eta=self.eta,
                    resample_start_block=self.resample_start_block,
                    resample_schedule=self.resample_schedule,
                    deficit_cap=self.deficit_cap,
                    pos_temperature=self.pos_temperature,
                    prm_fn=(self._make_prm_fn(req) if self.prm_guided else None),
                    prm_beta=self.prm_beta,
                    prm_weight_form=self.prm_weight_form,
                    reset_w_at_open=self.reset_w_at_open,
                    alpha=self.alpha, alpha_ramp=self.alpha_ramp,
                    debias_speed=self.debias_speed,
                    base_seed=self.base_seed, rng_mode=self.rng_mode)
                if self.dump_dir is not None:
                    self._dump_v2_record(req, v2_info, stop_tokens, input_ids.shape[1])
            elif self.use_cache:
                if self.dual_cache:
                    generated_answer, nfe = generate_with_dual_cache(self.model, input_ids, steps=self.steps, gen_length=self.gen_length, block_length=self.block_length, 
                                        temperature=self.temperature, remasking=self.remasking, mask_id=self.mask_id, threshold=self.threshold, factor=self.factor)
                else:
                    if self.use_smc:
                        generated_answer, nfe = generate_with_prefix_cache_smc(self.model, input_ids, steps=self.steps, gen_length=self.gen_length, block_length=self.block_length, 
                                        temperature=self.temperature, remasking=self.remasking, mask_id=self.mask_id, threshold=self.threshold, factor=self.factor, num_particles=self.num_particles)
                    else:
                        generated_answer, nfe = generate_with_prefix_cache(self.model, input_ids, steps=self.steps, gen_length=self.gen_length, block_length=self.block_length, 
                                        temperature=self.temperature, remasking=self.remasking, mask_id=self.mask_id, threshold=self.threshold, factor=self.factor)
            else:
                if self.use_smc:
                    generated_answer, nfe = generate_with_smc(self.model, input_ids, steps=self.steps, gen_length=self.gen_length, block_length=self.block_length, 
                                        temperature=self.temperature, remasking=self.remasking, mask_id=self.mask_id, threshold=self.threshold, factor=self.factor, num_particles=self.num_particles)
                else:
                    generated_answer, nfe = generate(self.model, input_ids, steps=self.steps, gen_length=self.gen_length, block_length=self.block_length, 
                                        temperature=self.temperature, remasking=self.remasking, mask_id=self.mask_id, threshold=self.threshold, factor=self.factor)

            if self.is_instruct and 'task_id' in req.doc and str(req.doc['task_id']).lower().startswith('humaneval'):
                generated_answer_ids = generated_answer[:, input_ids.shape[1]:]
                if self.show_speed:
                    num_tokens += (generated_answer_ids != 126081).sum()
                    num_nfe += nfe
                batched_generated_answer = [self.tokenizer.decode(generated_answer_ids[i], skip_special_tokens=True) for i in range(len(generated_answer_ids))]
            else:
                batched_generated_answer = []
                for i in range(len(generated_answer)):
                    generated_answer_i = self.tokenizer.decode(generated_answer[i][input_ids.shape[1]:], skip_special_tokens=False)
                    for stop_seq in stop_tokens:
                        if stop_seq in generated_answer_i:
                            generated_answer_i = generated_answer_i.split(stop_seq)[0]
                    generated_answer_ids = torch.tensor(self.tokenizer(generated_answer_i)["input_ids"])
                    if self.show_speed:
                        num_tokens += (generated_answer_ids != 126081).sum()
                        num_nfe += nfe
                    generated_answer_i = self.tokenizer.decode(generated_answer_ids, skip_special_tokens=True)
                    batched_generated_answer.append(generated_answer_i)

            # output.append(generated_answer)
            output.extend(batched_generated_answer)

            if self.save_dir is not None:
                # 增量保存新生成的答案
                with open(save_path, 'a', encoding='utf-8') as f:
                    for generated_answer in batched_generated_answer:
                        f.write(json.dumps(generated_answer, ensure_ascii=False) + '\n')

            for i in range(len(batched_generated_answer)):
                print('=' * 20)
                # print('question: ', question)
                print('answer: ', batched_generated_answer[i])
                print('nfe: ', nfe)
                print('avg nfe: ', num_nfe / len(output))
                print('=' * 20, end='\n\n')
            # self.accelerator.wait_for_everyone()
        end_time = time.time()
        if self.show_speed:
            print(f"Total number of tokens generated: {num_tokens}")
            print(f"Total time taken: {end_time - start_time} seconds")
            print(f"Tokens per second: {num_tokens / (end_time - start_time)}")
            print(f"Total NFE is {num_nfe}")
            
        return output


if __name__ == "__main__":
    cli_evaluate()
    
