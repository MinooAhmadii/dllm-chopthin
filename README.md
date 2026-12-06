<h1 align="center">Diversity-Preserving Resampling for Diffusion-LM SMC Decoding</h1>
<h3 align="center">Chopthin resampling and a deficit cap for masked diffusion language models</h3>

> **This repository is private and must stay private until the review concludes.**
> The paper is under double-blind review. Making this public links the method, the
> deficit cap and the arms to the authors. Authors, badges, paper link and citation are
> added after the decision. TODO (Minoo)

<p align="center">
  <img src="figures/lpsmc_fig1.svg" alt="Multinomial vs Chopthin resampling on four particles after block 1" width="900">
</p>

**Figure 1 of the paper. Multinomial resampling can remove a useful lineage before its completion is known.** Illustrative example, N = 4, problem (1+2)×3, answer 9; one token per box, two blocks, resampling after block 1 (ESS = 1.9 < N/2). Colors are founding lineages, bars are normalized weights; the blue lineage has the largest weight but ends wrong, orange and teal end right. **(a)** Multinomial resampling: three blue copies and one orange, two lineages left, ESS reset to 4. **(b)** Chopthin: blue, orange and teal survive with unequal weights, three lineages, ESS = 3.3. Resampling copies states and assigns weights; the token differences arise in later decoding.

## What it does

Masked diffusion language models decode a block at a time and never revise a committed token, so an early mistake is permanent. Self-Rewarding SMC (SR-SMC) hedges by decoding `N` trajectories in parallel, weighting each by the confidence of the tokens it commits, and resampling multinomially when the effective sample size falls below `N/2`; that draws ancestors independently and resets every weight to `1/N`, which can delete every trajectory holding a distinct answer while ESS reads its maximum. This repository replaces the resampler with **Chopthin** (Gandy & Lau, 2016), which bounds the ratio between the largest and smallest weight it returns and carries unequal weights forward, and adds a **deficit cap** so no trajectory trails the block leader by more than `kappa` nats when the weights are used. Neither costs an extra model call. The weight is either the decoder's own confidence or, in the PRM arms, Qwen2.5-Math-PRM-7B's score of the committed prefix. Every particle is written to a dump (`records.jsonl` under `dump_dir`), and the selectors in the tables (reward-model argmax, best-of-N, majority, distinct, coverage) are applied to the saved particles afterwards.

## Install

```bash
git clone https://github.com/MinooAhmadii/dllm-chopthin
cd dllm-chopthin
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -r requirements.txt
```

Python 3.10+. `transformers` is pinned to 4.47.1 and `lm-eval` to 0.4.12 deliberately: a different `transformers` changes generation, so results stop being comparable across arms, and a different `lm-eval` changes the MATH answer normalizer (see the note below).

Generation needs a CUDA GPU: the decoder loads LLaDA-1.5 (`GSAI-ML/LLaDA-1.5` on Hugging Face) in bfloat16. The PRM arms also load Qwen2.5-Math-PRM-7B from a local Hugging Face snapshot under `/models/models--Qwen--Qwen2.5-Math-PRM-7B/` and put it on a second GPU when there is one, because LLaDA and the PRM together are about 31 GB of weights and did not fit with activations on one 48 GB card.

The runs behind `results/` used NVIDIA RTX A6000 cards (48 GB): one per job for `srsmc`, `chopcap` and `rollout`, two per job for `multprm` and `chopprm`. On MATH-500 (500 problems, `N = 16`) one job took about 17.5 hours for `srsmc`, 18 hours for `chopcap` and 19.5 hours for `chopprm`.

The benchmarks are downloaded by `lm-eval` from Hugging Face (`HuggingFaceH4/MATH-500`, `openai/gsm8k`, and the `humaneval` and `mbpp` tasks that ship with `lm-eval`). No benchmark file is stored here.

## Run

These run on a CPU and check the configuration in the repository:

```bash
python scripts/show_arms.py      # prints the five arms; checks the N=16 arms differ only in resampler, cap and PRM
python scripts/shard_offsets.py  # checks the doc_id offsets used to merge sharded dumps
python -m pytest                 # resampler guarantees and the per-arm run arguments (needs pytest)
```

Generation runs through `lm-eval` with the model `llada_dist` registered in `src/dllm_chopthin/eval_llada.py`, the task definitions in `tasks/` and the per-arm settings in `src/configs/arms.yaml`. `scripts/run_arm.sh` puts the three together and writes every particle to `<dump_dir>/records.jsonl`:

```bash
scripts/run_arm.sh <arm> <task> <dump_dir> [extra lm-eval arguments]
scripts/run_arm.sh --print chopcap   # the model arguments of an arm; no GPU needed

scripts/run_arm.sh chopcap math500  dumps/chopcap_math --limit 500
scripts/run_arm.sh srsmc   gsm8k    dumps/srsmc_gsm    --num_fewshot 5 --limit 1319
scripts/run_arm.sh chopprm gsm8k_s0 dumps/chopprm_gsm0
ROLLOUT=3 scripts/run_arm.sh rollout math500 dumps/rollout_math/r3
```

The runs behind `results/` used these tasks and extra arguments. `srsmc` and `chopcap`: `math500` with `--limit 500`, and `humaneval` and `mbpp` whole. On GSM8K, `srsmc` ran `gsm8k` whole with `--num_fewshot 5 --limit 1319`, and `chopcap` ran the shards `gsm8k_s0`, `gsm8k_s1`, `gsm8k_s2a` and `gsm8k_s2b` with `--num_fewshot 5`. `multprm` and `chopprm`: `math500`, the four GSM8K shards, and the 25-problem shards `humaneval_s0` to `humaneval_s6` and `mbpp_s0` to `mbpp_s19`, with no extra arguments. `rollout`: sixteen single-trajectory jobs per benchmark, `ROLLOUT=0` to `15`.

The accuracy tables in [`results/tables/`](results/tables/) are rebuilt off-repo, on the cluster where the raw generation dumps live (gigabytes, excluded by `.gitignore`). The scripts that rebuild them are not in this repository, so there is no command here that reproduces a table. The per-particle scores they are computed from are in `results/*.jsonl`, described with sources and checksums in [`results/README.md`](results/README.md).

## The arms

Five configurations, defined once in `src/configs/arms.yaml` with values read out of the run records rather than transcribed from job scripts.

| arm | resampler | deficit cap | reward in the weight | role |
|---|---|---|---|---|
| `srsmc` | multinomial | none | decoder confidence | baseline |
| `chopcap` | chopthin | 2.7726 | decoder confidence | ours |
| `multprm` | multinomial | none | Qwen2.5-Math-PRM-7B | baseline |
| `chopprm` | chopthin | 2.7726 | Qwen2.5-Math-PRM-7B | ours |
| `rollout` | none (`N=1`) | none | none | matched-compute control |

Every other setting is shared: LLaDA-1.5, `gen_length=256`, `steps=8`, `block_length=32`, `N=16`, `threshold=0.9`, `temperature=1.0`, gate at `ESS < N/2`, `base_seed=1234`, per-particle RNG. The four `N=16` arms differ only in the resampler, the cap and the reward in the weight, so a difference between them is attributable to one of those three.

`eta = 3 + sqrt(8) = 5.8284...` is the large-`N` choice for an ESS floor of `N/2`. Chopthin's weight-ratio bound gives `ESS >= (4*eta*N + 1 - eta^2) / (eta + 1)^2` (`ess_floor_from_eta` in `src/dllm_chopthin/chopthin.py`), which tends to `N/2` as `N` grows; at `N = 16` the exact floor is 7.29, slightly below `N/2 = 8`. The cap `kappa = 2.7726 = ln 16` must exceed `ln(3 + sqrt(8)) = 1.7627`, the value the ESS floor needs (see the comments at the deficit cap in `generate_smc_v2.py`).

GSM8K, HumanEval and MBPP are generated in shards so an interrupted job costs a shard rather than a benchmark. **Every shard restarts `doc_id` at 0.** Merging on `doc_id` alone collapses shards onto each other; the offsets are in `arms.yaml` under `shard_offsets` and in `scripts/shard_offsets.py`, and must be applied before anything is scored.

**A note on the MATH golds.** lm-eval 0.4.12's Minerva normalizer strips unit strings with a plain substring `replace`, and one of the units is `"ft"`. Any `ft` anywhere is deleted, so `\left(` becomes `\le(` and `\infty` becomes `\iny` in the stored `gold` field of some MATH-500 problems (visible in `results/bon_scores_l256_math.jsonl`). The same normalizer runs over the prediction and the gold, so both sides get the same corruption and still match. Grading all 500 predictions against the corrupted and the corrected golds gave zero disagreeing verdicts; that check was run off-repo.

`src/dllm_chopthin/` holds the decoder, the SMC loop, Chopthin, the deficit cap and the PRM path; `src/configs/` the arm definitions and shard offsets; `tasks/` the `lm-eval` task definitions for the four benchmarks; `results/` the per-particle selector scores (`*.jsonl`) and the computed tables (`tables/`); `scripts/` the configuration checks and the per-arm run script; `tests/` the CPU tests; `figures/` Figure 1 of the paper.

## Citation

Added after the review. TODO (Minoo)

## License

No license yet. TODO (Minoo)

Third-party code: `generate.py`, `generate_smc.py`, `sanitize.py`, `postprocess_code.py` and `model/` are unmodified files from the Self-Rewarding SMC repository ([Algolzw/self-rewarding-smc](https://github.com/Algolzw/self-rewarding-smc), MIT), and `eval_llada.py` is modified from it; the commit and the license text are in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). All of these except `generate_smc.py` carry NVIDIA Apache-2.0 headers that name the LLaDA ([ML-GSAI/LLaDA](https://github.com/ML-GSAI/LLaDA)) and Dream ([HKUNLP/Dream](https://github.com/HKUNLP/Dream)) repositories as their origin. The task files in `tasks/` import helpers from `lm-evaluation-harness`. Chopthin follows Gandy & Lau, "The chopthin algorithm for resampling", IEEE Transactions on Signal Processing, 2016 (arXiv:1502.07532).
