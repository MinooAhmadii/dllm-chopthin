"""generate_smc_v2 — micro-batched SMC generation for LLaDA with a switchable resampler
(multinomial | chopthin), paired per-problem seeding, and full lineage instrumentation.

Phase-1 smoke: does the Chopthin resampler help particle-based decoding of a masked
diffusion LM?

Design (see plan file chopthin-dllm):
- Base sampler = the repo's CACHED path (generate_with_prefix_cache_smc), which is the
  validated baseline. Per block, per chunk: one full forward (use_cache=True) -> truncate
  the KV cache to [:block_start] -> run that chunk's while-loop to completion -> discard
  the KV. The cache never crosses a resample boundary, so resampling reindexes only
  (x, logp, roots, log_w).
- Chunk unit = forward + transfer-index selection: the float64 (b, L, V) intermediates
  (log_softmax / gumbel) dominate memory, so they must stay chunk-sized.
- rng_mode='per_particle' (production): Gumbel noise per row from a keyed torch.Generator
  seeded by mix(seed_noise, row, block, step). Keyed by row POSITION (not lineage), so
  post-resample duplicates re-diverge. Chunk-schedule invariant by construction.
- rng_mode='legacy': replicates the repo's exact op order (fused rand_like from the GLOBAL
  torch RNG, including the cached path's dead Gumbel draw; CUDA-global multinomial;
  float32 weight math). Single-chunk only. Exists for bitwise equivalence testing (T1).
- Chopthin carries its unequal output weights (log_w = log(new_w)); multinomial resets.
  Both arms carry log_w across NON-resampled block boundaries (repo behavior).
"""
import hashlib
import math
import random
import time
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from chopthin import chopthin, ess_floor_from_eta
from generate_smc import get_transfer_index, add_gumbel_noise, get_num_transfer_tokens

ETA_DEFAULT = 3.0 + math.sqrt(8.0)


# ---------------------------------------------------------------------------
# Seeding helpers (sha256-based: stable across processes; Python hash() is salted)
# ---------------------------------------------------------------------------

def _stable_seed(base_seed: int, token_ids, tag: str) -> int:
    payload = f"{base_seed}|{tag}|".encode() + b",".join(
        str(int(t)).encode() for t in token_ids)
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def _mix64(*parts) -> int:
    payload = "|".join(str(int(p)) for p in parts).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2 ** 63)


# ---------------------------------------------------------------------------
# Transfer-index selection with EXTERNAL noise (per-particle rng mode).
# Mirrors generate_smc.get_transfer_index exactly, except the Gumbel noise tensor is
# supplied by the caller (drawn per row from keyed generators) instead of rand_like.
# ---------------------------------------------------------------------------

def _transfer_index_ext_noise(logits, temperature, mask_index, x, num_transfer_tokens,
                              threshold, noise, pos_temperature=None, pos_noise=None):
    if temperature == 0:
        logits_with_noise = logits
    else:
        l64 = logits.to(torch.float64)
        gumbel = (-torch.log(noise)) ** temperature
        logits_with_noise = l64.exp() / gumbel
    x0 = torch.argmax(logits_with_noise, dim=-1)

    log_pt = F.log_softmax(logits.to(torch.float64), dim=-1)
    x0_logp = torch.squeeze(
        torch.gather(log_pt, dim=-1, index=torch.unsqueeze(x0, -1)), -1)
    x0_p = x0_logp.exp()

    x0 = torch.where(mask_index, x0, x)
    confidence = torch.where(mask_index, x0_p, torch.full_like(x0_p, -np.inf))

    # ---- TCT position temperature ------------------------------------------
    # Tempered Confidence Thresholding, Olausson & Jazbec et al., COLM 2026 (arXiv
    # 2604.09921), Algorithm 4:  b_k ~ Bernoulli( sigmoid( (c_k - lambda) / T_pos ) ).
    # Their Alg. 4 has NO progress guarantee (a step may commit nothing). Our while-loop
    # runs until the block is clear, so we keep this repo's existing guarantee that the
    # single most-confident masked position always commits. With that, T_pos -> 0 gives
    # exactly {c >= lambda} U {argmax}, which is the deterministic branch below.
    if pos_temperature is not None and float(pos_temperature) > 0.0:
        assert threshold is not None, "pos_temperature requires a confidence threshold"
        assert pos_noise is not None, "pos_temperature requires keyed position noise"
        p_keep = torch.sigmoid(
            (confidence.double() - float(threshold)) / float(pos_temperature))
        transfer_index = (pos_noise < p_keep) & mask_index
        has_mask = mask_index.any(dim=1)
        if bool(has_mask.any()):
            rows_ix = torch.arange(transfer_index.shape[0], device=transfer_index.device)
            top1 = torch.argmax(confidence, dim=1)
            transfer_index[rows_ix[has_mask], top1[has_mask]] = True
        return x0, transfer_index, x0_logp.float()

    transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
    if threshold is not None:
        num_transfer_tokens = mask_index.sum(dim=1, keepdim=True)
    for j in range(confidence.shape[0]):
        k_j = int(num_transfer_tokens[j])
        if k_j <= 0:
            continue
        _, select_index = torch.topk(confidence[j], k=k_j)
        transfer_index[j, select_index] = True
        if threshold is not None:
            for k in range(1, k_j):
                if confidence[j, select_index[k]] < threshold:
                    transfer_index[j, select_index[k]] = False
    return x0, transfer_index, x0_logp.float()


def _keyed_noise(shape, device, seed_noise, rows, block, step):
    """Per-row Gumbel uniforms from keyed generators; rows = iterable of GLOBAL row ids."""
    out = torch.empty(shape, dtype=torch.float64, device=device)
    for local_r, global_r in enumerate(rows):
        g = torch.Generator(device=device)
        g.manual_seed(_mix64(seed_noise, global_r, block, step))
        out[local_r] = torch.rand(shape[1:], generator=g, dtype=torch.float64,
                                  device=device)
    return out


# ---------------------------------------------------------------------------
# Disagreement metrics (pre-resample, block fully committed for all rows)
# ---------------------------------------------------------------------------

def _disagreement(region):
    """region: (N, L_region) committed tokens. Returns (frac_multi_unique, mean_pair_hamming)."""
    n = region.shape[0]
    if region.shape[1] == 0 or n < 2:
        return 0.0, 0.0
    differs = (region != region[0:1]).any(dim=0)
    frac = differs.float().mean().item()
    ham, pairs = 0.0, 0
    for i in range(n):
        for j in range(i + 1, n):
            ham += (region[i] != region[j]).float().mean().item()
            pairs += 1
    return frac, ham / max(pairs, 1)


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------

@torch.inference_mode()
def generate_smc_v2(model, prompt, *,
                    steps=8, gen_length=256, block_length=32, temperature=1.0,
                    pos_temperature=None,
                    remasking='low_confidence', mask_id=126336, threshold=0.9,
                    factor=None,
                    num_particles=16, chunk_size=3, use_kv_cache=True,
                    resampler='multinomial', force_resample=False, resample_start_block=0, reset_w_at_open=False, resample_schedule=None, deficit_cap=None, ess_threshold=0.5,
                    eta=ETA_DEFAULT,
                    alpha=1.0, alpha_ramp=False, debias_speed=False,
                    prm_fn=None, prm_beta=1.0, prm_weight_form='absolute',
                    base_seed: Optional[int] = None, rng_mode='per_particle',
                    collect_stats=True, verbose=False):
    """Returns (best_row 1x(L_prompt+gen_length), n_model_calls, info dict)."""
    t_start = time.time()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        # peak-memory window opens with the timer so the two cover the same interval
        for _d in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(_d)

    # ---- validation (plan A11) ----
    assert prompt.shape[0] == 1, "SMC v2 requires batch_size 1 (particle dim IS the batch)"
    # num_particles == 1 is allowed ONLY as the explicit independent-rollout mode:
    # one trajectory, its own base_seed, nothing to resample. Sixteen such runs with
    # distinct seeds give a textbook pass@16 control with no interaction of any kind.
    assert num_particles >= 1, "num_particles must be >= 1"
    _use_pos = pos_temperature is not None and float(pos_temperature) > 0.0
    if _use_pos:
        assert threshold is not None, "pos_temperature requires a confidence threshold"
        assert rng_mode != 'legacy', "pos_temperature is only defined on the keyed path"
    if num_particles == 1:
        assert resampler == 'none' or alpha == 0.0, \
            "single-particle mode is the independence control; use resampler='none'"
    assert gen_length % block_length == 0
    if factor is not None:
        raise NotImplementedError("factor/dynamic transfer not supported in v2")
    assert resampler in ('none', 'multinomial', 'systematic', 'chopthin')
    assert rng_mode in ('per_particle', 'legacy')
    assert remasking == 'low_confidence', "only low_confidence supported in v2"
    if rng_mode == 'legacy':
        assert chunk_size >= num_particles, "legacy rng mode is single-chunk only"
    if rng_mode == 'per_particle':
        assert base_seed is not None, "per_particle rng mode requires base_seed"

    # alpha=0 is meaningful: weights stay uniform -> gated never resamples
    # (independent particles / self-consistency); forced multinomial becomes
    # neutral Wright-Fisher drift; forced chopthin is an exact no-op (uniform
    # weights put every particle in the no-op band).
    assert alpha >= 0, "alpha must be non-negative"

    device = model.device
    N = num_particles
    prompt_len = prompt.shape[1]
    num_blocks = gen_length // block_length
    assert steps % num_blocks == 0
    steps_per_block = steps // num_blocks

    # ---- graduated resample schedule -------------------------------------------------
    # resample_schedule is a list/CSV of TOKEN intervals between successive resampler
    # calls, e.g. "128,64,32" = first gate after 128 generated tokens, next 64 tokens
    # later, then every 32 (last value repeats). Blocks are unchanged; this only changes
    # WHEN the gate may fire. None = the gate may fire at every block end (default).
    gate_blocks = None
    if resample_schedule is not None:
        _iv = [int(v) for v in str(resample_schedule).replace(" ", "").replace("-", ",").split(",") if v]
        assert _iv and all(v > 0 and v % block_length == 0 for v in _iv), \
            "resample_schedule entries must be positive multiples of block_length"
        gate_blocks = set(); _pos = 0; _k = 0
        while _pos < gen_length:
            _pos += _iv[_k] if _k < len(_iv) else _iv[-1]
            if _pos > gen_length:
                break
            gate_blocks.add(_pos // block_length - 1)
            _k += 1

    # ---- weight tempering (power-SMC-style sharpening of the self-reward) ----
    # alpha_ramp anneals alpha_t linearly from `alpha` (block 0) to 1.0 (last block):
    # flat early confidence is the least informative, so flatten selection pressure
    # early and restore it late. alpha=1.0 (default) is exactly the untempered path.
    def _alpha_for_block(b_i):
        if alpha_ramp and num_blocks > 1:
            return alpha + (1.0 - alpha) * (b_i / (num_blocks - 1))
        return float(alpha)

    # ---- seeding: two independent streams (token noise / resampling) ----
    prompt_ids = prompt[0].tolist()
    if base_seed is not None:
        seed_noise = _stable_seed(base_seed, prompt_ids, "noise")
        seed_resample = _stable_seed(base_seed, prompt_ids, "resample")
        # third independent stream; a distinct tag so the token-Gumbel stream is untouched
        seed_pos = _stable_seed(base_seed, prompt_ids, "postemp")
        py_rng = random.Random(seed_resample)                      # chopthin draws
        mult_gen = torch.Generator("cpu")                          # multinomial draws
        mult_gen.manual_seed(seed_resample % (2 ** 63))
    else:
        seed_noise = None
        seed_pos = None
        py_rng = random.Random()
        mult_gen = None

    # ---- particle state ----
    x = torch.full((N, prompt_len + gen_length), mask_id, dtype=torch.long, device=device)
    x[:, :prompt_len] = prompt
    logp = torch.zeros_like(x, dtype=torch.float32)
    log_w = torch.zeros(N, dtype=torch.float32, device=device)
    roots = torch.arange(N, device=device)
    # previous block's beta*logit(PRM), per particle, for the incremental weight form.
    # Follows the particles through resampling, exactly like x / logp / roots.
    prm_prev = None

    chunks = [slice(s, min(s + chunk_size, N)) for s in range(0, N, chunk_size)]
    n_calls = 0
    blocks_info = []

    def _step_chunk_cached(sl, idx_s, idx_t, block_i):
        """Run one chunk through the whole block (cached path port). Returns steps/row."""
        nonlocal n_calls
        rows = list(range(sl.start, sl.stop))
        a_w = _alpha_for_block(block_i)
        x_c = x[sl]          # view: in-place writes propagate
        logp_c = logp[sl]

        # first forward: full sequence, build + truncate cache (repo op order)
        out = model(x_c, use_cache=True)
        n_calls += 1
        logits_full = out.logits
        past = out.past_key_values
        del out
        mask_index = (x_c == mask_id)
        mask_index[:, idx_t:] = False

        if threshold is None:
            block_mask = (x_c[:, idx_s:idx_t] == mask_id)
            ntt = get_num_transfer_tokens(block_mask, steps_per_block)
        else:
            ntt = None

        if rng_mode == 'legacy':
            x0, ti, x0_lp = get_transfer_index(
                logits_full, temperature, remasking, mask_index, x_c,
                ntt[:, 0] if ntt is not None else None, threshold)
        else:
            noise = _keyed_noise(logits_full.shape, device, seed_noise, rows, block_i, 0)
            pnoise = (_keyed_noise(logits_full.shape[:2], device, seed_pos, rows, block_i, 0)
                      if _use_pos else None)
            x0, ti, x0_lp = _transfer_index_ext_noise(
                logits_full, temperature, mask_index, x_c,
                ntt[:, 0] if ntt is not None else None, threshold, noise,
                pos_temperature, pnoise)
            del noise, pnoise
        assert bool((ti & ~mask_index).any()) is False, "transfer at unmasked position"
        x_c[ti] = x0[ti]
        logp_c[ti] = x0_lp[ti]
        log_w[sl] += a_w * (x0_lp * ti.float()).sum(dim=1)
        del logits_full, x0, ti, x0_lp

        # truncate KV to prompt + previous blocks (repo loop)
        new_past = []
        for li in range(len(past)):
            new_past.append(())
            for j in range(len(past[li])):
                new_past[li] += (past[li][j][:, :, :idx_s],)
        past = new_past

        steps_done = torch.full((len(rows),), 1, dtype=torch.long)
        row_active_prev = (x_c[:, idx_s:idx_t] == mask_id).any(dim=1)
        i = 1
        while True:
            active_mask_region = (x_c[:, idx_s:idx_t] == mask_id)
            still = active_mask_region.any(dim=1)
            newly_done = row_active_prev & ~still
            steps_done[newly_done.cpu()] = i
            row_active_prev = still
            if not bool(still.any()):
                break

            suffix = x_c[:, idx_s:]
            logits = model(suffix, past_key_values=past, use_cache=True).logits
            n_calls += 1
            if rng_mode == 'legacy':
                # repo cached path: dead Gumbel draw whose x0 is overwritten; kept for
                # bitwise RNG-stream equivalence with the original function
                _lwn = add_gumbel_noise(logits, temperature=temperature)
                _ = torch.argmax(_lwn, dim=-1)

            m_index = (suffix == mask_id)
            m_index[:, block_length:] = False

            if rng_mode == 'legacy':
                x0, ti, x0_lp = get_transfer_index(
                    logits, temperature, remasking, m_index, suffix,
                    ntt[:, i] if ntt is not None else None, threshold)
            else:
                noise = _keyed_noise(logits.shape, device, seed_noise, rows, block_i, i)
                pnoise = (_keyed_noise(logits.shape[:2], device, seed_pos, rows, block_i, i)
                          if _use_pos else None)
                x0, ti, x0_lp = _transfer_index_ext_noise(
                    logits, temperature, m_index, suffix,
                    ntt[:, i] if ntt is not None else None, threshold, noise,
                    pos_temperature, pnoise)
                del noise, pnoise
            assert bool((ti & ~m_index).any()) is False
            x_c[:, idx_s:][ti] = x0[ti]
            logp_c[:, idx_s:][ti] = x0_lp[ti]
            log_w[sl] += a_w * (x0_lp * ti.float()).sum(dim=1)
            del logits, x0, ti, x0_lp
            i += 1
        return steps_done.tolist()

    def _step_chunk_nocache(sl, idx_s, idx_t, block_i):
        """Non-cached variant (repo `generate` port), kept as a sanity mode."""
        nonlocal n_calls
        rows = list(range(sl.start, sl.stop))
        a_w = _alpha_for_block(block_i)
        x_c = x[sl]
        logp_c = logp[sl]
        if threshold is None:
            block_mask = (x_c[:, idx_s:idx_t] == mask_id)
            ntt = get_num_transfer_tokens(block_mask, steps_per_block)
        else:
            ntt = None
        steps_done = torch.full((len(rows),), 0, dtype=torch.long)
        row_active_prev = torch.ones(len(rows), dtype=torch.bool, device=device)
        i = 0
        while True:
            still = (x_c[:, idx_s:idx_t] == mask_id).any(dim=1)
            newly_done = row_active_prev & ~still
            steps_done[newly_done.cpu()] = i
            row_active_prev = still
            if not bool(still.any()):
                break
            logits = model(x_c).logits
            n_calls += 1
            mask_index = (x_c == mask_id)
            mask_index[:, idx_t:] = False
            if rng_mode == 'legacy':
                x0, ti, x0_lp = get_transfer_index(
                    logits, temperature, remasking, mask_index, x_c,
                    ntt[:, i] if ntt is not None else None, threshold)
            else:
                noise = _keyed_noise(logits.shape, device, seed_noise, rows, block_i, i)
                pnoise = (_keyed_noise(logits.shape[:2], device, seed_pos, rows, block_i, i)
                          if _use_pos else None)
                x0, ti, x0_lp = _transfer_index_ext_noise(
                    logits, temperature, mask_index, x_c,
                    ntt[:, i] if ntt is not None else None, threshold, noise,
                    pos_temperature, pnoise)
                del noise, pnoise
            assert bool((ti & ~mask_index).any()) is False
            x_c[ti] = x0[ti]
            logp_c[ti] = x0_lp[ti]
            log_w[sl] += a_w * (x0_lp * ti.float()).sum(dim=1)
            del logits, x0, ti, x0_lp
            i += 1
        return steps_done.tolist()

    # =======================================================================
    for b in range(num_blocks):
        if reset_w_at_open and resample_start_block > 0 and b == resample_start_block:
            log_w = torch.zeros_like(log_w)  # weight amnesty: forget the thinking phase
        idx_s = prompt_len + b * block_length
        idx_t = idx_s + block_length

        prior_region_snapshot = x[:, prompt_len:idx_s].clone() if collect_stats else None
        lw_block_start = log_w.clone() if debias_speed else None
        # weight as the resampler left it, before this block's self-reward accumulates
        lw_open = log_w.clone()

        steps_per_row = []
        for sl in chunks:
            if use_kv_cache:
                steps_per_row += _step_chunk_cached(sl, idx_s, idx_t, b)
            else:
                steps_per_row += _step_chunk_nocache(sl, idx_s, idx_t, b)

        # ---- speed debias: remove the component of this block's weight increment
        # that is linearly explained by steps-to-fill-the-block (population-level
        # fit, population mean preserved). Measured 2026-08-15: selection pressure
        # on speed is ~unchanged when controlling for correctness, i.e. the raw
        # weight selects on parallel-commitment aggressiveness, not quality.
        if debias_speed:
            inc = (log_w - lw_block_start).double()
            st = torch.tensor(steps_per_row, dtype=torch.float64, device=log_w.device)
            st_c = st - st.mean()
            var = float((st_c * st_c).sum())
            if var > 1e-12:
                beta = float((st_c * (inc - inc.mean())).sum()) / var
                inc = inc - beta * st_c
            log_w = (lw_block_start.double() + inc).float()
            del lw_block_start, inc, st, st_c

        # T5 invariants: block fully committed; prior blocks untouched
        assert int((x[:, idx_s:idx_t] == mask_id).sum()) == 0, "block not fully unmasked"
        if collect_stats and prior_region_snapshot is not None and idx_s > prompt_len:
            assert torch.equal(x[:, prompt_len:idx_s], prior_region_snapshot), \
                "committed tokens changed"

        # ---- PRM-guided weight ------------------------------------------------------
        # The block is fully committed here. Replace the self-reward weight with a process
        # reward model's belief about each particle's committed prefix. The self-reward
        # measures AUC 0.48 against correctness (chance); a PRM on the committed prefix
        # measures 0.74 at 25% of the way through and 0.83 at 50% (job 47695).
        # log_w = beta * logit(p) keeps the weight on a log scale, so the deficit cap and the
        # ESS computation below are untouched. Scores are clamped so a saturated PRM cannot
        # produce an infinite weight. prm_fn=None leaves every existing path bitwise unchanged.
        _prm_scores = None
        if prm_fn is not None:
            _p = prm_fn(x[:, prompt_len:idx_t], b)
            _p = torch.as_tensor(list(_p), dtype=torch.float64, device=log_w.device)
            assert _p.shape == (N,), "prm_fn returned %s, expected (%d,)" % (tuple(_p.shape), N)
            _p = _p.clamp(1e-3, 1.0 - 1e-3)
            _pot = (float(prm_beta) * torch.log(_p / (1.0 - _p))).float()
            if prm_weight_form == 'difference':
                # PG-DLM Eq 5: the incremental weight is the CHANGE in partial reward, and it
                # ACCUMULATES onto whatever the resampler left behind, so chopthin's carried
                # weights propagate. At b=0 there is no predecessor; the reward of the fully
                # masked state is identical across particles, so it cancels in the softmax.
                log_w = lw_open + (_pot if prm_prev is None else _pot - prm_prev)
            elif prm_weight_form == 'absolute':
                log_w = _pot
            else:
                raise ValueError("prm_weight_form must be 'absolute' or 'difference', got %r"
                                 % (prm_weight_form,))
            prm_prev = _pot
            _prm_scores = [float(v) for v in _p.cpu()]

        # ---- bounded deficit (truncated importance weighting) ------------------------
        # No particle may trail the block leader by more than deficit_cap nats when the
        # weights are USED. cap = ln(N) puts a hopeless particle at 1/N of the leader
        # instead of e^-20: multinomial keeps it w.p. ~1-(1-1/N)^N ~ 0.4 instead of ~0,
        # and Chopthin keeps it with probability w/a, NOT 1. Chopthin passes a particle
        # through untouched only on [a, eta*a/2), a band spanning a ratio of eta/2 = 2.91,
        # while the cap permits e^cap = N = 16, so a lifted particle usually stays in the
        # thin branch and is merely raised within it. Measured on GSM8K doc 0, block 0:
        # w 5.5e-6 -> 0.0314 against the solved a = 0.0412, so survival goes 0.0002 -> 0.76.
        # (a is solved so expected offspring sum to N; a ~ 1/(eta*N) is off by ~4x here.)
        # Zero thinning would need cap <= ln(eta/2) = 1.07 while the ESS floor needs
        # cap > ln(3+sqrt8) = 1.76: disjoint by exactly ln 2, so some loss is structural.
        # Measured over GSM8K: 0% of resampling events lose no particle, in every arm.
        # Bounds the weight ratio to exp(cap) at every gate, so it shrinks
        # BOTH factors of the conserved product (gates fired) x (lineages killed per gate).
        # Ionides 2008 (truncated IS); Hesterberg 1995 (defensive IS).
        # The incremental form needs log_w to stay a clean accumulator, so it caps a COPY.
        # Every other path keeps the historical in-place cap, which is bitwise identical for
        # them because log_w is overwritten at the next block anyway.
        _cap_copy = (prm_fn is not None and prm_weight_form == 'difference')
        if deficit_cap is not None:
            if _cap_copy:
                log_w_used = torch.maximum(log_w, log_w.max() - float(deficit_cap))
            else:
                log_w = torch.maximum(log_w, log_w.max() - float(deficit_cap))
                log_w_used = log_w
        else:
            log_w_used = log_w

        # ---- weights / ESS (production math in float64; legacy replicates repo) ----
        if rng_mode == 'legacy':
            w32 = torch.exp(log_w_used - log_w_used.max())
            w32 = w32 / w32.sum()
            ess = float(1.0 / (w32.pow(2).sum()))
            wnorm = w32.double()
        else:
            logw64 = log_w_used.double()
            wnorm = torch.exp(logw64 - torch.logsumexp(logw64, dim=0))
            ess = float(1.0 / wnorm.square().sum())
        assert 0.999 <= ess <= N + 1e-6, f"ESS out of range: {ess}"

        rec = None
        if collect_stats:
            region = x[:, idx_s:idx_t]
            cum_region = x[:, prompt_len:idx_t]
            d_frac, d_ham = _disagreement(region)
            c_frac, c_ham = _disagreement(cum_region)
            rec = {
                "b": b, "n_steps_max": max(steps_per_row),
                "n_steps_per_row": steps_per_row,
                "ess_pre": ess, "weights_pre": [float(v) for v in wnorm.cpu()],
                "prm_scores": _prm_scores,
                "disagree_frac_block_pre": d_frac, "pairwise_hamming_block_pre": d_ham,
                "disagree_frac_cum_pre": c_frac, "pairwise_hamming_cum_pre": c_ham,
                "resampled": False, "ancestors": None, "weights_post": None,
            }

        # resampler='none': the explicit independence control. Weights still accumulate
        # exactly as in the SMC arms (so final_log_w is comparable), but the gate is
        # disabled, so the ONLY difference from an SMC arm is the resampling itself.
        if resampler == 'none':
            do_resample = False
        else:
            do_resample = force_resample or (ess < ess_threshold * N)
        if b < resample_start_block:  # late gate: no selection during the uninformed phase
            do_resample = False
        if gate_blocks is not None and b not in gate_blocks:  # graduated schedule
            do_resample = False
        if do_resample:
            if resampler == 'multinomial':
                if rng_mode == 'legacy':
                    k_idx = torch.multinomial(wnorm.float().to(device), N,
                                              replacement=True).squeeze(-1)
                else:
                    k_idx = torch.multinomial(wnorm.float().cpu(), N,
                                              replacement=True,
                                              generator=mult_gen).to(device)
                new_log_w = torch.zeros(N, dtype=torch.float32, device=device)
                w_post = None
            elif resampler == 'systematic':
                # classic systematic resampling (Douc et al. 2005): one uniform,
                # N evenly spaced pointers through the CDF; equal-weight reset.
                cum = torch.cumsum(wnorm.cpu(), dim=0)
                if mult_gen is not None:
                    u0 = torch.rand(1, generator=mult_gen).double() / N
                else:
                    u0 = torch.rand(1).double() / N
                pts = u0 + torch.arange(N, dtype=torch.float64) / N
                k_idx = torch.searchsorted(cum, pts).clamp_max(N - 1).to(device)
                new_log_w = torch.zeros(N, dtype=torch.float32, device=device)
                w_post = None
            else:  # chopthin, carried weights (bound to resampler; plan A7)
                anc, new_w = chopthin([float(v) for v in wnorm.cpu()], eta=eta, N=N,
                                      rng=py_rng)
                assert len(anc) == N and len(new_w) == N, \
                    f"chopthin returned {len(anc)}/{len(new_w)} items, expected {N}"
                k_idx = torch.tensor(anc, dtype=torch.long, device=device)
                w_post_t = torch.tensor(new_w, dtype=torch.float64)
                ratio = float(w_post_t.max() / w_post_t.min())
                assert ratio <= eta * (1 + 1e-9), f"chopthin ratio {ratio} > eta {eta}"
                new_log_w = torch.log(w_post_t).float().to(device)
                w_post = [float(v) for v in w_post_t]
            x = x[k_idx]
            logp = logp[k_idx]
            roots = roots[k_idx]
            if prm_prev is not None:
                prm_prev = prm_prev[k_idx]
            log_w = new_log_w
            if rec is not None:
                rec["resampled"] = True
                rec["ancestors"] = [int(v) for v in k_idx.cpu()]
                rec["weights_post"] = w_post
        if rec is not None:
            rec["unique_roots_post"] = int(torch.unique(roots).numel())
            if blocks_info:
                assert rec["unique_roots_post"] <= blocks_info[-1]["unique_roots_post"], \
                    "unique_roots increased"
            blocks_info.append(rec)
        if verbose:
            print(f"[v2] block {b + 1}/{num_blocks} steps={max(steps_per_row)} "
                  f"ess={ess:.2f} resampled={do_resample}")

    if force_resample and collect_stats:
        assert sum(r["resampled"] for r in blocks_info) == num_blocks

    best = int(torch.argmax(logp.sum(dim=1)))
    info = {
        "config": {
            "prm_weight_form": prm_weight_form,
            "steps": steps, "gen_length": gen_length, "block_length": block_length,
            "temperature": temperature, "threshold": threshold,
            "pos_temperature": pos_temperature,
            "prm_guided": prm_fn is not None,
            "prm_beta": (prm_beta if prm_fn is not None else None),
            "num_particles": N, "chunk_size": chunk_size, "use_kv_cache": use_kv_cache,
            "resampler": resampler, "force_resample": force_resample, "resample_start_block": resample_start_block, "reset_w_at_open": reset_w_at_open, "resample_schedule": resample_schedule, "deficit_cap": deficit_cap, "gate_blocks": (sorted(gate_blocks) if gate_blocks is not None else None),
            "ess_threshold": ess_threshold, "eta": eta, "rng_mode": rng_mode,
            "base_seed": base_seed,
            "alpha": alpha, "alpha_ramp": alpha_ramp, "debias_speed": debias_speed,
        },
        "prompt_len": prompt_len,
        "prompt_sha256": hashlib.sha256(
            ",".join(str(t) for t in prompt_ids).encode()).hexdigest(),
        "n_model_calls": n_calls,
        "wall_time_s": time.time() - t_start,
        "peak_mem_bytes": ([int(torch.cuda.max_memory_allocated(_d))
                            for _d in range(torch.cuda.device_count())]
                           if torch.cuda.is_available() else None),
        "selected_particle": best,
        "roots": [int(v) for v in roots.cpu()],
        "logp_sum": [float(v) for v in logp.sum(dim=1).cpu()],
        "final_log_w": [float(v) for v in log_w.cpu()],
        "sequences": x[:, prompt_len:].cpu().tolist(),
        "blocks": blocks_info,
        "ess_floor": ess_floor_from_eta(eta, N) if resampler == 'chopthin' else None,
    }
    return x[best:best + 1], n_calls, info
