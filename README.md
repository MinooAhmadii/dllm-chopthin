# Diversity-preserving resampling for diffusion-LM SMC decoding

> **This repository is private and must stay private until the review concludes.**
> The paper is under double-blind review. Making this public links the method, the
> deficit cap and the four arms to the authors.

Masked diffusion language models decode a block at a time and never revise a committed
token, so an early mistake is permanent. Self-Rewarding SMC (SR-SMC) hedges by running
`N` trajectories in parallel, weighting each by the confidence of the tokens it commits,
and resampling when the effective sample size falls below `N/2`.

That resampling step is multinomial: it draws ancestors independently and resets every
weight to `1/N`. Doing so can delete every trajectory that held a distinct answer while
leaving ESS at its maximum, because ESS measures the weights and not how many distinct
lineages survive.

This repository replaces the resampler with **Chopthin**, which bounds the ratio of the
weights it returns and carries unequal weights forward instead of flattening them, and
adds a **deficit cap** on the input weights so a trajectory cannot fall arbitrarily far
behind the highest-weight one before resampling. Neither costs an extra model call.

## The arms

Five configurations, defined once in `src/configs/arms.yaml` with values read out of the
actual run records rather than transcribed from job scripts.

| arm | resampler | deficit cap | reward in the weight | role |
|---|---|---|---|---|
| `srsmc` | multinomial | none | decoder confidence | baseline |
| `chopcap` | chopthin | 2.7726 | decoder confidence | ours |
| `multprm` | multinomial | none | Qwen2.5-Math-PRM-7B | baseline |
| `chopprm` | chopthin | 2.7726 | Qwen2.5-Math-PRM-7B | ours |
| `rollout` | none (`N=1`) | none | none | matched-compute control |

Every other setting is shared: LLaDA-1.5, `gen_length=256`, `steps=8`, `block_length=32`,
`N=16`, `threshold=0.9`, `temperature=1.0`, gate at `ESS < N/2`, `base_seed=1234`,
per-particle RNG. The arms differ in exactly three fields, so any difference between them
is attributable to the resampler, the cap, or the reward signal.

`eta = 3 + sqrt(8) = 5.8284...` is not arbitrary. Chopthin's weight-ratio bound implies
`ESS(w+) >= 4*eta*N/(eta+1)^2`, and at that value the floor is exactly `N/2`, so a
resampling event cannot leave the population below the gate that triggered it.

The cap `kappa = 2.7726` must exceed `kappa* = ln(3 + sqrt(8)) = 1.7627`. Below that
threshold the cap would suppress the gate entirely and the sampler would stop resampling.

## Benchmarks

MATH-500 (500), GSM8K (1319), HumanEval (164), MBPP (482). All at `L=256`, full test sets.

GSM8K and the code benchmarks are generated in shards so an interrupted job costs a shard
rather than a benchmark. **Every shard restarts `doc_id` at 0.** Merging on `doc_id`
alone silently collapses shards onto each other; the offsets are in `arms.yaml` under
`shard_offsets` and must be applied before anything is scored.

## Layout

```
src/dllm_chopthin/   decoder, SMC loop, chopthin, cap, PRM path
src/configs/         arms.yaml: the five arms and the shard offsets
tasks/               lm-eval task definitions for the four benchmarks
results/             per-problem selector scores (jsonl), enough to rebuild every table
logs/                trimmed job logs: arm, full config, outcome, final rate
scripts/             scoring and table-building entry points
```

Raw generation dumps are gigabytes and are not in git. `.gitignore` excludes them.

## Reproducing

```bash
uv venv && uv pip install -r requirements.txt
```

`transformers` is pinned to 4.47.1 and `lm-eval` to 0.4.12 deliberately. A different
`transformers` changes generation, and results stop being comparable across arms. A
different `lm-eval` changes the MATH answer normalizer (see `logs/README.md`).

## A note on the MATH golds

lm-eval 0.4.12's Minerva normalizer strips unit strings with a plain substring
`replace`, and one of the units is `"ft"`. Any `ft` anywhere is deleted, so `\left(`
becomes `\le(` and `\infty` becomes `\iny` in the stored `gold` field for 9 of the 500
MATH problems. This is inherited from appendix D of Lewkowycz et al. (2022) and fixed in
later lm-eval.

It changes no result. The same normalizer runs over the prediction and the gold, so both
sides get the same corruption and still match. Verified directly: grading all 500
predictions against the corrupted golds and against corrected ones gives zero disagreeing
verdicts.
