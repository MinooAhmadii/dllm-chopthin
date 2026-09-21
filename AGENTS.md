# AGENTS.md — project context for Codex / Claude Code

## What this is

The code and results behind the ICLR paper on diversity-preserving resampling for masked
diffusion LM decoding. Chopthin plus a deficit cap, replacing SR-SMC's multinomial
resampling, evaluated with the decoder's own confidence in the weight and again with an
external process reward model.

## Hard rules

- **Keep this repository private until the review concludes.** Double-blind submission.
- **Never commit raw dumps.** `*/records.jsonl` is gitignored. They are gigabytes.
- **Do not change a generation argument** without changing it for every arm. The arms are
  comparable only because they differ in exactly three fields: `resampler`, `deficit_cap`,
  `prm_guided`.
- **Pins are deliberate.** `transformers==4.47.1`, `lm-eval==0.4.12`. A different
  `transformers` changes generation and breaks comparability with everything already run.

## The traps, in order of how much damage they have caused

1. **Shard `doc_id` restarts at 0.** Merging shards on `doc_id` alone collapses them onto
   each other. GSM8K once read 86.78 instead of 83.47 this way: 1319 problems merged onto
   440. Offsets are in `src/configs/arms.yaml` under `shard_offsets`. GSM8K is handled by
   the loaders; **the code-shard offsets (`shard_index * 25`) are not yet wired in.**
2. **Never score a partially generated test set.** Coverage and selector accuracy on a
   partial set are meaningless and have been mistaken for real numbers before.
3. **A cancelled Slurm array task does not return to the queue.** It silently disappears
   from the schedule and the benchmark comes out short with nothing to flag it.
4. **The MATH gold corruption is cosmetic.** See README. Do not "fix" it by rescoring;
   it was verified to change zero verdicts.

## Layout

| path | what |
|---|---|
| `src/dllm_chopthin/chopthin.py` | the resampler: thin, keep, chop; offspring function `h` |
| `src/dllm_chopthin/generate_smc_v2.py` | the SMC loop, the ESS gate, the deficit cap |
| `src/dllm_chopthin/eval_llada.py` | lm-eval model adapter, dump writer |
| `src/dllm_chopthin/sanitize.py`, `postprocess_code.py` | code-benchmark output handling |
| `src/configs/arms.yaml` | the five arms; single source of truth for run parameters |
| `tasks/` | lm-eval task definitions, including the shard splits |
| `results/` | per-problem selector scores; rebuild any table without regenerating |
| `logs/` | trimmed job logs: arm, full config, outcome, final rate |

## Conventions

- `uv` for environments, dependencies in `pyproject.toml`, `uv.lock` committed.
- Config separate from logic; nothing that could change is hardcoded.
- Type hints; abstract base plus adapter subclasses rather than `if/elif` chains.
