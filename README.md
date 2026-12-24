<h1 align="center">Keep the Lineages Alive</h1>
<h3 align="center">Diversity-Preserving Resampling for Diffusion LLM Decoding</h3>

<p align="center">
  Minoo Ahmadi, Seyedarmin Azizi, Mehdi Kamal, Massoud Pedram<br>
  University of Southern California
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=mhJjOeX7oY"><img src="https://img.shields.io/badge/Paper-OpenReview-8c1b13" alt="Paper on OpenReview"></a>
  <a href="https://arxiv.org/abs/2610.25932"><img src="https://img.shields.io/badge/arXiv-2610.25932-b31b1b" alt="arXiv 2610.25932"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2e7d32" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Python-3.10+-3776ab" alt="Python 3.10+">
</p>

Official code for the paper, accepted at ICLR 2027.

<p align="center">
  <img src="figures/lpsmc_fig1.svg" alt="Multinomial vs Chopthin resampling on the same four particles" width="900">
</p>

*Four particles on the problem (1+2)×3 = 9, resampled after the first block (color = founding lineage, bar = normalized weight, ✕ = deleted, R = surviving lineages). Multinomial resampling makes three copies of the heaviest lineage, which ends wrong, and 2 lineages remain; Chopthin keeps 3 lineages with unequal weights, and two of them end right.*

## What it does

SMC decoding for masked diffusion LLMs runs N partial generations in parallel, weights each by a reward (the decoder's own confidence, as in Self-Rewarding SMC, or an external process reward model) and resamples them at block boundaries when the effective sample size falls below N/2. Multinomial resampling copies the heavy particles and deletes the light ones, so a lineage that could still reach a correct answer can disappear while the ESS resets to its maximum. LP-SMC (lineage-preserving SMC) changes only this step: **Chopthin resampling** bounds the ratio between the largest and smallest returned weight by η instead of equalizing all weights, and an **input weight floor** raises every weight to at least e<sup>−κ</sup> of the maximum before resampling, so a lineage with low early weight keeps a chance to recover. Neither adds a model evaluation.

## Install

```bash
git clone https://github.com/MinooAhmadii/keep-the-lineages-alive
cd keep-the-lineages-alive
pip install -r requirements.txt
```

Python 3.10+, one 48 GB GPU per job (two when the reward model is in the weight). `transformers` is pinned to 4.47.1 and `lm-eval` to 0.4.12, the versions of the paper's runs. LLaDA-1.5 (`GSAI-ML/LLaDA-1.5`), the reward model (`Qwen/Qwen2.5-Math-PRM-7B`, or a local copy named by `PRM_PATH`) and the four benchmarks are downloaded from Hugging Face.

## Run

```bash
scripts/run_arm.sh srsmc   math500 dumps/srsmc_math   --limit 500                     # SR-SMC (multinomial)
scripts/run_arm.sh chopcap math500 dumps/chopcap_math --limit 500                     # LP-SMC
scripts/run_arm.sh chopcap gsm8k   dumps/chopcap_gsm  --num_fewshot 5 --limit 1319
```

The arms are `srsmc` and `chopcap` (decoder confidence in the weight), `multprm` and `chopprm` (the same pair with the reward model in the weight) and `rollout` (16 independent samples, `ROLLOUT=0` to `15`). The tasks are `math500`, `gsm8k`, `humaneval`, `mbpp` and the shards under `tasks/`. Defaults are the paper's settings (N = 16, 256 tokens in blocks of 32, commit threshold 0.9, temperature 1, ESS trigger 0.5, η = 3+√8, κ = ln 16), set once in `src/configs/arms.yaml`, where the floor κ is the field `deficit_cap`. Every particle is saved to `<dump_dir>/records.jsonl`. Shards restart `doc_id` at 0, so apply the offsets in `arms.yaml` before merging them. HumanEval and MBPP grading executes model-written code; run it in an isolated environment.

`src/dllm_chopthin/` holds the decoder, the SMC loop, Chopthin and the floor, for LLaDA-1.5; `scripts/` the entry point (`run_arm.sh --print <arm>` shows an arm's arguments without a GPU); `tests/` the CPU tests (`python -m pytest`); `results/` the per-particle reward-model scores of the LLaDA-1.5 runs, described in [`results/README.md`](results/README.md).

## Citation

```bibtex
@inproceedings{ahmadi2027lineages,
  title     = {Keep the Lineages Alive: Diversity-Preserving Resampling for Diffusion {LLM} Decoding},
  author    = {Ahmadi, Minoo and Azizi, Seyedarmin and Kamal, Mehdi and Pedram, Massoud},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License

MIT. Built on [Self-Rewarding SMC](https://github.com/Algolzw/self-rewarding-smc) (MIT); file-level provenance in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
