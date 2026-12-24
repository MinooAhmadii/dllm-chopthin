# Result files

The `.jsonl` files here hold one record per problem and arm, with one score per particle (`N = 16`). They are the reward-model scores a selector takes the argmax over, not correctness; the accuracy tables are in the paper.

All files come from this project's own runs: LLaDA-1.5, `gen_length=256`, `N=16`, with the arm settings in `../src/configs/arms.yaml`. The arm names in the files carry a benchmark suffix (`_math`, `_gsm`, `_he`, `_mbpp`); `chop_gsm` is Chopthin without the floor, `chopcap_*` is LP-SMC and `srsmc_*` is SR-SMC.

Every file was written by a scoring pass over finished generations, one RTX A6000 per job, with no generation in the pass. The reward models are Qwen2.5-Math-PRM-7B (`Qwen/Qwen2.5-Math-PRM-7B`) for the math files, AceCodeRM-7B (`TIGER-Lab/AceCodeRM-7B`, a scalar value head read at the last token) for `code_rm_scores.jsonl`, and CodePRM (the `priv-True` LoRA adapter and value head released in `SIMONLQY/CodePRM`, merged into `Qwen/Qwen2.5-Coder-7B-Instruct`) for `code_rm_codeprm.jsonl`.

| File | Records | Arms (records each) | Fields | Scores from | sha256 |
|---|---|---|---|---|---|
| `bon_scores_l256_math.jsonl` | 1000 | `srsmc_math`, `chopcap_math` (500) | `arm`, `doc_id`, `gold`, `scores` | Qwen2.5-Math-PRM-7B | `472f8da85ec4a731…` |
| `bon_scores_tablec.jsonl` | 500 | `chopprm_math` (500) | `arm`, `doc_id`, `gold`, `scores` | Qwen2.5-Math-PRM-7B | `f92317ee1fbbe26e…` |
| `bon_scores_l256_gsmfull.jsonl` | 2638 | `srsmc_gsm`, `chop_gsm` (1319) | `arm`, `doc_id`, `gold`, `scores` | Qwen2.5-Math-PRM-7B | `6e1bdb21cb4dab9c…` |
| `bon_scores_l256_chopgsm.jsonl` | 1319 | `chopcap_gsm` (1319) | `arm`, `doc_id`, `gold`, `scores` | Qwen2.5-Math-PRM-7B | `3515dcd98ce3e5fe…` |
| `code_rm_scores.jsonl` | 1292 | `srsmc_he`, `chopcap_he` (164); `srsmc_mbpp`, `chopcap_mbpp` (482) | `arm`, `doc_id`, `scores` | AceCodeRM-7B | `e79b6315f6a6f9d2…` |
| `code_rm_codeprm.jsonl` | 1292 | same four arms as above | `model`, `arm`, `doc_id`, `scores`, `scores_mean` | CodePRM; `scores` is the value at the last token, `scores_mean` the mean over the response tokens | `5a024739435a521c…` |

## Source and license

- **Scores.** Produced by this project's runs; no third-party data. License: the repository's license (MIT).
- **`gold` field (math files only).** The reference answer of each problem as stored by `lm-eval` 0.4.12: MATH-500 from `HuggingFaceH4/MATH-500` (the 500-problem subset of MATH by Lightman et al., 2023; MATH by Hendrycks et al., 2021, MIT), GSM8K from the `openai/gsm8k` test split (Cobbe et al., 2021, MIT). The `lm-eval` 0.4.12 normalizer deletes the unit string `ft` anywhere in an answer, so some MATH-500 golds read `\le(` for `\left(` and `\iny` for `\infty`; the same normalizer runs over the prediction, so grading is unaffected.
- **Code files.** Scores only; no problem text, tests or programs.

No private, clinical, gated or restricted data is in these files.

Full checksums (`sha256sum results/*.jsonl` from the repository root):

```
3515dcd98ce3e5fe5b08456c619c98133ac2fcf6c930aca8388f3fe75fb4b5f2  results/bon_scores_l256_chopgsm.jsonl
6e1bdb21cb4dab9c098a83a3a8d38cabff66c9b20a0a9e80e8a5889e2de10e35  results/bon_scores_l256_gsmfull.jsonl
472f8da85ec4a73134d7f162462426380dd244c3ac88c0523a85bc01f6aa1583  results/bon_scores_l256_math.jsonl
f92317ee1fbbe26ed0f62c6a5500087b630dc94091baed6a1afcb089dd3ae579  results/bon_scores_tablec.jsonl
5a024739435a521c7cb6b7d986504a94fd56ae4b72db768d6b2a2c3fb577e823  results/code_rm_codeprm.jsonl
e79b6315f6a6f9d2ec91f2a6b9fbbd0d426a61329fb02b629ed270322337089a  results/code_rm_scores.jsonl
```
