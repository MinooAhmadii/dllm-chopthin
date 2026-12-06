# Accuracy tables

**Open these to see accuracy.** The `.jsonl` files one level up are the per-particle
reward scores a selector argmaxes over, not correctness. These `.txt` files are the
computed numbers, generated from the raw dumps on the cluster.

| file | benchmarks | arms | readout |
|---|---|---|---|
| `table_A_self_reward.txt` | MATH-500, GSM8K | SR-SMC, chopthin (no cap), Chopthin+cap | PRM-argmax, best-of-N, coverage, majority, distinct |
| `table_C_math_prm.txt` | MATH-500 | SR-SMC, Chopthin+cap, Chopthin+cap+PRM | PRM-argmax, coverage, majority, distinct, mean distinct trajectories |
| `table_A_code.txt` | HumanEval, MBPP | SR-SMC, chopthin (no cap), Chopthin+cap | coverage, best-of-N (own reward), majority, distinct programs |
| `dream_math_prm.txt` | MATH-500 | Dream-7B: Multinomial+PRM, Chopthin+cap+PRM | confidence, majority, distinct, reward-model argmax, coverage, lineages, distinct outputs |
| `dream_code_selectors.txt` | HumanEval, MBPP | Dream-7B: multinomial, chopthin (no cap), Chopthin+cap | confidence, majority, distinct, coverage, clusters, unparsable |
| `dream_selectors_complete.txt` | MATH-500, GSM8K, HumanEval, MBPP | Dream-7B: SR-SMC, Chopthin+floor; on MATH-500 also with the PRM in the weight | confidence, majority, distinct, reward model, coverage |

The three `dream_*` tables are from Dream-7B runs. The Dream generation code is not in this repository.

## The headline numbers

Chopthin+cap against SR-SMC, self-rewarded generation, PRM-argmax readout:

| benchmark | SR-SMC | Chopthin+cap | coverage SR-SMC -> ours |
|---|---|---|---|
| MATH-500 | 49.00 | **52.40** | 54.20 -> **63.60** |
| GSM8K | 88.17 | **90.52** | 90.83 -> **94.24** |

Putting the PRM inside the weight as well (MATH-500, all 500 problems):

| arm | PRM-argmax | coverage | distinct trajectories |
|---|---|---|---|
| SR-SMC | 49.00 | 54.20 | 6.90 |
| Chopthin+cap | 52.40 | 63.60 | 10.53 |
| Chopthin+cap+PRM | **55.00** | **67.60** | **13.60** |

Coverage moves further than accuracy in every cell. That is the paper's point: the
resampler decides how many distinct correct answers the population contains, and the
selector decides how much of that gets converted.

## What is deliberately absent

**Table C GSM8K, HumanEval and MBPP.** Those runs are still generating. Scoring a
partially generated test set produces a number that looks real and is not, so nothing is
reported until the benchmark is complete.

## Regenerating

These are captured from the cluster, where the raw dumps live:

```
postemp/table_a_prm.py    -> table_A_self_reward.txt
postemp/tablec_math.py    -> table_C_math_prm.txt
postemp/code_selectors.py -> table_A_code.txt
```

Every comparison is paired: arms are compared only on problems that every arm in the
comparison has finished, so a partially complete run cannot flatter itself with an
easier subset. Significance is an exact McNemar test on the paired wins and losses.
