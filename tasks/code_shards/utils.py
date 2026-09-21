"""HumanEval and MBPP split into ~1 hour doc ranges.

At the observed 142 s/problem with a PRM in the weight, 25 problems is about an hour, so a
job that is killed costs at most an hour rather than a whole benchmark. eval_llada does not
resume, so a partially finished run has to be redone from problem 0; sharding is what makes
that cheap.

doc_id restarts at 0 in every shard's dump. To merge back: OFFSET[shard] + doc_id, where
the offsets are the range starts below. This is the same convention as gsm8k_shards, and
postemp/fix_offsets.py must know about these names before any analysis merges them.

The metric and filter functions are re-exported from the stock lm-eval tasks so the shards
score exactly as the unsharded benchmarks do.
"""
from lm_eval.tasks.humaneval.utils import pass_at_k, build_predictions  # noqa: F401
from lm_eval.tasks.mbpp.utils import pass_at_1, list_fewshot_samples    # noqa: F401

CHUNK = 25
HE_N, MBPP_N = 164, 482

HE_BOUNDS   = [(i, min(i + CHUNK, HE_N))   for i in range(0, HE_N, CHUNK)]
MBPP_BOUNDS = [(i, min(i + CHUNK, MBPP_N)) for i in range(0, MBPP_N, CHUNK)]


def _slice(dataset, lo, hi):
    return dataset.select(range(lo, min(hi, len(dataset))))


def he_s0(dataset):
    return _slice(dataset, 0, 25)


def he_s1(dataset):
    return _slice(dataset, 25, 50)


def he_s2(dataset):
    return _slice(dataset, 50, 75)


def he_s3(dataset):
    return _slice(dataset, 75, 100)


def he_s4(dataset):
    return _slice(dataset, 100, 125)


def he_s5(dataset):
    return _slice(dataset, 125, 150)


def he_s6(dataset):
    return _slice(dataset, 150, 164)


def mbpp_s0(dataset):
    return _slice(dataset, 0, 25)


def mbpp_s1(dataset):
    return _slice(dataset, 25, 50)


def mbpp_s2(dataset):
    return _slice(dataset, 50, 75)


def mbpp_s3(dataset):
    return _slice(dataset, 75, 100)


def mbpp_s4(dataset):
    return _slice(dataset, 100, 125)


def mbpp_s5(dataset):
    return _slice(dataset, 125, 150)


def mbpp_s6(dataset):
    return _slice(dataset, 150, 175)


def mbpp_s7(dataset):
    return _slice(dataset, 175, 200)


def mbpp_s8(dataset):
    return _slice(dataset, 200, 225)


def mbpp_s9(dataset):
    return _slice(dataset, 225, 250)


def mbpp_s10(dataset):
    return _slice(dataset, 250, 275)


def mbpp_s11(dataset):
    return _slice(dataset, 275, 300)


def mbpp_s12(dataset):
    return _slice(dataset, 300, 325)


def mbpp_s13(dataset):
    return _slice(dataset, 325, 350)


def mbpp_s14(dataset):
    return _slice(dataset, 350, 375)


def mbpp_s15(dataset):
    return _slice(dataset, 375, 400)


def mbpp_s16(dataset):
    return _slice(dataset, 400, 425)


def mbpp_s17(dataset):
    return _slice(dataset, 425, 450)


def mbpp_s18(dataset):
    return _slice(dataset, 450, 475)


def mbpp_s19(dataset):
    return _slice(dataset, 475, 482)
