"""GSM8K split into three contiguous doc ranges.

lm-eval's --limit only takes the FIRST n docs, so a long run cannot be split across GPUs without
custom tasks. Unsharded, GSM8K with a PRM is a single ~49h job and adding GPUs does not help.
Sharded in three, the longest job is ~16h.

doc_id in each shard's dump restarts at 0. To merge back to original ids: OFFSETS[k] + doc_id.
"""
BOUNDS = [(0, 440), (440, 880), (880, 1319)]
OFFSETS = [b[0] for b in BOUNDS]


def _slice(dataset, k):
    lo, hi = BOUNDS[k]
    return dataset.select(range(lo, min(hi, len(dataset))))


def shard0(dataset):
    return _slice(dataset, 0)


def shard1(dataset):
    return _slice(dataset, 1)


def shard2(dataset):
    return _slice(dataset, 2)


# Shard 2 split in half on 2026-09-18 so the last GSM8K range can run on two GPUs instead
# of one; it had become the long pole. Offsets: shard2a -> 880 + doc_id, shard2b -> 1100 + doc_id.
HALVES = [(880, 1100), (1100, 1319)]


def shard2a(dataset):
    lo, hi = HALVES[0]
    return dataset.select(range(lo, min(hi, len(dataset))))


def shard2b(dataset):
    lo, hi = HALVES[1]
    return dataset.select(range(lo, min(hi, len(dataset))))
