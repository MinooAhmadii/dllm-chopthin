#!/usr/bin/env python3
"""Global doc_id for a sharded dump.

Every shard restarts doc_id at 0. Merging on doc_id alone collapses shards onto each
other: GSM8K once read 86.78 instead of 83.47 because 1319 problems merged onto 440.
Any loader that reads a sharded dump must go through this.
"""
from __future__ import annotations

GSM8K_OFFSETS = {"gsm0": 0, "gsm1": 440, "gsm2a": 880, "gsm2b": 1100}
CODE_CHUNK = 25


def offset_for(tag: str) -> int:
    """Offset to add to a shard-local doc_id, from the dump directory name."""
    tail = tag.rstrip("/").split("/")[-1]
    for suffix, off in GSM8K_OFFSETS.items():
        if tail.endswith("_" + suffix):
            return off
    # humaneval_s3 / mbpp_s12 -> shard index * 25
    if "_s" in tail:
        head, _, idx = tail.rpartition("_s")
        if idx.isdigit() and ("humaneval" in head or "mbpp" in head):
            return int(idx) * CODE_CHUNK
    return 0


def global_doc_id(tag: str, local_doc_id: int) -> int:
    return offset_for(tag) + local_doc_id


if __name__ == "__main__":
    checks = [
        ("chopprm_gsm0", 0, 0), ("chopprm_gsm1", 0, 440),
        ("chopprm_gsm2a", 0, 880), ("chopprm_gsm2b", 218, 1318),
        ("chopprm_humaneval_s0", 0, 0), ("chopprm_humaneval_s6", 13, 163),
        ("multprm_mbpp_s0", 0, 0), ("multprm_mbpp_s19", 6, 481),
        ("chopprm_math", 499, 499),
    ]
    for tag, local, want in checks:
        got = global_doc_id(tag, local)
        print(f"{'ok ' if got == want else 'FAIL'} {tag:<24} local {local:>3} -> {got:>4} (want {want})")
    assert all(global_doc_id(t, l) == w for t, l, w in checks), "offset mapping is wrong"
    print("\nall offset checks pass")
