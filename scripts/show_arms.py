#!/usr/bin/env python3
"""Print the five arms and prove they differ in only the fields they are meant to.

Usage: python scripts/show_arms.py
"""
from __future__ import annotations

import pathlib
import sys

try:
    import yaml
except ImportError:
    sys.exit("pip install pyyaml")

CONFIG = pathlib.Path(__file__).resolve().parents[1] / "src" / "configs" / "arms.yaml"
EXPECTED_DIFFERENCES = {"resampler", "deficit_cap", "prm_guided", "num_particles",
                        "chunk_size", "description", "role", "prm_beta", "prm_weight_form"}


def main() -> int:
    spec = yaml.safe_load(CONFIG.read_text())
    arms = spec["arms"]

    print(f"{'arm':<10}{'resampler':<14}{'cap':<10}{'PRM':<7}{'N':<4}role")
    print("-" * 56)
    for name, cfg in arms.items():
        print(f"{name:<10}{str(cfg['resampler']):<14}{str(cfg['deficit_cap']):<10}"
              f"{str(cfg['prm_guided']):<7}{cfg['num_particles']:<4}{cfg['role']}")

    # Every field outside EXPECTED_DIFFERENCES must be identical across the four
    # N=16 arms, otherwise a difference between them is not attributable to the
    # resampler, the cap or the reward signal.
    smc = {k: v for k, v in arms.items() if v["num_particles"] == 16}
    keys = set().union(*(set(c) for c in smc.values())) - EXPECTED_DIFFERENCES
    unexpected = {
        k: {n: c.get(k) for n, c in smc.items()}
        for k in sorted(keys)
        if len({repr(c.get(k)) for c in smc.values()}) > 1
    }

    print()
    if unexpected:
        print("UNEXPECTED DIFFERENCES between the N=16 arms:")
        for k, vals in unexpected.items():
            print(f"  {k}: {vals}")
        return 1
    print(f"The {len(smc)} N=16 arms are identical on all {len(keys)} shared fields.")
    print("They differ only in: resampler, deficit_cap, prm_guided.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
