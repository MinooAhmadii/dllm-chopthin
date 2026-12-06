#!/usr/bin/env python3
"""Print the `--model_args` string of one arm, built from src/configs/arms.yaml.

Usage: python scripts/arm_args.py <arm> [--rollout R]

Only the fields the cluster jobs passed on the command line are emitted; everything
else (eta, the ESS gate, alpha) is left at the default in eval_llada.py, as it was in
those jobs. `--rollout R` selects independent rollout R (0..15) of the `rollout` arm,
whose seed is base_seed + R; it has no effect on the other arms.
"""
from __future__ import annotations

import argparse
import pathlib
import sys
from typing import Any

try:
    import yaml
except ImportError:
    sys.exit("pip install pyyaml")

CONFIG = pathlib.Path(__file__).resolve().parents[1] / "src" / "configs" / "arms.yaml"

# arms.yaml field -> eval_llada.py argument, in the order the jobs wrote them.
SHARED_FIELDS: tuple[tuple[str, str], ...] = (
    ("model_path", "model_path"),
    ("gen_length", "gen_length"),
    ("steps", "steps"),
    ("block_length", "block_length"),
    ("use_kv_cache", "use_cache"),
    ("threshold", "threshold"),
    ("temperature", "temperature"),
    ("use_smc_v2", "use_smc_v2"),
    ("num_particles", "num_particles"),
    ("chunk_size", "chunk_size"),
    ("resampler", "resampler"),
)
PRM_FIELDS: tuple[str, ...] = ("prm_guided", "prm_beta", "prm_weight_form")


def load_arms(config: pathlib.Path = CONFIG) -> dict[str, dict[str, Any]]:
    return yaml.safe_load(config.read_text())["arms"]


def model_args(arm: dict[str, Any], rollout: int = 0) -> dict[str, Any]:
    """The eval_llada.py arguments of one arm, as an ordered mapping."""
    args: dict[str, Any] = {cli: arm[field] for field, cli in SHARED_FIELDS}
    single = arm["num_particles"] == 1
    if not single:
        args["force_resample"] = arm["force_resample"]
    if arm["deficit_cap"] is not None:
        args["deficit_cap"] = arm["deficit_cap"]
    if arm["prm_guided"]:
        args.update({field: arm[field] for field in PRM_FIELDS})
    args["base_seed"] = arm["base_seed"] + (rollout if single else 0)
    args["rng_mode"] = arm["rng_mode"]
    return args


def render(args: dict[str, Any]) -> str:
    return ",".join(f"{key}={value}" for key, value in args.items())


def main() -> int:
    arms = load_arms()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("arm", choices=sorted(arms))
    parser.add_argument("--rollout", type=int, default=0, choices=range(16), metavar="R")
    opts = parser.parse_args()
    print(render(model_args(arms[opts.arm], opts.rollout)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
