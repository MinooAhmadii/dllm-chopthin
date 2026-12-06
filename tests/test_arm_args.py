"""scripts/arm_args.py must reproduce the arguments of the cluster jobs behind results/."""
from __future__ import annotations

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

from arm_args import load_arms, model_args, render  # noqa: E402

SHARED = ("model_path=GSAI-ML/LLaDA-1.5,gen_length=256,steps=8,block_length=32,use_cache=True,"
          "threshold=0.9,temperature=1.0,use_smc_v2=True,")
PRM = "prm_guided=True,prm_beta=1.0,prm_weight_form=absolute,"
TAIL = "base_seed=1234,rng_mode=per_particle"

# Copied from the job scripts, without dump_dir and show_speed.
JOB_ARGS: dict[str, str] = {
    "srsmc": SHARED + "num_particles=16,chunk_size=2,resampler=multinomial,force_resample=False," + TAIL,
    "chopcap": SHARED + "num_particles=16,chunk_size=2,resampler=chopthin,force_resample=False,"
                        "deficit_cap=2.7726," + TAIL,
    "multprm": SHARED + "num_particles=16,chunk_size=2,resampler=multinomial,force_resample=False,"
                        "deficit_cap=None," + PRM + TAIL,
    "chopprm": SHARED + "num_particles=16,chunk_size=2,resampler=chopthin,force_resample=False,"
                        "deficit_cap=2.7726," + PRM + TAIL,
    "rollout": SHARED + "num_particles=1,chunk_size=1,resampler=none," + TAIL,
}


def parse(args: str) -> dict[str, str]:
    """Key/value pairs; an explicit deficit_cap=None is the same as leaving it out."""
    pairs = dict(item.split("=", 1) for item in args.split(","))
    if pairs.get("deficit_cap") == "None":
        del pairs["deficit_cap"]
    return pairs


@pytest.mark.parametrize("arm", sorted(JOB_ARGS))
def test_matches_job_arguments(arm: str) -> None:
    assert parse(render(model_args(load_arms()[arm]))) == parse(JOB_ARGS[arm])


def test_rollout_seed_is_base_plus_index() -> None:
    arms = load_arms()
    assert model_args(arms["rollout"], rollout=5)["base_seed"] == 1239
    assert model_args(arms["chopcap"], rollout=5)["base_seed"] == 1234
