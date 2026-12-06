"""The resampler's guarantees and the ESS floor quoted in the README. CPU only."""
from __future__ import annotations

import math
import pathlib
import random
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src" / "dllm_chopthin"))

from chopthin import chopthin, ess, ess_floor_from_eta, eta_for_ess_floor  # noqa: E402

ETA = 3.0 + math.sqrt(8.0)
N = 16


def weight_sets(count: int, seed: int) -> list[list[float]]:
    """Random weight vectors from flat to one-particle-dominates."""
    rng = random.Random(seed)
    sets: list[list[float]] = []
    for _ in range(count):
        spread = rng.choice([0.1, 1.0, 3.0, 6.0])
        sets.append([math.exp(spread * rng.gauss(0.0, 1.0)) for _ in range(N)])
    return sets


@pytest.mark.parametrize("seed", range(4))
def test_guarantees_hold_on_random_weights(seed: int) -> None:
    rng = random.Random(1000 + seed)
    floor = ess_floor_from_eta(ETA, N)
    for weights in weight_sets(500, seed):
        ancestors, new = chopthin(weights, ETA, N, rng)
        assert len(ancestors) == len(new) == N
        assert all(0 <= a < N for a in ancestors)
        assert math.fsum(new) == pytest.approx(math.fsum(weights), rel=1e-9)
        assert max(new) / min(new) <= ETA * (1.0 + 1e-9)
        assert ess(new) >= floor - 1e-9


def test_unbiased() -> None:
    weights = [8.0, 4.0, 2.0, 1.0] + [0.25] * 12
    rng = random.Random(7)
    draws = 20000
    mass = [0.0] * N
    for _ in range(draws):
        ancestors, new = chopthin(weights, ETA, N, rng)
        for a, w in zip(ancestors, new):
            mass[a] += w
    for expected, total in zip(weights, mass):
        assert total / draws == pytest.approx(expected, rel=0.03)


def test_ess_floor_values() -> None:
    # The worked example of Gandy & Lau: eta = 10, n = 32.
    assert ess_floor_from_eta(10.0, 32) == pytest.approx(1181.0 / 121.0)
    # eta = 3 + sqrt(8) gives N/2 only in the limit; at N = 16 the floor is 7.29.
    assert eta_for_ess_floor(0.5) == pytest.approx(ETA)
    assert ess_floor_from_eta(ETA, N) == pytest.approx(7.29, abs=0.005)
    assert ess_floor_from_eta(ETA, 10**6) / 10**6 == pytest.approx(0.5, abs=1e-5)


def test_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        chopthin([1.0, 2.0], 3.9, 2)
    with pytest.raises(ValueError):
        chopthin([1.0, -1.0], ETA, 2)
    with pytest.raises(ValueError):
        chopthin([0.0, 0.0], ETA, 2)
