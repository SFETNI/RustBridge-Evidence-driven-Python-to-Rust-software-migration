"""Timing statistics: medians with hierarchical bootstrap confidence intervals.

Timings come in rounds (one fresh process per round, several timed calls per round). Calls inside one
process share its state (allocator, caches, CPU frequency), so they are not independent. The bootstrap
therefore resamples at both levels: rounds with replacement, then calls within each resampled round.
With a single round the interval only reflects within-process noise, which the report states.
"""
from __future__ import annotations

import numpy as np

N_BOOT = 4000
SEED = 20261210
LEVEL = 0.95
_FLOOR_MS = 1e-6


def _matrix(rounds: list[list[float]]) -> np.ndarray:
    lengths = {len(r) for r in rounds}
    if not rounds or 0 in lengths or len(lengths) != 1:
        raise ValueError("timing rounds must be non-empty and of equal length")
    return np.maximum(np.asarray(rounds, dtype=np.float64), _FLOOR_MS)


def _boot_medians(samples: np.ndarray, rng: np.random.Generator, n_boot: int) -> np.ndarray:
    r, n = samples.shape
    pick_round = rng.integers(0, r, size=(n_boot, r))
    pick_call = rng.integers(0, n, size=(n_boot, r, n))
    return np.median(samples[pick_round[:, :, None], pick_call].reshape(n_boot, -1), axis=1)


def _interval(values: np.ndarray) -> list[float]:
    tail = (1 - LEVEL) / 2 * 100
    lo, hi = np.percentile(values, [tail, 100 - tail])
    return [float(lo), float(hi)]


def summarize(rounds: list[list[float]], n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    s = _matrix(rounds)
    boot = _boot_medians(s, np.random.default_rng(seed), n_boot)
    return {"median_ms": float(np.median(s)), "ci95_ms": _interval(boot), "round_medians_ms": [float(v) for v in np.median(s, axis=1)],
            "rounds": int(s.shape[0]), "calls_per_round": int(s.shape[1])}


def ratio(numerator: list[list[float]], denominator: list[list[float]], n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, list[float]]:
    """Point estimate and 95% bootstrap interval of median(numerator) / median(denominator).

    With numerator = Python times and denominator = candidate times this is the candidate's speedup.
    """
    num, den = _matrix(numerator), _matrix(denominator)
    rng = np.random.default_rng(seed)
    boot = _boot_medians(num, rng, n_boot) / _boot_medians(den, rng, n_boot)
    return float(np.median(num) / np.median(den)), _interval(boot)
