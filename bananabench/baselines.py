"""
Baseline optimizers: reference points for analysis, not competitors.

banana-bench evaluates optimizers; it doesn't try to be an algorithm library (algorithms come in
through their own packages). Benchmarking still needs a few baselines: a result means little
until it's compared with what plain random search or a textbook evolution strategy reaches on
the same budget. COCO and Moré & Wild-style comparisons use them that way.

Both follow the runner's calling convention ``algorithm(func, bounds, **kwargs) -> (best_x,
best_cost)``, so they plug into :class:`~bananabench.benchmarking.BenchmarkRunner`,
:func:`~bananabench.analysis.center_bias_test` and every analysis function. They use all the
budget the tracker allows and stop cleanly, and without ``seed`` they draw their randomness from
``np.random``, which the runner seeds per run, so runs are reproducible.

License: MIT
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

__all__ = ["one_plus_one_es", "random_search"]


def _rng(seed: int | None) -> np.random.Generator:
    # Without a seed, derive one from the legacy global RNG: BenchmarkRunner seeds it
    # before every run, so a run stays reproducible.
    if seed is None:
        seed = int(np.random.randint(0, 2**31 - 1))
    return np.random.default_rng(seed)


def _box(bounds: Sequence[Sequence[float]]) -> tuple[np.ndarray, np.ndarray]:
    box = np.asarray(bounds, dtype=float)
    if box.ndim != 2 or box.shape[1] != 2:
        raise ValueError("bounds must be a sequence of (min, max) pairs.")
    return box[:, 0], box[:, 1]


def _evaluation_budget(func: Any, max_evals: int | None, dim: int) -> int:
    """Explicit ``max_evals``, else the tracker's remaining budget, else 1000 * dim."""
    if max_evals is not None:
        if max_evals < 1:
            raise ValueError("max_evals must be positive.")
        return int(max_evals)
    left = getattr(func, "budget_left", None)
    return int(left) if left is not None else 1000 * dim


def random_search(
    func: Callable[[np.ndarray], float],
    bounds: Sequence[Sequence[float]],
    max_evals: int | None = None,
    seed: int | None = None,
) -> tuple[np.ndarray, float]:
    """
    Pure random search: sample uniformly in the box, keep the best point.

    The simplest baseline (Brooks 1958, "A Discussion of Random Methods for Seeking
    Maxima", Operations Research 6(2):244-251). Any optimizer worth reporting should beat
    it on the same budget.

    Parameters
    ----------
    func : callable
        Objective ``f(x) -> float``.
    bounds : sequence of (min, max)
        Search box.
    max_evals : int, optional
        Evaluations to spend. Defaults to the tracker's remaining budget (inside a runner
        with ``max_evals``), else ``1000 * dim``.
    seed : int, optional
        Seed. Defaults to a draw from ``np.random``, which the runner seeds per run.

    Returns
    -------
    best_x, best_cost : ndarray, float

    Examples
    --------
    >>> from bananabench import sphere
    >>> x, f = random_search(sphere, [(-5, 5)] * 2, max_evals=500, seed=0)
    >>> f < 1.0
    True
    """
    lower, upper = _box(bounds)
    rng = _rng(seed)
    n = _evaluation_budget(func, max_evals, lower.size)
    best_x = rng.uniform(lower, upper)
    best_f = float(func(best_x))
    for _ in range(n - 1):
        x = rng.uniform(lower, upper)
        f = float(func(x))
        if f < best_f or not np.isfinite(best_f):
            best_x, best_f = x, f
    return best_x, best_f


def one_plus_one_es(
    func: Callable[[np.ndarray], float],
    bounds: Sequence[Sequence[float]],
    max_evals: int | None = None,
    seed: int | None = None,
    sigma0: float = 0.2,
    min_sigma: float = 1e-12,
) -> tuple[np.ndarray, float]:
    """
    (1+1)-ES with the 1/5th success rule, restarting when the step size collapses.

    One parent, one Gaussian offspring per iteration. The step size grows by ``exp(1/3)``
    after a success (a strictly better offspring) and shrinks by ``exp(-1/12)`` otherwise,
    which is stationary at a success rate of 1/5 (Rechenberg 1973; this form from Kern,
    Müller, Hansen, Büche, Ocenasek & Koumoutsakos 2004, "Learning Probability Distributions
    in Continuous Evolutionary Algorithms - a Comparative Review", Natural Computing
    3(1):77-112). An equally good offspring still replaces the parent, so the search can
    drift across plateaus, but it doesn't count as a success: on a flat region the step size
    shrinks instead of growing without bound. It never exceeds ``max(1, sigma0)`` times the
    box width. Offspring are clipped to the box.

    When the step size falls below ``min_sigma`` (relative to the box width) the search
    restarts from a uniform random point, so the budget is never wasted at a converged
    point. The best point over all restarts is returned.

    Parameters
    ----------
    func : callable
        Objective ``f(x) -> float``.
    bounds : sequence of (min, max)
        Search box.
    max_evals : int, optional
        Evaluations to spend. Defaults to the tracker's remaining budget (inside a runner
        with ``max_evals``), else ``1000 * dim``.
    seed : int, optional
        Seed. Defaults to a draw from ``np.random``, which the runner seeds per run.
    sigma0 : float, default=0.2
        Initial step size as a fraction of each coordinate's width.
    min_sigma : float, default=1e-12
        Restart threshold for the relative step size.

    Returns
    -------
    best_x, best_cost : ndarray, float

    Examples
    --------
    >>> from bananabench import sphere
    >>> x, f = one_plus_one_es(sphere, [(-5, 5)] * 3, max_evals=2000, seed=0)
    >>> f < 1e-6
    True
    """
    if sigma0 <= 0:
        raise ValueError("sigma0 must be positive.")
    lower, upper = _box(bounds)
    width = upper - lower
    rng = _rng(seed)
    n = _evaluation_budget(func, max_evals, lower.size)
    grow, shrink = np.exp(1.0 / 3.0), np.exp(-1.0 / 12.0)
    max_sigma = max(1.0, sigma0)

    x = rng.uniform(lower, upper)
    fx = float(func(x))
    best_x, best_f = x.copy(), fx
    sigma = sigma0
    used = 1
    while used < n:
        if sigma < min_sigma:
            x = rng.uniform(lower, upper)
            fx = float(func(x))
            used += 1
            sigma = sigma0
        else:
            y = np.clip(x + sigma * width * rng.standard_normal(x.size), lower, upper)
            fy = float(func(y))
            used += 1
            if fy < fx or (np.isfinite(fy) and not np.isfinite(fx)):
                x, fx = y, fy
                sigma = min(sigma * grow, max_sigma)
            else:
                if fy == fx or not np.isfinite(fx):
                    # A neutral move: accept it (plateau drift) without rewarding it.
                    x, fx = y, fy
                sigma *= shrink
        if fx < best_f or not np.isfinite(best_f):
            best_x, best_f = x.copy(), fx
    return best_x, best_f
