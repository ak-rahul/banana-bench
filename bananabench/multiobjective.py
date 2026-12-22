"""
Multi-objective test suites: ZDT (bi-objective), DTLZ and WFG (any number of objectives).

**ZDT.** The five real-valued ZDT problems (ZDT1-ZDT4, ZDT6) from Zitzler, Deb &
Thiele (2000), "Comparison of Multiobjective Evolutionary Algorithms: Empirical
Results," Evolutionary Computation, 8(2), 173-195 -- the standard bi-objective
benchmark suite. ZDT5 is deliberately not included: it is binary-encoded (a 30-bit
plus ten 5-bit segments genome), which does not fit the ``x: np.ndarray ->
np.ndarray`` convention every other function in this package follows.

**DTLZ.** DTLZ1-DTLZ7 from Deb, Thiele, Laumanns & Zitzler (2005), "Scalable Test
Problems for Evolutionary Multiobjective Optimization," in *Evolutionary
Multiobjective Optimization*, Springer, pp. 105-145 (conference version: Proc. IEEE
CEC 2002, pp. 825-830). Each takes ``n_objectives`` (M, default 3) and has
``n = M + k - 1`` variables, with the paper's ``k = 5`` (DTLZ1), ``10`` (DTLZ2-6)
and ``20`` (DTLZ7). Every formula was cross-checked against two independent
implementations: pymoo (``pymoo/problems/many/dtlz.py``; agreement to <= 2.4e-15
relative error at random points for M = 2, 3, 4) and Platypus (DTLZ1-4, DTLZ7).

**WFG.** WFG1-WFG9 from Huband, Hingston, Barone & While (2006), "A Review of
Multiobjective Test Problems and a Scalable Test Problem Toolkit," IEEE Transactions on
Evolutionary Computation, 10(5), 477-506. Each takes ``n_objectives`` (M, default 3)
and ``k`` position parameters; the other ``l = n - k`` variables are distance
parameters, and variable ``i`` ranges over ``[0, 2i]``. Defaults follow pymoo:
``k = 4`` for two objectives and ``2(M - 1)`` otherwise, and ``l = 20``. The
transformations, shapes and chains were implemented from the paper and cross-checked
against pymoo 0.6.1.5 (``pymoo/problems/many/wfg.py``, Apache-2.0): agreement to
<= 1.2e-14 relative at random points for M = 2, 3, 4, and at Pareto-optimal
solutions of WFG2-9. One deliberate difference: variables are normalised so that the
documented optimum ``z_i = 0.35 * 2i`` gives exactly 0.35 (see ``_wfg_setup``). With
pymoo's plain division, WFG1's front is out of reach in floating point at the default
sizes: its optimal solutions evaluate 0.05-0.07 off the front.

Each function returns an objective vector (all minimized) rather than the single
float the scalar functions in ``functions.py`` return. The suites have their own
registries (``ZDT_SUITE``, ``DTLZ_SUITE``, ``WFG_SUITE``, and ``MO_SUITE`` for all
three) rather than
entries in ``metadata.BENCHMARK_SUITE``, which assumes a scalar
``known_minimum``/``optimal_point`` that doesn't apply to a Pareto *front*.

True Pareto fronts (``get_pareto_front``) are derived from each problem's own
structure rather than transcribed:

- ZDT: every ``g`` term is minimized at ``x[1:] = 0``, so sweeping ``x1`` with
  ``x[1:] = 0`` and keeping the non-dominated subset reconstructs the front,
  including ZDT3's disconnected front and ZDT6's partial one.
- DTLZ1-4: Das-Dennis points (Das & Dennis 1998) mapped onto the known front
  (the ``sum(f) = 0.5`` simplex, or the unit sphere).
- DTLZ5/6: the degenerate curve traced by ``theta_1`` at ``g = 0``.
- DTLZ7: the non-dominated subset of a grid on the ``g = 1`` manifold.
- WFG: every distance parameter at its optimum gives ``f = S h(x)``. WFG4-9 are the
  scaled sphere ``sum (f_m / 2m)^2 = 1``; WFG1/2 are the non-dominated subset of the
  shapes on a grid; WFG3 is the line segment its degeneracy constants leave.

DTLZ5/6 (M >= 4) and WFG3 (M >= 3) were designed with degenerate fronts, but their
true fronts also have a non-degenerate part (Ishibuchi, Masuda & Nojima 2016, IEEE
TEVC 20(5):807-813); the reference fronts here are the degenerate part only.

``hypervolume`` is exact for any number of objectives (a sweep for 2, slicing for
3, the WFG algorithm of While, Bradstreet & Barone 2012 for more), with a seeded
Monte Carlo estimate for large fronts; it was cross-checked against pymoo's
independent implementation for 2-5 objectives.
"""

import functools
import itertools
import math
from collections.abc import Callable
from typing import Any, TypedDict

import numpy as np

from .provenance import Provenance


class _ZDTEntry(TypedDict):
    function: Callable[[np.ndarray], np.ndarray]
    n_objectives: int
    default_dim: int
    bounds: Callable[[int], list[tuple[float, float]]]
    properties: list[str]


def _check_min_dim(x: np.ndarray, name: str) -> None:
    if x.size < 2:
        raise ValueError(f"{name} requires at least 2 dimensions.")


def zdt1(x: np.ndarray) -> np.ndarray:
    """
    ZDT1: convex Pareto front.
    Dimension: scalable (default 30), bounds [0, 1]^n.
    Objectives: minimize f1(x), f2(x).
    """
    x = np.asarray(x, dtype=float)
    _check_min_dim(x, "zdt1")
    n = x.size
    f1 = x[0]
    g = 1.0 + 9.0 * np.sum(x[1:]) / (n - 1)
    h = 1.0 - np.sqrt(f1 / g)
    f2 = g * h
    return np.array([f1, f2])


def zdt2(x: np.ndarray) -> np.ndarray:
    """
    ZDT2: non-convex Pareto front.
    Dimension: scalable (default 30), bounds [0, 1]^n.
    Objectives: minimize f1(x), f2(x).
    """
    x = np.asarray(x, dtype=float)
    _check_min_dim(x, "zdt2")
    n = x.size
    f1 = x[0]
    g = 1.0 + 9.0 * np.sum(x[1:]) / (n - 1)
    h = 1.0 - (f1 / g) ** 2
    f2 = g * h
    return np.array([f1, f2])


def zdt3(x: np.ndarray) -> np.ndarray:
    """
    ZDT3: disconnected Pareto front (5 discrete segments).
    Dimension: scalable (default 30), bounds [0, 1]^n.
    Objectives: minimize f1(x), f2(x).
    """
    x = np.asarray(x, dtype=float)
    _check_min_dim(x, "zdt3")
    n = x.size
    f1 = x[0]
    g = 1.0 + 9.0 * np.sum(x[1:]) / (n - 1)
    h = 1.0 - np.sqrt(f1 / g) - (f1 / g) * np.sin(10 * np.pi * f1)
    f2 = g * h
    return np.array([f1, f2])


def zdt4(x: np.ndarray) -> np.ndarray:
    """
    ZDT4: many local Pareto fronts (multimodal g).
    Dimension: scalable (default 10), bounds x1 in [0, 1], x2..xn in [-5, 5].
    Objectives: minimize f1(x), f2(x).
    """
    x = np.asarray(x, dtype=float)
    _check_min_dim(x, "zdt4")
    n = x.size
    f1 = x[0]
    g = 1.0 + 10.0 * (n - 1) + np.sum(x[1:] ** 2 - 10.0 * np.cos(4 * np.pi * x[1:]))
    h = 1.0 - np.sqrt(f1 / g)
    f2 = g * h
    return np.array([f1, f2])


def zdt6(x: np.ndarray) -> np.ndarray:
    """
    ZDT6: non-convex, non-uniformly spaced Pareto front.
    Dimension: scalable (default 10), bounds [0, 1]^n.
    Objectives: minimize f1(x), f2(x).
    """
    x = np.asarray(x, dtype=float)
    _check_min_dim(x, "zdt6")
    n = x.size
    f1 = 1.0 - np.exp(-4.0 * x[0]) * np.sin(6 * np.pi * x[0]) ** 6
    g = 1.0 + 9.0 * (np.sum(x[1:]) / (n - 1)) ** 0.25
    h = 1.0 - (f1 / g) ** 2
    f2 = g * h
    return np.array([f1, f2])


def _zdt4_bounds(dim: int) -> list[tuple[float, float]]:
    return [(0.0, 1.0)] + [(-5.0, 5.0)] * (dim - 1)


def _uniform_unit_bounds(dim: int) -> list[tuple[float, float]]:
    return [(0.0, 1.0)] * dim


ZDT_SUITE: dict[str, _ZDTEntry] = {
    "zdt1": {
        "function": zdt1,
        "n_objectives": 2,
        "default_dim": 30,
        "bounds": _uniform_unit_bounds,
        "properties": [
            "multi-objective",
            "continuous",
            "differentiable",
            "scalable",
            "convex-front",
        ],
    },
    "zdt2": {
        "function": zdt2,
        "n_objectives": 2,
        "default_dim": 30,
        "bounds": _uniform_unit_bounds,
        "properties": [
            "multi-objective",
            "continuous",
            "differentiable",
            "scalable",
            "non-convex-front",
        ],
    },
    "zdt3": {
        "function": zdt3,
        "n_objectives": 2,
        "default_dim": 30,
        "bounds": _uniform_unit_bounds,
        "properties": [
            "multi-objective",
            "continuous",
            "differentiable",
            "scalable",
            "disconnected-front",
        ],
    },
    "zdt4": {
        "function": zdt4,
        "n_objectives": 2,
        "default_dim": 10,
        "bounds": _zdt4_bounds,
        "properties": [
            "multi-objective",
            "continuous",
            "differentiable",
            "scalable",
            "multimodal",
            "convex-front",
        ],
    },
    "zdt6": {
        "function": zdt6,
        "n_objectives": 2,
        "default_dim": 10,
        "bounds": _uniform_unit_bounds,
        "properties": [
            "multi-objective",
            "continuous",
            "differentiable",
            "scalable",
            "non-convex-front",
        ],
    },
}


# ---------------------------------------------------------------------------
# DTLZ suite (scalable number of objectives)
# ---------------------------------------------------------------------------


def _dtlz_split(x: np.ndarray, n_objectives: int, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Split ``x`` into position variables ``x[:M-1]`` and distance variables ``x[M-1:]``."""
    if n_objectives < 2:
        raise ValueError(f"{name} needs at least 2 objectives, got {n_objectives}.")
    if x.size < n_objectives:
        raise ValueError(
            f"{name} with {n_objectives} objectives needs at least {n_objectives} variables "
            f"(k = n - M + 1 >= 1), got {x.size}."
        )
    return x[: n_objectives - 1], x[n_objectives - 1 :]


def _g_rastrigin(xm: np.ndarray) -> float:
    """DTLZ1/DTLZ3 distance function: multimodal, minimized (g = 0) at xm = 0.5."""
    return float(100.0 * (xm.size + np.sum((xm - 0.5) ** 2 - np.cos(20.0 * np.pi * (xm - 0.5)))))


def _g_sphere(xm: np.ndarray) -> float:
    """DTLZ2/DTLZ4/DTLZ5 distance function, minimized (g = 0) at xm = 0.5."""
    return float(np.sum((xm - 0.5) ** 2))


def _sphere_objectives(angles: np.ndarray, g: float) -> np.ndarray:
    """f_i = (1 + g) * prod_{j < M-1-i} cos(angle_j) * [sin(angle_{M-1-i}) if i > 0]."""
    m = angles.size + 1
    f = np.full(m, 1.0 + g)
    for i in range(m):
        f[i] *= np.prod(np.cos(angles[: m - 1 - i]))
        if i > 0:
            f[i] *= np.sin(angles[m - 1 - i])
    return f


def _dtlz56_angles(xp: np.ndarray, g: float) -> np.ndarray:
    """DTLZ5/DTLZ6 angle mapping: theta_1 = x_1 * pi/2 and, for i >= 2,
    theta_i = pi / (4 (1 + g)) * (1 + 2 g x_i), which collapses the front to a curve."""
    angles = np.pi / (4.0 * (1.0 + g)) * (1.0 + 2.0 * g * xp)
    angles[0] = xp[0] * np.pi / 2.0
    return angles


def dtlz1(x: np.ndarray, n_objectives: int = 3) -> np.ndarray:
    """
    DTLZ1: linear Pareto front sum(f) = 0.5, with a highly multimodal g
    (11^k - 1 local fronts).
    Dimension: n = M + k - 1, default k = 5. Bounds [0, 1]^n.
    Pareto-optimal: x_M = 0.5 (all distance variables).
    """
    x = np.asarray(x, dtype=float)
    xp, xm = _dtlz_split(x, n_objectives, "dtlz1")
    g = _g_rastrigin(xm)
    m = n_objectives
    f = np.full(m, 0.5 * (1.0 + g))
    for i in range(m):
        f[i] *= np.prod(xp[: m - 1 - i])
        if i > 0:
            f[i] *= 1.0 - xp[m - 1 - i]
    return f


def dtlz2(x: np.ndarray, n_objectives: int = 3) -> np.ndarray:
    """
    DTLZ2: spherical Pareto front sum(f^2) = 1 in the positive orthant.
    Dimension: n = M + k - 1, default k = 10. Bounds [0, 1]^n.
    Pareto-optimal: x_M = 0.5.
    """
    x = np.asarray(x, dtype=float)
    xp, xm = _dtlz_split(x, n_objectives, "dtlz2")
    return _sphere_objectives(xp * np.pi / 2.0, _g_sphere(xm))


def dtlz3(x: np.ndarray, n_objectives: int = 3) -> np.ndarray:
    """
    DTLZ3: DTLZ2's spherical front with DTLZ1's multimodal g (3^k - 1 local fronts).
    Dimension: n = M + k - 1, default k = 10. Bounds [0, 1]^n.
    Pareto-optimal: x_M = 0.5.
    """
    x = np.asarray(x, dtype=float)
    xp, xm = _dtlz_split(x, n_objectives, "dtlz3")
    return _sphere_objectives(xp * np.pi / 2.0, _g_rastrigin(xm))


def dtlz4(x: np.ndarray, n_objectives: int = 3, alpha: float = 100.0) -> np.ndarray:
    """
    DTLZ4: DTLZ2's spherical front with a biased density of solutions
    (position variables mapped through x^alpha, alpha = 100).
    Dimension: n = M + k - 1, default k = 10. Bounds [0, 1]^n.
    Pareto-optimal: x_M = 0.5.
    """
    x = np.asarray(x, dtype=float)
    xp, xm = _dtlz_split(x, n_objectives, "dtlz4")
    return _sphere_objectives(xp**alpha * np.pi / 2.0, _g_sphere(xm))


def dtlz5(x: np.ndarray, n_objectives: int = 3) -> np.ndarray:
    """
    DTLZ5: degenerate Pareto front (a curve on the unit sphere) for M >= 3.
    Dimension: n = M + k - 1, default k = 10. Bounds [0, 1]^n.
    Pareto-optimal: x_M = 0.5.
    """
    x = np.asarray(x, dtype=float)
    xp, xm = _dtlz_split(x, n_objectives, "dtlz5")
    g = _g_sphere(xm)
    return _sphere_objectives(_dtlz56_angles(xp, g), g)


def dtlz6(x: np.ndarray, n_objectives: int = 3) -> np.ndarray:
    """
    DTLZ6: DTLZ5's degenerate curve with a harder g = sum(x_M^0.1).
    Dimension: n = M + k - 1, default k = 10. Bounds [0, 1]^n.
    Pareto-optimal: x_M = 0.
    """
    x = np.asarray(x, dtype=float)
    xp, xm = _dtlz_split(x, n_objectives, "dtlz6")
    g = float(np.sum(xm**0.1))
    return _sphere_objectives(_dtlz56_angles(xp, g), g)


def dtlz7(x: np.ndarray, n_objectives: int = 3) -> np.ndarray:
    """
    DTLZ7: disconnected Pareto front (2^(M-1) regions).
    f_i = x_i for i < M; g = 1 + 9/k * sum(x_M); h = M - sum_{i<M} f_i/(1+g) (1 + sin(3 pi f_i));
    f_M = (1 + g) h.
    Dimension: n = M + k - 1, default k = 20. Bounds [0, 1]^n.
    Pareto-optimal: x_M = 0 (g = 1).
    """
    x = np.asarray(x, dtype=float)
    xp, xm = _dtlz_split(x, n_objectives, "dtlz7")
    g = 1.0 + 9.0 / xm.size * float(np.sum(xm))
    h = n_objectives - float(np.sum(xp / (1.0 + g) * (1.0 + np.sin(3.0 * np.pi * xp))))
    return np.concatenate([xp, [(1.0 + g) * h]])


class _DTLZEntry(TypedDict):
    function: Callable[..., np.ndarray]
    n_objectives: int
    k: int
    default_dim: int
    bounds: Callable[[int], list[tuple[float, float]]]
    optimal_distance_value: float
    properties: list[str]


def _dtlz_entry(func, k, optimal_distance_value, properties) -> _DTLZEntry:
    return {
        "function": func,
        "n_objectives": 3,
        "k": k,
        "default_dim": 3 + k - 1,
        "bounds": _uniform_unit_bounds,
        "optimal_distance_value": optimal_distance_value,
        "properties": ["multi-objective", "scalable", "scalable-objectives", *properties],
    }


DTLZ_SUITE: dict[str, _DTLZEntry] = {
    "dtlz1": _dtlz_entry(dtlz1, 5, 0.5, ["continuous", "multimodal", "linear-front"]),
    "dtlz2": _dtlz_entry(dtlz2, 10, 0.5, ["continuous", "differentiable", "concave-front"]),
    "dtlz3": _dtlz_entry(dtlz3, 10, 0.5, ["continuous", "multimodal", "concave-front"]),
    "dtlz4": _dtlz_entry(
        dtlz4, 10, 0.5, ["continuous", "differentiable", "concave-front", "biased"]
    ),
    "dtlz5": _dtlz_entry(dtlz5, 10, 0.5, ["continuous", "differentiable", "degenerate-front"]),
    "dtlz6": _dtlz_entry(dtlz6, 10, 0.0, ["continuous", "degenerate-front"]),
    "dtlz7": _dtlz_entry(dtlz7, 20, 0.0, ["continuous", "disconnected-front"]),
}


# ---------------------------------------------------------------------------
# WFG suite (Huband, Hingston, Barone & While 2006)
# ---------------------------------------------------------------------------

#: Width of the band around 0 and 1 that ``_correct_to_01`` snaps onto the bound.
_WFG_EPSILON = 1e-10

#: Distance-parameter value that each WFG transformation chain maps to 0 (the paper's
#: ``0.35`` shift), which puts a solution on the Pareto-optimal front.
_WFG_OPTIMUM_SHIFT = 0.35

#: Distance parameters in the default configuration (``l``): ``n = k + l``.
WFG_DEFAULT_L = 20


def wfg_default_k(n_objectives: int) -> int:
    """
    Default number of position parameters ``k`` for an ``M``-objective WFG problem:
    4 for two objectives and ``2 (M - 1)`` otherwise (pymoo's defaults).
    """
    m = int(n_objectives)
    if m < 2:
        raise ValueError(f"WFG problems need at least 2 objectives, got {n_objectives}.")
    return 4 if m == 2 else 2 * (m - 1)


def _wfg_setup(
    x: np.ndarray, n_objectives: int, k: int | None, name: str, *, even_l: bool = False
) -> tuple[np.ndarray, int, int]:
    """Validate ``(n_objectives, k)`` against ``x`` and return ``(y, k, l)``.

    ``y = z / z_max`` with ``z_max_i = 2i``, the paper's normalisation of the domain
    ``z_i in [0, 2i]`` onto ``[0, 1]``. Within ``1e-6`` of 0.35 it is computed as
    ``0.35 + (z - 0.35 z_max) / z_max``: the same value up to rounding, but exactly 0.35 at
    the documented optimum ``z = 0.35 * 2i``. Plain division misses 0.35 by an ulp for some
    ``i`` (3, 6, 12, 24, ...), and WFG1's ``y^0.02`` bias turns that ulp into an objective
    error of about 0.07. Everywhere else it is plain division, which keeps tiny values
    accurate: the shifted form cancels them to 0, and WFG8's optimum at the all-zero
    position needs distance values near 1e-23 (``0.35^50``).
    """
    m = int(n_objectives)
    if m != n_objectives or m < 2:
        raise ValueError(f"{name} needs an integer n_objectives >= 2, got {n_objectives}.")
    k = wfg_default_k(m) if k is None else int(k)
    if k < m - 1 or k % (m - 1) != 0:
        raise ValueError(
            f"{name}: k (position parameters) must be a positive multiple of "
            f"n_objectives - 1 = {m - 1}, got k={k}."
        )
    n = x.size
    l_ = n - k
    if l_ < 1:
        raise ValueError(
            f"{name} with k={k} needs at least {k + 1} variables (k position plus at least "
            f"one distance parameter), got {n}."
        )
    if even_l and l_ % 2 != 0:
        raise ValueError(
            f"{name} needs an even number of distance parameters l = n - k, got l={l_}."
        )
    z_max = 2.0 * np.arange(1, n + 1)
    y = x / z_max
    near_optimum = np.abs(y - _WFG_OPTIMUM_SHIFT) < 1e-6
    shifted = _WFG_OPTIMUM_SHIFT + (x - _WFG_OPTIMUM_SHIFT * z_max) / z_max
    return np.where(near_optimum, shifted, y), k, l_


def _correct_to_01(y: np.ndarray) -> np.ndarray:
    """Snap values within ``1e-10`` outside ``[0, 1]`` back onto the bound (round-off guard)."""
    y = np.where((y < 0.0) & (y >= -_WFG_EPSILON), 0.0, y)
    return np.where((y > 1.0) & (y <= 1.0 + _WFG_EPSILON), 1.0, y)


# Transformation functions (Huband et al. 2006, Table XI). Each maps [0, 1] onto [0, 1].


def _b_poly(y: np.ndarray, alpha: float) -> np.ndarray:
    """Polynomial bias: ``y^alpha``."""
    return _correct_to_01(y**alpha)


def _b_flat(y: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Flat-region bias: ``y`` in ``[B, C]`` maps to the constant ``A``."""
    below = np.minimum(0.0, np.floor(y - b)) * a * (b - y) / b
    above = np.minimum(0.0, np.floor(c - y)) * (1.0 - a) * (y - c) / (1.0 - c)
    return _correct_to_01(a + below - above)


def _b_param(y: np.ndarray, u: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Parameter-dependent bias: ``y^(B + (C - B) v(u))``, ``u`` another parameter's value."""
    return _correct_to_01(y ** _b_param_exponent(u, a, b, c))


def _b_param_exponent(u: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    v = a - (1.0 - 2.0 * u) * np.abs(np.floor(0.5 - u) + a)
    return b + (c - b) * v


def _s_linear(y: np.ndarray, a: float) -> np.ndarray:
    """Linear shift: the optimum moves from 0 to ``A``."""
    return _correct_to_01(np.abs(y - a) / np.abs(np.floor(a - y) + a))


def _s_decept(y: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Deceptive shift: global optimum at ``A`` (aperture ``B``), deceptive optima at 0 and 1."""
    lower = np.floor(y - a + b) * (1.0 - c + (a - b) / b) / (a - b)
    upper = np.floor(a + b - y) * (1.0 - c + (1.0 - a - b) / b) / (1.0 - a - b)
    return _correct_to_01(1.0 + (np.abs(y - a) - b) * (lower + upper + 1.0 / b))


def _s_multi(y: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Multi-modal shift: ``A`` minima, hill size ``B``, global optimum at ``C``."""
    t = np.abs(y - c) / (2.0 * (np.floor(c - y) + c))
    return _correct_to_01(
        (1.0 + np.cos((4.0 * a + 2.0) * np.pi * (0.5 - t)) + 4.0 * b * t**2) / (b + 2.0)
    )


def _r_sum(y: np.ndarray, w: np.ndarray | None = None) -> float:
    """Weighted-sum reduction (plain mean when ``w`` is None)."""
    if w is None:
        return float(_correct_to_01(np.asarray(np.mean(y))))
    return float(_correct_to_01(np.asarray(np.dot(y, w) / np.sum(w))))


def _r_nonsep(y: np.ndarray, a: int) -> float:
    """Non-separable reduction with degree of non-separability ``A`` (``A`` divides ``|y|``)."""
    n = y.size
    total = float(np.sum(y))
    for shift in range(1, a):
        total += float(np.sum(np.abs(y - np.roll(y, -shift))))
    half = math.ceil(a / 2.0)
    return float(
        _correct_to_01(np.asarray(total / ((n / a) * half * (1.0 + 2.0 * a - 2.0 * half))))
    )


def _wfg_reduce_positions(
    y: np.ndarray, k: int, n_objectives: int, reduce: Callable[[np.ndarray, int], float]
) -> list[float]:
    """Apply ``reduce(group, start)`` to the ``M - 1`` equal groups of position parameters."""
    size = k // (n_objectives - 1)
    return [reduce(y[i * size : (i + 1) * size], i * size) for i in range(n_objectives - 1)]


# Shape functions (Huband et al. 2006, Table X), vectorized over leading axes: ``x`` holds
# the M - 1 position values in its last axis and the result the M objectives' h_m.


def _shape_products(first: np.ndarray, second: np.ndarray, last: np.ndarray) -> np.ndarray:
    """``h_1 = prod first``; ``h_m = prod first[:M-m] * second[M-m]``; ``h_M = last``."""
    m = first.shape[-1] + 1
    h = [np.prod(first, axis=-1)]
    for obj in range(2, m):
        h.append(np.prod(first[..., : m - obj], axis=-1) * second[..., m - obj])
    h.append(last)
    return np.stack(h, axis=-1)


def _shape_linear(x: np.ndarray) -> np.ndarray:
    return _shape_products(x, 1.0 - x, 1.0 - x[..., 0])


def _shape_convex(x: np.ndarray) -> np.ndarray:
    half_pi = np.pi / 2.0
    return _shape_products(
        1.0 - np.cos(x * half_pi), 1.0 - np.sin(x * half_pi), 1.0 - np.sin(x[..., 0] * half_pi)
    )


def _shape_concave(x: np.ndarray) -> np.ndarray:
    half_pi = np.pi / 2.0
    return _shape_products(np.sin(x * half_pi), np.cos(x * half_pi), np.cos(x[..., 0] * half_pi))


def _shape_mixed(x1: np.ndarray, alpha: float = 1.0, a: float = 5.0) -> np.ndarray:
    """``mixed_M``: convex/concave alternation, ``A`` concave segments (WFG1: alpha 1, A 5)."""
    two_a_pi = 2.0 * a * np.pi
    return (1.0 - x1 - np.cos(two_a_pi * x1 + np.pi / 2.0) / two_a_pi) ** alpha


def _shape_disc(
    x1: np.ndarray, alpha: float = 1.0, beta: float = 1.0, a: float = 5.0
) -> np.ndarray:
    """``disc_M``: ``A`` disconnected regions (WFG2: alpha 1, beta 1, A 5)."""
    return 1.0 - x1**alpha * np.cos(a * x1**beta * np.pi) ** 2


def _wfg_shape(name: str, x: np.ndarray) -> np.ndarray:
    """``h_1..h_M`` of WFG problem ``name`` at position values ``x`` (last axis M - 1)."""
    if name == "wfg1":
        h = _shape_convex(x)
        h[..., -1] = _shape_mixed(x[..., 0])
        return h
    if name == "wfg2":
        h = _shape_convex(x)
        h[..., -1] = _shape_disc(x[..., 0])
        return h
    if name == "wfg3":
        return _shape_linear(x)
    return _shape_concave(x)


def _wfg_objectives(name: str, t: np.ndarray) -> np.ndarray:
    """Map the ``M`` reduced parameters ``t`` to objectives: ``f_m = D x_M + S_m h_m``.

    ``x_i = max(t_M, A_i) (t_i - 0.5) + 0.5`` for the position parameters, with
    ``A_i = 1`` except WFG3's degeneracy constants ``A = (1, 0, ..., 0)``; ``D = 1`` and
    ``S_m = 2m``.
    """
    m = t.size
    degeneracy = np.ones(m - 1)
    if name == "wfg3":
        degeneracy[1:] = 0.0
    x = np.maximum(t[-1], degeneracy) * (t[:-1] - 0.5) + 0.5
    return t[-1] + 2.0 * np.arange(1, m + 1) * _wfg_shape(name, x)


def _wfg_b_param_chain(u: np.ndarray, y: np.ndarray) -> np.ndarray:
    return _b_param(y, u, 0.98 / 49.98, 0.02, 50.0)


def _wfg1_t(y: np.ndarray, k: int, m: int) -> np.ndarray:
    y = y.copy()
    y[k:] = _s_linear(y[k:], _WFG_OPTIMUM_SHIFT)
    y[k:] = _b_flat(y[k:], 0.8, 0.75, 0.85)
    y = _b_poly(y, 0.02)
    w = 2.0 * np.arange(1, y.size + 1)
    t = _wfg_reduce_positions(y, k, m, lambda g, s: _r_sum(g, w[s : s + g.size]))
    return np.array([*t, _r_sum(y[k:], w[k:])])


def _wfg23_t(y: np.ndarray, k: int, m: int) -> np.ndarray:
    y = y.copy()
    y[k:] = _s_linear(y[k:], _WFG_OPTIMUM_SHIFT)
    pairs = np.array([_r_nonsep(y[i : i + 2], 2) for i in range(k, y.size, 2)])
    t = _wfg_reduce_positions(y, k, m, lambda g, s: _r_sum(g))
    return np.array([*t, _r_sum(pairs)])


def _wfg4_t(y: np.ndarray, k: int, m: int) -> np.ndarray:
    y = _s_multi(y, 30.0, 10.0, _WFG_OPTIMUM_SHIFT)
    t = _wfg_reduce_positions(y, k, m, lambda g, s: _r_sum(g))
    return np.array([*t, _r_sum(y[k:])])


def _wfg5_t(y: np.ndarray, k: int, m: int) -> np.ndarray:
    y = _s_decept(y, _WFG_OPTIMUM_SHIFT, 0.001, 0.05)
    t = _wfg_reduce_positions(y, k, m, lambda g, s: _r_sum(g))
    return np.array([*t, _r_sum(y[k:])])


def _wfg6_t(y: np.ndarray, k: int, m: int) -> np.ndarray:
    y = y.copy()
    y[k:] = _s_linear(y[k:], _WFG_OPTIMUM_SHIFT)
    group = k // (m - 1)
    t = _wfg_reduce_positions(y, k, m, lambda g, s: _r_nonsep(g, group))
    return np.array([*t, _r_nonsep(y[k:], y.size - k)])


def _wfg7_t(y: np.ndarray, k: int, m: int) -> np.ndarray:
    y = y.copy()
    # Every position parameter is biased by the mean of all *later* original values.
    tail_means = np.array([np.mean(y[i + 1 :]) for i in range(k)])
    y[:k] = _wfg_b_param_chain(tail_means, y[:k])
    y[k:] = _s_linear(y[k:], _WFG_OPTIMUM_SHIFT)
    t = _wfg_reduce_positions(y, k, m, lambda g, s: _r_sum(g))
    return np.array([*t, _r_sum(y[k:])])


def _wfg8_t(y: np.ndarray, k: int, m: int) -> np.ndarray:
    y = y.copy()
    # Every distance parameter is biased by the mean of all *earlier* original values.
    head_means = np.array([np.mean(y[:i]) for i in range(k, y.size)])
    y[k:] = _wfg_b_param_chain(head_means, y[k:])
    y[k:] = _s_linear(y[k:], _WFG_OPTIMUM_SHIFT)
    t = _wfg_reduce_positions(y, k, m, lambda g, s: _r_sum(g))
    return np.array([*t, _r_sum(y[k:])])


def _wfg9_t(y: np.ndarray, k: int, m: int) -> np.ndarray:
    y = y.copy()
    n = y.size
    tail_means = np.array([np.mean(y[i + 1 :]) for i in range(n - 1)])
    y[: n - 1] = _wfg_b_param_chain(tail_means, y[: n - 1])
    y[:k] = _s_decept(y[:k], _WFG_OPTIMUM_SHIFT, 0.001, 0.05)
    y[k:] = _s_multi(y[k:], 30.0, 95.0, _WFG_OPTIMUM_SHIFT)
    group = k // (m - 1)
    t = _wfg_reduce_positions(y, k, m, lambda g, s: _r_nonsep(g, group))
    return np.array([*t, _r_nonsep(y[k:], n - k)])


def _wfg_chain_eval(
    name: str,
    chain: Callable[[np.ndarray, int, int], np.ndarray],
    x: np.ndarray,
    n_objectives: int,
    k: int | None,
    even_l: bool = False,
) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y, k, _ = _wfg_setup(x, n_objectives, k, name, even_l=even_l)
    return _wfg_objectives(name, chain(y, k, int(n_objectives)))


def wfg1(x: np.ndarray, n_objectives: int = 3, k: int | None = None) -> np.ndarray:
    """
    WFG1 (Huband et al. 2006): separable, unimodal, with a flat region and polynomial
    bias; convex front with a mixed (convex/concave) last objective.

    ``x_i in [0, 2i]``; the first ``k`` variables are position parameters (default
    ``wfg_default_k(n_objectives)``), the remaining ``l = n - k`` distance parameters.
    Pareto-optimal when every distance parameter equals ``0.35 * 2i``. The polynomial bias
    ``y^0.02`` makes WFG1 extremely sensitive there: a normalised distance parameter
    1e-16 away from 0.35 already lifts the objectives by about 0.07.
    """
    return _wfg_chain_eval("wfg1", _wfg1_t, x, n_objectives, k)


def wfg2(x: np.ndarray, n_objectives: int = 3, k: int | None = None) -> np.ndarray:
    """
    WFG2 (Huband et al. 2006): non-separable; convex, disconnected front.

    ``l = n - k`` must be even. Pareto-optimal when every distance parameter equals
    ``0.35 * 2i``.
    """
    return _wfg_chain_eval("wfg2", _wfg23_t, x, n_objectives, k, even_l=True)


def wfg3(x: np.ndarray, n_objectives: int = 3, k: int | None = None) -> np.ndarray:
    """
    WFG3 (Huband et al. 2006): non-separable, unimodal; linear front, designed to be
    degenerate (a line segment) for three or more objectives through the degeneracy
    constants ``A = (1, 0, ..., 0)``. Ishibuchi, Masuda & Nojima (2016) showed the true
    front also has a non-degenerate part; ``get_pareto_front`` returns the line segment,
    which is Pareto-optimal but only part of the front.

    ``l = n - k`` must be even. Pareto-optimal when every distance parameter equals
    ``0.35 * 2i``.
    """
    return _wfg_chain_eval("wfg3", _wfg23_t, x, n_objectives, k, even_l=True)


def wfg4(x: np.ndarray, n_objectives: int = 3, k: int | None = None) -> np.ndarray:
    """
    WFG4 (Huband et al. 2006): separable, highly multimodal; concave front.

    Pareto-optimal when every distance parameter equals ``0.35 * 2i``.
    """
    return _wfg_chain_eval("wfg4", _wfg4_t, x, n_objectives, k)


def wfg5(x: np.ndarray, n_objectives: int = 3, k: int | None = None) -> np.ndarray:
    """
    WFG5 (Huband et al. 2006): separable, deceptive; concave front.

    Pareto-optimal when every distance parameter equals ``0.35 * 2i``.
    """
    return _wfg_chain_eval("wfg5", _wfg5_t, x, n_objectives, k)


def wfg6(x: np.ndarray, n_objectives: int = 3, k: int | None = None) -> np.ndarray:
    """
    WFG6 (Huband et al. 2006): non-separable, unimodal; concave front.

    Pareto-optimal when every distance parameter equals ``0.35 * 2i``.
    """
    return _wfg_chain_eval("wfg6", _wfg6_t, x, n_objectives, k)


def wfg7(x: np.ndarray, n_objectives: int = 3, k: int | None = None) -> np.ndarray:
    """
    WFG7 (Huband et al. 2006): separable, unimodal, with parameter-dependent bias on the
    position parameters; concave front.

    Pareto-optimal when every distance parameter equals ``0.35 * 2i``.
    """
    return _wfg_chain_eval("wfg7", _wfg7_t, x, n_objectives, k)


def wfg8(x: np.ndarray, n_objectives: int = 3, k: int | None = None) -> np.ndarray:
    """
    WFG8 (Huband et al. 2006): non-separable, unimodal, with parameter-dependent bias on the
    distance parameters; concave front.

    The optimal distance values depend on all earlier variables; ``wfg_optimal_solution``
    builds them.
    """
    return _wfg_chain_eval("wfg8", _wfg8_t, x, n_objectives, k)


def wfg9(x: np.ndarray, n_objectives: int = 3, k: int | None = None) -> np.ndarray:
    """
    WFG9 (Huband et al. 2006): non-separable, multimodal and deceptive, with
    parameter-dependent bias; concave front.

    The optimal distance values depend on all later variables; ``wfg_optimal_solution``
    builds them.
    """
    return _wfg_chain_eval("wfg9", _wfg9_t, x, n_objectives, k)


def wfg_optimal_solution(
    name: str,
    positions: np.ndarray,
    n_objectives: int = 3,
    dim: int | None = None,
    k: int | None = None,
) -> np.ndarray:
    """
    A Pareto-optimal solution of a WFG problem.

    Parameters
    ----------
    name : str
        ``"wfg1"`` ... ``"wfg9"``.
    positions : array_like, shape (k,)
        Normalised position parameters in ``[0, 1]``, which choose the point on the front.
    n_objectives : int, default=3
    dim : int, optional
        Number of variables; default ``k + 20``.
    k : int, optional
        Position parameters; default ``wfg_default_k(n_objectives)``.

    Returns
    -------
    np.ndarray, shape (dim,)
        ``z`` in the problem's domain ``z_i in [0, 2i]``: the positions scaled by ``2i``
        and every distance parameter at the value its transformation chain maps to 0.
        WFG1-7 use ``0.35``; WFG8 and WFG9 invert the parameter-dependent bias, forwards
        from the first distance parameter (WFG8) or backwards from the last (WFG9).
    """
    if name not in WFG_SUITE:
        raise KeyError(name)
    k = wfg_default_k(n_objectives) if k is None else int(k)
    positions = np.asarray(positions, dtype=float)
    if positions.shape != (k,):
        raise ValueError(f"positions must have shape ({k},), got {positions.shape}.")
    if np.any((positions < 0.0) | (positions > 1.0)):
        raise ValueError("positions must lie in [0, 1].")
    n = k + WFG_DEFAULT_L if dim is None else int(dim)
    if n <= k:
        raise ValueError(f"dim must exceed k={k}, got {n}.")
    y = np.concatenate([positions, np.full(n - k, _WFG_OPTIMUM_SHIFT)])

    def unbiased(u: float) -> float:
        # The y whose parameter-dependent bias y^e(u) equals the 0.35 optimum shift.
        exponent = float(_b_param_exponent(np.asarray(u), 0.98 / 49.98, 0.02, 50.0))
        return _WFG_OPTIMUM_SHIFT ** (1.0 / exponent)

    if name == "wfg8":
        for i in range(k, n):
            y[i] = unbiased(float(np.mean(y[:i])))
    elif name == "wfg9":
        for i in range(n - 2, k - 1, -1):
            y[i] = unbiased(float(np.mean(y[i + 1 :])))
    return y * 2.0 * np.arange(1, n + 1)


def _wfg_bounds(dim: int) -> list[tuple[float, float]]:
    return [(0.0, 2.0 * i) for i in range(1, dim + 1)]


class _WFGEntry(TypedDict):
    function: Callable[..., np.ndarray]
    n_objectives: int
    default_dim: int
    bounds: Callable[[int], list[tuple[float, float]]]
    properties: list[str]


def _wfg_entry(func, properties) -> _WFGEntry:
    return {
        "function": func,
        "n_objectives": 3,
        "default_dim": wfg_default_k(3) + WFG_DEFAULT_L,
        "bounds": _wfg_bounds,
        "properties": [
            "multi-objective",
            "continuous",
            "scalable",
            "scalable-objectives",
            *properties,
        ],
    }


WFG_SUITE: dict[str, _WFGEntry] = {
    "wfg1": _wfg_entry(wfg1, ["separable", "unimodal", "biased", "convex-front", "mixed-front"]),
    "wfg2": _wfg_entry(wfg2, ["non-separable", "multimodal", "convex-front", "disconnected-front"]),
    "wfg3": _wfg_entry(wfg3, ["non-separable", "unimodal", "linear-front", "degenerate-front"]),
    "wfg4": _wfg_entry(wfg4, ["separable", "multimodal", "concave-front"]),
    "wfg5": _wfg_entry(wfg5, ["separable", "deceptive", "concave-front"]),
    "wfg6": _wfg_entry(wfg6, ["non-separable", "unimodal", "concave-front"]),
    "wfg7": _wfg_entry(wfg7, ["separable", "unimodal", "biased", "concave-front"]),
    "wfg8": _wfg_entry(wfg8, ["non-separable", "unimodal", "biased", "concave-front"]),
    "wfg9": _wfg_entry(
        wfg9, ["non-separable", "multimodal", "deceptive", "biased", "concave-front"]
    ),
}


def _bisect(f: Callable[[float], float], lo: float, hi: float) -> float:
    """A root of ``f`` in ``[lo, hi]``, given a sign change; to machine precision."""
    f_lo = f(lo)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid in (lo, hi):
            break
        f_mid = f(mid)
        if (f_mid > 0) == (f_lo > 0):
            lo, f_lo = mid, f_mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _wfg2_pareto_intervals() -> list[tuple[float, float]]:
    """The ``x_1`` intervals on which WFG2's position is Pareto-optimal.

    Every WFG2 objective but the last carries the factor ``1 - cos(x_1 pi / 2)``, which
    grows with ``x_1``, and the last is ``disc(x_1)`` alone. So a point is dominated exactly
    when a smaller ``x_1`` reaches a ``disc`` no higher, whatever the other positions are,
    and the optimal ``x_1`` are where ``disc`` sets a new record low: ``[0, m_1]`` and
    ``(a_j, m_j]``, with ``m_j`` the local minima of ``disc`` and ``a_j`` where its next
    trough comes back down to ``disc(m_{j-1})``. Both are solved by bisection.
    """

    def slope(x: float) -> float:  # d/dx disc(x) for alpha = beta = 1, A = 5
        c = np.cos(5.0 * np.pi * x)
        return float(-(c * c - 5.0 * np.pi * x * np.sin(10.0 * np.pi * x)))

    grid = np.linspace(0.0, 1.0, 20001)
    d = np.array([slope(x) for x in grid])
    minima = [
        _bisect(slope, grid[i], grid[i + 1]) for i in range(grid.size - 1) if d[i] < 0 <= d[i + 1]
    ]
    minima.append(1.0)  # disc(1) = 0, the global minimum, at the edge of the domain
    intervals = [(0.0, minima[0])]
    for prev, m in zip(minima[:-1], minima[1:], strict=True):
        level = float(_shape_disc(np.asarray(prev)))
        peak = prev + float(np.argmax(_shape_disc(np.linspace(prev, m, 2001)))) * (m - prev) / 2000
        a = _bisect(lambda x: float(_shape_disc(np.asarray(x))) - level, peak, m)
        intervals.append((a, m))
    return intervals


def _wfg2_pareto_x1(n: int) -> np.ndarray:
    """About ``n`` Pareto-optimal ``x_1`` values, spread over the intervals by length."""
    intervals = _wfg2_pareto_intervals()
    lengths = np.array([b - a for a, b in intervals])
    # At least one point per interval: its right end m_j, a record low, is always optimal.
    counts = np.maximum(1, np.round(n * lengths / lengths.sum()).astype(int))
    parts = [np.linspace(intervals[0][1], 0.0, counts[0])[::-1]]
    for (a, b), c in zip(intervals[1:], counts[1:], strict=True):
        parts.append(np.linspace(a, b, c + 1)[1:])  # a_j itself ties disc(m_{j-1}): dominated
    return np.concatenate(parts)


def _wfg_pareto_front(name: str, n_points: int, n_objectives: int) -> np.ndarray:
    m = n_objectives
    scale = 2.0 * np.arange(1, m + 1)
    if name not in ("wfg1", "wfg2", "wfg3"):
        # Concave front: the positive orthant of the sphere sum (f_m / 2m)^2 = 1.
        w = das_dennis(m, _partitions_for(m, n_points))
        return scale * w / np.linalg.norm(w, axis=1, keepdims=True)
    if name == "wfg3":
        # At t_M = 0 the degeneracy constants pin x_2..x_{M-1} to 0.5: a line segment.
        x = np.column_stack([np.linspace(0.0, 1.0, n_points), np.full((n_points, m - 2), 0.5)])
        return scale * _wfg_shape(name, x)
    # WFG1/2: evaluate the shape on a grid of position values at t_M = 0. WFG1's mixed
    # shape never increases, so its whole surface is optimal; WFG2's x_1 is restricted to
    # the exact optimal intervals (a grid filter kept points that finer ones dominate).
    per_axis = max(2, int(np.ceil((8 * n_points) ** (1.0 / (m - 1)))))
    axis = np.linspace(0.0, 1.0, per_axis)
    # WFG2 keeps about a third of x_1 (its optimal share), as many points as filtering left.
    first = _wfg2_pareto_x1(max(6, per_axis // 3)) if name == "wfg2" else axis
    grid = np.array(list(itertools.product(first, *([axis] * (m - 2)))))
    # Still filtered: boundary values (x_i = 0 or 1) repeat or weakly dominate points.
    return non_dominated_front(scale * _wfg_shape(name, grid))


#: Every multi-objective problem: the ZDT suite (bi-objective), DTLZ and WFG
#: (any number of objectives, default 3).
MO_SUITE: dict[str, Any] = {**ZDT_SUITE, **DTLZ_SUITE, **WFG_SUITE}

#: The problems whose number of objectives is a parameter (DTLZ and WFG).
SCALABLE_OBJECTIVE_SUITE: dict[str, Any] = {**DTLZ_SUITE, **WFG_SUITE}


def get_mo_default_dim(name: str, n_objectives: int | None = None) -> int:
    """Default dimension of a multi-objective problem.

    ``M + k - 1`` for DTLZ and ``wfg_default_k(M) + 20`` for WFG, with ``M`` defaulting to 3;
    fixed per problem for ZDT.
    """
    info = MO_SUITE[name]
    if name in WFG_SUITE:
        m = 3 if n_objectives is None else int(n_objectives)
        return wfg_default_k(m) + WFG_DEFAULT_L
    if name in DTLZ_SUITE and n_objectives is not None:
        return int(n_objectives + info["k"] - 1)
    return int(info["default_dim"])


def get_mo_n_objectives(name: str, n_objectives: int | None = None) -> int:
    """Number of objectives: fixed at 2 for ZDT, ``n_objectives`` (default 3) otherwise."""
    if name in SCALABLE_OBJECTIVE_SUITE:
        if n_objectives is None:
            return 3
        if int(n_objectives) != n_objectives or n_objectives < 2:
            raise ValueError(f"n_objectives must be an integer >= 2, got {n_objectives}.")
        return int(n_objectives)
    if n_objectives not in (None, 2):
        raise ValueError(f"{name} is bi-objective; n_objectives must be 2, got {n_objectives}.")
    return 2


def get_mo_function(
    name: str, n_objectives: int | None = None
) -> Callable[[np.ndarray], np.ndarray]:
    """The objective function, with ``n_objectives`` bound for DTLZ and WFG problems."""
    func = MO_SUITE[name]["function"]
    if name in SCALABLE_OBJECTIVE_SUITE:
        return functools.partial(func, n_objectives=get_mo_n_objectives(name, n_objectives))
    get_mo_n_objectives(name, n_objectives)  # validates
    return func


def das_dennis(n_objectives: int, n_partitions: int) -> np.ndarray:
    """
    Das–Dennis uniformly spaced points on the unit simplex.

    Every vector whose components are non-negative multiples of
    ``1 / n_partitions`` and sum to 1: ``C(n_partitions + M - 1, M - 1)`` points.
    The standard way to place reference points/weights for many-objective
    problems (Das & Dennis 1998, SIAM J. Optim. 8(3):631-657; used by NSGA-III,
    Deb & Jain 2014).
    """
    if n_objectives < 1 or n_partitions < 0:
        raise ValueError("n_objectives must be >= 1 and n_partitions >= 0.")
    if n_objectives == 1:
        return np.ones((1, 1))
    points = []
    # Stars and bars: choose positions of M-1 bars among H + M - 1 slots.
    for bars in itertools.combinations(range(n_partitions + n_objectives - 1), n_objectives - 1):
        edges = (-1, *bars, n_partitions + n_objectives - 1)
        points.append([edges[i + 1] - edges[i] - 1 for i in range(n_objectives)])
    return np.asarray(points, dtype=float) / max(n_partitions, 1)


def _partitions_for(n_objectives: int, n_points: int) -> int:
    """Smallest Das–Dennis partition count giving at least ``n_points`` points."""
    h = 1
    while math.comb(h + n_objectives - 1, n_objectives - 1) < n_points:
        h += 1
    return h


def _dtlz_pareto_front(name: str, n_points: int, n_objectives: int) -> np.ndarray:
    m = n_objectives
    if name == "dtlz1":
        return 0.5 * das_dennis(m, _partitions_for(m, n_points))
    if name in ("dtlz2", "dtlz3", "dtlz4"):
        w = das_dennis(m, _partitions_for(m, n_points))
        return w / np.linalg.norm(w, axis=1, keepdims=True)
    if name in ("dtlz5", "dtlz6"):
        # At g = 0 every theta_i (i >= 2) equals pi/4: the front is the curve traced by theta_1.
        theta1 = np.linspace(0.0, np.pi / 2.0, n_points)
        angles = np.column_stack([theta1, np.full((n_points, m - 2), np.pi / 4.0)])
        return np.array([_sphere_objectives(a, 0.0) for a in angles])
    if name == "dtlz7":
        # Sample the g = 1 manifold on a grid, then keep the non-dominated points;
        # this recovers the 2^(M-1) disconnected regions without transcribing them.
        per_axis = max(2, int(np.ceil((8 * n_points) ** (1.0 / (m - 1)))))
        axis = np.linspace(0.0, 1.0, per_axis)
        grid = np.array(list(itertools.product(axis, repeat=m - 1)))
        last = 2.0 * m - np.sum(grid * (1.0 + np.sin(3.0 * np.pi * grid)), axis=1)
        return non_dominated_front(np.column_stack([grid, last]))
    raise KeyError(name)


def get_mo_function_list() -> list[str]:
    """Return the names of every multi-objective problem (ZDT, then DTLZ, then WFG)."""
    return list(MO_SUITE.keys())


def get_mo_bounds(
    name: str, dim: int | None = None, n_objectives: int | None = None
) -> list[tuple[float, float]]:
    """Return ``[(min, max), ...]`` bounds for a multi-objective problem at a given dimension."""
    info = MO_SUITE[name]
    resolved_dim = dim if dim is not None else get_mo_default_dim(name, n_objectives)
    return info["bounds"](resolved_dim)


def non_dominated_front(points: np.ndarray) -> np.ndarray:
    """
    Filter ``points`` (shape ``(n, n_objectives)``, all objectives minimized)
    down to its Pareto-non-dominated subset.
    """
    points = np.asarray(points, dtype=float)
    n = points.shape[0]
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        dominates_i = np.all(points <= points[i], axis=1) & np.any(points < points[i], axis=1)
        dominates_i[i] = False
        if np.any(dominates_i):
            keep[i] = False
    return points[keep]


def get_pareto_front(name: str, n_points: int = 200, n_objectives: int | None = None) -> np.ndarray:
    """
    Return a sample of the true Pareto-optimal front, sorted by the first objective.

    - ZDT: built by evaluating the function along its minimal-``g`` manifold
      (``x[1:] = 0``) and keeping the non-dominated points (see the module
      docstring for why this is derived rather than transcribed).
    - DTLZ1–4: Das–Dennis reference points mapped onto the known front (the
      ``sum(f) = 0.5`` simplex for DTLZ1, the unit sphere for DTLZ2–4), about
      ``n_points`` of them.
    - DTLZ5/6: ``n_points`` points along the degenerate curve.
    - DTLZ7: the non-dominated subset of a grid on the ``g = 1`` manifold.
    - WFG1/WFG2: the shape functions evaluated on a grid of position values, with every
      distance parameter at its optimum. WFG1's whole surface is optimal. For WFG2 the
      first position value is drawn from the exact intervals where ``disc`` sets a new
      record low, the only values not dominated.
    - WFG3: ``n_points`` points along the line segment its degeneracy constants leave.
    - WFG4–9: Das–Dennis points mapped onto the scaled sphere ``sum (f_m / 2m)^2 = 1``.

    For DTLZ5/6 with four or more objectives and WFG3 with three or more, the returned
    degenerate curve is Pareto-optimal but is only part of the true front, which also has
    a non-degenerate part (Ishibuchi, Masuda & Nojima 2016, "Pareto Fronts of
    Many-Objective Degenerate Test Problems", IEEE TEVC 20(5):807-813). Indicators
    measured against it, such as IGD, ignore that part.
    """
    if name in DTLZ_SUITE:
        front = _dtlz_pareto_front(name, n_points, get_mo_n_objectives(name, n_objectives))
        return front[np.lexsort(front.T[::-1])]
    if name in WFG_SUITE:
        front = _wfg_pareto_front(name, n_points, get_mo_n_objectives(name, n_objectives))
        return front[np.lexsort(front.T[::-1])]

    get_mo_n_objectives(name, n_objectives)  # validates
    info = ZDT_SUITE[name]
    func = info["function"]
    dim = info["default_dim"]
    bounds = get_mo_bounds(name, dim)
    x1_lo, x1_hi = bounds[0]

    x1_values = np.linspace(x1_lo, x1_hi, n_points)
    rest = np.zeros(dim - 1)
    raw_front = np.array([func(np.concatenate(([x1], rest))) for x1 in x1_values])

    front = non_dominated_front(raw_front)
    return front[np.argsort(front[:, 0])]


def igd(front: np.ndarray, reference_front: np.ndarray) -> float:
    """
    Inverted Generational Distance: mean distance from each point of the true
    ``reference_front`` to its nearest point in the approximation ``front``.
    Lower is better; 0.0 means every reference point was reached exactly.
    """
    front = np.asarray(front, dtype=float)
    reference_front = np.asarray(reference_front, dtype=float)
    if front.size == 0:
        return float("inf")
    dists = np.linalg.norm(reference_front[:, None, :] - front[None, :, :], axis=2)
    return float(np.mean(dists.min(axis=1)))


# ---------------------------------------------------------------------------
# Hypervolume
# ---------------------------------------------------------------------------

# method="auto" is always exact for 2-3 objectives (polynomial sweeps); for 4+ it uses
# WFG up to these sizes and Monte Carlo beyond them (WFG's cost grows quickly).
_HV_EXACT_MAX_OBJECTIVES = 5
_HV_EXACT_MAX_POINTS = 100


def _hv_2d(points: np.ndarray, ref: np.ndarray) -> float:
    """Exact 2-objective sweep over non-dominated points (O(n log n))."""
    points = points[np.argsort(points[:, 0])]
    hv = 0.0
    prev_f2 = ref[1]
    for f1, f2 in points:
        if f2 < prev_f2:
            hv += (ref[0] - f1) * (prev_f2 - f2)
            prev_f2 = f2
    return float(hv)


def _hv_3d(points: np.ndarray, ref: np.ndarray) -> float:
    """Exact 3-objective slicing: sweep f3 upward, multiplying each slab's height by the
    2-D hypervolume of every point at or below it (O(n^2 log n))."""
    points = points[np.argsort(points[:, 2])]
    total = 0.0
    for i in range(points.shape[0]):
        upper = points[i + 1, 2] if i + 1 < points.shape[0] else ref[2]
        height = upper - points[i, 2]
        if height > 0:
            total += _hv_2d(points[: i + 1, :2], ref[:2]) * height
    return float(total)


def _wfg(points: np.ndarray, ref: np.ndarray) -> float:
    """
    WFG exact hypervolume (While, Bradstreet & Barone 2012):
    HV(S) = sum_k [ inclhv(p_k) - HV(nondom(limitset(S, k))) ], where
    limitset(S, k) = { max(p_k, p_j) : j > k } (componentwise "worse" point).
    Points are sorted by the last objective, which keeps limit sets small.
    """
    n, m = points.shape
    if n == 0:
        return 0.0
    if n == 1:
        return float(np.prod(ref - points[0]))
    if m == 2:
        return _hv_2d(points, ref)
    if m == 3:
        return _hv_3d(points, ref)
    points = points[np.argsort(points[:, -1])]
    total = 0.0
    for k in range(n):
        p = points[k]
        incl = float(np.prod(ref - p))
        rest = points[k + 1 :]
        if rest.shape[0] == 0:
            total += incl
            continue
        limit = non_dominated_front(np.maximum(rest, p))
        total += incl - _wfg(limit, ref)
    return total


def _hv_monte_carlo(
    points: np.ndarray, ref: np.ndarray, n_samples: int, seed: int | None
) -> tuple[float, float]:
    """Uniform sampling in the box [ideal, ref]: returns (estimate, standard error)."""
    ideal = points.min(axis=0)
    box_volume = float(np.prod(ref - ideal))
    rng = np.random.default_rng(seed)
    hits = 0
    remaining = n_samples
    while remaining > 0:
        chunk = min(remaining, 20_000)
        samples = rng.uniform(ideal, ref, size=(chunk, points.shape[1]))
        dominated = np.zeros(chunk, dtype=bool)
        for p in points:
            dominated |= np.all(samples >= p, axis=1)
        hits += int(dominated.sum())
        remaining -= chunk
    fraction = hits / n_samples
    return box_volume * fraction, box_volume * np.sqrt(fraction * (1 - fraction) / n_samples)


def hypervolume(
    front: np.ndarray,
    reference_point: np.ndarray,
    method: str = "auto",
    n_samples: int = 100_000,
    seed: int | None = None,
) -> float:
    """
    Hypervolume indicator: the volume dominated by ``front`` and bounded by
    ``reference_point`` (all objectives minimized). Higher is better.

    Parameters
    ----------
    front : array_like, shape (n_points, n_objectives)
    reference_point : array_like, shape (n_objectives,)
        Points that don't strictly dominate it contribute nothing.
    method : {"auto", "exact", "monte_carlo"}, default="auto"
        ``"exact"`` uses a sweep for 2 objectives, slicing along the third
        objective for 3, and the WFG algorithm (While, Bradstreet & Barone 2012,
        "A Fast Way of Calculating Exact Hypervolumes", IEEE TEC 16(1):86-95)
        for more, with the 3-objective sweep as its base case. ``"monte_carlo"``
        estimates it by uniform sampling, with standard error
        ``V * sqrt(p (1 - p) / n_samples)`` for box volume ``V`` and hit rate
        ``p``. ``"auto"`` is exact for 2 and 3 objectives, and for 4–5 objectives
        up to 100 non-dominated points; Monte Carlo otherwise.
    n_samples : int, default=100000
        Samples for the Monte Carlo estimate.
    seed : int, optional
        Seed for the Monte Carlo estimate (reproducible when given).

    Returns
    -------
    float
    """
    front = np.asarray(front, dtype=float)
    reference_point = np.asarray(reference_point, dtype=float)
    if front.ndim != 2 or front.shape[1] != reference_point.size:
        raise ValueError(
            "front must have shape (n_points, n_objectives) matching reference_point's length."
        )
    if method not in ("auto", "exact", "monte_carlo"):
        raise ValueError(f"Unknown method {method!r}; use 'auto', 'exact' or 'monte_carlo'.")

    dominating = front[np.all(front < reference_point, axis=1)]
    if dominating.size == 0:
        return 0.0
    points = np.unique(non_dominated_front(dominating), axis=0)
    m = points.shape[1]

    if method == "auto":
        exact = m <= 3 or (m <= _HV_EXACT_MAX_OBJECTIVES and len(points) <= _HV_EXACT_MAX_POINTS)
        method = "exact" if exact else "monte_carlo"
    if method == "exact":
        return _wfg(points, reference_point)
    return float(_hv_monte_carlo(points, reference_point, n_samples, seed)[0])


_ZDT_SOURCE = (
    "Zitzler, E., Deb, K. & Thiele, L. (2000). Comparison of Multiobjective Evolutionary "
    "Algorithms: Empirical Results. Evolutionary Computation 8(2), 173-195."
)
_DTLZ_SOURCE = (
    "Deb, K., Thiele, L., Laumanns, M. & Zitzler, E. (2005). Scalable Test Problems for "
    "Evolutionary Multiobjective Optimization. In Evolutionary Multiobjective Optimization, "
    "Springer, 105-145."
)


_WFG_SOURCE = (
    "Huband, S., Hingston, P., Barone, L. & While, L. (2006). A Review of Multiobjective "
    "Test Problems and a Scalable Test Problem Toolkit. IEEE Transactions on Evolutionary "
    "Computation 10(5), 477-506."
)


_DEGENERATE_NOTE = (
    "With {m} or more objectives the true front is not fully degenerate (Ishibuchi, Masuda "
    "& Nojima 2016, IEEE TEVC 20(5):807-813); the reference front is its degenerate part."
)


def get_mo_provenance(name: str) -> Provenance:
    """
    Provenance record of a multi-objective problem.

    ``minimum_status`` is ``"analytic"``: the true front is derived from the problem's own
    formula (see the module docstring), not transcribed.
    """
    if name in DTLZ_SUITE:
        return Provenance(
            sources=(_DTLZ_SOURCE,),
            cross_checks=("pymoo 0.6.2 (dtlz.py)", "Platypus"),
            minimum_status="analytic",
            notes=_DEGENERATE_NOTE.format(m=4) if name in ("dtlz5", "dtlz6") else "",
        )
    if name in WFG_SUITE:
        return Provenance(
            sources=(_WFG_SOURCE,),
            cross_checks=("pymoo 0.6.1.5 (wfg.py)",),
            minimum_status="analytic",
            notes=" ".join(
                note
                for note in (
                    "Default k and l (k = 4 for M = 2, else 2(M - 1); l = 20) follow pymoo.",
                    _DEGENERATE_NOTE.format(m=3) if name == "wfg3" else "",
                )
                if note
            ),
        )
    if name in ZDT_SUITE:
        return Provenance(sources=(_ZDT_SOURCE,), minimum_status="analytic")
    raise KeyError(name)
