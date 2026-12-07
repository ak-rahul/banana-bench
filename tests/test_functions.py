"""
Tests for bananabench.functions: correctness of each benchmark function at
its documented global minimum, general numerical properties, and dimension
validation.

Global-minimum test cases are driven directly by ``BENCHMARK_SUITE`` (see
bananabench.metadata) instead of a hand-duplicated list, so every function
registered there is exercised automatically and the suite can't silently
drift out of sync as functions are added or their metadata changes.

References
----------
[1] Adorio, E. P. (2005). MVF - Multivariate Test Functions Library in C
    for Unconstrained Global Optimization.
"""

import numpy as np
import pytest

from bananabench import (
    BENCHMARK_SUITE,
    fraudenstein_roth,
    freudenstein_roth,
    holzman1,
    maxmod,
    schwefel2_21,
)
from bananabench.metadata import get_all_functions, get_bounds

# Functions whose true minimum is achieved at more than one point. Each is tested
# against every optimum its metadata lists, read from the metadata itself so the two
# can't drift apart (a stale copy here once kept branin's third point at 9.42478).
_MULTI_MINIMA_POINTS = {
    name: BENCHMARK_SUITE[name]["optimal_point"] for name in ("branin", "camel6", "trecanni")
}

# Functions with no single known optimal_point recorded (approximate/complex
# optima from the literature) — covered only by the weaker sanity checks
# below, not an exact known-minimum assertion.
_NO_KNOWN_POINT = {"langerman", "stretched_v", "watson", "xor", "lennard_jones"}

_SINGLE_POINT_FUNCTIONS = sorted(set(BENCHMARK_SUITE) - set(_MULTI_MINIMA_POINTS) - _NO_KNOWN_POINT)


def _minimum_tolerance(known_minimum):
    """f(optimal_point) must match known_minimum to ~1e-9 relative. It used to be 1e-4
    absolute (1e-3 for a few functions), which let 20 documented minima drift by up to
    1.3e-4 from the function's own value at its documented minimizer, enough to mis-rank a
    solver that reached the true optimum."""
    return 1e-9 * max(1.0, abs(known_minimum))


def _optimal_point_array(info):
    """Broadcast a single-element optimal_point to default_dim, as bounds are."""
    point = np.asarray(info["optimal_point"], dtype=float)
    if point.size == 1 and info["default_dim"] > 1:
        return np.full(info["default_dim"], point[0])
    return point


def _sample_within_bounds(name, dim=None):
    """A deterministic, in-domain point — avoids degenerate inputs like the all-zero
    vector, which sits outside gear's [12, 60] domain and makes every particle in
    lennard_jones coincide (both produce spurious divide-by-zero/NaN)."""
    bounds = get_bounds(name, dim=dim)
    low = np.array([b[0] for b in bounds])
    high = np.array([b[1] for b in bounds])
    rng = np.random.default_rng(0)
    return rng.uniform(low, high)


class TestGlobalMinima:
    """Every function in BENCHMARK_SUITE reaches its claimed minimum at its claimed point."""

    @pytest.mark.parametrize("name", _SINGLE_POINT_FUNCTIONS)
    def test_known_minimum_at_optimal_point(self, name):
        info = BENCHMARK_SUITE[name]
        x = _optimal_point_array(info)
        tol = _minimum_tolerance(info["known_minimum"])
        assert info["function"](x) == pytest.approx(info["known_minimum"], abs=tol)

    @pytest.mark.parametrize(
        "name,point",
        [(name, point) for name, points in _MULTI_MINIMA_POINTS.items() for point in points],
    )
    def test_known_minimum_at_each_multiple_optimum(self, name, point):
        info = BENCHMARK_SUITE[name]
        result = info["function"](np.array(point))
        assert result == pytest.approx(
            info["known_minimum"], abs=_minimum_tolerance(info["known_minimum"])
        )

    def test_holzman1_finite_and_nonnegative_in_domain(self):
        """holzman1 is a sum of squares (Moré, Garbow & Hillstrom 1981, problem 11): it must
        be finite and >= 0 everywhere in its documented domain. Before 0.4.0 it returned NaN
        for in-domain points and missed its own documented minimum."""
        bounds = np.array(BENCHMARK_SUITE["holzman1"]["bounds"], dtype=float)
        rng = np.random.default_rng(0)
        points = rng.uniform(bounds[:, 0], bounds[:, 1], size=(2000, 3))
        values = np.array([holzman1(p) for p in points])
        assert np.all(np.isfinite(values))
        assert np.all(values >= 0.0)

    def test_freudenstein_roth_minimum(self):
        """Freudenstein-Roth: f(5, 4) = 0. Not in BENCHMARK_SUITE, tested directly."""
        x = np.array([5.0, 4.0])
        assert abs(fraudenstein_roth(x)) < 1e-8
        assert abs(freudenstein_roth(x)) < 1e-8

    def test_freudenstein_roth_spelling_alias(self):
        """freudenstein_roth is the corrected spelling of fraudenstein_roth; same function."""
        assert freudenstein_roth is fraudenstein_roth


class TestApproximateOptima:
    """Functions whose known_minimum comes from a complex/approximate literature optimum.

    No single exact optimal_point is recorded for these, so we only sanity-check that
    the function is finite/callable at its default dimension and that nothing in a
    modest random sample undercuts the claimed known_minimum (which would indicate the
    claimed value is wrong, not just approximate).
    """

    @pytest.mark.parametrize("name", sorted(_NO_KNOWN_POINT))
    def test_finite_at_default_dimension(self, name):
        x = _sample_within_bounds(name)
        assert np.isfinite(BENCHMARK_SUITE[name]["function"](x))

    @pytest.mark.parametrize("name", sorted(_NO_KNOWN_POINT))
    def test_random_samples_do_not_undercut_known_minimum(self, name):
        info = BENCHMARK_SUITE[name]
        bounds = get_bounds(name)
        rng = np.random.default_rng(0)
        low = np.array([b[0] for b in bounds])
        high = np.array([b[1] for b in bounds])
        for _ in range(200):
            x = rng.uniform(low, high)
            value = info["function"](x)
            assert value >= info["known_minimum"] - 1e-6, (
                f"{name}({x}) = {value} undercuts known_minimum={info['known_minimum']}"
            )


@pytest.mark.filterwarnings("ignore:maxmod is deprecated:DeprecationWarning")
@pytest.mark.parametrize("name", sorted(BENCHMARK_SUITE))
def test_no_point_in_domain_undercuts_known_minimum(name):
    """Every function, not only the approximate ones: a value below known_minimum
    anywhere in the domain means the documented minimum is wrong. `step2` and
    `plateau` claimed 30 at x = 0 until this test found 0 at the domain's corner, so
    the box corners are sampled as well as uniform points."""
    info = BENCHMARK_SUITE[name]
    bounds = np.array(get_bounds(name), dtype=float)
    low, high = bounds[:, 0], bounds[:, 1]
    rng = np.random.default_rng(0)
    points = list(rng.uniform(low, high, size=(500, low.size)))
    if low.size <= 10:
        for mask in range(2**low.size):
            bits = np.array([(mask >> i) & 1 for i in range(low.size)], dtype=bool)
            points.append(np.where(bits, high, low))
    tol = 1e-6 * max(1.0, abs(info["known_minimum"]))
    worst = min(points, key=info["function"])
    value = info["function"](worst)
    assert value >= info["known_minimum"] - tol, (
        f"{name}({worst}) = {value} undercuts known_minimum={info['known_minimum']}"
    )


class TestFunctionProperties:
    """General numerical properties every registered function should have."""

    @pytest.mark.parametrize("name", get_all_functions())
    def test_returns_finite_float_at_default_dimension(self, name):
        x = _sample_within_bounds(name)
        result = BENCHMARK_SUITE[name]["function"](x)
        assert isinstance(result, float)
        assert np.isfinite(result)

    @pytest.mark.parametrize("name", get_all_functions())
    def test_accepts_plain_list_input(self, name):
        """Every function coerces via np.asarray, so plain lists (not just ndarrays) must work."""
        x = list(_sample_within_bounds(name))
        result = BENCHMARK_SUITE[name]["function"](x)
        assert np.isfinite(result)

    @pytest.mark.parametrize(
        "name", [n for n in get_all_functions() if "scalable" in BENCHMARK_SUITE[n]["properties"]]
    )
    def test_scalable_functions_accept_other_dimensions(self, name):
        if name == "langerman":
            pytest.skip("langerman has a hardcoded 10-dimensional coefficient table")
        if name == "powell":
            pytest.skip("powell requires a dimension divisible by 4")
        for dim in (2, 6, 10):  # even dims only: rosenbrock_ext1/ext2 require pairs
            result = BENCHMARK_SUITE[name]["function"](_sample_within_bounds(name, dim=dim))
            assert np.isfinite(result)

    @pytest.mark.parametrize(
        "name",
        ["sphere", "sphere2", "sum_squares", "hyperellipsoid", "schwefel1_2", "schwefel2_21"],
    )
    def test_convex_unimodal_functions_are_nonnegative(self, name):
        info = BENCHMARK_SUITE[name]
        rng = np.random.default_rng(0)
        x = rng.uniform(-10, 10, info["default_dim"])
        assert info["function"](x) >= 0


class TestDimensionValidation:
    """Fixed-dimension functions must reject input of the wrong size."""

    @pytest.mark.parametrize(
        "name,expected_dim",
        [
            ("beale", 2),
            ("bohachevsky1", 2),
            ("bohachevsky2", 2),
            ("booth", 2),
            ("box_betts", 3),
            ("branin", 2),
            ("camel3", 2),
            ("camel6", 2),
            ("chichinadze", 2),
            ("colville", 4),
            ("easom", 2),
            ("gear", 4),
            ("goldstein_price", 2),
            ("himmelblau", 2),
            ("holzman1", 3),
            ("hosaki", 2),
            ("kowalik", 4),
            ("leon", 2),
            ("matyas", 2),
            ("mccormick", 2),
            ("rastrigin2", 2),
            ("schaffer1", 2),
            ("schaffer2", 2),
            ("trecanni", 2),
            ("trefethen4", 2),
            ("watson", 6),
            ("xor", 9),
            ("zettl", 2),
            ("zimmerman", 2),
            ("hansen", 2),
            ("hartman3", 3),
            ("hartman6", 6),
            ("neumaier_powersum", 4),
            ("paviani", 10),
            ("plateau", 5),
            ("powell", 4),
            ("shekel2", 2),
            ("shekel4_5", 4),
            ("shekel4_7", 4),
            ("shekel4_10", 4),
        ],
    )
    def test_wrong_dimension_raises_value_error(self, name, expected_dim):
        func = BENCHMARK_SUITE[name]["function"]
        wrong_size = expected_dim + 1
        with pytest.raises(ValueError):
            func(np.zeros(wrong_size))


class TestMaxmodDeprecation:
    """maxmod is deprecated in favor of the identical schwefel2_21."""

    def test_maxmod_warns(self):
        with pytest.deprecated_call():
            maxmod(np.zeros(5))

    def test_maxmod_matches_schwefel2_21(self):
        x = np.array([1.0, -2.0, 3.0, -4.0])
        with pytest.deprecated_call():
            maxmod_value = maxmod(x)
        assert maxmod_value == schwefel2_21(x)
