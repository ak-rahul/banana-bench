"""
Tests for bananabench.multiobjective: the ZDT suite (zdt1-zdt4, zdt6), the DTLZ
suite (dtlz1-dtlz7), the WFG suite (wfg1-wfg9), and the Pareto-front /
quality-indicator utilities.
"""

import itertools

import numpy as np
import pytest

from bananabench import multiobjective as mo

FUNCTION_NAMES = list(mo.ZDT_SUITE.keys())


class TestRegistry:
    def test_zdt5_deliberately_excluded(self):
        assert "zdt5" not in mo.ZDT_SUITE

    def test_get_mo_function_list(self):
        assert set(mo.get_mo_function_list()) == set(FUNCTION_NAMES) | set(mo.DTLZ_SUITE) | set(
            mo.WFG_SUITE
        )

    @pytest.mark.parametrize("name", FUNCTION_NAMES)
    def test_registry_entry_shape(self, name):
        info = mo.ZDT_SUITE[name]
        assert callable(info["function"])
        assert info["n_objectives"] == 2
        assert info["default_dim"] >= 2
        assert callable(info["bounds"])
        assert isinstance(info["properties"], list) and "multi-objective" in info["properties"]

    @pytest.mark.parametrize("name", FUNCTION_NAMES)
    def test_get_mo_bounds_matches_default_dim(self, name):
        info = mo.ZDT_SUITE[name]
        bounds = mo.get_mo_bounds(name)
        assert len(bounds) == info["default_dim"]
        assert all(lo < hi for lo, hi in bounds)

    def test_zdt4_bounds_are_per_dimension(self):
        bounds = mo.get_mo_bounds("zdt4", dim=5)
        assert bounds[0] == (0.0, 1.0)
        assert bounds[1:] == [(-5.0, 5.0)] * 4


class TestZDTFunctions:
    @pytest.mark.parametrize("name", FUNCTION_NAMES)
    def test_dimension_validation(self, name):
        func = mo.ZDT_SUITE[name]["function"]
        with pytest.raises(ValueError):
            func(np.ones(1))

    @pytest.mark.parametrize("name", FUNCTION_NAMES)
    def test_return_shape(self, name):
        info = mo.ZDT_SUITE[name]
        func = info["function"]
        dim = info["default_dim"]
        x = np.zeros(dim)
        result = func(x)
        assert isinstance(result, np.ndarray)
        assert result.shape == (2,)

    def test_zdt1_at_origin(self):
        f1, f2 = mo.zdt1(np.zeros(30))
        assert f1 == pytest.approx(0.0)
        assert f2 == pytest.approx(1.0)

    def test_zdt1_at_minimal_g_manifold(self):
        # x1 = 1, x[1:] = 0 -> g = 1, f2 = 1 - sqrt(1/1) = 0
        x = np.zeros(30)
        x[0] = 1.0
        f1, f2 = mo.zdt1(x)
        assert f1 == pytest.approx(1.0)
        assert f2 == pytest.approx(0.0, abs=1e-9)

    def test_zdt2_non_convex_front_shape(self):
        x = np.zeros(30)
        x[0] = 0.5
        f1, f2 = mo.zdt2(x)
        assert f2 == pytest.approx(1 - f1**2)

    def test_zdt4_minimal_g_within_bounds(self):
        # g's minimizer x[1:] = 0 lies inside zdt4's [-5, 5] bounds, so g = 1 there.
        x = np.zeros(10)
        x[0] = 0.5
        f1, f2 = mo.zdt4(x)
        assert f2 == pytest.approx(1 - np.sqrt(0.5))

    def test_zdt6_f1_not_identity(self):
        # Unlike zdt1/2/3/4, zdt6's f1 is not simply x[0].
        x = np.zeros(10)
        x[0] = 0.5
        f1, _ = mo.zdt6(x)
        assert f1 != pytest.approx(0.5)


class TestNonDominatedFront:
    def test_filters_dominated_points(self):
        points = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [1.0, 1.0]])
        front = mo.non_dominated_front(points)
        assert len(front) == 3
        assert not any(np.allclose(p, [1.0, 1.0]) for p in front)

    def test_all_points_nondominated(self):
        points = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
        front = mo.non_dominated_front(points)
        assert len(front) == 3


class TestGetParetoFront:
    @pytest.mark.parametrize("name", FUNCTION_NAMES)
    def test_front_is_nondominated_and_sorted(self, name):
        front = mo.get_pareto_front(name, n_points=100)
        assert front.ndim == 2 and front.shape[1] == 2
        assert len(front) > 1
        assert np.all(np.diff(front[:, 0]) >= 0)
        assert np.array_equal(front, mo.non_dominated_front(front))

    def test_zdt1_front_matches_analytic_formula(self):
        front = mo.get_pareto_front("zdt1", n_points=50)
        assert np.allclose(front[:, 1], 1 - np.sqrt(front[:, 0]), atol=1e-6)

    def test_zdt3_front_is_disconnected(self):
        front = mo.get_pareto_front("zdt3", n_points=300)
        # A disconnected front has at least one gap between consecutive f1 samples
        # noticeably larger than the uniform sampling step.
        step = 1.0 / 300
        assert np.any(np.diff(front[:, 0]) > 5 * step)

    def test_zdt6_front_does_not_start_at_zero(self):
        # zdt6's f1 isn't x1 itself and isn't monotonic on [0, 1], so the true
        # front's minimum f1 is strictly greater than 0 (~0.2808 in the literature).
        front = mo.get_pareto_front("zdt6", n_points=300)
        assert front[0, 0] > 0.2


class TestIGD:
    def test_zero_when_front_equals_reference(self):
        front = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
        assert mo.igd(front, front) == pytest.approx(0.0)

    def test_positive_when_fronts_differ(self):
        reference = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
        front = np.array([[0.0, 2.0]])
        assert mo.igd(front, reference) > 0.0

    def test_empty_front_is_infinite(self):
        reference = np.array([[0.0, 1.0]])
        assert mo.igd(np.empty((0, 2)), reference) == float("inf")


class TestHypervolume:
    def test_known_value(self):
        front = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
        ref = np.array([1.1, 1.1])
        assert mo.hypervolume(front, ref) == pytest.approx(0.46, abs=1e-9)

    def test_zero_when_nothing_dominates_reference(self):
        front = np.array([[2.0, 2.0]])
        ref = np.array([1.1, 1.1])
        assert mo.hypervolume(front, ref) == 0.0

    def test_single_point_is_its_box_volume(self):
        for m in (2, 3, 4, 5):
            assert mo.hypervolume(np.full((1, m), 0.5), np.ones(m)) == pytest.approx(0.5**m)

    def test_larger_front_has_larger_hypervolume(self):
        ref = np.array([1.1, 1.1])
        small = np.array([[0.5, 0.5]])
        large = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
        assert mo.hypervolume(large, ref) > mo.hypervolume(small, ref)


# Reference values from pymoo 0.6.2 (anyoptimization/pymoo, problems/many/dtlz.py), an
# implementation independent of this one, at x = linspace(0.05, 0.95, n) with M = 3 and
# the paper's default k. Every function also matched pymoo to <= 2.4e-15 relative error
# at 200 random points for M = 2, 3, 4 when this suite was added; Platypus's DTLZ1-4/7
# formulas agree as well.
_PYMOO_REFERENCE = {
    "dtlz1": [3.1737500000000005, 12.695, 301.50624999999997],
    "dtlz2": [1.579743014590091, 0.33185707550796356, 0.12704213496262826],
    "dtlz3": [996.4816421137755, 209.33118899408927, 80.13655011986134],
    "dtlz4": [1.6192148760330576, 2.529042163412256e-88, 2.006433617517688e-130],
    "dtlz5": [1.36401821590179, 0.8632331188033654, 0.12704213496262826],
    "dtlz6": [10.003763694347276, 2.690329500867642, 0.8152872388471067],
    "dtlz7": [0.05, 0.09285714285714286, 20.420304891979775],
}
DTLZ_NAMES = list(mo.DTLZ_SUITE)


class TestDTLZFunctions:
    @pytest.mark.parametrize("name", DTLZ_NAMES)
    def test_matches_independent_implementation(self, name):
        n = mo.get_mo_default_dim(name, 3)
        x = np.linspace(0.05, 0.95, n)
        np.testing.assert_allclose(
            mo.DTLZ_SUITE[name]["function"](x, n_objectives=3),
            _PYMOO_REFERENCE[name],
            rtol=1e-12,
            atol=1e-300,
        )

    @pytest.mark.parametrize("name", DTLZ_NAMES)
    @pytest.mark.parametrize("m", [2, 3, 5])
    def test_pareto_optimal_points_lie_on_the_front(self, name, m):
        info = mo.DTLZ_SUITE[name]
        n = mo.get_mo_default_dim(name, m)
        rng = np.random.default_rng(0)
        X = rng.random((25, n))
        X[:, m - 1 :] = info["optimal_distance_value"]
        F = np.array([mo.get_mo_function(name, m)(x) for x in X])
        assert F.shape == (25, m)
        if name == "dtlz1":
            np.testing.assert_allclose(F.sum(axis=1), 0.5, atol=1e-12)
        elif name == "dtlz7":
            expected = 2 * m - np.sum(F[:, :-1] * (1 + np.sin(3 * np.pi * F[:, :-1])), axis=1)
            np.testing.assert_allclose(F[:, -1], expected, atol=1e-12)
        else:
            np.testing.assert_allclose((F**2).sum(axis=1), 1.0, atol=1e-12)

    @pytest.mark.parametrize("name", DTLZ_NAMES)
    def test_rejects_too_few_variables(self, name):
        with pytest.raises(ValueError):
            mo.DTLZ_SUITE[name]["function"](np.full(2, 0.5), n_objectives=3)

    def test_rejects_single_objective(self):
        with pytest.raises(ValueError):
            mo.dtlz2(np.full(5, 0.5), n_objectives=1)

    @pytest.mark.parametrize("name,k", [("dtlz1", 5), ("dtlz2", 10), ("dtlz6", 10), ("dtlz7", 20)])
    def test_default_dimension_follows_the_paper(self, name, k):
        assert mo.DTLZ_SUITE[name]["k"] == k
        assert mo.get_mo_default_dim(name) == 3 + k - 1
        assert mo.get_mo_default_dim(name, 5) == 5 + k - 1

    def test_n_objectives_validation(self):
        assert mo.get_mo_n_objectives("dtlz2") == 3
        assert mo.get_mo_n_objectives("dtlz2", 6) == 6
        assert mo.get_mo_n_objectives("zdt1") == 2
        with pytest.raises(ValueError):
            mo.get_mo_n_objectives("zdt1", 3)


class TestDasDennis:
    @pytest.mark.parametrize("m,h", [(2, 4), (3, 12), (5, 3)])
    def test_count_and_simplex(self, m, h):
        import math

        w = mo.das_dennis(m, h)
        assert w.shape == (math.comb(h + m - 1, m - 1), m)
        np.testing.assert_allclose(w.sum(axis=1), 1.0)
        assert np.all(w >= 0)
        np.testing.assert_allclose(w * h, np.round(w * h))
        assert len(np.unique(w, axis=0)) == len(w)

    def test_two_objectives(self):
        np.testing.assert_allclose(mo.das_dennis(2, 2), [[0, 1], [0.5, 0.5], [1, 0]])


class TestDTLZParetoFront:
    @pytest.mark.parametrize("name", DTLZ_NAMES)
    def test_front_is_non_dominated(self, name):
        front = mo.get_pareto_front(name, n_points=60)
        assert front.shape[1] == 3
        assert len(mo.non_dominated_front(front)) == len(front)

    def test_dtlz1_front_is_the_half_simplex(self):
        np.testing.assert_allclose(mo.get_pareto_front("dtlz1").sum(axis=1), 0.5)

    @pytest.mark.parametrize("name", ["dtlz2", "dtlz3", "dtlz4", "dtlz5", "dtlz6"])
    def test_spherical_fronts(self, name):
        front = mo.get_pareto_front(name, n_objectives=4)
        np.testing.assert_allclose(np.linalg.norm(front, axis=1), 1.0)

    def test_dtlz5_front_is_a_curve(self):
        # At g = 0, theta_2 = theta_3 = pi/4, so f1 == f2 for M = 4.
        front = mo.get_pareto_front("dtlz5", n_points=50, n_objectives=4)
        np.testing.assert_allclose(front[:, 0], front[:, 1])

    def test_dtlz7_front_is_disconnected(self):
        # 2^(M-1) = 4 regions: f1 splits into separate intervals with a wide gap.
        front = mo.get_pareto_front("dtlz7", n_points=400)
        assert np.max(np.diff(np.sort(front[:, 0]))) > 0.2


class TestHypervolumeManyObjectives:
    def test_exact_matches_independent_implementation(self):
        # Values from pymoo 0.6.2's independent HV implementation on the same random fronts.
        rng = np.random.default_rng(7)
        expected = {
            (2, 50): 1.1508653170683796,
            (3, 60): 1.1007641050647117,
            (3, 150): 1.1341773790931484,
            (4, 40): 1.0800631845122428,
            (5, 25): 0.6313341166384926,
        }
        for (m, n), value in expected.items():
            points = rng.random((n, m))
            result = mo.hypervolume(points, np.full(m, 1.1), method="exact")
            assert result == pytest.approx(value, rel=1e-12)

    def test_dominated_and_duplicate_points_do_not_change_it(self):
        points = np.array([[0.2, 0.5, 0.4], [0.5, 0.2, 0.3], [0.4, 0.4, 0.1]])
        ref = np.ones(3)
        base = mo.hypervolume(points, ref)
        noisy = np.vstack([points, points[0], [0.9, 0.9, 0.9], [0.6, 0.6, 0.5]])
        assert mo.hypervolume(noisy, ref) == pytest.approx(base)

    def test_sphere_front_converges_to_analytic_value(self):
        # HV of the positive-orthant unit sphere w.r.t. ref 1.1^3 is 1.331 - pi/6.
        limit = 1.1**3 - np.pi / 6
        coarse = mo.hypervolume(mo.get_pareto_front("dtlz2", n_points=100), np.full(3, 1.1))
        fine = mo.hypervolume(mo.get_pareto_front("dtlz2", n_points=1000), np.full(3, 1.1))
        assert coarse < fine < limit
        assert limit - fine < 0.03

    def test_monte_carlo_agrees_with_exact(self):
        rng = np.random.default_rng(3)
        points = rng.random((40, 4))
        ref = np.full(4, 1.1)
        exact = mo.hypervolume(points, ref, method="exact")
        estimate = mo.hypervolume(points, ref, method="monte_carlo", n_samples=200_000, seed=0)
        assert estimate == pytest.approx(exact, rel=0.01)

    def test_monte_carlo_is_reproducible_with_seed(self):
        points = np.random.default_rng(1).random((30, 4))
        ref = np.full(4, 1.1)
        first = mo.hypervolume(points, ref, method="monte_carlo", seed=5)
        assert first == mo.hypervolume(points, ref, method="monte_carlo", seed=5)

    def test_rejects_bad_input(self):
        with pytest.raises(ValueError):
            mo.hypervolume(np.zeros((2, 3)), np.ones(2))
        with pytest.raises(ValueError):
            mo.hypervolume(np.zeros((2, 2)), np.ones(2), method="magic")


# ---------------------------------------------------------------------------
# WFG
# ---------------------------------------------------------------------------

# pymoo 0.6.1.5 (an independent implementation, Apache-2.0) at
# x = linspace(0.05, 0.95, n) * 2i with its default k and n = k + 20.
_PYMOO_WFG_REFERENCE = {
    ("wfg1", 2): [2.853196284978206, 1.025911930383593],
    ("wfg1", 3): [2.715690670277775, 0.9894098671885526, 1.0972929416303387],
    ("wfg1", 4): [2.6287737537562013, 0.9871640615047084, 0.9932197909628707, 1.1392340830605647],
    ("wfg2", 2): [0.35989797364348486, 4.322755549805661],
    ("wfg2", 3): [0.33113715760674245, 0.3491842055916878, 6.24247203282359],
    ("wfg2", 4): [0.32230079506727277, 0.3226552673548901, 0.349021507566539, 8.196030602520002],
    ("wfg3", 2): [0.5482083134257046, 3.8960344003822263],
    ("wfg3", 3): [0.38417281838733297, 0.5023662600241872, 5.913425704730052],
    ("wfg3", 4): [0.34354910637912817, 0.3842007129560294, 0.5736230400000001, 7.778285714285714],
    ("wfg4", 2): [1.6573984266682444, 3.2494038013120905],
    ("wfg4", 3): [1.1421217279262936, 3.069841330638952, 3.835316520307186],
    ("wfg4", 4): [0.6599506652731286, 1.7844539934626584, 4.184962052260882, 5.405544939040913],
    ("wfg5", 2): [1.6305415067254887, 4.020638404553185],
    ("wfg5", 3): [1.0756495509354558, 1.7098768479845319, 6.177485281391636],
    ("wfg5", 4): [0.9707775345637297, 1.0940072957732192, 2.281752381013947, 8.054513836114584],
    ("wfg6", 2): [1.0109928748097399, 4.55795156368876],
    ("wfg6", 3): [0.67505477092727, 1.0765062576637456, 6.592037783376713],
    ("wfg6", 4): [0.6638192743132284, 0.7305955356216093, 1.2947036712668853, 8.606191288505306],
    ("wfg7", 2): [0.425837950331655, 4.425704721178735],
    ("wfg7", 3): [0.4257047302887256, 0.4262340417101334, 6.4257046775205255],
    ("wfg7", 4): [0.4285714285714287, 0.4285714299851135, 0.4298365256325495, 8.428571250741363],
    ("wfg8", 2): [0.9659999667014192, 4.568017267512873],
    ("wfg8", 3): [0.676371661216467, 1.0506934394254612, 6.590393200037308],
    ("wfg8", 4): [0.6475955474408823, 0.720306450786522, 1.2566526775125828, 8.58679732588739],
    ("wfg9", 2): [0.20603574261287727, 4.140200744842946],
    ("wfg9", 3): [0.1477852491005008, 0.3539762871285841, 6.133801086223245],
    ("wfg9", 4): [0.14745842679358065, 0.15833039731871254, 0.4671085577046722, 8.135752779690655],
}
WFG_NAMES = list(mo.WFG_SUITE)
_CONCAVE_WFG = ["wfg4", "wfg5", "wfg6", "wfg7", "wfg8", "wfg9"]


def _scale(n):
    return 2.0 * np.arange(1, n + 1)


class TestWFGTransformations:
    """Hand-computed values of the paper's transformation functions."""

    @pytest.mark.parametrize("y,expected", [(0.0, 0.0), (0.8, 0.8), (0.75, 0.8), (1.0, 1.0)])
    def test_b_flat(self, y, expected):
        # WFG1's b_flat(0.8, 0.75, 0.85): flat at A = 0.8 on [0.75, 0.85], spanning [0, 1].
        assert mo._b_flat(np.array(y), 0.8, 0.75, 0.85) == pytest.approx(expected, abs=1e-15)

    @pytest.mark.parametrize("y,expected", [(0.35, 0.0), (0.0, 1.0), (1.0, 1.0), (0.175, 0.5)])
    def test_s_linear(self, y, expected):
        assert mo._s_linear(np.array(y), 0.35) == pytest.approx(expected, abs=1e-15)

    @pytest.mark.parametrize("y,expected", [(0.35, 0.0), (0.0, 0.05), (1.0, 0.05)])
    def test_s_decept(self, y, expected):
        # Global optimum 0 at A = 0.35; deceptive optima of value C = 0.05 at both ends.
        assert mo._s_decept(np.array(y), 0.35, 0.001, 0.05) == pytest.approx(expected, abs=1e-12)

    @pytest.mark.parametrize("y,expected", [(0.35, 0.0), (0.0, 1.0), (1.0, 1.0)])
    def test_s_multi(self, y, expected):
        # t = 0.5 at either end: (1 + cos 0 + 4 * 10 * 0.25) / 12 = 1.
        assert mo._s_multi(np.array(y), 30.0, 10.0, 0.35) == pytest.approx(expected, abs=1e-15)

    @pytest.mark.parametrize("u,exponent", [(0.0, 0.02), (0.5, 1.0), (1.0, 50.0)])
    def test_b_param_exponent(self, u, exponent):
        value = mo._b_param_exponent(np.array(u), 0.98 / 49.98, 0.02, 50.0)
        assert value == pytest.approx(exponent, rel=1e-14)

    def test_r_nonsep(self):
        # A = 2 on (a, b): (a + b + 2|a - b|) / 3.
        assert mo._r_nonsep(np.array([0.2, 0.6]), 2) == pytest.approx(1.6 / 3)
        # A = 1 is the plain mean.
        assert mo._r_nonsep(np.array([0.2, 0.6, 0.4]), 1) == pytest.approx(0.4)

    def test_r_sum_weights(self):
        assert mo._r_sum(np.array([0.0, 1.0]), np.array([1.0, 3.0])) == pytest.approx(0.75)

    def test_shapes_at_the_corners(self):
        x = np.array([[0.0, 0.0], [1.0, 1.0]])
        np.testing.assert_allclose(mo._shape_concave(x), [[0, 0, 1], [1, 0, 0]], atol=1e-15)
        np.testing.assert_allclose(mo._shape_convex(x), [[0, 0, 1], [1, 0, 0]], atol=1e-15)
        np.testing.assert_allclose(mo._shape_linear(x), [[0, 0, 1], [1, 0, 0]], atol=1e-15)
        assert mo._shape_mixed(np.array(0.0)) == pytest.approx(1.0)
        assert mo._shape_mixed(np.array(1.0)) == pytest.approx(0.0, abs=1e-15)
        assert mo._shape_disc(np.array(0.0)) == pytest.approx(1.0)
        assert mo._shape_disc(np.array(1.0)) == pytest.approx(0.0, abs=1e-15)


class TestWFGFunctions:
    @pytest.mark.parametrize("key", list(_PYMOO_WFG_REFERENCE))
    def test_matches_independent_implementation(self, key):
        name, m = key
        n = mo.get_mo_default_dim(name, m)
        x = np.linspace(0.05, 0.95, n) * _scale(n)
        np.testing.assert_allclose(
            mo.get_mo_function(name, m)(x), _PYMOO_WFG_REFERENCE[key], rtol=1e-12
        )

    @pytest.mark.parametrize("m,k", [(2, 4), (3, 4), (4, 6), (5, 8)])
    def test_default_parameters(self, m, k):
        assert mo.wfg_default_k(m) == k
        assert mo.get_mo_default_dim("wfg4", m) == k + 20
        assert mo.get_mo_default_dim("wfg4") == 24
        assert mo.get_mo_n_objectives("wfg4") == 3

    def test_bounds_grow_with_the_index(self):
        assert mo.get_mo_bounds("wfg1", dim=3) == [(0.0, 2.0), (0.0, 4.0), (0.0, 6.0)]
        assert len(mo.get_mo_bounds("wfg1", n_objectives=4)) == 26

    @pytest.mark.parametrize("name", WFG_NAMES)
    def test_custom_k(self, name):
        # k = 6 with 3 objectives (two groups of 3) and l = 10.
        x = np.full(16, 0.5) * _scale(16)
        f = mo.WFG_SUITE[name]["function"](x, n_objectives=3, k=6)
        assert f.shape == (3,) and np.all(np.isfinite(f))

    @pytest.mark.parametrize("name", WFG_NAMES)
    def test_rejects_invalid_configurations(self, name):
        func = mo.WFG_SUITE[name]["function"]
        with pytest.raises(ValueError, match="multiple"):
            func(np.ones(24), n_objectives=3, k=5)
        with pytest.raises(ValueError, match="at least"):
            func(np.ones(4), n_objectives=3)
        with pytest.raises(ValueError, match="n_objectives"):
            func(np.ones(24), n_objectives=1)

    @pytest.mark.parametrize("name", ["wfg2", "wfg3"])
    def test_wfg2_and_wfg3_need_an_even_l(self, name):
        with pytest.raises(ValueError, match="even"):
            mo.WFG_SUITE[name]["function"](np.ones(23), n_objectives=3)

    def test_n_objectives_must_be_an_integer(self):
        with pytest.raises(ValueError):
            mo.get_mo_n_objectives("wfg1", 2.5)
        with pytest.raises(ValueError):
            mo.get_mo_n_objectives("dtlz2", 1)


class TestWFGOptimalSolutions:
    @pytest.mark.parametrize("name", _CONCAVE_WFG)
    @pytest.mark.parametrize("m", [2, 3, 4])
    def test_lie_on_the_scaled_sphere(self, name, m):
        rng = np.random.default_rng(0)
        k = mo.wfg_default_k(m)
        for positions in rng.random((10, k)):
            f = mo.get_mo_function(name, m)(mo.wfg_optimal_solution(name, positions, m))
            assert np.sum((f / _scale(m)) ** 2) == pytest.approx(1.0, abs=1e-12)

    @pytest.mark.parametrize("name", _CONCAVE_WFG)
    def test_corner_positions_lie_on_the_sphere(self, name):
        """At the all-zero position WFG8's optimal distance values are ~0.35^50 ~ 1e-23.
        The 0.35-exact normalisation once cancelled them to 0, which put the optimum
        0.88 off the front (sum (f/2m)^2 = 1.56)."""
        k = mo.wfg_default_k(3)
        for corner in itertools.product((0.0, 1.0), repeat=k):
            f = mo.get_mo_function(name, 3)(mo.wfg_optimal_solution(name, np.array(corner), 3))
            assert np.sum((f / _scale(3)) ** 2) == pytest.approx(1.0, abs=1e-12), corner

    def test_normalisation_keeps_tiny_values(self):
        z = np.array([1e-22, 3e-20, 0.35 * 6, 0.7, 2e-300, 0.35 * 12])
        y, _, _ = mo._wfg_setup(z, 2, 2, "wfg4")
        np.testing.assert_allclose(y[[0, 1, 3, 4]], z[[0, 1, 3, 4]] / _scale(6)[[0, 1, 3, 4]])
        assert y[2] == 0.35 and y[5] == 0.35  # exact at the optimum, where division misses

    @pytest.mark.parametrize("name", ["wfg1", "wfg3"])
    @pytest.mark.parametrize("m", [2, 3, 4])
    def test_are_not_dominated_by_the_front(self, name, m):
        # WFG2 is left out: its disc shape makes part of the optimal surface dominated.
        rng = np.random.default_rng(1)
        front = mo.get_pareto_front(name, 300, m)
        for positions in rng.random((10, mo.wfg_default_k(m))):
            f = mo.get_mo_function(name, m)(mo.wfg_optimal_solution(name, positions, m))
            assert not np.any(np.all(front <= f - 1e-9, axis=1))

    @pytest.mark.parametrize("name", WFG_NAMES)
    @pytest.mark.parametrize("m", [2, 3, 5])
    def test_distance_part_is_zero(self, name, m):
        # t_M, the reduced distance parameter, must vanish at an optimal solution. The
        # normalisation makes the canonical 0.35 * 2i exact even at i = 6, 12, 24, where
        # plain division misses by an ulp and WFG1's y^0.02 bias would give t_M ~ 0.07.
        chains = {
            "wfg1": mo._wfg1_t,
            "wfg2": mo._wfg23_t,
            "wfg3": mo._wfg23_t,
            "wfg4": mo._wfg4_t,
            "wfg5": mo._wfg5_t,
            "wfg6": mo._wfg6_t,
            "wfg7": mo._wfg7_t,
            "wfg8": mo._wfg8_t,
            "wfg9": mo._wfg9_t,
        }
        k = mo.wfg_default_k(m)
        z = mo.wfg_optimal_solution(name, np.full(k, 0.3), m)
        y, _, _ = mo._wfg_setup(z, m, None, name)
        if name not in ("wfg8", "wfg9"):
            assert np.all(y[k:] == 0.35)
        assert chains[name](y, k, m)[-1] < 1e-12

    def test_wfg1_two_objectives_lies_on_its_curve(self):
        # f1 = 2 (1 - cos(x pi/2)) and f2 = 4 mixed(x): recover x from f1, check f2.
        rng = np.random.default_rng(2)
        for positions in rng.random((10, 4)):
            f = mo.wfg1(mo.wfg_optimal_solution("wfg1", positions, 2), 2)
            x = np.arccos(1.0 - f[0] / 2.0) * 2.0 / np.pi
            expected = 4.0 * (1.0 - x - np.cos(10.0 * np.pi * x + np.pi / 2.0) / (10.0 * np.pi))
            assert f[1] == pytest.approx(expected, rel=1e-12)

    def test_distance_values(self):
        positions = np.full(4, 0.5)
        z = mo.wfg_optimal_solution("wfg4", positions, 3)
        np.testing.assert_allclose(z[4:] / _scale(24)[4:], 0.35)
        np.testing.assert_allclose(z[:4] / _scale(24)[:4], 0.5)
        # WFG9's backward recursion starts at the last variable, which stays 0.35.
        z9 = mo.wfg_optimal_solution("wfg9", positions, 3)
        assert z9[-1] / 48.0 == pytest.approx(0.35)
        assert not np.allclose(z9[4:-1] / _scale(24)[4:-1], 0.35)
        # WFG8's forward recursion biases every distance variable.
        # WFG8's forward recursion: the first distance variable sees the positions' mean
        # 0.5, where the bias exponent is 1, so it stays 0.35; later ones move.
        z8 = mo.wfg_optimal_solution("wfg8", positions, 3)
        assert z8[4] / 10.0 == pytest.approx(0.35)
        assert not np.any(np.isclose(z8[5:] / _scale(24)[5:], 0.35))

    def test_validation(self):
        with pytest.raises(KeyError):
            mo.wfg_optimal_solution("dtlz2", np.zeros(4))
        with pytest.raises(ValueError, match="shape"):
            mo.wfg_optimal_solution("wfg1", np.zeros(3))
        with pytest.raises(ValueError, match="0, 1"):
            mo.wfg_optimal_solution("wfg1", np.full(4, 1.5))
        with pytest.raises(ValueError, match="exceed"):
            mo.wfg_optimal_solution("wfg1", np.zeros(4), dim=4)
        assert mo.wfg_optimal_solution("wfg1", np.zeros(4), dim=10).shape == (10,)


class TestWFGParetoFront:
    @pytest.mark.parametrize("name", WFG_NAMES)
    @pytest.mark.parametrize("m", [2, 3, 4])
    def test_front_is_non_dominated(self, name, m):
        front = mo.get_pareto_front(name, n_points=80, n_objectives=m)
        assert front.shape[1] == m
        assert len(mo.non_dominated_front(front)) == len(front)

    @pytest.mark.parametrize("name", _CONCAVE_WFG)
    def test_concave_fronts_are_the_scaled_sphere(self, name):
        front = mo.get_pareto_front(name, n_objectives=4)
        np.testing.assert_allclose(np.sum((front / _scale(4)) ** 2, axis=1), 1.0)

    def test_wfg3_front_is_a_line_segment(self):
        two = mo.get_pareto_front("wfg3", n_points=50, n_objectives=2)
        np.testing.assert_allclose(two[:, 0] / 2 + two[:, 1] / 4, 1.0)
        # M = 3: (x1, 2 x1, 6 (1 - x1)), so f2 = 2 f1.
        three = mo.get_pareto_front("wfg3", n_points=50, n_objectives=3)
        np.testing.assert_allclose(three[:, 1], 2 * three[:, 0])

    def test_wfg3_line_is_not_the_whole_front(self):
        # Ishibuchi, Masuda & Nojima (2016): this point, with every distance parameter
        # slightly off its optimum, is not dominated by any point of the line
        # (x1, 2 x1, 6 - 6 x1): no x1 has x1 <= min(f1, f2 / 2) and 6 - 6 x1 <= f3.
        rng = np.random.default_rng(0)
        found = False
        for _ in range(2000):
            y = np.concatenate([rng.random(4), np.clip(0.35 + rng.normal(0, 0.05, 20), 0, 1)])
            f = mo.wfg3(y * _scale(24), 3)
            if (1 - f[2] / 6) - min(f[0], f[1] / 2) > 1e-6:
                found = True
                break
        assert found
        assert "Ishibuchi" in mo.get_mo_provenance("wfg3").notes

    def test_wfg1_two_objective_extremes(self):
        front = mo.get_pareto_front("wfg1", n_points=100, n_objectives=2)
        np.testing.assert_allclose(front[0], [0.0, 4.0], atol=1e-12)
        np.testing.assert_allclose(front[-1], [2.0, 0.0], atol=1e-12)

    def test_wfg2_front_is_disconnected(self):
        front = mo.get_pareto_front("wfg2", n_points=400, n_objectives=2)
        assert np.max(np.diff(front[:, 0])) > 0.1

    @pytest.mark.parametrize("m", [2, 3])
    def test_wfg2_front_has_no_dominated_point(self, m):
        """Filtering a grid kept points that finer samples dominate (by up to 7e-3 at
        M = 3). Every front point must survive a dense sample of the optimal surface."""
        rng = np.random.default_rng(5)
        k = mo.wfg_default_k(m)
        f = mo.get_mo_function("wfg2", m)
        surface = np.array(
            [f(mo.wfg_optimal_solution("wfg2", p, m)) for p in rng.random((4000, k))]
        )
        front = mo.get_pareto_front("wfg2", 300, m)
        dominated = [np.any(np.all(surface <= q - 1e-9, axis=1)) for q in front]
        assert not any(dominated)

    def test_wfg2_optimal_x1_are_the_record_lows_of_disc(self):
        # x1 is optimal iff disc(x1) beats disc at every smaller x1 (the other objectives
        # all grow with x1). Check the intervals against that rule on a fine grid.
        x = np.linspace(0.0, 1.0, 200_001)
        d = mo._shape_disc(x)
        record = np.concatenate([[True], d[1:] < np.minimum.accumulate(d)[:-1]])
        inside = np.zeros_like(x, dtype=bool)
        for a, b in mo._wfg2_pareto_intervals():
            inside |= (x > a) & (x <= b)
        inside[0] = True
        near_edge = np.zeros_like(x, dtype=bool)
        for a, b in mo._wfg2_pareto_intervals():
            near_edge |= (np.abs(x - a) < 1e-5) | (np.abs(x - b) < 1e-5)
        assert np.array_equal(record[~near_edge], inside[~near_edge])


class TestWFGRegistry:
    def test_registered_in_mo_suite(self):
        assert set(mo.WFG_SUITE) == {f"wfg{i}" for i in range(1, 10)}
        assert set(mo.WFG_SUITE) <= set(mo.MO_SUITE)
        assert set(mo.SCALABLE_OBJECTIVE_SUITE) == set(mo.DTLZ_SUITE) | set(mo.WFG_SUITE)

    @pytest.mark.parametrize("name", WFG_NAMES)
    def test_properties_and_provenance(self, name):
        props = mo.WFG_SUITE[name]["properties"]
        assert "scalable-objectives" in props
        assert ("separable" in props) != ("non-separable" in props)
        provenance = mo.get_mo_provenance(name)
        assert "Huband" in provenance.sources[0]
        assert provenance.minimum_status == "analytic"

    def test_dtlz5_and_6_note_the_non_degenerate_part(self):
        for name in ("dtlz5", "dtlz6"):
            assert "Ishibuchi" in mo.get_mo_provenance(name).notes
        assert mo.get_mo_provenance("dtlz2").notes == ""

    def test_get_problem_resolves_wfg(self):
        from bananabench.problems import get_problem

        problem = get_problem("wfg4", n_objectives=2)
        assert problem.dim == 24 and problem.n_objectives == 2
        assert problem.bounds[23].tolist() == [0.0, 48.0]
        front = problem.pareto_front(50)
        np.testing.assert_allclose(np.sum((front / _scale(2)) ** 2, axis=1), 1.0)
