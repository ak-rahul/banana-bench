"""
Tests for bananabench.generators (GNBG).

Expected values are worked by hand from the formula in arXiv:2312.07083 / arXiv:2312.07034:
f(x) = min_k { sigma_k + (T(R_k(x - m_k))^T H_k T(R_k(x - m_k)))^lambda_k }.
"""

import pickle

import numpy as np
import pytest

from bananabench.audit import audit_problem
from bananabench.generators import (
    GNBG,
    gnbg_rotation,
    gnbg_transform,
    load_gnbg_mat,
    random_gnbg,
)
from bananabench.instances import make_instance


class TestTransform:
    def test_identity_without_oscillation(self):
        y = np.array([2.5, -0.3, 0.0, 7.0])
        np.testing.assert_allclose(gnbg_transform(y, [0, 0], [0, 0, 0, 0]), y)

    def test_hand_computed_positive_branch(self):
        # a = e: log a = 1, so T = exp(1 + mu1 (sin(w1) + sin(w2))).
        mu, omega = [0.3, 0.7], [2.0, 5.0, 1.0, 1.0]
        expected = np.exp(1.0 + 0.3 * (np.sin(2.0) + np.sin(5.0)))
        assert gnbg_transform(np.array([np.e]), mu, omega)[0] == pytest.approx(expected, rel=1e-15)

    def test_hand_computed_negative_branch(self):
        # a = -e^2: log|a| = 2; the negative branch uses mu2 and omega3, omega4.
        mu, omega = [0.3, 0.7], [9.0, 9.0, 1.5, 4.0]
        expected = -np.exp(2.0 + 0.7 * (np.sin(3.0) + np.sin(8.0)))
        got = gnbg_transform(np.array([-(np.e**2)]), mu, omega)[0]
        assert got == pytest.approx(expected, rel=1e-15)

    def test_zero_maps_to_zero_and_signs_are_kept(self):
        y = np.linspace(-3, 3, 13)
        t = gnbg_transform(y, [0.5, 0.5], [20, 30, 40, 50])
        assert t[6] == 0.0
        np.testing.assert_array_equal(np.sign(t), np.sign(y))

    def test_per_component_parameters_broadcast(self):
        y = np.array([[np.e, np.e], [np.e, np.e]])
        t = gnbg_transform(y, [[0, 0], [1, 0]], [[0, 0, 0, 0], [np.pi / 2, 0, 0, 0]])
        np.testing.assert_allclose(t[0], [np.e, np.e])
        np.testing.assert_allclose(t[1], [np.exp(2.0), np.exp(2.0)])

    def test_bad_parameter_shapes(self):
        with pytest.raises(ValueError, match="axis of 2"):
            gnbg_transform([1.0], [0.0], [0, 0, 0, 0])


class TestRotation:
    def test_single_givens_entries(self):
        theta = np.zeros((3, 3))
        theta[0, 2] = 0.4
        r = gnbg_rotation(theta)
        c, s = np.cos(0.4), np.sin(0.4)
        expected = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
        np.testing.assert_allclose(r, expected, atol=1e-15)

    def test_product_order(self):
        """R = G(0,1) @ G(0,2) @ G(1,2): pairs in row-major order, multiplied on the right."""
        theta = np.zeros((3, 3))
        theta[0, 1], theta[0, 2], theta[1, 2] = 0.3, -1.1, 2.0

        def givens(p, q, angle):
            g = np.eye(3)
            g[p, p] = g[q, q] = np.cos(angle)
            g[p, q], g[q, p] = -np.sin(angle), np.sin(angle)
            return g

        expected = givens(0, 1, 0.3) @ givens(0, 2, -1.1) @ givens(1, 2, 2.0)
        np.testing.assert_allclose(gnbg_rotation(theta), expected, atol=1e-14)

    def test_lower_triangle_and_diagonal_ignored(self):
        theta = np.tril(np.full((4, 4), 1.0))
        np.testing.assert_array_equal(gnbg_rotation(theta), np.eye(4))

    def test_random_angles_give_a_rotation(self):
        rng = np.random.default_rng(0)
        r = gnbg_rotation(rng.uniform(-np.pi, np.pi, (6, 6)))
        np.testing.assert_allclose(r @ r.T, np.eye(6), atol=1e-12)
        assert np.linalg.det(r) == pytest.approx(1.0)

    @pytest.mark.parametrize("theta", [np.zeros((2, 3)), [[0, np.nan], [0, 0]]])
    def test_validation(self, theta):
        with pytest.raises(ValueError):
            gnbg_rotation(theta)


class TestGNBG:
    def test_reduces_to_a_power_of_the_sphere(self):
        # One component, H = I, R = I, mu = 0: f = sigma + (x^T x)^lambda.
        p = GNBG([[0.0, 0.0, 0.0]], [2.0], lambdas=0.5, bounds=[(-5, 5)] * 3)
        x = np.array([1.0, 2.0, 2.0])
        assert p(x) == pytest.approx(2.0 + 9.0**0.5)
        assert p.known_minimum == 2.0

    def test_hand_computed_value(self):
        # Two components in 2-D; the second is lower at x = (1, 0) after rotation by 90 deg.
        r90 = gnbg_rotation([[0, np.pi / 2], [0, 0]])
        p = GNBG(
            min_positions=[[0.0, 0.0], [1.0, 1.0]],
            sigmas=[0.0, 0.5],
            h=[[1.0, 1.0], [2.0, 3.0]],
            rotations=[np.eye(2), r90],
            bounds=[(-5, 5)] * 2,
        )
        x = np.array([1.0, 0.0])
        # Component 0: |x|^2 = 1. Component 1: R90 (x - m) = R90 (0, -1) = (1, 0), so
        # 0.5 + 2 * 1^2 + 3 * 0^2 = 2.5.
        np.testing.assert_allclose(p.component_values(x), [1.0, 2.5], atol=1e-15)
        assert p(x) == pytest.approx(1.0)

    def test_minimum_and_optimal_points(self):
        p = GNBG([[1.0, 1.0], [-2.0, 3.0], [4.0, 0.0]], [-3.0, -7.0, -7.0], bounds=[(-5, 5)] * 2)
        assert p.known_minimum == -7.0
        assert {tuple(x) for x in p.optimal_points} == {(-2.0, 3.0), (4.0, 0.0)}
        for x in p.optimal_points:
            assert p(x) == -7.0

    def test_duplicate_optimal_positions_collapse(self):
        p = GNBG([[1.0, 1.0], [1.0, 1.0]], [0.0, 0.0], bounds=[(-5, 5)] * 2)
        assert len(p.optimal_points) == 1

    def test_one_dimensional_positions_are_one_component(self):
        p = GNBG([1.0, 2.0], [0.0], bounds=[(-5, 5)] * 2)
        assert p.n_components == 1 and p.dim == 2

    def test_batch_matches_pointwise(self):
        p = random_gnbg(6, n_components=4, seed=3)
        x = np.random.default_rng(0).uniform(-100, 100, (50, 6))
        np.testing.assert_allclose(p.evaluate_batch(x), [p(row) for row in x], rtol=1e-15)
        with pytest.raises(ValueError, match="shape"):
            p.evaluate_batch(x[:, :5])

    def test_input_size_checked(self):
        p = GNBG([[0.0, 0.0]], [0.0], bounds=[(-1, 1)] * 2)
        with pytest.raises(ValueError):
            p(np.zeros(3))

    @pytest.mark.parametrize(
        "kwargs,match",
        [
            ({"h": [[1.0, 0.0]]}, "positive"),
            ({"lambdas": 0.0}, "positive"),
            ({"sigmas": [0.0, 1.0]}, "broadcast"),
            ({"mu": [0.1, 0.2, 0.3]}, "broadcast"),
            ({"omega": np.nan}, "finite"),
            ({"rotations": [[1.0, 1.0], [0.0, 1.0]]}, "orthogonal"),
            ({"min_positions": [[9.0, 0.0]]}, "outside the bounds"),
            ({"min_positions": [[[0.0]]]}, "shape"),
        ],
    )
    def test_validation(self, kwargs, match):
        args = {"min_positions": [[0.0, 0.0]], "sigmas": [0.0], "bounds": [(-5, 5)] * 2}
        args.update(kwargs)
        with pytest.raises(ValueError, match=match):
            GNBG(**args)

    def test_non_optimal_component_may_lie_outside(self):
        p = GNBG([[0.0, 0.0], [50.0, 0.0]], [0.0, 1.0], bounds=[(-5, 5)] * 2)
        assert p.known_minimum == 0.0

    def test_parameters_are_read_only(self):
        p = GNBG([[0.0, 0.0]], [0.0], bounds=[(-5, 5)] * 2)
        with pytest.raises(ValueError):
            p.sigmas[0] = -1.0

    def test_parameters_rebuild_the_problem(self):
        p = random_gnbg(4, n_components=3, seed=5)
        q = GNBG(**p.parameters())
        x = np.random.default_rng(1).uniform(-100, 100, (20, 4))
        np.testing.assert_array_equal(p.evaluate_batch(x), q.evaluate_batch(x))

    def test_properties(self):
        assert GNBG([[0.0]], [0.0], bounds=[(-1, 1)]).properties == {
            "continuous",
            "separable",
            "unimodal",
        }
        funnel = GNBG([[0.0, 0.0]], [0.0], lambdas=0.5, bounds=[(-1, 1)] * 2)
        assert "non-separable" in funnel.properties
        rugged = GNBG([[0.0]], [0.0], mu=0.5, omega=20.0, bounds=[(-1, 1)])
        assert "unimodal" not in rugged.properties

    def test_provenance_and_dict(self):
        p = GNBG([[0.0]], [0.0], bounds=[(-1, 1)], max_evals=100, acceptance_threshold=1e-8)
        assert p.provenance.minimum_status == "by-construction"
        record = p.to_dict()
        assert record["n_components"] == 1 and record["max_evals"] == 100

    def test_picklable(self):
        p = random_gnbg(3, 2, seed=1)
        q = pickle.loads(pickle.dumps(p))
        assert q([1.0, 2.0, 3.0]) == p([1.0, 2.0, 3.0])


class TestRandomGNBG:
    def test_deterministic(self):
        a, b = random_gnbg(5, 3, seed=7), random_gnbg(5, 3, seed=7)
        x = np.random.default_rng(0).uniform(-100, 100, (10, 5))
        np.testing.assert_array_equal(a.evaluate_batch(x), b.evaluate_batch(x))

    def test_splits_and_seeds_differ(self):
        base = random_gnbg(5, 3, seed=7)
        for other in (random_gnbg(5, 3, seed=8), random_gnbg(5, 3, seed=7, split="test")):
            assert not np.allclose(other.min_positions, base.min_positions)
        assert random_gnbg(5, 3, seed=7, split="test").name == "gnbg_d5_o3@test7"
        assert base.name == "gnbg_d5_o3@7"

    def test_parameters_in_range(self):
        p = random_gnbg(8, 6, seed=2)
        assert np.all((p.min_positions >= -80) & (p.min_positions <= 80))
        assert p.sigmas[0] == 0.0 and np.all((p.sigmas[1:] >= 1.0) & (p.sigmas[1:] <= 2.0))
        assert np.all((p.h >= 1) & (p.h <= 10))
        assert np.all((p.mu >= 0.2) & (p.mu <= 0.5))
        assert np.all((p.omega >= 5) & (p.omega <= 50))
        assert p.optimal_points[0].tolist() == p.min_positions[0].tolist()

    def test_connection_probability(self):
        flat = random_gnbg(5, 2, seed=1, connection_probability=0.0)
        for r in flat.rotations:
            np.testing.assert_array_equal(r, np.eye(5))
        full = random_gnbg(5, 2, seed=1, connection_probability=1.0)
        assert all(np.count_nonzero(r - np.diag(np.diag(r))) > 0 for r in full.rotations)

    def test_provenance_records_the_draw(self):
        p = random_gnbg(4, 2, seed=9, split="test")
        assert p.provenance.extra["generator"] == {
            "dim": 4,
            "n_components": 2,
            "seed": 9,
            "split": "test",
        }
        assert p.split == "test"

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"dim": 0},
            {"n_components": 0},
            {"split": "valid"},
            {"connection_probability": 1.5},
            {"lambda_": 0.0},
            {"sigma_gap": (0.0, 1.0)},
            {"h_range": (0.0, 1.0)},
            {"position_range": (-120.0, 80.0)},
            {"mu_range": (0.5, 0.2)},
        ],
    )
    def test_validation(self, kwargs):
        args = {"dim": 3, "n_components": 2, "seed": 0}
        args.update(kwargs)
        with pytest.raises(ValueError):
            random_gnbg(**args)

    @pytest.mark.parametrize("seed", range(12))
    def test_audit_passes(self, seed):
        """No sample of a random instance beats its minimum, and the optimum checks out."""
        p = random_gnbg(4, n_components=1 + seed % 5, seed=seed, lambda_=(0.25, 0.5, 1.0)[seed % 3])
        report = audit_problem(p, n_samples=500, seed=seed)
        assert report.passed, str(report)

    def test_minimum_is_global_beyond_the_box(self):
        p = random_gnbg(3, n_components=4, seed=0)
        assert audit_problem(p, n_samples=500, extend=10.0).passed

    def test_can_be_made_into_an_instance(self):
        p = random_gnbg(3, n_components=2, seed=0)
        inst = make_instance(p, 1, rotate=True, force=True)
        assert inst(inst.optimal_point) == pytest.approx(p.known_minimum)


# ---------------------------------------------------------------------------
# .mat loading, against files written in the official layout
# ---------------------------------------------------------------------------


def _write_instance(path, problem, *, dtype=float, optimum_value=None, **overrides):
    """Write ``problem`` in the layout of the official GNBG files (MATLAB d x d x o)."""
    sio = pytest.importorskip("scipy.io")
    o, d = problem.min_positions.shape
    struct = {
        "MaxEvals": np.array([[1000]], dtype=np.int32),
        "AcceptanceThreshold": np.array([[1e-8]]),
        "Dimension": np.array([[d]], dtype=np.uint8),
        "o": np.array([[o]], dtype=np.uint8),
        "MinCoordinate": np.array([[problem.lower[0]]], dtype=np.int16),
        "MaxCoordinate": np.array([[problem.upper[0]]], dtype=np.uint8),
        "Component_MinimumPosition": problem.min_positions,
        "ComponentSigma": problem.sigmas.reshape(o, 1),
        "Component_H": problem.h.astype(dtype),
        "Mu": problem.mu.astype(dtype),
        "Omega": problem.omega.astype(dtype),
        "lambda": problem.lambdas.reshape(o, 1).astype(dtype),
        "RotationMatrix": np.squeeze(problem.rotations.transpose(1, 2, 0)).astype(dtype),
        "OptimumValue": np.array(
            [[problem.known_minimum if optimum_value is None else optimum_value]]
        ),
        "OptimumPosition": problem.optimal_point.reshape(1, d),
    }
    struct.update(overrides)
    sio.savemat(path, {"GNBG": struct})


class TestLoadMat:
    def test_round_trip(self, tmp_path):
        p = random_gnbg(5, n_components=3, seed=4, bounds=(-100, 100))
        _write_instance(tmp_path / "f99.mat", p)
        q = load_gnbg_mat(tmp_path / "f99.mat")
        x = np.random.default_rng(0).uniform(-100, 100, (30, 5))
        np.testing.assert_allclose(q.evaluate_batch(x), p.evaluate_batch(x), rtol=1e-14)
        assert q.name == "gnbg_f99"
        assert q.max_evals == 1000 and q.acceptance_threshold == 1e-8
        assert q.provenance.extra["file"] == "f99.mat"
        assert q.known_minimum == p.known_minimum

    def test_single_component_rotation_loads_as_a_matrix(self, tmp_path):
        p = random_gnbg(4, n_components=1, seed=2, connection_probability=1.0)
        _write_instance(tmp_path / "one.mat", p)
        q = load_gnbg_mat(tmp_path / "one.mat", name="mine")
        np.testing.assert_allclose(q.rotations, p.rotations)
        assert q.name == "mine"

    def test_integer_fields_do_not_wrap(self, tmp_path):
        """The official files store H, mu, omega and lambda as uint8 when they are whole."""
        p = GNBG(
            [[10.0, -20.0]],
            [-5.0],
            h=[[200.0, 3.0]],
            lambdas=2.0,
            bounds=[(-100, 100)] * 2,
        )
        _write_instance(tmp_path / "ints.mat", p, dtype=np.uint8)
        q = load_gnbg_mat(tmp_path / "ints.mat")
        x = np.array([30.0, -20.0])
        # 200 * 20^2 = 80000, squared: 6.4e9, far past any small integer type.
        assert q(x) == pytest.approx(-5.0 + 80000.0**2)

    def test_inconsistent_file_rejected(self, tmp_path):
        p = random_gnbg(3, 2, seed=1)
        _write_instance(tmp_path / "bad.mat", p, optimum_value=-1.0)
        with pytest.raises(ValueError, match="OptimumValue"):
            load_gnbg_mat(tmp_path / "bad.mat")
        assert load_gnbg_mat(tmp_path / "bad.mat", check=False).known_minimum == 0.0

    def test_wrong_optimum_position_rejected(self, tmp_path):
        p = random_gnbg(3, 2, seed=1)
        _write_instance(tmp_path / "pos.mat", p, OptimumPosition=np.zeros((1, 3)))
        with pytest.raises(ValueError, match="OptimumPosition"):
            load_gnbg_mat(tmp_path / "pos.mat")

    def test_not_a_gnbg_file(self, tmp_path):
        sio = pytest.importorskip("scipy.io")
        sio.savemat(tmp_path / "other.mat", {"x": np.zeros(3)})
        with pytest.raises(ValueError, match="no GNBG struct"):
            load_gnbg_mat(tmp_path / "other.mat")
        sio.savemat(tmp_path / "partial.mat", {"GNBG": {"Dimension": 3}})
        with pytest.raises(ValueError, match="no 'o' field"):
            load_gnbg_mat(tmp_path / "partial.mat")

    def test_without_scipy(self, monkeypatch):
        from bananabench import generators

        monkeypatch.setattr(generators, "SCIPY_AVAILABLE", False)
        with pytest.raises(ImportError, match="SciPy"):
            load_gnbg_mat("f1.mat")
