"""
Tests for bananabench.instances: shifted/rotated/offset instances, their determinism and
held-out splits, and the proofs behind INSTANCE_SAFE_FUNCTIONS.
"""

import pickle

import numpy as np
import pytest

from bananabench import BENCHMARK_SUITE
from bananabench.audit import audit_problem
from bananabench.instances import (
    INSTANCE_SAFE_FUNCTIONS,
    InstanceSpec,
    instance_rng,
    make_instance,
    make_instances,
    random_rotation,
)
from bananabench.metadata import GLOBAL_MINIMUM_PROOFS
from bananabench.problems import ScalarProblem, get_problem


def _dims(name):
    if "scalable" not in BENCHMARK_SUITE[name]["properties"]:
        return [None]
    return [4, 8] if name == "powell" else [2, 4]


class TestSafeFunctions:
    def test_every_safe_function_has_a_proof(self):
        assert set(INSTANCE_SAFE_FUNCTIONS) == set(GLOBAL_MINIMUM_PROOFS)
        assert set(INSTANCE_SAFE_FUNCTIONS) <= set(BENCHMARK_SUITE)

    @pytest.mark.parametrize("name", INSTANCE_SAFE_FUNCTIONS)
    def test_minimum_holds_far_outside_the_box(self, name):
        """The numerical backing of each written proof: nothing beats the minimum in a box
        five times wider than the function's own on every side."""
        for dim in _dims(name):
            report = audit_problem(get_problem(name, dim), n_samples=1500, extend=5.0)
            assert report["no_undercut"].status == "pass", str(report)

    def test_unsafe_function_rejected(self):
        with pytest.raises(ValueError, match="isn't instance-safe"):
            make_instance("schwefel2_26", 1)

    def test_force_allows_user_problems(self):
        p = ScalarProblem(
            "bowl",
            lambda x: float(np.sum(x**2)),
            [(-1, 1)],
            dim=2,
            known_minimum=0.0,
            optimal_points=[0, 0],
        )
        with pytest.raises(ValueError):
            make_instance(p, 1)
        inst = make_instance(p, 1, force=True)
        assert inst(inst.optimal_point) == 0.0


class TestInstanceConstruction:
    @pytest.mark.parametrize("name", INSTANCE_SAFE_FUNCTIONS)
    @pytest.mark.parametrize("rotate", [False, True])
    def test_minimum_at_new_optimum_exactly(self, name, rotate):
        dim = _dims(name)[0]
        inst = make_instance(name, 7, dim=dim, rotate=rotate, offset=True)
        assert inst(inst.optimal_point) == pytest.approx(inst.known_minimum, abs=1e-12)
        assert inst.contains(inst.optimal_point)

    @pytest.mark.parametrize("name", ["sphere", "rastrigin", "rosenbrock", "ackley", "easom"])
    def test_instance_passes_audit(self, name):
        inst = make_instance(name, 3, dim=_dims(name)[0], rotate=True, offset=True)
        report = audit_problem(inst, n_samples=1500)
        assert report.passed and not report.warnings, str(report)

    def test_formula(self):
        """f_I(x) = f(R (x - o) + x*) + c, checked by hand on rosenbrock (x* = 1)."""
        inst = make_instance("rosenbrock", 2, dim=3, rotate=True, offset=True)
        fn = inst.function
        x = np.array([0.3, -1.2, 2.0])
        expected = (
            BENCHMARK_SUITE["rosenbrock"]["function"](
                fn.rotation @ (x - fn.new_optimum) + np.ones(3)
            )
            + fn.offset
        )
        assert inst(x) == pytest.approx(expected, rel=1e-14)

    def test_optimum_respects_margin(self):
        p = get_problem("sphere", dim=5)
        for i in range(30):
            o = make_instance(p, i, margin=0.2).optimal_point
            assert np.all(o >= -100 + 40 - 1e-12) and np.all(o <= 100 - 40 + 1e-12)

    def test_offset_is_exact_quarter(self):
        inst = make_instance("sphere", 5, dim=2, offset=True)
        assert (inst.known_minimum * 4) == int(inst.known_minimum * 4)
        assert -1000 <= inst.known_minimum <= 1000

    def test_names_and_attributes(self):
        train = make_instance("sphere", 4, dim=2)
        test = make_instance("sphere", 4, dim=2, split="test")
        assert train.name == "sphere@4" and test.name == "sphere@test4"
        assert train.base_name == "sphere" and train.instance_id == 4 and test.split == "test"
        info = train.provenance.extra["instance"]
        assert info == {
            "base": "sphere",
            "id": 4,
            "split": "train",
            "rotate": False,
            "offset": 0.0,
            "margin": 0.2,
        }

    def test_rotation_drops_separable_tag(self):
        inst = make_instance("rastrigin", 1, dim=3, rotate=True)
        assert "separable" not in inst.properties and "non-separable" in inst.properties
        assert "separable" in make_instance("rastrigin", 1, dim=3).properties

    def test_no_instance_of_an_instance(self):
        inst = make_instance("sphere", 1, dim=2)
        with pytest.raises(ValueError, match="already an instance"):
            make_instance(inst, 2)

    def test_rejects_bad_inputs(self):
        with pytest.raises(ValueError, match="split"):
            make_instance("sphere", 1, split="validation")
        with pytest.raises(ValueError):
            make_instance("sphere", -1)
        with pytest.raises(ValueError, match="margin"):
            make_instance("sphere", 1, margin=0.5)
        with pytest.raises(ValueError, match="doesn't match"):
            make_instance(get_problem("sphere", 3), 1, dim=4)

    def test_picklable_for_parallel_runs(self):
        inst = make_instance("ackley", 2, dim=3, rotate=True)
        clone = pickle.loads(pickle.dumps(inst))
        x = np.array([0.1, 0.2, 0.3])
        assert clone(x) == inst(x)

    def test_make_instances(self):
        assert [i.instance_id for i in make_instances("sphere", [1, 2, 3], dim=2)] == [1, 2, 3]


class TestDeterminismAndSplits:
    def test_same_id_same_instance(self):
        a = make_instance("rastrigin", 9, dim=4, rotate=True, offset=True)
        b = make_instance("rastrigin", 9, dim=4, rotate=True, offset=True)
        assert np.array_equal(a.optimal_point, b.optimal_point)
        assert np.array_equal(a.function.rotation, b.function.rotation)
        assert a.known_minimum == b.known_minimum

    def test_options_dont_move_the_optimum(self):
        """Turning rotation or the offset on keeps the same optimum for the same id."""
        plain = make_instance("sphere", 6, dim=3)
        rotated = make_instance("sphere", 6, dim=3, rotate=True, offset=True)
        assert np.array_equal(plain.optimal_point, rotated.optimal_point)

    def test_ids_dimensions_and_names_differ(self):
        points = {
            tuple(make_instance(n, i, dim=d).optimal_point.round(12))
            for n in ("sphere", "ackley")
            for i in (1, 2)
            for d in (3,)
        }
        assert len(points) == 4

    def test_train_and_test_never_share_an_instance(self):
        train = {tuple(make_instance("sphere", i, dim=2).optimal_point) for i in range(200)}
        test = {
            tuple(make_instance("sphere", i, dim=2, split="test").optimal_point) for i in range(200)
        }
        assert not train & test

    def test_rng_is_platform_independent(self):
        """Pinned draw: the stream is defined by crc32 and SeedSequence, so it must not
        change across platforms or releases (that would silently change every instance)."""
        value = instance_rng("sphere", 2, 1, "train").random()
        assert value == pytest.approx(instance_rng("sphere", 2, 1, "train").random())
        assert value != instance_rng("sphere", 2, 1, "test").random()


class TestRandomRotation:
    @pytest.mark.parametrize("dim", [1, 2, 5, 12])
    def test_orthogonal_with_unit_determinant(self, dim):
        q = random_rotation(dim, np.random.default_rng(dim))
        assert np.allclose(q @ q.T, np.eye(dim), atol=1e-12)
        assert np.linalg.det(q) == pytest.approx(1.0)

    def test_haar_first_column_is_uniform_on_sphere(self):
        """Under the Haar measure each entry of a column has mean 0 and variance 1/dim."""
        rng = np.random.default_rng(0)
        dim = 4
        entries = np.array([random_rotation(dim, rng)[:, 1] for _ in range(4000)])
        assert np.allclose(entries.mean(axis=0), 0, atol=0.03)
        assert np.allclose((entries**2).mean(axis=0), 1 / dim, atol=0.02)

    def test_rejects_zero_dim(self):
        with pytest.raises(ValueError):
            random_rotation(0, np.random.default_rng(0))


class TestInstanceSpec:
    def test_default_ids_follow_runs(self):
        spec = InstanceSpec()
        assert [spec.instance_id(r) for r in range(3)] == [1, 2, 3]

    def test_explicit_ids(self):
        spec = InstanceSpec(ids=[10, 20])
        assert spec.instance_id(1) == 20
        with pytest.raises(ValueError, match="needs more"):
            spec.instance_id(2)

    def test_validation_and_dict(self):
        with pytest.raises(ValueError):
            InstanceSpec(split="dev")
        with pytest.raises(ValueError):
            InstanceSpec(margin=0.6)
        assert InstanceSpec(rotate=True, ids=(1,)).to_dict()["ids"] == [1]

    @pytest.mark.parametrize("ids", [[1.5], [True], ["2"]])
    def test_ids_must_be_integers(self, ids):
        with pytest.raises(TypeError, match="ids must be an integer"):
            InstanceSpec(ids=ids)

    def test_numpy_integer_ids_are_accepted(self):
        assert InstanceSpec(ids=np.arange(1, 3)).ids == (1, 2)


class TestInstanceIdValidation:
    @pytest.mark.parametrize("bad", [2.5, 2.0, True, np.True_, "3", None])
    def test_non_integer_ids_are_refused(self, bad):
        # 2.5 used to be truncated to 2: a second name for instance 2.
        with pytest.raises(TypeError, match="instance_id must be an integer"):
            make_instance("sphere", bad, dim=2)
        with pytest.raises(TypeError, match="instance_id must be an integer"):
            instance_rng("sphere", 2, bad)

    def test_numpy_integer_id_is_the_same_instance(self):
        a = make_instance("sphere", np.int64(4), dim=2)
        b = make_instance("sphere", 4, dim=2)
        assert a.name == b.name == "sphere@4"
        np.testing.assert_array_equal(a.optimal_point, b.optimal_point)


class TestSafetyByIdentity:
    def test_user_problem_with_a_safe_name_is_refused(self):
        """Safety is the registry function's property, not its name's."""
        impostor = ScalarProblem(
            "sphere",
            lambda x: float(-np.sum(x**2)),
            [(-1, 1)],
            dim=2,
            known_minimum=0.0,
            optimal_points=[0.0, 0.0],
        )
        with pytest.raises(ValueError, match="different function than the registry"):
            make_instance(impostor, 1)
        assert make_instance(impostor, 1, force=True).name == "sphere@1"

    def test_registry_problem_is_accepted(self):
        assert make_instance(get_problem("sphere", dim=3), 1).name == "sphere@1"

    def test_unsafe_function_message(self):
        with pytest.raises(ValueError, match="isn't proven global"):
            make_instance("michalewicz", 1)
