"""
Tests for bananabench.problems and bananabench.provenance: the Problem classes, the
cross-suite registry, and the provenance attached to every shipped problem.
"""

import numpy as np
import pytest

# maxmod is a deprecated alias that stays registered; auditing it calls it thousands of times.
from bananabench import BENCHMARK_SUITE
from bananabench.engineering import ENGINEERING_SUITE
from bananabench.g_suite import G_SUITE
from bananabench.multiobjective import MO_SUITE
from bananabench.problems import (
    KINDS,
    SUITES,
    ConstrainedProblem,
    MultiObjectiveProblem,
    Problem,
    ScalarProblem,
    get_problem,
    list_problems,
)
from bananabench.provenance import MINIMUM_STATUSES, Provenance

pytestmark = pytest.mark.filterwarnings("ignore:maxmod is deprecated:DeprecationWarning")

# CEC 2006 best-known solutions as recorded in pagmo2's cec2006 (src/problems/cec2006.cpp),
# an independent source for the G-suite: every one must lie inside the bounds G_SUITE now
# records, and reach the recorded known minimum.
_PAGMO_BEST_KNOWN = {
    "g01": [1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 1],
    "g04": [78, 33, 29.9952560256815985, 45, 36.7758129057882073],
    "g05": [679.945148297028709, 1026.06697600004691, 0.118876369094410433, -0.39623348521517826],
    "g06": [14.09500000000000064, 0.8429607892154795668],
    "g07": [
        2.17199634142692,
        2.3636830416034,
        8.77392573913157,
        5.09598443745173,
        0.990654756560493,
        1.43057392853463,
        1.32164415364306,
        9.82872576524495,
        8.2800915887356,
        8.3759266477347,
    ],
    "g08": [1.22797135260752599, 4.24537336612274885],
    "g09": [
        2.33049935147405174,
        1.95137236847114592,
        -0.477541399510615805,
        4.36572624923625874,
        -0.624486959100388983,
        1.03813099410962173,
        1.5942266780671519,
    ],
    "g10": [
        579.306685017979589,
        1359.97067807935605,
        5109.97065743133317,
        182.01769963061534,
        295.601173702746792,
        217.982300369384632,
        286.41652592786852,
        395.601173702746735,
    ],
    "g11": [-0.707036070037170616, 0.500000004333606807],
    "g12": [5.0, 5.0, 5.0],
    "g13": [
        -1.71714224003,
        1.59572124049468,
        1.8272502406271,
        -0.763659881912867,
        -0.76365986736498,
    ],
    "g15": [3.51212812611795133, 0.216987510429556135, 3.55217854929179921],
    "g16": [
        705.174537070090537,
        68.5999999999999943,
        102.899999999999991,
        282.324931593660324,
        37.5841164258054832,
    ],
    "g17": [
        201.784467214523659,
        99.9999999999999005,
        383.071034852773266,
        420,
        -10.9076584514292652,
        0.0731482312084287128,
    ],
    "g21": [
        193.724510070034967,
        5.56944131553368433e-27,
        17.3191887294084914,
        100.047897801386839,
        6.68445185362377892,
        5.99168428444264833,
        6.21451648886070451,
    ],
    "g24": [2.32952019747762, 3.17849307411774],
}


class TestProvenance:
    def test_defaults_and_dict(self):
        p = Provenance()
        assert p.minimum_status == "unknown"
        assert p.to_dict() == {
            "sources": [],
            "cross_checks": [],
            "minimum_status": "unknown",
            "notes": "",
        }

    def test_string_sources_become_tuples(self):
        p = Provenance(sources="A paper", cross_checks=["B", "C"])
        assert p.sources == ("A paper",) and p.cross_checks == ("B", "C")

    def test_rejects_unknown_status(self):
        with pytest.raises(ValueError, match="minimum_status"):
            Provenance(minimum_status="pretty-sure")

    def test_replace_keeps_the_rest(self):
        p = Provenance(sources=("A",), minimum_status="proven")
        q = p.replace(notes="caveat")
        assert q.sources == ("A",) and q.minimum_status == "proven" and q.notes == "caveat"


class TestScalarProblem:
    def make(self, **kwargs):
        defaults = dict(
            bounds=[(-5, 5)],
            dim=3,
            known_minimum=0.0,
            optimal_points=[1.0, 1.0, 1.0],
        )
        defaults.update(kwargs)
        return ScalarProblem("shifted", lambda x: float(np.sum((x - 1) ** 2)), **defaults)

    def test_basic_attributes(self):
        p = self.make()
        assert p.kind == "scalar" and p.dim == 3
        assert p.bounds.shape == (3, 2)
        assert p.lower.tolist() == [-5, -5, -5] and p.upper.tolist() == [5, 5, 5]
        assert p.optimal_point.tolist() == [1.0, 1.0, 1.0]
        assert p(np.ones(3)) == 0.0
        assert isinstance(p.evaluate([0, 0, 0]), float)

    def test_bounds_are_read_only(self):
        p = self.make()
        with pytest.raises(ValueError):
            p.bounds[0, 0] = 1.0
        with pytest.raises(ValueError):
            p.optimal_point[0] = 2.0

    def test_dimension_inferred_from_per_dimension_bounds(self):
        p = ScalarProblem("f", np.sum, [(-1, 1), (0, 2)])
        assert p.dim == 2

    def test_single_pair_needs_dim(self):
        with pytest.raises(ValueError, match="dim"):
            ScalarProblem("f", np.sum, [(-1, 1)])

    @pytest.mark.parametrize("bounds", [[(1, 1)], [(2, 1)], [(-np.inf, 1)]])
    def test_rejects_degenerate_bounds(self, bounds):
        with pytest.raises(ValueError):
            ScalarProblem("f", np.sum, bounds, dim=2)

    def test_evaluate_checks_size(self):
        p = self.make()
        with pytest.raises(ValueError, match="expects 3 variables"):
            p(np.ones(4))
        # A (1, 3) row is reshaped, not rejected.
        assert p(np.ones((1, 3))) == 0.0

    def test_optimal_points_shape_validated(self):
        with pytest.raises(ValueError, match="coordinates"):
            self.make(optimal_points=[1.0, 2.0])

    def test_rejects_non_finite_minimum(self):
        with pytest.raises(ValueError):
            self.make(known_minimum=np.inf)

    def test_contains(self):
        p = self.make()
        assert p.contains([5, 5, 5]) and not p.contains([5.1, 0, 0])
        assert p.contains([5.1, 0, 0], tol=0.2)

    def test_to_dict_is_json_ready(self):
        import json

        record = self.make().to_dict()
        json.dumps(record)
        assert record["kind"] == "scalar" and record["known_minimum"] == 0.0
        assert record["optimal_points"] == [[1.0, 1.0, 1.0]]

    def test_name_and_doc_for_wrappers(self):
        from bananabench.wrappers import NoisyFunction

        p = self.make()
        assert p.__name__ == "shifted"
        noisy = NoisyFunction(p, scale=0.0)
        assert noisy(np.ones(3)) == 0.0

    def test_not_callable_rejected(self):
        with pytest.raises(TypeError):
            ScalarProblem("f", 3, [(-1, 1)], dim=1)

    @pytest.mark.parametrize("dim", [2.7, True])
    def test_dim_must_be_an_integer(self, dim):
        # 2.7 used to be truncated to 2.
        with pytest.raises(TypeError, match="dim must be an integer"):
            ScalarProblem("a", np.sum, (0, 1), dim=dim)

    def test_base_class_is_abstract(self):
        p = Problem("f", np.sum, [(-1, 1)], dim=1)
        with pytest.raises(NotImplementedError):
            p(np.zeros(1))


class TestConstrainedProblem:
    def make(self):
        def f(x):
            return float(x[0] + x[1]), np.array([1.0 - x[0] - x[1]]), np.array([])

        return ConstrainedProblem(
            "half_plane", f, [(0, 2), (0, 2)], n_inequality=1, n_equality=0, known_minimum=1.0
        )

    def test_evaluate_returns_arrays(self):
        f, g, h = self.make().evaluate([0.5, 0.5])
        assert f == 1.0 and g.tolist() == [0.0] and h.shape == (0,)

    def test_feasibility(self):
        p = self.make()
        assert p.is_feasible([1.0, 1.0]) and not p.is_feasible([0.0, 0.0])
        assert p.violation([0.0, 0.0]) == pytest.approx(1.0)

    @pytest.mark.parametrize("value", [np.inf, -np.inf, np.nan])
    def test_known_minimum_must_be_finite(self, value):
        with pytest.raises(ValueError, match="finite"):
            ConstrainedProblem(
                "c",
                lambda x: (0.0, [], []),
                [(0, 1)],
                dim=1,
                n_inequality=0,
                n_equality=0,
                known_minimum=value,
            )

    @pytest.mark.parametrize("count", [1.5, True, -1])
    def test_constraint_counts_must_be_non_negative_integers(self, count):
        with pytest.raises((TypeError, ValueError), match="n_inequality"):
            ConstrainedProblem(
                "c", lambda x: (0.0, [], []), [(0, 1)], dim=1, n_inequality=count, n_equality=0
            )

    def test_constraint_count_checked(self):
        p = ConstrainedProblem(
            "bad", lambda x: (0.0, [1.0, 2.0], []), [(0, 1)], dim=1, n_inequality=1, n_equality=0
        )
        with pytest.raises(ValueError, match="expected 1 and 0"):
            p(np.zeros(1))


class TestMultiObjectiveProblem:
    def test_evaluate_and_front(self):
        p = get_problem("zdt1", dim=5)
        assert isinstance(p, MultiObjectiveProblem)
        assert p.evaluate(np.zeros(5)).shape == (2,)
        assert p.pareto_front(50).shape[1] == 2

    def test_objective_count_checked(self):
        p = MultiObjectiveProblem("m", lambda x: [1.0, 2.0, 3.0], [(0, 1)], dim=1, n_objectives=2)
        with pytest.raises(ValueError, match="expected 2"):
            p(np.zeros(1))

    def test_n_objectives_must_be_an_integer(self):
        with pytest.raises(TypeError, match="n_objectives must be an integer"):
            MultiObjectiveProblem("m", lambda x: x, [(0, 1)] * 2, n_objectives=2.0)

    @pytest.mark.parametrize(
        ("name", "dim", "n_objectives", "reason"),
        [
            ("wfg4", 3, 3, "at least 5 variables"),
            ("wfg2", 25, 3, "even number of distance parameters"),
            ("dtlz1", 2, 3, "at least 3 variables"),
        ],
    )
    def test_invalid_dimension_fails_at_construction(self, name, dim, n_objectives, reason):
        # It used to build, and fail only at the first evaluation.
        with pytest.raises(ValueError, match=f"not defined at dim={dim}.*{reason}"):
            get_problem(name, dim=dim, n_objectives=n_objectives)

    def test_no_front(self):
        p = MultiObjectiveProblem("m", lambda x: x, [(0, 1), (0, 1)], n_objectives=2)
        assert not p.has_front
        with pytest.raises(ValueError, match="no known Pareto front"):
            p.pareto_front()


class TestRegistry:
    def test_list_problems_covers_every_registry(self):
        names = list_problems()
        assert len(names) == len(BENCHMARK_SUITE) + len(G_SUITE) + len(ENGINEERING_SUITE) + len(
            MO_SUITE
        )
        assert len(set(names)) == len(names), "problem names must be unique across suites"

    def test_list_by_kind_and_suite(self):
        assert set(list_problems(kind="constrained")) == set(G_SUITE) | set(ENGINEERING_SUITE)
        assert list_problems(suite="engineering") == list(ENGINEERING_SUITE)
        with pytest.raises(ValueError):
            list_problems(suite="nope")
        with pytest.raises(ValueError):
            list_problems(kind="nope")

    @pytest.mark.parametrize("name", list_problems())
    def test_every_problem_builds_and_evaluates(self, name):
        p = get_problem(name)
        assert p.kind in KINDS
        assert p.provenance.minimum_status in MINIMUM_STATUSES
        assert p.provenance.sources, f"{name} has no source"
        x = (p.lower + p.upper) / 2
        if name == "lennard_jones":  # all atoms coincide at the centre
            x = np.random.default_rng(0).uniform(p.lower, p.upper)
        p(x)

    def test_unknown_name(self):
        with pytest.raises(ValueError, match="Unknown problem"):
            get_problem("not_a_function")

    def test_suite_restriction(self):
        with pytest.raises(ValueError, match="not in suite"):
            get_problem("sphere", suite="constrained")
        assert set(SUITES) == {"scalar", "constrained", "engineering", "multiobjective"}

    def test_n_objectives_only_for_multiobjective(self):
        with pytest.raises(ValueError, match="multi-objective"):
            get_problem("sphere", n_objectives=3)
        assert get_problem("dtlz2", n_objectives=5).n_objectives == 5

    def test_constrained_dimension_is_fixed(self):
        with pytest.raises(ValueError, match="fixed dimension"):
            get_problem("g01", dim=5)


class TestScalarDimensions:
    def test_default_dimension_matches_metadata(self):
        p = get_problem("michalewicz")
        assert p.dim == 10 and p.known_minimum == BENCHMARK_SUITE["michalewicz"]["known_minimum"]
        assert p.provenance.minimum_status == "certified"

    def test_replicated_minimizer_carries_over(self):
        p = get_problem("schwefel2_26", dim=3)
        assert p.optimal_point.shape == (3,)
        # -418.9828872724 n, the documented scaling.
        assert p.known_minimum == pytest.approx(-418.9828872724 * 3, rel=1e-9)
        assert p(p.optimal_point) == p.known_minimum

    def test_dimension_specific_minimizer_is_dropped(self):
        """michalewicz's 10-D minimizer doesn't apply at 5-D; scoring against the 10-D minimum
        would be wrong, so the minimum is unknown there."""
        p = get_problem("michalewicz", dim=5)
        assert p.known_minimum is None and p.optimal_points == ()
        assert p.provenance.minimum_status == "unknown"

    def test_fixed_function_at_other_dimension_is_refused(self):
        # colville is a 4-variable function: a 6-variable problem would only fail later,
        # at its first evaluation.
        with pytest.raises(ValueError, match="fixed dimension of 4"):
            get_problem("colville", dim=6)
        with pytest.raises(ValueError, match="fixed dimension of 2"):
            get_problem("branin", dim=5)

    @pytest.mark.parametrize("dim", [2.5, True, "3"])
    def test_non_integer_dimension_is_refused(self, dim):
        with pytest.raises(TypeError, match="dim must be an integer"):
            get_problem("sphere", dim=dim)

    def test_scalable_function_without_replicated_minimizer_has_no_minimum(self):
        # A scalable function whose minimizer isn't one value in every coordinate keeps no
        # minimum at another dimension.
        names = [
            name
            for name, info in BENCHMARK_SUITE.items()
            if "scalable" in info["properties"]
            and info["optimal_point"] is not None
            and np.asarray(info["optimal_point"]).size > 1
        ]
        assert names, "expected at least one such function in the registry"
        info = BENCHMARK_SUITE[names[0]]
        p = get_problem(names[0], dim=int(info["default_dim"]) + 1)
        assert p.known_minimum is None
        assert p.provenance.minimum_status == "unknown"

    def test_multiple_minima(self):
        p = get_problem("branin")
        assert len(p.optimal_points) == 3
        for point in p.optimal_points:
            assert p(point) == pytest.approx(p.known_minimum, abs=1e-9)

    def test_undefined_dimension(self):
        with pytest.raises(ValueError, match="not defined at dim=3"):
            get_problem("rosenbrock_ext1", dim=3)

    def test_per_dimension_bounds_reject_other_dimension(self):
        with pytest.raises(ValueError):
            get_problem("beale", dim=3)


class TestConstrainedRegistry:
    @pytest.mark.parametrize("name", list(G_SUITE))
    def test_bounds_match_dimension(self, name):
        p = get_problem(name)
        assert p.bounds.shape == (G_SUITE[name]["dim"], 2)
        assert np.all(p.lower < p.upper)

    @pytest.mark.parametrize("name", sorted(_PAGMO_BEST_KNOWN))
    def test_independent_best_known_points_lie_in_bounds(self, name):
        p = get_problem(name)
        x = np.asarray(_PAGMO_BEST_KNOWN[name], dtype=float)
        assert p.contains(x, tol=1e-9), f"{name}'s best-known point is outside its bounds"
        f, _, _ = p(x)
        assert f == pytest.approx(G_SUITE[name]["known_minimum"], rel=1e-6, abs=1e-6)

    @pytest.mark.parametrize("name", list(ENGINEERING_SUITE))
    def test_engineering_optimum_in_bounds_and_on_minimum(self, name):
        p = get_problem(name)
        assert p.contains(p.optimal_point)
        assert p(p.optimal_point)[0] == pytest.approx(p.known_minimum, rel=1e-5)

    def test_engineering_provenance(self):
        assert get_problem("pressure_vessel").provenance.minimum_status == "proven"
        assert "reach 0" in get_problem("gear_train").provenance.notes
        assert get_problem("welded_beam").provenance.cross_checks

    def test_gear_minimum_full_precision(self):
        x = np.array([19.0, 16.0, 43.0, 49.0])
        f, _, _ = get_problem("gear_train")(x)
        assert ENGINEERING_SUITE["gear_train"]["known_minimum"] == pytest.approx(f, rel=1e-12)
        assert BENCHMARK_SUITE["gear"]["known_minimum"] == pytest.approx(f, rel=1e-12)


class TestScalarProvenance:
    def test_default_is_mvf(self):
        p = get_problem("beale").provenance
        assert "MVF" in p.sources[0]
        assert p.minimum_status in ("documented", "proven")

    def test_certified_and_documented_overrides(self):
        assert get_problem("eggholder").provenance.minimum_status == "certified"
        assert "Gulf" in get_problem("holzman1").provenance.sources[0]
        assert get_problem("watson").provenance.minimum_status == "best-known"

    def test_proofs_mark_minimum_proven(self):
        p = get_problem("rastrigin").provenance
        assert p.minimum_status == "proven" and "Global on R^n" in p.notes
