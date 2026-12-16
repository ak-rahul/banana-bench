"""
Tests for bananabench.analysis. Expected values are worked by hand from each
method's defining paper (Dolan & Moré 2002; Moré & Wild 2009; COCO; Demšar 2006).
"""

import numpy as np
import pytest

from bananabench import analysis
from bananabench.analysis import (
    COCO_TARGETS,
    _holm,
    data_profile,
    ert_from_runners,
    evaluations_to_target,
    expected_running_time,
    histories_from_runners,
    performance_profile,
    performance_profile_from_runners,
    runtime_ecdf,
    statistical_comparison,
)
from bananabench.benchmarking import BenchmarkRunner, load_results
from bananabench.instances import InstanceSpec


def _random_search(func, bounds, seed=0, **kwargs):
    rng = np.random.default_rng(seed)
    low = np.array([b[0] for b in bounds])
    high = np.array([b[1] for b in bounds])
    while True:
        func(rng.uniform(low, high))


def _shrinking_search(func, bounds, **kwargs):
    """Converges quickly on sphere: samples ever closer to the origin."""
    dim = len(bounds)
    rng = np.random.default_rng(1)
    scale = 1.0
    while True:
        func(rng.normal(0, scale, dim))
        scale *= 0.97


class TestPerformanceProfile:
    def test_hand_computed_profile(self):
        costs = {
            "A": {"p1": 1.0, "p2": 4.0, "p3": np.inf},
            "B": {"p1": 2.0, "p2": 2.0, "p3": 3.0},
        }
        # ratios  p1: A=1, B=2   p2: A=2, B=1   p3: A=inf, B=1
        taus, rho = performance_profile(costs)
        np.testing.assert_array_equal(taus, [1.0, 2.0])
        np.testing.assert_allclose(rho["A"], [1 / 3, 2 / 3])
        np.testing.assert_allclose(rho["B"], [2 / 3, 1.0])

    def test_missing_problem_counts_as_failure(self):
        taus, rho = performance_profile({"A": {"p1": 1.0}, "B": {"p1": 1.0, "p2": 5.0}})
        assert rho["A"][-1] == 0.5
        assert rho["B"][-1] == 1.0

    def test_zero_best_cost(self):
        _, rho = performance_profile({"A": {"p": 0.0}, "B": {"p": 5.0}})
        assert rho["A"][0] == 1.0
        assert rho["B"][-1] == 0.0

    def test_custom_taus(self):
        taus, rho = performance_profile({"A": {"p": 1.0}, "B": {"p": 3.0}}, taus=[1, 2, 4])
        np.testing.assert_array_equal(rho["B"], [0, 0, 1])

    def test_rejects_negative_costs(self):
        with pytest.raises(ValueError):
            performance_profile({"A": {"p": -1.0}})

    def test_profile_is_monotone(self):
        rng = np.random.default_rng(0)
        costs = {s: {p: float(rng.uniform(1, 100)) for p in range(30)} for s in "ABC"}
        _, rho = performance_profile(costs)
        for curve in rho.values():
            assert np.all(np.diff(curve) >= 0)
            assert curve[-1] == 1.0


class TestTraceMetrics:
    TRACE = [[1, 10.0], [3, 8.0], [5, 3.0]]

    @pytest.mark.parametrize("target,expected", [(10.0, 1.0), (8.0, 3.0), (3.0, 5.0)])
    def test_evaluations_to_target(self, target, expected):
        assert evaluations_to_target(self.TRACE, target) == expected

    def test_unreached_target_is_inf(self):
        assert evaluations_to_target(self.TRACE, 2.0) == np.inf

    def test_expected_running_time(self):
        # (10 + 30 successful) + (100 unsuccessful) over 2 successes
        assert expected_running_time([10, np.inf, 30], [10, 100, 30]) == 70.0

    def test_ert_all_successful_is_mean_runtime(self):
        assert expected_running_time([10, 20], [50, 50]) == 15.0

    def test_ert_no_success_is_inf(self):
        assert expected_running_time([np.inf, np.inf], [100, 100]) == np.inf

    def test_ert_length_mismatch(self):
        with pytest.raises(ValueError):
            expected_running_time([1, 2], [3])


class TestDataProfile:
    def test_hand_computed_profile(self):
        # One 1-D problem, so a simplex gradient is n + 1 = 2 evaluations.
        histories = {
            "A": {"p": (10.0, [[1, 10.0], [4, 1.0]])},
            "B": {"p": (10.0, [[1, 10.0], [2, 5.0]])},
        }
        # f_L = 1 (best of all solvers); target = f_L + tau (f0 - f_L) = 1 + 0.1 * 9 = 1.9
        alphas, d = data_profile(histories, dims={"p": 1}, tau=0.1)
        np.testing.assert_array_equal(alphas, [0.0, 2.0])
        np.testing.assert_array_equal(d["A"], [0.0, 1.0])
        np.testing.assert_array_equal(d["B"], [0.0, 0.0])

    def test_explicit_f_lowest(self):
        histories = {"A": {"p": (10.0, [[1, 10.0], [4, 1.0]])}}
        # With f_L = 0, the target is 0 + 0.1 * 10 = 1.0: still reached at eval 4.
        _, d = data_profile(histories, dims={"p": 1}, tau=0.1, f_lowest={"p": 0.0})
        assert d["A"][-1] == 1.0
        # With tau = 0.01 the target is 0.1: never reached.
        _, d = data_profile(histories, dims={"p": 1}, tau=0.01, f_lowest={"p": 0.0})
        assert d["A"][-1] == 0.0

    def test_rejects_bad_tau(self):
        with pytest.raises(ValueError):
            data_profile({"A": {}}, dims={}, tau=1.5)


class TestRuntimeECDF:
    def test_hand_computed_ecdf(self):
        histories = {
            "A": {"p": [[1, 5.0], [3, 0.5], [10, 0.05]]},
            "B": {"p": [[1, 0.5]]},
        }
        budgets, ecdf = runtime_ecdf(histories, f_opt={"p": 0.0}, targets=[1.0, 0.1])
        np.testing.assert_array_equal(budgets, [1.0, 3.0, 10.0])
        np.testing.assert_allclose(ecdf["A"], [0.0, 0.5, 1.0])
        np.testing.assert_allclose(ecdf["B"], [0.5, 0.5, 0.5])

    def test_dimension_scaling(self):
        histories = {"A": {"p": [[1, 5.0], [10, 0.0]]}}
        budgets, _ = runtime_ecdf(histories, f_opt={"p": 0.0}, targets=[0.5], dims={"p": 5})
        np.testing.assert_array_equal(budgets, [2.0])

    def test_accepts_data_profile_history_format(self):
        histories = {"A": {"p": (5.0, [[1, 5.0], [2, 0.0]])}}
        _, ecdf = runtime_ecdf(histories, f_opt={"p": 0.0}, targets=[1.0])
        assert ecdf["A"][-1] == 1.0

    def test_coco_targets(self):
        assert COCO_TARGETS.size == 51
        assert COCO_TARGETS[0] == pytest.approx(100.0)
        assert COCO_TARGETS[-1] == pytest.approx(1e-8)
        np.testing.assert_allclose(COCO_TARGETS[:-1] / COCO_TARGETS[1:], 10**0.2)


class TestRunnerAdapters:
    @pytest.fixture
    def runners(self):
        fast = BenchmarkRunner(
            _shrinking_search,
            "Fast",
            n_runs=2,
            seed=0,
            max_evals=400,
            record_trace=True,
            verbose=False,
            show_progress=False,
        )
        slow = BenchmarkRunner(
            _random_search,
            "Slow",
            n_runs=2,
            seed=0,
            max_evals=400,
            record_trace=True,
            verbose=False,
            show_progress=False,
        )
        for runner in (fast, slow):
            runner.run_suite(functions=["sphere"], dimensions={"sphere": 2})
        return [fast, slow]

    def test_histories_from_runners(self, runners):
        histories, f_opt, dims = histories_from_runners(runners)
        assert set(histories) == {"Fast", "Slow"}
        assert set(histories["Fast"]) == {"sphere#1", "sphere#2"}
        assert f_opt["sphere#1"] == 0.0
        assert dims["sphere#1"] == 2

    def test_untraced_runner_raises(self):
        runner = BenchmarkRunner(_random_search, "NoTrace", max_evals=10, verbose=False)
        runner.run_suite(functions=["sphere"])
        with pytest.raises(ValueError, match="record_trace"):
            histories_from_runners([runner])

    def test_ert_ranks_the_faster_algorithm_first(self, runners):
        ert = ert_from_runners(runners, target=1e-2)
        assert ert["Fast"]["sphere"] < ert["Slow"]["sphere"]

    def test_performance_profile_from_runners(self, runners):
        _, rho = performance_profile_from_runners(runners, target=1e-2)
        assert rho["Fast"][0] == 1.0

    def test_end_to_end_data_profile_and_ecdf(self, runners):
        histories, f_opt, dims = histories_from_runners(runners)
        _, d = data_profile(histories, dims)
        assert set(d) == {"Fast", "Slow"}
        _, ecdf = runtime_ecdf(histories, f_opt, dims=dims)
        assert ecdf["Fast"][-1] >= ecdf["Slow"][-1]


def _fake_runner(name, errors_by_function):
    runner = BenchmarkRunner(lambda f, b: (None, None), algorithm_name=name, verbose=False)
    runner.results = [
        {"function": fn, "success": True, "error": err, "run": 1}
        for fn, err in errors_by_function.items()
    ]
    return runner


class TestStatisticalComparison:
    FUNCTIONS = [f"f{i}" for i in range(8)]

    def _three(self):
        return [
            _fake_runner("A", {fn: 1.0 + i for i, fn in enumerate(self.FUNCTIONS)}),
            _fake_runner("B", {fn: 2.0 + i for i, fn in enumerate(self.FUNCTIONS)}),
            _fake_runner("C", {fn: 3.0 + i for i, fn in enumerate(self.FUNCTIONS)}),
        ]

    def test_holm_correction(self):
        np.testing.assert_allclose(_holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_average_ranks_and_friedman(self):
        pytest.importorskip("scipy")
        result = statistical_comparison(self._three())
        assert result["average_ranks"] == {"A": 1.0, "B": 2.0, "C": 3.0}
        # Perfect agreement across 8 functions: chi2_F = 12*8/(3*4) * (1+4+9 - 3*16/4) = 16
        assert result["friedman"]["statistic"] == pytest.approx(16.0)
        assert result["friedman"]["p_value"] < 0.001
        # CD = 2.343 * sqrt(3 * 4 / (6 * 8)) for k = 3, N = 8 (Demšar 2006, Table 5)
        assert result["critical_difference"] == pytest.approx(2.343 * np.sqrt(12 / 48))

    def test_pairwise_wilcoxon_with_holm(self):
        pytest.importorskip("scipy")
        result = statistical_comparison(self._three())
        a_vs_c = next(p for p in result["pairwise"] if {p["a"], p["b"]} == {"A", "C"})
        # Exact two-sided Wilcoxon p for 8 same-sign differences is 2/256.
        assert a_vs_c["p_value"] == pytest.approx(2 / 256)
        assert a_vs_c["significant"] is True
        assert a_vs_c["better"] == "A"
        assert "Average rank" in result["report"]

    def test_two_algorithms_skip_friedman(self):
        pytest.importorskip("scipy")
        result = statistical_comparison(self._three()[:2])
        assert result["friedman"] is None
        assert len(result["pairwise"]) == 1

    def test_identical_algorithms_not_significant(self):
        pytest.importorskip("scipy")
        errors = {fn: 1.0 for fn in self.FUNCTIONS}
        result = statistical_comparison([_fake_runner("A", errors), _fake_runner("B", errors)])
        assert result["pairwise"][0]["significant"] is False

    def test_failed_function_ranks_worst(self):
        pytest.importorskip("scipy")
        a = _fake_runner("A", {fn: 1.0 for fn in self.FUNCTIONS})
        b = _fake_runner("B", {fn: 1.0 for fn in self.FUNCTIONS})
        b.results[0]["success"] = False
        result = statistical_comparison([a, b])
        assert result["average_ranks"]["B"] > result["average_ranks"]["A"]

    def test_requires_two_runners_with_distinct_names(self):
        pytest.importorskip("scipy")
        with pytest.raises(ValueError):
            statistical_comparison(self._three()[:1])
        with pytest.raises(ValueError):
            statistical_comparison([_fake_runner("A", {"f": 1}), _fake_runner("A", {"f": 2})])

    def test_scipy_unavailable_raises(self, monkeypatch):
        monkeypatch.setattr(analysis, "SCIPY_AVAILABLE", False)
        with pytest.raises(ImportError, match="stats"):
            statistical_comparison(self._three())


def test_importing_bananabench_does_not_import_scipy():
    # scipy.stats takes ~1.5 s to import; loading it eagerly once doubled the import time
    # of the whole package (and of every CLI call). Run in a fresh interpreter, since this
    # session has already imported scipy.
    import subprocess
    import sys

    code = "import sys, bananabench; print('scipy' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def _evaluates_center(func, bounds):
    """The most center-biased algorithm possible: evaluates only the box center."""
    low, high = np.array(bounds, dtype=float).T
    x = (low + high) / 2
    return x, func(x)


def _random_search(func, bounds, n=100):
    low, high = np.array(bounds, dtype=float).T
    best_x, best_f = None, np.inf
    for _ in range(n):
        x = np.random.uniform(low, high)
        fx = func(x)
        if fx < best_f:
            best_x, best_f = x, fx
    return best_x, best_f


class TestCenterBias:
    def test_minimum_taken_at_the_run_dimension(self):
        """schwefel2_26's minimum is -418.98 d; the registry's -4189.8 is d = 10's only."""
        x_star = np.full(3, 420.968746)

        def finds_optimum(func, bounds):
            return x_star, func(x_star)

        result = analysis.center_bias_test(
            finds_optimum, functions=["schwefel2_26"], dim=3, n_runs=1, seed=0
        )
        assert result["unshifted_error"]["schwefel2_26"] < 1e-6

    def test_function_without_minimum_at_dim_is_refused_up_front(self):
        calls = []

        def records(func, bounds):
            calls.append(1)
            return np.zeros(len(bounds)), func(np.zeros(len(bounds)))

        with pytest.raises(ValueError, match="no known minimum at dim=7"):
            analysis.center_bias_test(records, functions=["sphere", "michalewicz"], dim=7)
        assert not calls

    def test_center_seeking_algorithm_is_flagged(self):
        result = analysis.center_bias_test(
            _evaluates_center, functions=["sphere", "rastrigin"], n_runs=2, seed=0
        )
        # Exact optimum unshifted (error floored at 1e-8), far off once shifted.
        assert result["unshifted_error"]["sphere"] == 1e-8
        assert result["shifted_error"]["sphere"] > 1.0
        assert result["center_biased"] is True
        assert result["geometric_mean"] > 1e6
        assert "CENTER-BIASED" in result["report"]

    def test_random_search_is_not_flagged(self):
        result = analysis.center_bias_test(
            _random_search, functions=["sphere", "ackley", "griewank"], n_runs=3, seed=0
        )
        assert result["center_biased"] is False
        assert 0.1 < result["geometric_mean"] < 10
        assert "no center bias detected" in result["report"]

    def test_shift_moves_optimum_by_minus_s(self):
        # sphere on [-100, 100]: s = 0.1 * 200 = 20, so f(x + s) is 0 at x = -20.
        def evaluates_minus_s(func, bounds):
            x = np.full(len(bounds), -20.0)
            return x, func(x)

        result = analysis.center_bias_test(evaluates_minus_s, functions=["sphere"], n_runs=1)
        assert result["shifted_error"]["sphere"] == 1e-8
        assert result["unshifted_error"]["sphere"] > 1.0

    def test_scores_evaluated_values_not_reports(self):
        def lies(func, bounds):
            func(np.zeros(len(bounds)))
            return np.zeros(len(bounds)), -1e9

        result = analysis.center_bias_test(lies, functions=["sphere"], n_runs=1)
        # sphere(0) = 0 unshifted; shifted, the same point is worth sphere(s) = 10 * 20^2.
        assert result["unshifted_error"]["sphere"] == 1e-8
        assert result["shifted_error"]["sphere"] == pytest.approx(4000.0)

    def test_algorithm_that_never_evaluates_is_inconclusive(self):
        result = analysis.center_bias_test(
            lambda f, b: (np.zeros(len(b)), 0.0), functions=["sphere"], n_runs=1
        )
        assert np.isnan(result["geometric_mean"])
        assert result["center_biased"] is False
        assert "inconclusive" in result["report"]

    def test_budget_is_enforced(self):
        calls = []

        def counting(func, bounds):
            while True:
                calls.append(1)
                func(np.zeros(len(bounds)))

        analysis.center_bias_test(counting, functions=["sphere"], n_runs=2, max_evals=7)
        assert len(calls) == 2 * 2 * 8  # 2 variants x 2 runs, the 8th call raises

    def test_paired_seeds_make_runs_reproducible(self):
        kwargs = dict(functions=["sphere"], n_runs=2, seed=3)
        a = analysis.center_bias_test(_random_search, **kwargs)
        b = analysis.center_bias_test(_random_search, **kwargs)
        assert a["ratios"] == b["ratios"]

    @pytest.mark.parametrize(
        "kwargs",
        [{"shift_fraction": 0.5}, {"shift_fraction": 0.0}, {"n_runs": 0}, {"functions": []}],
    )
    def test_invalid_arguments_raise(self, kwargs):
        with pytest.raises(ValueError):
            analysis.center_bias_test(_evaluates_center, **kwargs)

    @pytest.mark.parametrize("name", analysis.CENTER_BIAS_FUNCTIONS)
    def test_shifted_region_never_undercuts_known_minimum(self, name):
        # The shifted function is evaluated up to 10% of the range outside the box,
        # where nothing guarantees f >= known_minimum. Check it holds there.
        from bananabench.metadata import BENCHMARK_SUITE, get_bounds

        info = BENCHMARK_SUITE[name]
        low, high = np.array(get_bounds(name), dtype=float).T
        shift = 0.1 * (high - low)
        rng = np.random.default_rng(0)
        values = [info["function"](rng.uniform(low, high) + shift) for _ in range(2000)]
        values.append(info["function"](high + shift))
        assert min(values) >= info["known_minimum"] - 1e-6 * max(1.0, abs(info["known_minimum"]))


class TestResultListAdapters:
    """The adapters read saved results (``load_results``) as well as runners."""

    @pytest.fixture
    def saved(self, tmp_path):
        rows = []
        for search, name in ((_shrinking_search, "Fast"), (_random_search, "Slow")):
            runner = BenchmarkRunner(
                search,
                name,
                n_runs=2,
                seed=0,
                max_evals=400,
                record_trace=True,
                verbose=False,
                show_progress=False,
            )
            runner.run_suite(functions=["sphere"], dimensions={"sphere": 2})
            path = tmp_path / f"{name}.json"
            runner.save_results(path, format="json")
            rows.extend(load_results(path)[0])
        return rows

    def test_one_list_is_split_by_algorithm(self, saved):
        histories, f_opt, _ = histories_from_runners([saved])
        assert set(histories) == {"Fast", "Slow"}
        assert f_opt["sphere#2"] == 0.0

    def test_ert_from_saved_results(self, saved):
        ert = ert_from_runners([saved], target=1e-2)
        assert ert["Fast"]["sphere"] < ert["Slow"]["sphere"]

    def test_a_single_dict_is_rejected(self):
        with pytest.raises(TypeError, match="single result dict"):
            histories_from_runners([{"function": "sphere"}])

    def test_unknown_minimum_becomes_nan(self):
        rows = [
            {
                "algorithm": "A",
                "function": "mystery",
                "run": 1,
                "dimension": 2,
                "first_cost": 1.0,
                "known_minimum": None,
                "trace": [[1, 1.0]],
            }
        ]
        _, f_opt, _ = histories_from_runners([rows])
        assert np.isnan(f_opt["mystery#1"])


class TestFixedBudget:
    TRACE = [[1, 9.0], [4, 3.0], [10, 1.0]]

    @pytest.mark.parametrize(
        "budget,expected", [(1, 9.0), (3, 9.0), (4, 3.0), (9.5, 3.0), (10, 1.0), (1e6, 1.0)]
    )
    def test_best_so_far_at(self, budget, expected):
        assert analysis.best_so_far_at(self.TRACE, budget) == expected

    def test_before_the_first_evaluation_is_nan(self):
        assert np.isnan(analysis.best_so_far_at(self.TRACE, 0.5))
        assert np.isnan(analysis.best_so_far_at([], 10))

    def test_non_finite_values_are_skipped(self):
        assert analysis.best_so_far_at([[1, np.inf], [2, 5.0]], 2) == 5.0
        assert analysis.best_so_far_at([[1, np.inf]], 2) == np.inf

    def test_hand_computed_statistics(self):
        # Run 1 reaches 4 then 1 by evaluation 3; run 2 stops at 2 after one evaluation.
        res = analysis.fixed_budget(
            [[[1, 4.0], [3, 1.0]], [[1, 2.0]]], budgets=[1, 3], quantiles=(0.0, 0.5, 1.0)
        )
        assert res["values"].tolist() == [[4.0, 1.0], [2.0, 2.0]]
        assert res["mean"].tolist() == [3.0, 1.5]
        assert res["quantiles"][0.0].tolist() == [2.0, 1.0]
        assert res["quantiles"][0.5].tolist() == [3.0, 1.5]
        assert res["quantiles"][1.0].tolist() == [4.0, 2.0]
        assert res["n_runs"] == 2

    def test_per_run_offsets(self):
        # Two instances with different minima: errors, not raw values, compare.
        res = analysis.fixed_budget([[[1, 11.0]], [[1, 3.0]]], budgets=[1], f_opt=[10.0, 2.0])
        assert res["values"].ravel().tolist() == [1.0, 1.0]
        scalar = analysis.fixed_budget([[[1, 11.0]]], budgets=[1], f_opt=10.0)
        assert scalar["mean"].tolist() == [1.0]

    def test_budget_before_any_evaluation(self):
        res = analysis.fixed_budget([[[5, 1.0]], [[2, 3.0]]], budgets=[1, 3])
        assert np.isnan(res["mean"][0])
        assert res["mean"][1] == 3.0

    @pytest.mark.parametrize(
        "kwargs,match",
        [
            ({"traces": [], "budgets": [1]}, "at least one trace"),
            ({"traces": [[[1, 1.0]]], "budgets": []}, "budgets"),
            ({"traces": [[[1, 1.0]]], "budgets": [1], "quantiles": (1.5,)}, "quantiles"),
        ],
    )
    def test_validation(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            analysis.fixed_budget(**kwargs)

    def _runners(self, **kwargs):
        runners = []
        for search, name in ((_shrinking_search, "Fast"), (_random_search, "Slow")):
            runner = BenchmarkRunner(
                search,
                name,
                n_runs=3,
                seed=0,
                max_evals=300,
                record_trace=True,
                verbose=False,
                show_progress=False,
                **kwargs,
            )
            runner.run_suite(functions=["sphere"], dimensions={"sphere": 2})
            runners.append(runner)
        return runners

    def test_from_runners_default_budgets(self):
        table = analysis.fixed_budget_from_runners(self._runners(), "sphere")
        assert set(table) == {"Fast", "Slow"}
        budgets = table["Fast"]["budgets"]
        assert budgets[0] == 1 and budgets[-1] == 300
        assert np.all(np.diff(budgets) > 0)
        # Best-so-far never gets worse with more budget.
        assert np.all(np.diff(table["Fast"]["mean"]) <= 0)
        assert table["Fast"]["mean"][-1] < table["Slow"]["mean"][-1]

    def test_from_runners_uses_each_runs_minimum(self):
        runners = self._runners(instances=InstanceSpec(offset=True))
        table = analysis.fixed_budget_from_runners(runners, "sphere", budgets=[300])
        raw = analysis.fixed_budget_from_runners(runners, "sphere", budgets=[300], error=False)
        minima = [r["known_minimum"] for r in runners[0].results]
        assert len(set(minima)) == 3
        np.testing.assert_allclose(
            table["Fast"]["values"].ravel(), raw["Fast"]["values"].ravel() - minima
        )
        assert np.all(table["Fast"]["values"] >= 0)

    def test_from_runners_needs_traces(self):
        runner = BenchmarkRunner(_random_search, "NoTrace", max_evals=10, verbose=False)
        runner.run_suite(functions=["sphere"])
        with pytest.raises(ValueError, match="record_trace"):
            analysis.fixed_budget_from_runners([runner], "sphere")

    def test_from_runners_without_minimum_needs_error_false(self):
        rows = [
            {
                "algorithm": "A",
                "function": "mystery",
                "known_minimum": None,
                "n_evals": 2,
                "trace": [[1, 5.0], [2, 4.0]],
            }
        ]
        with pytest.raises(ValueError, match="error=False"):
            analysis.fixed_budget_from_runners([rows], "mystery")
        table = analysis.fixed_budget_from_runners([rows], "mystery", error=False)
        assert table["A"]["mean"].tolist() == [5.0, 4.0]


def _row(function, run, dim, values, algorithm="A", known_minimum=0.0):
    trace = [[i + 1, v] for i, v in enumerate(values)]
    return {
        "algorithm": algorithm,
        "function": function,
        "run": run,
        "dimension": dim,
        "known_minimum": known_minimum,
        "first_cost": values[0],
        "n_evals": len(values),
        "success": True,
        "trace": trace,
    }


class TestRunKeys:
    """Runs on one function must never silently overwrite each other in the adapters."""

    def test_one_dimension_keeps_the_plain_key(self):
        histories, _, _ = histories_from_runners([[_row("sphere", 1, 2, [3.0, 1.0])]])
        assert set(histories["A"]) == {"sphere#1"}

    def test_several_dimensions_are_kept_apart(self):
        rows = [_row("sphere", 1, 2, [3.0, 1.0]), _row("sphere", 1, 5, [9.0, 8.0])]
        histories, _, dims = histories_from_runners([rows])
        assert set(histories["A"]) == {"sphere/d2#1", "sphere/d5#1"}
        assert dims == {"sphere/d2#1": 2, "sphere/d5#1": 5}
        ert = ert_from_runners([rows], target=1.5)
        assert set(ert["A"]) == {"sphere/d2", "sphere/d5"}

    def test_repeated_runs_are_kept(self):
        # run_suite called twice on one function numbers its runs from 1 again.
        rows = [_row("sphere", 1, 2, [3.0]), _row("sphere", 1, 2, [4.0])]
        histories, _, _ = histories_from_runners([rows])
        assert set(histories["A"]) == {"sphere#1", "sphere#1~2"}

    def test_keys_match_across_algorithms(self):
        rows = [
            _row(f, r, d, [2.0, 1.0], algorithm=a)
            for a in ("A", "B")
            for f, d in (("sphere", 2), ("sphere", 4))
            for r in (1, 2)
        ]
        histories, _, _ = histories_from_runners([rows])
        assert set(histories["A"]) == set(histories["B"])
        assert len(histories["A"]) == 4


class TestFailedTracedRuns:
    """A failed run keeps its trace; analysis must still find its known minimum."""

    @staticmethod
    def _runner(problem):
        calls = {"n": 0}

        def sometimes_fails(func, bounds):
            calls["n"] += 1
            x = np.full(len(bounds), 0.5)
            cost = func(x)
            if calls["n"] == 2:
                raise RuntimeError("boom")
            return x, cost

        runner = BenchmarkRunner(
            sometimes_fails, "A", n_runs=3, record_trace=True, verbose=False, show_progress=False
        )
        runner.run_suite([problem], dimensions={"sphere": 2})
        assert [r["status"] for r in runner.results] == ["success", "exception", "success"]
        return runner

    def test_fixed_budget_on_a_registry_function(self):
        table = analysis.fixed_budget_from_runners([self._runner("sphere")], "sphere", budgets=[1])
        assert table["A"]["mean"].tolist() == [0.5]

    def test_ert_on_a_user_problem(self):
        from bananabench.problems import ScalarProblem

        mine = ScalarProblem(
            "mine", lambda x: float(np.sum(x**2)), [(-1, 1)], dim=2, known_minimum=0.0
        )
        ert = ert_from_runners([self._runner(mine)], target=1.0)
        assert ert["A"]["mine"] == pytest.approx(1.0)


class TestStatisticalComparisonDimensions:
    def test_dimensions_are_separate_data_sets(self):
        pytest.importorskip("scipy")
        rows = {
            name: [
                {**_row("rastrigin", 1, d, [e]), "algorithm": name, "error": e}
                for d, e in ((2, e2), (30, e30))
            ]
            for name, e2, e30 in (("A", 1.0, 9.0), ("B", 2.0, 8.0))
        }
        result = statistical_comparison([rows["A"], rows["B"]])
        assert result["functions"] == ["rastrigin/d2", "rastrigin/d30"]

    def test_unbuilt_dimension_is_not_a_data_set(self):
        """An invalid_problem run records the dimension asked for; it must not split the
        function or add an all-inf tie."""
        pytest.importorskip("scipy")
        runners = []
        for name, errors in (("A", (1.0, 2.0)), ("B", (2.0, 1.0))):
            ok = [
                {**_row(fn, 1, 2, [e]), "algorithm": name, "error": e}
                for fn, e in zip(("branin", "beale"), errors, strict=True)
            ]
            bad = {
                "function": "branin",
                "dimension": 5,
                "status": "invalid_problem",
                "success": False,
                "algorithm": name,
            }
            runners.append([*ok, bad])
        result = statistical_comparison(runners)
        assert result["functions"] == ["beale", "branin"]


class TestLegacyResultsWithoutKnownMinimum:
    """Results saved before 0.5.0: failed runs had no known_minimum key."""

    def test_fixed_budget_uses_the_same_lookup(self):
        ok = _row("sphere", 1, 2, [4.0, 1.0])
        failed = {**_row("sphere", 2, 2, [3.0]), "success": False, "status": "exception"}
        del failed["known_minimum"]
        table = analysis.fixed_budget_from_runners([[ok, failed]], "sphere", budgets=[1])
        assert table["A"]["mean"].tolist() == [3.5]

    def test_unbuilt_runs_are_not_called_untraced(self):
        bad = {
            "function": "michalewicz",
            "dimension": 7,
            "status": "invalid_problem",
            "success": False,
            "algorithm": "A",
        }
        with pytest.raises(ValueError, match="No run on 'michalewicz'"):
            analysis.fixed_budget_from_runners([[bad]], "michalewicz")

    def test_minimum_taken_at_the_run_dimension(self):
        rows = [
            _row("sphere", 1, 2, [1.0]),  # same minimum at every dimension
            _row("schwefel2_26", 1, 2, [1.0]),  # minimum scales with dimension
            _row("michalewicz", 1, 7, [1.0]),  # documented at 2, 5 and 10 only
            _row("not_registered", 1, 2, [1.0]),
        ]
        for r in rows:
            del r["known_minimum"]
        _, f_opt, _ = histories_from_runners([rows])
        assert f_opt["sphere#1"] == 0.0
        assert f_opt["schwefel2_26#1"] == pytest.approx(-837.9657745448674, rel=1e-9)
        assert np.isnan(f_opt["michalewicz#1"]) and np.isnan(f_opt["not_registered#1"])


class TestFixedBudgetSelection:
    def test_several_dimensions_need_dim(self):
        rows = [_row("sphere", 1, 2, [3.0, 1.0]), _row("sphere", 1, 5, [9.0, 8.0])]
        with pytest.raises(ValueError, match=r"dimensions \[2, 5\]; pass dim="):
            analysis.fixed_budget_from_runners([rows], "sphere")
        table = analysis.fixed_budget_from_runners([rows], "sphere", budgets=[2], dim=5)
        assert table["A"]["mean"].tolist() == [8.0]

    def test_missing_dimension_is_named(self):
        rows = [_row("sphere", 1, 2, [3.0])]
        with pytest.raises(ValueError, match="No run on 'sphere' at dim=7"):
            analysis.fixed_budget_from_runners([rows], "sphere", dim=7)

    def test_runs_without_trace_explain_csv(self, tmp_path):
        runner = BenchmarkRunner(
            _random_search,
            n_runs=1,
            seed=0,
            max_evals=20,
            record_trace=True,
            verbose=False,
            show_progress=False,
        )
        runner.run_suite(functions=["sphere"], dimensions={"sphere": 2})
        runner.save_results(tmp_path / "r.csv")
        rows, _ = load_results(tmp_path / "r.csv")
        with pytest.raises(ValueError, match="have no trace.*CSV files store no traces"):
            analysis.fixed_budget_from_runners([rows], "sphere")
        with pytest.raises(ValueError, match="CSV files store no traces"):
            histories_from_runners([rows])


def test_importing_bananabench_does_not_import_plotly():
    # plotly is only needed by plotly_viz's plotting functions; importing it eagerly cost
    # every `import bananabench` (and CLI call) its import time whenever it was installed.
    import subprocess
    import sys

    code = (
        "import sys, bananabench; from bananabench import plotly_viz; "
        "print('plotly' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
