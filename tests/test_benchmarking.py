"""
Tests for bananabench.benchmarking: BenchmarkRunner and quick_benchmark.
"""

import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from bananabench import multiobjective as mo
from bananabench.benchmarking import (
    RESULTS_FORMAT_VERSION,
    BenchmarkRunner,
    MOBenchmarkRunner,
    compare_algorithms,
    load_results,
    quick_benchmark,
)
from bananabench.instances import InstanceSpec, make_instance
from bananabench.problems import MultiObjectiveProblem, ScalarProblem, get_problem


def simple_optimizer(func, bounds, max_iter=50):
    """Random search: enough runs to be deterministic-ish, cheap enough for tests."""
    bounds_array = np.array(bounds)
    best_x = None
    best_cost = float("inf")

    for _ in range(max_iter):
        x = bounds_array[:, 0] + np.random.rand(len(bounds)) * (
            bounds_array[:, 1] - bounds_array[:, 0]
        )
        cost = func(x)
        if cost < best_cost:
            best_cost = cost
            best_x = x

    return best_x, best_cost


def zero_optimizer(func, bounds, **kwargs):
    """Deterministic optimizer that always returns the origin, for reproducibility tests."""
    return np.zeros(len(bounds)), func(np.zeros(len(bounds)))


def far_optimizer(func, bounds, **kwargs):
    """Deterministic optimizer that returns each bound's upper edge -- a worse result than
    zero_optimizer for every function in the suite, for comparison-ranking tests."""
    x = np.array([b[1] for b in bounds])
    return x, func(x)


def failing_optimizer(func, bounds, **kwargs):
    """Optimizer that never succeeds, for zero-successful-runs tests."""
    return None, None


class TestBenchmarkRunnerInit:
    def test_stores_configuration(self):
        runner = BenchmarkRunner(simple_optimizer, algorithm_name="TestAlgo", n_runs=3)
        assert runner.algorithm_name == "TestAlgo"
        assert runner.n_runs == 3

    def test_default_algorithm_name(self):
        runner = BenchmarkRunner(simple_optimizer)
        assert runner.algorithm_name == "UnnamedAlgorithm"


class TestRunSingle:
    def test_returns_result_dict(self):
        runner = BenchmarkRunner(simple_optimizer, algorithm_name="TestAlgo", verbose=False)
        result = runner.run_single("sphere", dim=2, max_iter=50)
        assert result["function"] == "sphere"
        assert result["dimension"] == 2
        assert result["success"] is True

    def test_uses_default_dim_when_not_specified(self):
        runner = BenchmarkRunner(simple_optimizer, verbose=False)
        result = runner.run_single("sphere", max_iter=50)
        assert result["dimension"] == 10  # sphere's default_dim

    def test_algorithm_exception_is_captured_not_raised(self):
        def broken_optimizer(func, bounds, **kwargs):
            raise RuntimeError("boom")

        runner = BenchmarkRunner(broken_optimizer, verbose=False)
        result = runner.run_single("sphere")
        assert result["status"] == "exception"
        assert result["success"] is False

    def test_nan_result_marked_invalid(self):
        def nan_optimizer(func, bounds, **kwargs):
            return np.zeros(len(bounds)), float("nan")

        runner = BenchmarkRunner(nan_optimizer, verbose=False)
        result = runner.run_single("sphere")
        assert result["status"] == "invalid_result"
        assert result["success"] is False


def endless_optimizer(func, bounds, **kwargs):
    """Random search with no stopping rule: only a budget can stop it."""
    rng = np.random.default_rng(0)
    low = np.array([b[0] for b in bounds])
    high = np.array([b[1] for b in bounds])
    while True:
        func(rng.uniform(low, high))


def lying_optimizer(func, bounds, **kwargs):
    """Reports a perfect score its point doesn't achieve."""
    x = np.array([b[1] for b in bounds], dtype=float)
    func(x)
    return x, 0.0


class TestEvaluationBudget:
    def test_budget_stops_an_endless_algorithm(self):
        runner = BenchmarkRunner(endless_optimizer, max_evals=250, verbose=False)
        result = runner.run_single("sphere", dim=3)
        assert result["status"] == "budget_exhausted"
        assert result["success"] is True
        assert result["n_evals"] == 250
        assert result["max_evals"] == 250

    def test_budget_exhausted_run_is_scored_on_best_so_far(self):
        runner = BenchmarkRunner(endless_optimizer, max_evals=500, verbose=False)
        result = runner.run_single("sphere", dim=2)
        assert np.isfinite(result["best_cost"])
        assert result["cost_mismatch"] is False
        assert result["error"] == pytest.approx(result["best_cost"])

    def test_budget_as_function_of_dimension(self):
        runner = BenchmarkRunner(endless_optimizer, max_evals=lambda d: 100 * d, verbose=False)
        assert runner.run_single("sphere", dim=2)["n_evals"] == 200
        assert runner.run_single("sphere", dim=5)["n_evals"] == 500

    def test_invalid_budget_raises(self):
        runner = BenchmarkRunner(zero_optimizer, max_evals=lambda d: 0, verbose=False)
        with pytest.raises(ValueError):
            runner.run_single("sphere", dim=2)

    def test_evaluations_counted_without_budget(self):
        runner = BenchmarkRunner(simple_optimizer, verbose=False)
        result = runner.run_single("sphere", dim=2, max_iter=40)
        assert result["n_evals"] == 40
        assert result["max_evals"] is None

    def test_failed_runs_still_report_evaluations(self):
        def crashes_after_some_work(func, bounds, **kwargs):
            for _ in range(5):
                func(np.zeros(len(bounds)))
            raise RuntimeError("boom")

        result = BenchmarkRunner(crashes_after_some_work, verbose=False).run_single("sphere", dim=2)
        assert result["status"] == "exception"
        assert result["n_evals"] == 5

    def test_suite_aggregates_evaluations(self):
        runner = BenchmarkRunner(
            endless_optimizer, n_runs=3, max_evals=120, verbose=False, show_progress=False
        )
        (agg,) = runner.run_suite(functions=["sphere"], dimensions={"sphere": 2})
        assert agg["n_evals_mean"] == 120
        assert agg["n_budget_exhausted"] == 3

    def test_parallel_matches_serial_under_budget(self):
        kwargs = dict(n_runs=2, seed=7, max_evals=200, verbose=False, show_progress=False)
        serial = BenchmarkRunner(endless_optimizer, n_jobs=1, **kwargs).run_suite(
            functions=["sphere"]
        )
        parallel = BenchmarkRunner(endless_optimizer, n_jobs=2, **kwargs).run_suite(
            functions=["sphere"]
        )
        assert serial[0]["error_mean"] == parallel[0]["error_mean"]
        assert serial[0]["n_evals_mean"] == parallel[0]["n_evals_mean"] == 200


class TestVerification:
    def test_lying_algorithm_is_scored_on_the_truth(self):
        result = BenchmarkRunner(lying_optimizer, verbose=False).run_single("sphere", dim=2)
        assert result["reported_cost"] == 0.0
        assert result["cost_mismatch"] is True
        # sphere's upper bound corner is far from zero; the error must reflect that.
        assert result["best_cost"] > 1.0
        assert result["error"] == pytest.approx(result["best_cost"])

    def test_honest_algorithm_has_no_mismatch(self):
        result = BenchmarkRunner(zero_optimizer, verbose=False).run_single("sphere", dim=2)
        assert result["cost_mismatch"] is False
        assert result["best_cost"] == result["reported_cost"]

    def test_verify_false_scores_the_reported_cost(self):
        runner = BenchmarkRunner(lying_optimizer, verify=False, verbose=False)
        result = runner.run_single("sphere", dim=2)
        assert result["best_cost"] == 0.0
        assert result["cost_mismatch"] is None

    def test_verification_is_not_counted_against_the_budget(self):
        runner = BenchmarkRunner(endless_optimizer, max_evals=50, verbose=False)
        assert runner.run_single("sphere", dim=2)["n_evals"] == 50

    def test_summary_warns_about_mismatches(self, capsys):
        BenchmarkRunner(lying_optimizer, verbose=True, show_progress=False).run_suite(
            functions=["sphere"]
        )
        assert "does not match f(best_x)" in capsys.readouterr().out

    def test_compare_algorithms_shows_evaluations(self):
        a = BenchmarkRunner(endless_optimizer, algorithm_name="A", max_evals=100, verbose=False)
        b = BenchmarkRunner(zero_optimizer, algorithm_name="B", verbose=False)
        for runner in (a, b):
            runner.run_suite(functions=["sphere"])
        table = compare_algorithms([a, b])
        assert "Evals Mean" in table
        assert "100" in table


class TestTraces:
    def test_trace_recorded_when_requested(self):
        runner = BenchmarkRunner(endless_optimizer, max_evals=300, record_trace=True, verbose=False)
        result = runner.run_single("sphere", dim=2)
        trace = np.array(result["trace"])
        assert trace.shape[1] == 2
        assert trace[0, 0] == 1
        assert result["first_cost"] == trace[0, 1]
        assert trace[-1, 1] == pytest.approx(result["best_cost"])

    def test_no_trace_by_default(self):
        result = BenchmarkRunner(zero_optimizer, verbose=False).run_single("sphere", dim=2)
        assert "trace" not in result

    def test_json_keeps_traces_and_csv_drops_them(self, tmp_path):
        import json

        runner = BenchmarkRunner(
            endless_optimizer, max_evals=50, record_trace=True, verbose=False, show_progress=False
        )
        runner.run_suite(functions=["sphere"])
        runner.save_results(tmp_path / "r.json", format="json")
        runner.save_results(tmp_path / "r.csv", format="csv")
        assert "trace" in json.loads((tmp_path / "r.json").read_text())[0]
        with open(tmp_path / "r.csv", newline="") as f:
            assert "trace" not in next(csv.DictReader(f))


class TestRunSuite:
    def test_runs_every_requested_function(self):
        runner = BenchmarkRunner(
            simple_optimizer, algorithm_name="TestAlgo", n_runs=2, verbose=False
        )
        results = runner.run_suite(functions=["sphere", "ackley"], max_iter=50)
        assert len(results) == 2
        assert all("function" in r for r in results)

    def test_reproducible_with_seed(self):
        """A fixed seed on the runner must produce identical results across independent runs."""
        runner1 = BenchmarkRunner(zero_optimizer, n_runs=3, seed=123, verbose=False)
        results1 = runner1.run_suite(functions=["sphere"])

        runner2 = BenchmarkRunner(zero_optimizer, n_runs=3, seed=123, verbose=False)
        results2 = runner2.run_suite(functions=["sphere"])

        assert results1[0]["error_mean"] == results2[0]["error_mean"]

    def test_progress_bars_do_not_change_results(self):
        results_with = BenchmarkRunner(
            zero_optimizer, n_runs=2, seed=1, show_progress=True, verbose=False
        ).run_suite(functions=["sphere", "ackley"])
        results_without = BenchmarkRunner(
            zero_optimizer, n_runs=2, seed=1, show_progress=False, verbose=False
        ).run_suite(functions=["sphere", "ackley"])
        assert [r["error_mean"] for r in results_with] == [r["error_mean"] for r in results_without]

    def test_verbose_table_shows_tiny_known_minimum(self, capsys):
        """gear's known minimum (~2.7e-12) used to print as 0.000000 in the verbose table."""

        def lower_edge_optimizer(func, bounds, **kwargs):
            # gear is undefined at the origin; its lower bound edge (12, 12, 12, 12) is in-domain.
            x = np.array([b[0] for b in bounds], dtype=float)
            return x, func(x)

        BenchmarkRunner(lower_edge_optimizer, verbose=True, show_progress=False).run_suite(
            functions=["gear"]
        )
        gear_rows = [
            line for line in capsys.readouterr().out.splitlines() if line.startswith("gear ")
        ]
        assert gear_rows, "gear row missing from verbose output"
        assert "e-12" in gear_rows[0]


class TestParallelExecution:
    def test_parallel_matches_serial_result_shape(self):
        runner_serial = BenchmarkRunner(zero_optimizer, n_runs=2, n_jobs=1, verbose=False)
        results_serial = runner_serial.run_suite(functions=["sphere"])

        runner_parallel = BenchmarkRunner(zero_optimizer, n_runs=2, n_jobs=2, verbose=False)
        results_parallel = runner_parallel.run_suite(functions=["sphere"])

        assert len(results_serial) == len(results_parallel) == 1
        assert results_parallel[0]["n_runs"] == 2
        assert results_parallel[0]["success_rate"] == 1.0


class TestSaveResults:
    def test_save_csv(self):
        runner = BenchmarkRunner(simple_optimizer, verbose=False)
        runner.run_suite(functions=["sphere"], max_iter=50)

        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".csv") as f:
            filepath = Path(f.name)
        try:
            runner.save_results(filepath, format="csv")
            assert filepath.exists()
        finally:
            filepath.unlink()

    def test_save_json(self):
        runner = BenchmarkRunner(simple_optimizer, verbose=False)
        runner.run_suite(functions=["sphere"], max_iter=50)

        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".json") as f:
            filepath = Path(f.name)
        try:
            runner.save_results(filepath, format="json")
            assert filepath.exists()
        finally:
            filepath.unlink()

    def test_unknown_format_raises(self):
        runner = BenchmarkRunner(simple_optimizer, verbose=False)
        runner.run_suite(functions=["sphere"], max_iter=50)
        with pytest.raises(ValueError):
            runner.save_results("out.xyz", format="xyz")

    def test_save_csv_with_mixed_success_and_failure_results(self):
        # A run mixing successes and failures produces result dicts with different
        # key sets (run_single's exception branch returns fewer keys than a
        # successful run), so fieldnames must be the union across every result --
        # csv.DictWriter raises ValueError if any row has a key outside fieldnames.
        runner = BenchmarkRunner(failing_optimizer, verbose=False, show_progress=False)
        runner.run_suite(functions=["sphere"])

        good_runner = BenchmarkRunner(zero_optimizer, verbose=False, show_progress=False)
        good_runner.run_suite(functions=["beale"])
        runner.results.extend(good_runner.results)

        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".csv") as f:
            filepath = Path(f.name)
        try:
            runner.save_results(filepath, format="csv")  # must not raise
            with open(filepath, newline="") as saved:
                rows = list(csv.DictReader(saved))
            assert len(rows) == 2
            assert {"sphere", "beale"} == {row["function"] for row in rows}
        finally:
            filepath.unlink()


class TestSummaryStats:
    def test_reports_success_counts_and_error_stats(self):
        runner = BenchmarkRunner(simple_optimizer, verbose=False)
        runner.run_suite(functions=["sphere", "ackley"], max_iter=50)
        stats = runner.get_summary_stats()
        assert "n_results" in stats
        assert "n_successful" in stats
        assert "error_mean" in stats
        assert stats["n_successful"] <= stats["n_results"]

    def test_empty_results_reports_zero_successful(self):
        runner = BenchmarkRunner(simple_optimizer, verbose=False)
        stats = runner.get_summary_stats()
        assert stats == {"n_results": 0, "n_successful": 0}


class TestCompareAlgorithms:
    def test_rejects_fewer_than_two_runners(self):
        runner = BenchmarkRunner(zero_optimizer, algorithm_name="Solo", verbose=False)
        runner.run_suite(functions=["sphere"])
        with pytest.raises(ValueError):
            compare_algorithms([runner])

    def test_ranks_lower_error_first(self):
        good = BenchmarkRunner(zero_optimizer, algorithm_name="Good", verbose=False)
        good.run_suite(functions=["sphere", "ackley"])

        bad = BenchmarkRunner(far_optimizer, algorithm_name="Bad", verbose=False)
        bad.run_suite(functions=["sphere", "ackley"])

        table = compare_algorithms([bad, good])  # deliberately passed worse-first
        # Good's row must appear before Bad's row in the rendered table.
        assert table.index("Good") < table.index("Bad")

    def test_zero_successful_runs_sorts_last_and_does_not_crash(self):
        good = BenchmarkRunner(zero_optimizer, algorithm_name="Good", verbose=False)
        good.run_suite(functions=["sphere"])

        failing = BenchmarkRunner(failing_optimizer, algorithm_name="Failing", verbose=False)
        failing.run_suite(functions=["sphere"])

        table = compare_algorithms([failing, good])
        assert table.index("Good") < table.index("Failing")
        assert "no successful runs" in table

    def test_output_mentions_every_algorithm_name(self):
        good = BenchmarkRunner(zero_optimizer, algorithm_name="AlphaAlgo", verbose=False)
        good.run_suite(functions=["sphere"])
        bad = BenchmarkRunner(far_optimizer, algorithm_name="BetaAlgo", verbose=False)
        bad.run_suite(functions=["sphere"])

        table = compare_algorithms([good, bad])
        assert "AlphaAlgo" in table
        assert "BetaAlgo" in table


def test_quick_benchmark():
    results = quick_benchmark(
        simple_optimizer, function_names=["sphere", "ackley"], n_runs=2, max_iter=50
    )
    assert len(results) == 2


def test_quick_benchmark_default_function_subset():
    results = quick_benchmark(simple_optimizer, n_runs=1, max_iter=20, show_progress=False)
    assert len(results) == 10  # documented default subset size


def random_search_mo(func, bounds, n_objectives, n_points=30, seed=0):
    """Cheap, deterministic-given-seed multi-objective 'optimizer' for tests."""
    rng = np.random.default_rng(seed)
    bounds_array = np.array(bounds)
    lo, hi = bounds_array[:, 0], bounds_array[:, 1]
    X = lo + rng.random((n_points, len(bounds))) * (hi - lo)
    F = np.array([func(x) for x in X])
    return X, F


class TestMOBenchmarkRunnerInit:
    def test_stores_configuration(self):
        runner = MOBenchmarkRunner(random_search_mo, algorithm_name="TestMOAlgo", seed=1)
        assert runner.algorithm_name == "TestMOAlgo"
        assert runner.seed == 1
        assert runner.results == []

    def test_default_algorithm_name(self):
        runner = MOBenchmarkRunner(random_search_mo)
        assert runner.algorithm_name == "UnnamedMOAlgorithm"


class TestMORunSingle:
    def test_returns_result_dict_with_igd_and_hypervolume(self):
        runner = MOBenchmarkRunner(random_search_mo, verbose=False, seed=1)
        result = runner.run_single("zdt1", dim=5, n_points=20)
        assert result["function"] == "zdt1"
        assert result["dimension"] == 5
        assert result["n_solutions"] == 20
        assert result["igd"] >= 0.0
        assert result["hypervolume"] >= 0.0

    def test_uses_default_dim_when_not_specified(self):
        runner = MOBenchmarkRunner(random_search_mo, verbose=False, seed=1)
        result = runner.run_single("zdt1", n_points=10)
        assert result["dimension"] == 30  # zdt1's default_dim

    def test_custom_reference_point(self):
        runner = MOBenchmarkRunner(random_search_mo, verbose=False, seed=1)
        result = runner.run_single("zdt1", dim=5, n_points=20, reference_point=np.array([2.0, 2.0]))
        assert result["hypervolume"] >= 0.0

    def test_algorithm_exception_returns_failure_dict_instead_of_raising(self):
        def failing_mo(func, bounds, n_objectives, **kwargs):
            raise RuntimeError("mo boom")

        runner = MOBenchmarkRunner(failing_mo, verbose=False, seed=1)
        result = runner.run_single("zdt1", dim=5)
        assert result["function"] == "zdt1"
        assert result["success"] is False
        assert result["status"] == "exception"
        assert "mo boom" in result["error_message"]

    def test_successful_result_is_marked_success(self):
        runner = MOBenchmarkRunner(random_search_mo, verbose=False, seed=1)
        result = runner.run_single("zdt1", dim=5, n_points=20)
        assert result["success"] is True
        assert result["status"] == "success"


class TestMORunSuite:
    def test_runs_every_mo_function_by_default(self):
        runner = MOBenchmarkRunner(random_search_mo, verbose=False, seed=1)
        results = runner.run_suite(n_points=10)
        assert {r["function"] for r in results} == set(mo.get_mo_function_list())

    def test_runs_selected_functions_and_stores_results(self):
        runner = MOBenchmarkRunner(random_search_mo, verbose=False, seed=1)
        results = runner.run_suite(functions=["zdt1", "zdt2"], n_points=10)
        assert len(results) == 2
        assert len(runner.results) == 2

    def test_one_failing_function_does_not_abort_the_rest_of_the_suite(self):
        # A single bad algorithm call must not take down the whole batch --
        # run_single isolates exceptions the same way BenchmarkRunner.run_single
        # does, so run_suite (which has no try/except of its own around the
        # run_single call) still returns a result for every requested function.
        def flaky_mo(func, bounds, n_objectives, **kwargs):
            if len(bounds) == 30:  # zdt1's default_dim -- fail only this one
                raise RuntimeError("mo boom")
            return random_search_mo(func, bounds, n_objectives, **kwargs)

        runner = MOBenchmarkRunner(flaky_mo, verbose=False, seed=1)
        results = runner.run_suite(functions=["zdt1", "zdt4"], n_points=10)  # zdt4 default_dim=10
        assert len(results) == 2
        by_name = {r["function"]: r for r in results}
        assert by_name["zdt1"]["success"] is False
        assert by_name["zdt4"]["success"] is True


class TestMODTLZ:
    def test_dtlz_runs_with_three_objectives_by_default(self):
        result = MOBenchmarkRunner(random_search_mo, verbose=False, seed=1).run_single(
            "dtlz2", n_points=30
        )
        assert result["success"] is True
        assert result["n_objectives"] == 3
        assert result["dimension"] == 12  # M + k - 1 with k = 10
        assert result["igd"] > 0.0
        assert result["hypervolume"] >= 0.0

    def test_n_objectives_override(self):
        runner = MOBenchmarkRunner(random_search_mo, verbose=False, seed=1, n_objectives=5)
        result = runner.run_single("dtlz1", n_points=20)
        assert result["n_objectives"] == 5
        assert result["dimension"] == 9  # 5 + 5 - 1

    def test_pareto_optimal_points_score_near_zero_igd(self):
        def optimal_dtlz2(func, bounds, n_objectives, **kwargs):
            rng = np.random.default_rng(0)
            X = rng.random((400, len(bounds)))
            X[:, n_objectives - 1 :] = 0.5
            return X, np.array([func(x) for x in X])

        result = MOBenchmarkRunner(optimal_dtlz2, verbose=False).run_single("dtlz2")
        assert result["igd"] < 0.1

    def test_zdt_rejects_more_objectives(self):
        """A runner-wide n_objectives=3 fails ZDT (bi-objective only), not the suite."""
        runner = MOBenchmarkRunner(random_search_mo, verbose=False, n_objectives=3)
        results = runner.run_suite(["zdt1", "dtlz2"], dimensions={"zdt1": 5})
        assert [r["status"] for r in results] == ["invalid_problem", "success"]
        assert results[1]["n_objectives"] == 3


class TestMOBudget:
    def test_counts_evaluations(self):
        result = MOBenchmarkRunner(random_search_mo, verbose=False, seed=1).run_single(
            "zdt1", dim=5, n_points=25
        )
        assert result["n_evals"] == 25
        assert result["max_evals"] is None

    def test_budget_exhausted_run_is_scored_on_archive(self):
        runner = MOBenchmarkRunner(random_search_mo, verbose=False, seed=1, max_evals=15)
        result = runner.run_single("zdt1", dim=5, n_points=100)
        assert result["status"] == "budget_exhausted"
        assert result["success"] is True
        assert result["n_evals"] == 15
        assert result["n_solutions"] == 15
        assert np.isfinite(result["igd"])

    def test_budget_as_function_of_dimension(self):
        runner = MOBenchmarkRunner(random_search_mo, verbose=False, max_evals=lambda d: 2 * d)
        assert runner.run_single("zdt1", dim=5, n_points=100)["n_evals"] == 10


class TestMOResultsOutput:
    def _runner(self):
        def sometimes_fails(func, bounds, n_objectives, **kwargs):
            if len(bounds) == 7:
                raise RuntimeError("boom")
            return random_search_mo(func, bounds, n_objectives, **kwargs)

        runner = MOBenchmarkRunner(sometimes_fails, "Mixed", verbose=False, seed=1, max_evals=20)
        runner.run_suite(functions=["zdt1", "dtlz2"], dimensions={"zdt1": 5, "dtlz2": 7})
        return runner

    def test_csv_takes_union_of_keys_across_mixed_results(self, tmp_path):
        runner = self._runner()
        path = tmp_path / "mo.csv"
        runner.save_results(path, format="csv")
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        assert [r["function"] for r in rows] == ["zdt1", "dtlz2"]
        assert rows[0]["status"] == "budget_exhausted"
        assert rows[1]["status"] == "exception"
        assert rows[1]["igd"] == ""  # key absent from the failed run

    def test_json_round_trips(self, tmp_path):
        runner = self._runner()
        path = tmp_path / "mo.json"
        runner.save_results(path, format="json")
        with open(path) as f:
            loaded = json.load(f)
        assert loaded[0]["n_evals"] == 20
        assert loaded[1]["error_message"] == "boom"

    def test_unknown_format_raises(self, tmp_path):
        with pytest.raises(ValueError):
            self._runner().save_results(tmp_path / "x", format="xml")

    def test_summary_stats_cover_successful_runs_only(self):
        stats = self._runner().get_summary_stats()
        assert stats["n_results"] == 2
        assert stats["n_successful"] == 1
        assert stats["success_rate"] == 0.5
        assert stats["n_evals_mean"] == 20.0
        assert stats["n_budget_exhausted"] == 1
        assert stats["igd_min"] == stats["igd_max"] == stats["igd_mean"]
        assert "hypervolume_mean" not in stats

    def test_summary_stats_with_no_results(self):
        stats = MOBenchmarkRunner(random_search_mo, verbose=False).get_summary_stats()
        assert stats == {"n_results": 0, "n_successful": 0}


class TestResultValidation:
    @staticmethod
    def _run(algorithm, func="sphere", dim=3):
        runner = BenchmarkRunner(algorithm, "probe", verbose=False, show_progress=False)
        return runner.run_single(func, dim)

    def test_wrong_length_best_x_is_invalid(self):
        # sphere accepts any length, so verification alone can't catch this.
        result = self._run(lambda f, b: (np.zeros(len(b) + 1), 0.0))
        assert result["status"] == "invalid_result"
        assert "expected 3" in result["error_message"]

    def test_malformed_cost_fails_one_run_not_the_suite(self):
        runner = BenchmarkRunner(
            lambda f, b: (np.zeros(len(b)), "not a number"),
            "bad",
            verbose=False,
            show_progress=False,
        )
        results = runner.run_suite(functions=["sphere", "ackley"], dimensions={"sphere": 2})
        assert [r["n_successful"] for r in results] == [0, 0]
        assert all(r["status"] == "invalid_result" for r in runner.results)

    def test_out_of_bounds_best_x_is_flagged(self):
        def outside(func, bounds):
            x = np.array([hi for _, hi in bounds]) + 1.0
            return x, func(x)

        result = self._run(outside)
        assert result["success"] is True
        assert result["out_of_bounds"] is True
        assert self._run(lambda f, b: (np.zeros(len(b)), 0.0))["out_of_bounds"] is False

    def test_out_of_bounds_counted_in_summaries(self, capsys):
        def outside(func, bounds):
            x = np.array([hi for _, hi in bounds]) + 1.0
            return x, func(x)

        runner = BenchmarkRunner(outside, "out", n_runs=2, verbose=False, show_progress=False)
        results = runner.run_suite(functions=["sphere"], dimensions={"sphere": 2})
        assert results[0]["n_out_of_bounds"] == 2
        assert runner.get_summary_stats()["n_out_of_bounds"] == 2
        runner.print_summary(results)
        assert "outside the search bounds" in capsys.readouterr().out

    def test_json_output_is_strict_json(self, tmp_path):
        runner = BenchmarkRunner(
            lambda f, b: (np.zeros(len(b)), float("inf")),
            "inf",
            verbose=False,
            show_progress=False,
        )
        runner.run_suite(functions=["sphere"], dimensions={"sphere": 2})
        path = tmp_path / "r.json"
        runner.save_results(path, format="json")
        text = path.read_text()
        assert "Infinity" not in text and "NaN" not in text

        def reject(constant):
            raise ValueError(constant)

        loaded = json.loads(text, parse_constant=reject)
        assert loaded[0]["reported_cost"] is None


def _mo_returning(F, X=None):
    def algorithm(func, bounds, n_objectives):
        x = np.zeros((len(np.atleast_2d(F)), len(bounds))) if X is None else X
        return x, F

    return algorithm


class TestMOResultValidation:
    def test_wrong_objective_count_is_invalid_not_raised(self):
        result = MOBenchmarkRunner(_mo_returning(np.zeros((3, 3))), verbose=False).run_single(
            "zdt1", dim=5
        )
        assert result["status"] == "invalid_result"
        assert "expected (n_points, 2)" in result["error_message"]

    def test_non_finite_objectives_are_invalid_without_verification(self):
        runner = MOBenchmarkRunner(
            _mo_returning(np.full((3, 2), np.nan)), verbose=False, verify=False
        )
        assert runner.run_single("zdt1", dim=5)["status"] == "invalid_result"

    def test_verification_scores_true_objectives(self):
        # Claims the ideal point (0, 0), which no ZDT1 solution reaches.
        lying = _mo_returning(np.zeros((4, 2)), X=np.full((4, 5), 0.5))
        result = MOBenchmarkRunner(lying, verbose=False).run_single("zdt1", dim=5)
        assert result["success"] is True
        assert result["n_mismatched"] == 4
        assert result["igd"] > 0.1
        unchecked = MOBenchmarkRunner(lying, verbose=False, verify=False).run_single("zdt1", dim=5)
        assert unchecked["n_mismatched"] is None
        assert result["hypervolume"] < unchecked["hypervolume"]

    def test_honest_algorithm_has_no_mismatches(self):
        result = MOBenchmarkRunner(random_search_mo, verbose=False, seed=1).run_single(
            "dtlz2", n_points=10
        )
        assert result["n_mismatched"] == 0

    def test_x_not_matching_f_is_invalid(self):
        bad = _mo_returning(np.zeros((4, 2)), X=np.zeros((3, 5)))
        result = MOBenchmarkRunner(bad, verbose=False).run_single("zdt1", dim=5)
        assert result["status"] == "invalid_result"
        assert "to match F" in result["error_message"]


# ---------------------------------------------------------------------------
# 0.5.0: problems, instances, provenance sidecar, load_results
# ---------------------------------------------------------------------------


def _quiet(algorithm, **kwargs):
    return BenchmarkRunner(algorithm, verbose=False, show_progress=False, **kwargs)


class TestRunnerWithProblems:
    def test_problem_object_matches_name(self):
        by_name = _quiet(zero_optimizer).run_single("rastrigin", dim=3)
        by_problem = _quiet(zero_optimizer).run_single(get_problem("rastrigin", 3))
        for key in ("function", "dimension", "best_cost", "known_minimum", "error"):
            assert by_name[key] == by_problem[key]

    def test_user_problem(self):
        p = ScalarProblem(
            "shifted_bowl",
            lambda x: float(np.sum((x - 1) ** 2)),
            [(-5, 5)],
            dim=2,
            known_minimum=0.0,
            optimal_points=[1, 1],
        )
        result = _quiet(zero_optimizer).run_single(p)
        assert result["function"] == "shifted_bowl"
        assert result["error"] == pytest.approx(2.0)
        assert result["distance_to_optimum"] == pytest.approx(np.sqrt(2))

    def test_problem_without_known_minimum(self):
        p = ScalarProblem("unknown", lambda x: float(np.sum(x)), [(-1, 1)], dim=2)
        runner = _quiet(zero_optimizer)
        result = runner.run_single(p)
        assert result["success"] and result["error"] is None and result["known_minimum"] is None
        agg = runner.run_suite([p])
        assert agg[0]["error_mean"] is None and agg[0]["best_cost"] == 0.0
        stats = runner.get_summary_stats()
        assert "error_mean" not in stats and stats["n_successful"] == 1

    def test_unknown_minimum_prints_and_compares(self, capsys):
        p = ScalarProblem("unknown", lambda x: float(np.sum(x)), [(-1, 1)], dim=2)
        runner = BenchmarkRunner(zero_optimizer, "A", show_progress=False)
        runner.run_suite([p])
        assert "N/A" in capsys.readouterr().out
        other = _quiet(zero_optimizer, algorithm_name="B")
        other.run_suite(["sphere"])
        table = compare_algorithms([runner, other])
        assert "A" in table and "B" in table
        # Ranked by error where known, so B (with an error) sorts before A (N/A).
        assert table.index("B ") < table.index("A ")
        assert "N/A" in table

    def test_dimension_mismatch_with_problem_is_one_failed_run(self):
        result = _quiet(zero_optimizer).run_single(get_problem("sphere", 3), dim=4)
        assert result["status"] == "invalid_problem" and not result["success"]
        assert "doesn't match" in result["error_message"]

    def test_verbose_output_says_why_a_problem_is_invalid(self, capsys):
        BenchmarkRunner(zero_optimizer, show_progress=False).run_suite(
            ["sphere"], dimensions={"sphere": 5.0}
        )
        assert "INVALID: dim must be an integer" in capsys.readouterr().out

    def test_bad_dimension_fails_one_function_not_the_suite(self):
        """A float dim (TypeError) and a mismatched problem dim used to raise out of
        run_suite and lose every other function's result."""
        runner = _quiet(zero_optimizer)
        rows = runner.run_suite(
            ["sphere", get_problem("ackley", 3), "rastrigin"],
            dimensions={"sphere": 5.0, "ackley": 4},
        )
        assert [r["function"] for r in rows] == ["sphere", "ackley", "rastrigin"]
        assert rows[0]["status"] == rows[1]["status"] == "all_runs_failed"
        assert rows[2]["n_successful"] == 1

    def test_failed_runs_carry_the_known_minimum(self):
        """Analysis reads known_minimum from every traced run, failed ones included."""

        def raises(func, bounds):
            func(np.zeros(len(bounds)))
            raise RuntimeError("boom")

        mine = ScalarProblem(
            "mine",
            lambda x: float(np.sum(x**2)) + 1.0,
            [(-1, 1)],
            dim=2,
            known_minimum=1.0,
            optimal_points=[0, 0],
        )
        runner = _quiet(raises, record_trace=True)
        results = [runner.run_single(p) for p in ("sphere", mine)]
        assert [r["status"] for r in results] == ["exception", "exception"]
        assert [r["known_minimum"] for r in results] == [0.0, 1.0]

    def test_wrong_type(self):
        with pytest.raises(TypeError):
            _quiet(zero_optimizer).run_single(42)

    def test_unknown_name_still_raises(self):
        with pytest.raises(ValueError, match="not found"):
            _quiet(zero_optimizer).run_single("not_a_function")

    def test_invalid_dimension_is_one_failed_run(self):
        result = _quiet(zero_optimizer).run_single("beale", dim=3)
        assert result["status"] == "invalid_problem" and not result["success"]

    def test_wrong_sized_evaluation_fails_the_run(self):
        """Problems check the input size, so an algorithm evaluating the wrong number of
        variables fails its run instead of being scored on a different function."""

        def wrong_size(func, bounds):
            return np.zeros(len(bounds) + 1), func(np.zeros(len(bounds) + 1))

        result = _quiet(wrong_size).run_single("sphere", dim=3)
        assert result["status"] == "exception" and "expects 3 variables" in result["error_message"]

    def test_distance_uses_whole_points(self):
        """Before 0.5.0 an explicit optimal point such as beale's (3, 0.5) was read as two
        one-dimensional optima, so the distance came out as min(|x - 3|, |x - 0.5|)."""
        result = _quiet(zero_optimizer).run_single("beale")
        assert result["distance_to_optimum"] == pytest.approx(np.hypot(3.0, 0.5))

    def test_dimension_specific_minimum_not_misapplied(self):
        result = _quiet(zero_optimizer).run_single("michalewicz", dim=5)
        assert result["known_minimum"] is None and result["error"] is None

    def test_run_suite_mixes_names_and_problems(self):
        runner = _quiet(zero_optimizer)
        rows = runner.run_suite(["sphere", get_problem("ackley", 3)])
        assert [r["function"] for r in rows] == ["sphere", "ackley"]
        assert rows[1]["dimension"] == 3


class TestRunnerInstances:
    def test_each_run_gets_its_instance(self):
        runner = _quiet(zero_optimizer, n_runs=3, seed=0, instances=True)
        runner.run_suite(["sphere"], dimensions={"sphere": 2})
        assert [r["instance"] for r in runner.results] == [1, 2, 3]
        assert all(r["split"] == "train" for r in runner.results)
        # The origin is no longer optimal, so the error is positive on every instance.
        assert all(r["error"] > 1.0 for r in runner.results)
        for r in runner.results:
            inst = make_instance("sphere", r["instance"], dim=2)
            assert r["error"] == pytest.approx(inst(np.zeros(2)) - inst.known_minimum)

    def test_instances_are_the_same_for_every_algorithm(self):
        a = _quiet(zero_optimizer, n_runs=2, seed=1, instances=True)
        b = _quiet(zero_optimizer, n_runs=2, seed=99, instances=True)
        a.run_suite(["rastrigin"], dimensions={"rastrigin": 3})
        b.run_suite(["rastrigin"], dimensions={"rastrigin": 3})
        assert [r["best_cost"] for r in a.results] == [r["best_cost"] for r in b.results]

    def test_spec_controls_split_rotation_and_ids(self):
        spec = InstanceSpec(rotate=True, offset=True, split="test", ids=(5, 6))
        runner = _quiet(zero_optimizer, n_runs=2, instances=spec)
        runner.run_suite(["ackley"], dimensions={"ackley": 3})
        assert [r["instance"] for r in runner.results] == [5, 6]
        assert all(r["split"] == "test" for r in runner.results)
        expected = make_instance("ackley", 5, dim=3, rotate=True, offset=True, split="test")
        assert runner.results[0]["known_minimum"] == expected.known_minimum

    def test_direct_instance_keeps_its_identity_when_invalid(self):
        inst = make_instance("rastrigin", 3, dim=4, split="test")
        result = _quiet(zero_optimizer).run_single(inst, dim=5)
        assert result["status"] == "invalid_problem"
        assert (result["function"], result["instance"], result["split"]) == (
            "rastrigin",
            3,
            "test",
        )

    def test_too_few_ids_fail_at_construction(self):
        """A short id list used to raise from run n, partway through run_suite."""
        with pytest.raises(ValueError, match="2 ids, n_runs=3"):
            _quiet(zero_optimizer, n_runs=3, instances=InstanceSpec(ids=(1, 2)))

    def test_direct_instance_keeps_its_identity(self):
        """A make_instance problem passed in directly reports its instance and split."""
        inst = make_instance("rastrigin", 3, dim=4, rotate=True, split="test")
        result = _quiet(zero_optimizer).run_single(inst)
        assert result["function"] == "rastrigin"
        assert (result["instance"], result["split"]) == (3, "test")
        assert result["error"] == pytest.approx(inst(np.zeros(4)) - inst.known_minimum)

    def test_direct_instance_and_base_stay_apart_in_analysis(self):
        from bananabench.analysis import histories_from_runners

        runner = _quiet(zero_optimizer, n_runs=1, record_trace=True)
        runner.run_suite([get_problem("sphere", 2), make_instance("sphere", 1, dim=2)])
        assert [r.get("instance") for r in runner.results] == [None, 1]
        histories, f_opt, _ = histories_from_runners([runner])
        assert len(histories[runner.algorithm_name]) == 2
        assert sorted(f_opt.values()) == [0.0, 0.0]

    def test_plain_problem_has_no_instance_fields(self):
        result = _quiet(zero_optimizer).run_single(get_problem("sphere", 2))
        assert "instance" not in result and "split" not in result

    def test_instance_cannot_be_instanced_again(self):
        runner = _quiet(zero_optimizer, n_runs=1, instances=True)
        result = runner.run_single(make_instance("sphere", 1, dim=2), instance=2)
        assert result["status"] == "invalid_problem"
        assert "already an instance" in result["error_message"]

    def test_unsafe_function_fails_its_runs_only(self):
        runner = _quiet(zero_optimizer, n_runs=2, instances=True)
        rows = runner.run_suite(["schwefel2_26", "sphere"])
        assert rows[0]["status"] == "all_runs_failed"
        assert runner.results[0]["status"] == "invalid_problem"
        assert "instance-safe" in runner.results[0]["error_message"]
        assert rows[1]["n_successful"] == 2

    def test_parallel_runs_see_the_same_instances(self):
        pytest.importorskip("joblib")
        serial = _quiet(zero_optimizer, n_runs=3, seed=0, instances=True)
        parallel = _quiet(zero_optimizer, n_runs=3, seed=0, instances=True, n_jobs=2)
        serial.run_suite(["sphere"], dimensions={"sphere": 2})
        parallel.run_suite(["sphere"], dimensions={"sphere": 2})
        assert [r["best_cost"] for r in serial.results] == [
            r["best_cost"] for r in parallel.results
        ]

    def test_run_single_instance_without_spec(self):
        result = _quiet(zero_optimizer).run_single("sphere", dim=2, instance=4)
        assert result["instance"] == 4 and result["split"] == "train"

    def test_bad_instances_argument(self):
        with pytest.raises(TypeError):
            BenchmarkRunner(zero_optimizer, instances="yes")


class TestMetadataAndLoading:
    def test_metadata_contents(self):
        runner = _quiet(zero_optimizer, n_runs=2, seed=3, max_evals=lambda d: 10 * d)
        runner.run_suite(["sphere", "eggholder"])
        meta = runner.metadata()
        assert meta["results_format_version"] == RESULTS_FORMAT_VERSION
        assert meta["runner"] == "BenchmarkRunner" and meta["seed"] == 3
        assert meta["numpy_version"] == np.__version__
        assert meta["max_evals"]["per_dimension_examples"] == {"2": 20, "10": 100}
        assert meta["problems"]["eggholder"]["provenance"]["minimum_status"] == "certified"
        assert meta["n_results"] == 4
        json.dumps(meta)

    @pytest.mark.parametrize("fmt", ["json", "csv"])
    def test_round_trip(self, fmt):
        runner = _quiet(zero_optimizer, n_runs=2, instances=True, record_trace=True)
        runner.run_suite(["sphere"], dimensions={"sphere": 2})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"results.{fmt}"
            runner.save_results(path, format=fmt)
            assert (Path(tmp) / "results.meta.json").exists()
            results, meta = load_results(path)
        assert meta["instances"]["split"] == "train"
        assert len(results) == 2
        for loaded, original in zip(results, runner.results, strict=True):
            assert loaded["best_cost"] == pytest.approx(original["best_cost"])
            assert loaded["instance"] == original["instance"]
            assert loaded["success"] is True
        if fmt == "json":
            assert results[0]["trace"] == runner.results[0]["trace"]

    def test_metadata_can_be_skipped(self):
        runner = _quiet(zero_optimizer)
        runner.run_suite(["sphere"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.json"
            runner.save_results(path, format="json", metadata=False)
            assert not (Path(tmp) / "r.meta.json").exists()
            assert load_results(path)[1] is None

    def test_load_rejects_unknown_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.txt"
            path.write_text("x")
            with pytest.raises(ValueError, match="Unknown results format"):
                load_results(path)
            bad = Path(tmp) / "r.json"
            bad.write_text("{}")
            with pytest.raises(ValueError, match="list of results"):
                load_results(bad)

    def test_mo_metadata_sidecar(self):
        runner = MOBenchmarkRunner(random_search_mo, verbose=False, seed=1)
        runner.run_suite(["zdt1"], dimensions={"zdt1": 5})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mo.json"
            runner.save_results(path, format="json")
            _, meta = load_results(path)
        assert meta["runner"] == "MOBenchmarkRunner"
        assert meta["problems"]["zdt1"]["n_objectives"] == 2


class TestMORunnerWithProblems:
    def test_problem_object(self):
        problem = get_problem("dtlz2", n_objectives=3)
        result = MOBenchmarkRunner(random_search_mo, verbose=False, seed=1).run_single(problem)
        assert result["success"] and result["n_objectives"] == 3

    def test_problem_without_front(self):
        problem = MultiObjectiveProblem(
            "two_bowls",
            lambda x: np.array([np.sum(x**2), np.sum((x - 1) ** 2)]),
            [(-1, 2), (-1, 2)],
            n_objectives=2,
        )
        runner = MOBenchmarkRunner(random_search_mo, verbose=False, seed=1)
        result = runner.run_single(problem)
        assert result["success"] and result["igd"] is None and result["hypervolume"] is None
        with_ref = runner.run_single(problem, reference_point=np.array([10.0, 10.0]))
        assert with_ref["hypervolume"] > 0
        assert "igd_mean" not in runner.get_summary_stats()

    def test_dimension_mismatch_is_one_failed_run(self):
        result = MOBenchmarkRunner(random_search_mo, verbose=False).run_single(
            get_problem("zdt1", dim=5), dim=6
        )
        assert result["status"] == "invalid_problem" and not result["success"]
        assert "doesn't match" in result["error_message"]

    def test_bad_size_fails_one_function_not_the_suite(self, capsys):
        """get_problem rejects a DTLZ size the formula doesn't allow; that used to raise
        out of run_suite before zdt1 ran."""
        runner = MOBenchmarkRunner(random_search_mo, seed=1)
        results = runner.run_suite(["dtlz1", "zdt1"], dimensions={"dtlz1": 2})
        assert [r["status"] for r in results] == ["invalid_problem", "success"]
        assert "INVALID" in capsys.readouterr().out
        assert runner.get_summary_stats()["n_successful"] == 1

    def test_wrong_type_still_raises(self):
        with pytest.raises(TypeError):
            MOBenchmarkRunner(random_search_mo, verbose=False).run_single(42)

    @pytest.mark.parametrize("bad, error", [(1, ValueError), (2.0, TypeError), (True, TypeError)])
    def test_runner_wide_n_objectives_checked_once(self, bad, error):
        """A setting no problem can take raises at construction instead of failing every
        function quietly."""
        with pytest.raises(error, match="n_objectives"):
            MOBenchmarkRunner(random_search_mo, verbose=False, n_objectives=bad)
