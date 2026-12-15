"""Tests for bananabench.baselines: random search and the (1+1)-ES."""

import numpy as np
import pytest

from bananabench import BenchmarkRunner, sphere
from bananabench.baselines import one_plus_one_es, random_search
from bananabench.tracking import TrackedFunction


@pytest.mark.parametrize("algorithm", [random_search, one_plus_one_es])
class TestCommonBehaviour:
    def test_spends_exactly_max_evals(self, algorithm):
        f = TrackedFunction(sphere)
        algorithm(f, [(-5, 5)] * 3, max_evals=123, seed=0)
        assert f.n_evals == 123

    def test_uses_the_trackers_remaining_budget(self, algorithm):
        f = TrackedFunction(sphere, max_evals=300)
        f(np.zeros(2))  # one evaluation already spent
        algorithm(f, [(-5, 5)] * 2, seed=0)
        assert f.n_evals == 300  # never raises BudgetExhausted

    def test_default_budget_without_tracker(self, algorithm):
        calls = []

        def counted(x):
            calls.append(1)
            return float(np.sum(x**2))

        algorithm(counted, [(-1, 1)] * 2, seed=0)
        assert len(calls) == 2000

    def test_seeded_runs_reproduce(self, algorithm):
        a = algorithm(sphere, [(-5, 5)] * 2, max_evals=200, seed=4)
        b = algorithm(sphere, [(-5, 5)] * 2, max_evals=200, seed=4)
        assert np.array_equal(a[0], b[0]) and a[1] == b[1]

    def test_unseeded_runs_follow_np_random(self, algorithm):
        np.random.seed(11)
        a = algorithm(sphere, [(-5, 5)] * 2, max_evals=200)
        np.random.seed(11)
        b = algorithm(sphere, [(-5, 5)] * 2, max_evals=200)
        assert a[1] == b[1]

    def test_result_in_bounds_and_consistent(self, algorithm):
        x, f = algorithm(sphere, [(-5, 5), (0, 1)], max_evals=300, seed=1)
        assert -5 <= x[0] <= 5 and 0 <= x[1] <= 1
        assert f == sphere(x)

    def test_rejects_bad_inputs(self, algorithm):
        with pytest.raises(ValueError):
            algorithm(sphere, [(-5, 5)], max_evals=0)
        with pytest.raises(ValueError):
            algorithm(sphere, [-5, 5], max_evals=10)


class TestOnePlusOneES:
    def test_converges_on_sphere(self):
        _, f = one_plus_one_es(sphere, [(-5, 5)] * 5, max_evals=5000, seed=0)
        assert f < 1e-10

    def test_beats_random_search(self):
        _, es = one_plus_one_es(sphere, [(-5, 5)] * 5, max_evals=1000, seed=0)
        _, rs = random_search(sphere, [(-5, 5)] * 5, max_evals=1000, seed=0)
        assert es < rs

    def test_restarts_after_step_size_collapse(self):
        """With a huge restart threshold every iteration restarts, which is random search."""
        f = TrackedFunction(sphere)
        one_plus_one_es(f, [(-1, 1)] * 2, max_evals=50, seed=0, min_sigma=10.0)
        assert f.n_evals == 50

    def test_rejects_bad_sigma(self):
        with pytest.raises(ValueError):
            one_plus_one_es(sphere, [(-1, 1)], max_evals=10, sigma0=0)


class TestInRunner:
    def test_runner_scores_baselines_on_budget(self):
        runner = BenchmarkRunner(
            one_plus_one_es,
            "ES",
            n_runs=2,
            seed=0,
            verbose=False,
            show_progress=False,
            max_evals=lambda d: 500 * d,
        )
        runner.run_suite(["sphere", "rastrigin"], dimensions={"sphere": 3, "rastrigin": 3})
        assert all(r["status"] == "success" and r["n_evals"] == 1500 for r in runner.results)
        # Reproducible: a second runner with the same seed gets the same costs.
        again = BenchmarkRunner(
            one_plus_one_es,
            "ES",
            n_runs=2,
            seed=0,
            verbose=False,
            show_progress=False,
            max_evals=lambda d: 500 * d,
        )
        again.run_suite(["sphere", "rastrigin"], dimensions={"sphere": 3, "rastrigin": 3})
        assert [r["best_cost"] for r in runner.results] == [r["best_cost"] for r in again.results]
