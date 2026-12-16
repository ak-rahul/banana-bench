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

    def test_flat_landscape_keeps_step_size_bounded(self):
        """
        On a plateau every offspring ties its parent. Ties must not count as successes:
        before 0.5.0's fix the step size grew by exp(1/3) per tie, overflowed after ~2000
        evaluations, and the search only ever sampled the box corners.
        """
        points = []

        def flat(x):
            points.append(np.array(x, dtype=float))
            return 1.0

        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)  # an overflow would raise here
            one_plus_one_es(flat, [(-5, 5)] * 3, max_evals=5000, seed=0)
        tail = np.array(points[-1000:])
        at_corner = np.all(np.abs(tail) == 5.0, axis=1)
        assert at_corner.mean() < 0.05
        assert np.all(np.isfinite(tail))

    def test_ties_move_the_parent(self):
        """An equally good offspring replaces the parent, so the search drifts on plateaus."""
        seen = []

        def flat(x):
            seen.append(tuple(np.round(x, 12)))
            return 0.0

        one_plus_one_es(flat, [(-1, 1)] * 2, max_evals=200, seed=1)
        assert len(set(seen)) > 100

    def test_non_finite_values_do_not_grow_the_step(self):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            x, f = one_plus_one_es(lambda x: np.inf, [(-1, 1)] * 2, max_evals=3000, seed=0)
        assert np.all(np.isfinite(x)) and f == np.inf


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
