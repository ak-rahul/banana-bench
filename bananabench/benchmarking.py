"""
Benchmarking utilities for optimization algorithms.

This module provides tools for systematically testing optimization algorithms
across multiple benchmark functions, tracking performance metrics, and
generating comprehensive reports.

License: MIT
"""

import csv
import json
import time
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

try:
    from tqdm import tqdm

    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

from .instances import InstanceSpec, make_instance
from .metadata import get_all_functions, get_function_info
from .multiobjective import (
    get_mo_function_list,
    get_mo_n_objectives,
    hypervolume,
    igd,
    non_dominated_front,
)
from .problems import MultiObjectiveProblem, ScalarProblem, _as_int, get_problem
from .tracking import BudgetExhausted, TrackedFunction
from .utils import _format_value, calculate_distance_to_optimum

# A budget is either a fixed evaluation count or a function of the problem dimension,
# e.g. ``lambda dim: 10_000 * dim`` (budgets proportional to dimension are the usual
# convention in COCO and in Moré & Wild's data profiles).
Budget = int | Callable[[int], int]

# Tolerances for BenchmarkRunner's verification of a reported best_cost against a
# fresh evaluation of f(best_x). Deliberately tight: the algorithm sees the exact same
# deterministic function, so a correct report matches to rounding error.
_VERIFY_RTOL = 1e-9
_VERIFY_ATOL = 1e-12


def _write_results(results: list[dict[str, Any]], filepath: Path, format: str) -> None:
    """Write runner results as CSV or JSON (shared by both runners' ``save_results``)."""
    if format == "csv":
        with open(filepath, "w", newline="") as f:
            if results:
                # A run mixing successes and failures produces heterogeneous result
                # dicts (run_single's exception/invalid_problem/invalid_result branches
                # return fewer keys than a successful run's), so fieldnames must be
                # the union across every result, not just the first one's keys --
                # DictWriter raises ValueError on any row with a key outside
                # fieldnames, and a fieldnames list based on a single result can't
                # anticipate keys introduced only by a different result's status.
                # Traces (record_trace=True) and their best points are arrays and
                # don't fit a CSV cell; they're kept in the JSON output only.
                fieldnames: list[str] = []
                seen = {"trace", "trace_best_x"}
                for result in results:
                    for key in result:
                        if key not in seen:
                            seen.add(key)
                            fieldnames.append(key)
                writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(results)
    elif format == "json":
        # allow_nan=False: Python's json would otherwise write NaN/Infinity, which
        # aren't JSON, and strict parsers (JavaScript, jq, most other languages)
        # reject the whole file. Non-finite values are written as null instead.
        with open(filepath, "w") as f:
            json.dump(_json_safe(results), f, indent=2, allow_nan=False)
    else:
        raise ValueError(f"Unknown format: {format}. Use 'csv' or 'json'")


def _json_safe(value: Any) -> Any:
    """Recursively convert NumPy scalars/arrays to Python types and NaN/inf to None."""
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def _resolve_budget(max_evals: Budget | None, dim: int) -> int | None:
    """Turn a ``max_evals`` setting into a concrete evaluation count for ``dim``."""
    if max_evals is None:
        return None
    budget = int(max_evals(dim) if callable(max_evals) else max_evals)
    if budget < 1:
        raise ValueError(
            f"max_evals must resolve to a positive integer, got {budget} for dim={dim}."
        )
    return budget


#: Version of the result-file layout written by ``save_results`` and read by
#: ``load_results``. Bumped on any incompatible change to result fields.
RESULTS_FORMAT_VERSION = "1"


def _format_optional(value: float | None, width: int, precision: int) -> str:
    return f"{'N/A':>{width}}" if value is None else _format_value(value, width, precision)


def _resolve_instances(instances: bool | InstanceSpec | None) -> InstanceSpec | None:
    if instances is None or instances is False:
        return None
    if instances is True:
        return InstanceSpec()
    if isinstance(instances, InstanceSpec):
        return instances
    raise TypeError("instances must be None, a bool or an InstanceSpec.")


def _budget_description(max_evals: Budget | None) -> Any:
    """A JSON-ready description of a budget: the count, or the callable's name and examples."""
    if max_evals is None or isinstance(max_evals, int):
        return max_evals
    name = getattr(max_evals, "__qualname__", None) or repr(max_evals)
    examples = {str(d): _resolve_budget(max_evals, d) for d in (2, 10)}
    return {"callable": name, "per_dimension_examples": examples}


def _environment_metadata() -> dict[str, Any]:
    """Software, platform and time: the part of a result's provenance every runner shares."""
    import platform
    from datetime import timezone
    from importlib.metadata import PackageNotFoundError, version

    try:
        package_version = version("banana-bench")
    except PackageNotFoundError:  # pragma: no cover - only from an uninstalled source tree
        package_version = "unknown"
    return {
        "results_format_version": RESULTS_FORMAT_VERSION,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "banana_bench_version": package_version,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
    }


def _metadata_path(filepath: Path) -> Path:
    return filepath.with_name(filepath.stem + ".meta.json")


def _write_metadata(metadata: dict[str, Any], filepath: Path) -> Path:
    path = _metadata_path(filepath)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(metadata), f, indent=2, allow_nan=False)
    return path


def _parse_csv_value(value: str | None) -> Any:
    if value is None or value == "":
        return None
    if value in ("True", "False"):
        return value == "True"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def load_results(filepath: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """
    Read results written by ``BenchmarkRunner.save_results`` or
    ``MOBenchmarkRunner.save_results``.

    Parameters
    ----------
    filepath : str or Path
        A ``.json`` or ``.csv`` results file.

    Returns
    -------
    results : list of dict
        One dict per run. CSV cells are converted back to ``int``, ``float``,
        ``bool`` or ``None`` (empty cells). In JSON, ``null`` stands for a missing
        or non-finite value. CSV files have no ``trace``; save JSON for analysis.
    metadata : dict or None
        The ``<name>.meta.json`` sidecar, if there is one.

    Notes
    -----
    The results can go straight into :mod:`bananabench.analysis`: its
    ``*_from_runners`` functions accept lists of result dicts as well as runners,
    so an analysis can be rerun from saved files without the algorithm.

    Examples
    --------
    >>> runner.save_results("run.json", format="json")  # doctest: +SKIP
    >>> results, meta = load_results("run.json")  # doctest: +SKIP
    >>> meta["results_format_version"]  # doctest: +SKIP
    '1'
    """
    filepath = Path(filepath)
    suffix = filepath.suffix.lower()
    if suffix == ".json":
        with open(filepath, encoding="utf-8") as f:
            results = json.load(f)
        if not isinstance(results, list):
            raise ValueError(f"{filepath} doesn't hold a list of results.")
    elif suffix == ".csv":
        with open(filepath, newline="", encoding="utf-8") as f:
            results = [
                {k: _parse_csv_value(v) for k, v in row.items()} for row in csv.DictReader(f)
            ]
    else:
        raise ValueError(f"Unknown results format {suffix!r}; expected .json or .csv.")
    meta_path = _metadata_path(filepath)
    metadata = None
    if meta_path.exists():
        with open(meta_path, encoding="utf-8") as f:
            metadata = json.load(f)
    return results, metadata


class BenchmarkRunner:
    """
    Systematic benchmarking tool for optimization algorithms.

    This class provides a standardized interface for testing optimization
    algorithms across multiple benchmark functions with automatic result
    collection, statistical analysis, and report generation.

    Parameters
    ----------
    algorithm : callable
        Optimization algorithm with signature
        ``algorithm(func, bounds, **kwargs) -> (best_x, best_cost)``. ``func`` is a
        ``tracking.TrackedFunction`` around the benchmark problem.
    algorithm_name : str, optional
        Name of the algorithm for reporting
    n_runs : int, default=1
        Number of independent runs per function
    seed : int, optional
        Random seed for reproducibility
    verbose : bool, default=True
        Whether to print progress information
    show_progress : bool, default=True
        Whether to show progress bars (requires tqdm)
    n_jobs : int, default=1
        Number of parallel workers for multiple runs (requires joblib)
    max_evals : int or callable, optional
        Evaluation budget per run: a fixed count, or a function of the problem
        dimension such as ``lambda dim: 10_000 * dim``. The algorithm receives a
        :class:`~bananabench.tracking.TrackedFunction` that raises
        :class:`~bananabench.tracking.BudgetExhausted` instead of exceeding the
        budget. The runner catches it and scores the best point evaluated so far,
        so algorithms don't need to handle the budget themselves. ``None``
        (default) means unlimited.
    record_trace : bool, default=False
        Store each run's best-so-far trace (``trace``, ``first_cost``, and
        ``trace_best_x``, the best point evaluated) for :mod:`bananabench.analysis`
        (data profiles, runtime ECDFs, ERT, fixed-budget) and
        :func:`bananabench.export.to_iohprofiler`.
    verify : bool, default=True
        Re-evaluate the benchmark function at the reported ``best_x`` (not
        counted against the budget) and score that value instead of the reported
        ``best_cost``. A run whose report disagrees gets ``cost_mismatch=True``.
        Pass ``False`` to score reported costs as-is.
    instances : bool or InstanceSpec, optional
        Run each repetition on a different instance of the function: a shifted
        (optionally rotated and offset) copy with a relocated optimum, so an
        algorithm can't profit from the optimum sitting at the centre of the box.
        ``True`` uses :class:`~bananabench.instances.InstanceSpec` defaults; run
        ``r`` uses instance ``r``, the COCO convention. Every algorithm sees the
        same instances. Only instance-safe functions can be transformed (see
        :data:`~bananabench.instances.INSTANCE_SAFE_FUNCTIONS`); other functions'
        runs fail with ``status="invalid_problem"``. Results carry ``instance``
        and ``split``.

    Attributes
    ----------
    results : list
        List of result dictionaries, one per run. Every run records
        ``n_evals`` (evaluations the algorithm actually performed) and
        ``max_evals``.

    Examples
    --------
    >>> def my_optimizer(func, bounds, max_iter=1000):
    ...     # Your optimization code
    ...     return best_x, best_cost
    >>>
    >>> runner = BenchmarkRunner(my_optimizer, algorithm_name='MyAlgo', n_runs=10)
    >>> results = runner.run_suite(functions=['sphere', 'ackley'])
    >>> runner.save_results('results.csv')
    """

    def __init__(
        self,
        algorithm: Callable,
        algorithm_name: str | None = None,
        n_runs: int = 1,
        seed: int | None = None,
        verbose: bool = True,
        show_progress: bool = True,
        n_jobs: int = 1,
        max_evals: Budget | None = None,
        record_trace: bool = False,
        verify: bool = True,
        instances: bool | InstanceSpec | None = None,
    ):
        self.algorithm = algorithm
        self.algorithm_name = algorithm_name or "UnnamedAlgorithm"
        self.n_runs = n_runs
        self.seed = seed
        self.verbose = verbose
        self.show_progress = show_progress and TQDM_AVAILABLE  # Only if tqdm available
        self.n_jobs = n_jobs
        self.max_evals = max_evals
        self.record_trace = record_trace
        self.verify = verify
        self.instances = _resolve_instances(instances)
        if (
            self.instances is not None
            and self.instances.ids is not None
            and len(self.instances.ids) < n_runs
        ):
            # Checked here, not at run n: a short id list is a setup error that would
            # otherwise stop run_suite partway through.
            raise ValueError(
                f"InstanceSpec.ids has {len(self.instances.ids)} ids, n_runs={n_runs} needs "
                f"{n_runs}."
            )
        self.results: list[dict[str, Any]] = []
        self._problems: dict[str, dict[str, Any]] = {}

        self.rng = np.random.default_rng(seed)
        if seed is not None:
            # Also seed global numpy RNG for algorithms that use np.random directly.
            # Prefer passing seed explicitly to your algorithm when possible.
            np.random.seed(seed)

    def _resolve(
        self, function: str | ScalarProblem, dim: int | None
    ) -> tuple[str, ScalarProblem | None, str | None]:
        """``(label, problem, error)``: a name or problem made ready to run."""
        if isinstance(function, str):
            get_function_info(function)  # unknown names raise, as before 0.5.0
            try:
                problem = get_problem(function, dim, suite="scalar")
            except (TypeError, ValueError) as e:
                # A bad dimension fails this function only, not the whole suite.
                return function, None, str(e)
            assert isinstance(problem, ScalarProblem)
            return function, problem, None
        if isinstance(function, ScalarProblem):
            label = getattr(function, "base_name", function.name)
            if dim is not None and dim != function.dim:
                return (
                    label,
                    None,
                    f"dim={dim} doesn't match problem {function.name!r} (dim={function.dim}).",
                )
            return label, function, None
        raise TypeError(
            f"Expected a function name or a ScalarProblem, got {type(function).__name__}."
        )

    def run_single(
        self,
        function_name: str | ScalarProblem,
        dim: int | None = None,
        run_seed: int | None = None,
        instance: int | None = None,
        **algorithm_kwargs,
    ) -> dict[str, Any]:
        """
        Run algorithm on a single function.

        Parameters
        ----------
        function_name : str or ScalarProblem
            Name of the benchmark function, or any scalar problem (your own, a
            generated one, an instance). An instance from
            :func:`~bananabench.instances.make_instance` is reported under its base
            function's name with its own ``instance`` and ``split``.
        dim : int, optional
            Dimension to use (if None, uses default from metadata). Must match a
            problem's own dimension when a problem is given.
        run_seed : int, optional
            Seed for ``np.random`` before the run.
        instance : int, optional
            Run on this instance of the function, built with the runner's
            :class:`~bananabench.instances.InstanceSpec` (or its defaults).
        **algorithm_kwargs
            Additional arguments passed to the algorithm

        Returns
        -------
        dict
            Result dictionary with metrics
        """
        label, problem, problem_error = self._resolve(function_name, dim)
        base: dict[str, Any] = {"function": label}
        if instance is not None:
            spec = self.instances or InstanceSpec()
            if problem is not None:
                try:
                    problem = make_instance(
                        problem,
                        instance,
                        rotate=spec.rotate,
                        offset=spec.offset,
                        split=spec.split,
                        margin=spec.margin,
                    )
                except (TypeError, ValueError) as e:
                    problem, problem_error = None, str(e)
        if problem is None:
            failed = {
                **base,
                "dimension": dim,
                "algorithm": self.algorithm_name,
                "status": "invalid_problem",
                "error_message": problem_error,
                "success": False,
            }
            if instance is not None:
                failed.update(instance=int(instance), split=spec.split)
            elif getattr(function_name, "instance_id", None) is not None:
                failed.update(
                    instance=int(function_name.instance_id),  # type: ignore[union-attr]
                    split=str(getattr(function_name, "split", "train")),
                )
            return failed
        dim = problem.dim
        known_min = problem.known_minimum
        # Every result, failed runs included, carries the problem's own minimum, so
        # analysis never has to look it up in the registry (wrong for instances and
        # other dimensions, missing for user problems).
        base.update(
            dimension=dim,
            algorithm=self.algorithm_name,
            known_minimum=None if known_min is None else float(known_min),
        )
        if instance is not None:
            base.update(instance=int(instance), split=spec.split)
        elif getattr(problem, "instance_id", None) is not None:
            # An instance passed in directly (make_instance) keeps its identity, so its
            # runs never merge with runs on the base function in analysis or export.
            base.update(
                instance=int(problem.instance_id),  # type: ignore[attr-defined]
                split=str(getattr(problem, "split", "train")),
            )
        bounds = problem.bounds_list()

        budget = _resolve_budget(self.max_evals, dim)
        tracked = TrackedFunction(problem, max_evals=budget, record_trace=self.record_trace)

        def accounting() -> dict[str, Any]:
            extra: dict[str, Any] = {"n_evals": tracked.n_evals, "max_evals": budget}
            if self.record_trace:
                extra["first_cost"] = tracked.first_f
                extra["trace"] = tracked.trace.tolist()
                extra["trace_best_x"] = None if tracked.best_x is None else tracked.best_x.tolist()
            return extra

        def failure(status: str, elapsed: float, **fields: Any) -> dict[str, Any]:
            return {
                **base,
                "status": status,
                **fields,
                "time": float(elapsed),
                "success": False,
                **accounting(),
            }

        # Run algorithm
        if run_seed is not None:
            np.random.seed(run_seed)
        start_time = time.time()
        budget_exhausted = False
        try:
            try:
                best_x, best_cost = self.algorithm(tracked, bounds, **algorithm_kwargs)
            except BudgetExhausted:
                # Not a failure: the run is scored on the best point it evaluated.
                budget_exhausted = True
                best_x = tracked.best_x
                best_cost = tracked.best_f if tracked.best_x is not None else None
        except Exception as e:
            return failure("exception", time.time() - start_time, error_message=str(e))
        elapsed = time.time() - start_time

        # Validate the reported result. Conversions stay inside try: a malformed
        # report (a string, a ragged list, an array cost) must fail this run only,
        # not raise out of run_suite and lose every other function's result.
        if best_x is None or best_cost is None:
            return failure("failed", elapsed)
        try:
            reported_cost = float(best_cost)
            best_x = np.asarray(best_x, dtype=float)
        except (TypeError, ValueError) as e:
            return failure("invalid_result", elapsed, error_message=f"malformed result: {e}")
        if best_x.size != dim:
            return failure(
                "invalid_result",
                elapsed,
                reported_cost=reported_cost,
                error_message=f"best_x has {best_x.size} entries, expected {dim}",
            )
        best_x = best_x.reshape(dim)
        if not np.isfinite(reported_cost) or not np.all(np.isfinite(best_x)):
            return failure("invalid_result", elapsed, reported_cost=reported_cost)
        out_of_bounds = bool(np.any(best_x < problem.lower) or np.any(best_x > problem.upper))

        # Verify the report against a fresh evaluation of the raw problem
        # (not counted against the budget).
        cost_mismatch: bool | None = None
        scored_cost = reported_cost
        if self.verify:
            try:
                verified_cost = float(problem.evaluate(best_x))
            except Exception as e:
                return failure(
                    "exception",
                    elapsed,
                    error_message=f"evaluating the reported best_x failed: {e}",
                )
            if not np.isfinite(verified_cost):
                return failure(
                    "invalid_result", elapsed, reported_cost=reported_cost, cost_mismatch=True
                )
            cost_mismatch = not bool(
                np.isclose(reported_cost, verified_cost, rtol=_VERIFY_RTOL, atol=_VERIFY_ATOL)
            )
            scored_cost = verified_cost

        # Distance to the nearest documented minimizer. Each point is passed as an
        # array: a bare list of coordinates would be read as a list of 1-D optima.
        distance = (
            calculate_distance_to_optimum(best_x, list(problem.optimal_points))
            if problem.optimal_points
            else None
        )
        result = {
            **base,
            "best_cost": float(scored_cost),
            "reported_cost": reported_cost,
            "cost_mismatch": cost_mismatch,
            "out_of_bounds": out_of_bounds,
            "error": None if known_min is None else float(abs(scored_cost - known_min)),
            "distance_to_optimum": float(distance) if distance is not None else None,
            "time": float(elapsed),
            "status": "budget_exhausted" if budget_exhausted else "success",
            "success": True,
            **accounting(),
        }
        return result

    def run_suite(
        self,
        functions: Sequence[str | ScalarProblem] | None = None,
        dimensions: dict[str, int] | None = None,
        **algorithm_kwargs,
    ) -> list[dict[str, Any]]:
        """
        Run algorithm across multiple functions.

        Parameters
        ----------
        functions : list of str or ScalarProblem, optional
            Function names and/or problems to test (if None, uses all functions)
        dimensions : dict, optional
            Custom dimensions per function name {function_name: dim}
        **algorithm_kwargs
            Additional arguments passed to the algorithm

        Returns
        -------
        list of dict
            List of result dictionaries
        """
        if functions is None:
            functions = list(get_all_functions())

        dimensions = dimensions or {}

        if self.verbose:
            print("=" * 102)
            print(f"BENCHMARK: {self.algorithm_name}")
            print("=" * 102)
            budget_note = "" if self.max_evals is None else ", evaluation budget enforced"
            instance_note = "" if self.instances is None else ", one instance per run"
            print(
                f"Testing {len(functions)} functions with {self.n_runs} run(s) each"
                f"{budget_note}{instance_note}"
            )
            print("=" * 102)
            print(
                f"{'Function':<25} | {'Dim':>3} | {'Best':>12} | {'Known':>12} | "
                f"{'Error':>12} | {'Evals':>9} | {'Time':>7}"
            )
            print("-" * 102)

        all_results = []

        func_iterator: Any
        if self.show_progress:
            func_iterator = tqdm(functions, desc="Benchmarking", unit="func")
        else:
            func_iterator = functions

        for function in func_iterator:
            func_name = function if isinstance(function, str) else function.name
            dim = dimensions.get(func_name, None)
            self._record_problem(function, dim)

            # Update progress bar description
            if self.show_progress:
                func_iterator.set_description(f"Testing {func_name:<15}")

            # PARALLEL OR SERIAL EXECUTION
            if self.n_jobs != 1 and self.n_runs > 1:
                # Parallel execution using joblib
                try:
                    from joblib import Parallel, delayed

                    seeds = self._run_seeds()
                    parallel_runs = Parallel(n_jobs=self.n_jobs)(
                        delayed(self.run_single)(
                            function,
                            dim,
                            run_seed=seeds[i],
                            instance=self._instance_id(i),
                            **algorithm_kwargs,
                        )
                        for i in range(self.n_runs)
                    )

                    # Add run numbers post-hoc
                    run_results = []
                    for i, result in enumerate(parallel_runs):
                        result["run"] = i + 1
                        run_results.append(result)

                except ImportError:
                    if self.verbose:
                        print("Warning: joblib not installed. Falling back to serial execution.")
                    # Fallback to serial
                    run_results = self._run_serial(function, dim, **algorithm_kwargs)
            else:
                # Serial execution
                run_results = self._run_serial(function, dim, **algorithm_kwargs)

            label = run_results[0]["function"] if run_results else func_name
            all_results.append(self._aggregate(label, run_results))
            self.results.extend(run_results)  # Store individual run results

        if self.verbose:
            self.print_summary(all_results)

        return all_results

    def _aggregate(self, func_name: str, run_results: list[dict[str, Any]]) -> dict[str, Any]:
        """One row per function: statistics across its runs."""
        successful_runs = [r for r in run_results if r["success"]]
        if not successful_runs:
            if self.verbose:
                if run_results and all(r["status"] == "invalid_problem" for r in run_results):
                    # Say why: the cause used to be an exception's message.
                    print(f"{func_name:<25} | INVALID: {run_results[0].get('error_message')}")
                else:
                    print(
                        f"{func_name:<25} | {'?':>3} | {'FAILED':>12} | "
                        f"{'N/A':>12} | {'N/A':>12} | {'N/A':>9} | {'N/A':>7}"
                    )
            return {
                "function": func_name,
                "algorithm": self.algorithm_name,
                "n_runs": self.n_runs,
                "n_successful": 0,
                "success_rate": 0.0,
                "status": "all_runs_failed",
            }

        errors = [r["error"] for r in successful_runs if r.get("error") is not None]
        times = [r["time"] for r in successful_runs]
        # Rank runs by error when the minimum is known, by cost otherwise.
        best_run = min(
            successful_runs,
            key=lambda r: r["error"] if r.get("error") is not None else r["best_cost"],
        )
        agg_result = {
            "function": func_name,
            "dimension": best_run["dimension"],
            "algorithm": self.algorithm_name,
            "n_runs": self.n_runs,
            "n_successful": len(successful_runs),
            "success_rate": len(successful_runs) / self.n_runs,
            "best_cost": best_run["best_cost"],
            "known_minimum": best_run["known_minimum"],
            "error_mean": float(np.mean(errors)) if errors else None,
            "error_std": float(np.std(errors)) if errors else None,
            "error_min": float(np.min(errors)) if errors else None,
            "error_max": float(np.max(errors)) if errors else None,
            "time_mean": float(np.mean(times)),
            "time_std": float(np.std(times)),
            "n_evals_mean": float(np.mean([r["n_evals"] for r in successful_runs])),
            "n_budget_exhausted": sum(
                1 for r in successful_runs if r["status"] == "budget_exhausted"
            ),
            "n_cost_mismatch": sum(1 for r in successful_runs if r.get("cost_mismatch")),
            "n_out_of_bounds": sum(1 for r in successful_runs if r.get("out_of_bounds")),
        }

        if self.verbose:
            # ASCII only: this prints to whatever stream the caller has, and a
            # non-ASCII marker crashes with UnicodeEncodeError on legacy
            # codepages (e.g. Windows cp1252 when stdout is redirected).
            error_mean = agg_result["error_mean"]
            marker = "*" if error_mean is not None and error_mean < 1.0 else " "
            print(
                f"{func_name:<25} | {agg_result['dimension']:3d} | "
                f"{_format_value(agg_result['best_cost'], 12, 6)} | "
                f"{_format_optional(agg_result['known_minimum'], 12, 6)} | "
                f"{_format_optional(error_mean, 12, 6)} | "
                f"{agg_result['n_evals_mean']:>9.0f} | "
                f"{agg_result['time_mean']:6.2f}s {marker}"
            )
        return agg_result

    def _run_seeds(self) -> list[int]:
        """Distinct per-run seeds drawn from the runner's RNG."""
        return [int(s) for s in self.rng.integers(0, 2**31 - 1, size=self.n_runs)]

    def _instance_id(self, run_index: int) -> int | None:
        return None if self.instances is None else self.instances.instance_id(run_index)

    def _record_problem(self, function: str | ScalarProblem, dim: int | None) -> None:
        """Keep each problem's description and provenance for ``metadata()``."""
        try:
            label, problem, _ = self._resolve(function, dim)
        except (TypeError, ValueError):
            return
        if problem is not None:
            self._problems[label] = problem.to_dict()

    def _run_serial(self, func_name, dim, **algorithm_kwargs):
        """Helper for serial execution of runs."""
        run_results = []
        seeds = self._run_seeds()
        for run in range(self.n_runs):
            result = self.run_single(
                func_name,
                dim,
                run_seed=seeds[run],
                instance=self._instance_id(run),
                **algorithm_kwargs,
            )
            result["run"] = run + 1
            run_results.append(result)
        return run_results

    def print_summary(self, results: list[dict[str, Any]]):
        """Print summary statistics."""
        print("=" * 102)
        print("SUMMARY")
        print("=" * 102)

        successful = [r for r in results if r.get("n_successful", 0) > 0]
        scored = [r for r in successful if r.get("error_mean") is not None]

        if successful:
            total_functions = len(results)
            n_successful = len(successful)
            print(f"Total functions tested: {total_functions}")
            print(
                f"Successful runs: {n_successful}/{total_functions} "
                f"({n_successful / total_functions * 100:.1f}%)"
            )

        if scored:
            n_scored = len(scored)
            errors = [r["error_mean"] for r in scored]
            times = [r["time_mean"] for r in successful]

            # Convergence metrics
            converged_1 = sum(1 for e in errors if e < 1.0)
            converged_01 = sum(1 for e in errors if e < 0.1)
            converged_001 = sum(1 for e in errors if e < 0.01)

            if n_scored < len(successful):
                print(f"Functions with a known minimum: {n_scored}/{len(successful)}")
            print(
                f"Converged (error < 1.0): {converged_1}/{n_scored} "
                f"({converged_1 / n_scored * 100:.1f}%)"
            )
            print(
                f"Converged (error < 0.1): {converged_01}/{n_scored} "
                f"({converged_01 / n_scored * 100:.1f}%)"
            )
            print(
                f"Converged (error < 0.01): {converged_001}/{n_scored} "
                f"({converged_001 / n_scored * 100:.1f}%)"
            )

            print("\nError statistics:")
            print(f"  Mean: {np.mean(errors):.6f}")
            print(f"  Median: {np.median(errors):.6f}")
            print(f"  Std: {np.std(errors):.6f}")
            print(f"  Min: {np.min(errors):.6f}")
            print(f"  Max: {np.max(errors):.6f}")

            print("\nTime statistics:")
            print(f"  Total: {np.sum(times):.2f}s")
            print(f"  Mean: {np.mean(times):.2f}s")
            print(f"  Median: {np.median(times):.2f}s")

            # Best and worst
            best_5 = sorted(scored, key=lambda x: x["error_mean"])[:5]
            worst_5 = sorted(scored, key=lambda x: x["error_mean"])[-5:]

            print("\nTop 5 best results:")
            for r in best_5:
                print(f"  {r['function']:<25} | Error: {_format_value(r['error_mean'], 12, 6)}")

            print("\nTop 5 worst results:")
            for r in worst_5:
                print(f"  {r['function']:<25} | Error: {_format_value(r['error_mean'], 12, 6)}")

        if successful:
            exhausted = sum(r.get("n_budget_exhausted", 0) for r in successful)
            if exhausted:
                print(
                    f"\n{exhausted} run(s) stopped at the evaluation budget (scored on best-so-far)."
                )
            outside = sum(r.get("n_out_of_bounds", 0) for r in successful)
            if outside:
                print(
                    f"\nWarning: {outside} run(s) returned a best_x outside the search bounds; "
                    "those results aren't comparable with in-bounds ones."
                )
            mismatched = sum(r.get("n_cost_mismatch", 0) for r in successful)
            if mismatched:
                print(
                    f"\nWarning: {mismatched} run(s) reported a best_cost that does not match "
                    "f(best_x); errors above use the verified value."
                )

        print("=" * 102)

    def metadata(self) -> dict[str, Any]:
        """
        Provenance of this runner's results: software and platform versions, the
        settings that produced them, and each problem's description and provenance.

        ``save_results`` writes this beside the results as ``<name>.meta.json``.
        Instances aren't listed one by one: they're reproducible from the base
        problem and the ``instances`` spec recorded here.
        """
        record = _environment_metadata()
        record.update(
            runner="BenchmarkRunner",
            algorithm=self.algorithm_name,
            n_runs=self.n_runs,
            seed=self.seed,
            n_jobs=self.n_jobs,
            max_evals=_budget_description(self.max_evals),
            record_trace=self.record_trace,
            verify=self.verify,
            instances=None if self.instances is None else self.instances.to_dict(),
            n_results=len(self.results),
            problems=dict(self._problems),
        )
        return record

    def save_results(self, filepath: str | Path, format: str = "csv", metadata: bool = True):
        """
        Save results to file.

        Parameters
        ----------
        filepath : str or Path
            Output file path
        format : str, default='csv'
            Output format ('csv' or 'json')
        metadata : bool, default=True
            Also write :meth:`metadata` to ``<name>.meta.json`` beside the results
            (``results.csv`` gets ``results.meta.json``).
        """
        filepath = Path(filepath)
        _write_results(self.results, filepath, format)
        if metadata:
            _write_metadata(self.metadata(), filepath)
        if self.verbose:
            print(f"\nResults saved to: {filepath}")

    def get_summary_stats(self) -> dict[str, Any]:
        """
        Get summary statistics.

        Error statistics cover the runs whose problem has a known minimum, and are
        left out when no run has one.

        Returns
        -------
        dict
            Summary statistics
        """
        successful = [r for r in self.results if r.get("success", False)]

        if not successful:
            return {"n_results": len(self.results), "n_successful": 0}

        errors = [r["error"] for r in successful if r.get("error") is not None]
        times = [r["time"] for r in successful]

        stats: dict[str, Any] = {
            "algorithm": self.algorithm_name,
            "n_results": len(self.results),
            "n_successful": len(successful),
            "success_rate": len(successful) / len(self.results),
        }
        if errors:
            stats.update(
                error_mean=float(np.mean(errors)),
                error_median=float(np.median(errors)),
                error_std=float(np.std(errors)),
                error_min=float(np.min(errors)),
                error_max=float(np.max(errors)),
            )
        stats.update(
            time_total=float(np.sum(times)),
            time_mean=float(np.mean(times)),
            time_median=float(np.median(times)),
            n_evals_mean=float(np.mean([r.get("n_evals", np.nan) for r in successful])),
            n_cost_mismatch=sum(1 for r in successful if r.get("cost_mismatch")),
            n_out_of_bounds=sum(1 for r in successful if r.get("out_of_bounds")),
        )
        return stats


class _ObjectiveArchive:
    """Counts evaluations of a vector-valued objective, enforces a budget, and keeps
    every objective vector it returned, so a run stopped by its budget can still be
    scored on the non-dominated set of everything it evaluated."""

    def __init__(self, func: Callable[[np.ndarray], np.ndarray], max_evals: int | None):
        self.func = func
        self.max_evals = max_evals
        self.n_evals = 0
        self._objectives: list[np.ndarray] = []

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.max_evals is not None and self.n_evals >= self.max_evals:
            raise BudgetExhausted(self.max_evals)
        value = np.asarray(self.func(x), dtype=float)
        self.n_evals += 1
        self._objectives.append(value.copy())
        return value

    @property
    def objectives(self) -> np.ndarray:
        return np.asarray(self._objectives, dtype=float)


class MOBenchmarkRunner:
    """
    Systematic benchmarking tool for multi-objective optimization algorithms,
    run against ``bananabench.multiobjective.MO_SUITE`` (ZDT and DTLZ).

    Unlike ``BenchmarkRunner`` (which assumes a scalar cost and a single
    ``known_minimum``), a multi-objective algorithm returns a whole
    approximation of the Pareto front, so quality is measured against the
    true front via IGD and hypervolume (any number of objectives; see
    ``multiobjective.hypervolume``).

    Parameters
    ----------
    algorithm : callable
        Multi-objective optimizer with signature
        ``algorithm(func, bounds, n_objectives, **kwargs) -> (X, F)``, where
        ``X`` is an ``(n_points, dim)`` array of decision vectors and ``F``
        is the corresponding ``(n_points, n_objectives)`` array of objective
        values.
    algorithm_name : str, optional
        Name of the algorithm for reporting.
    seed : int, optional
        Random seed for reproducibility.
    verbose : bool, default=True
        Whether to print progress information.
    n_objectives : int, optional
        Number of objectives for DTLZ problems (default 3). ZDT problems are
        always bi-objective.
    max_evals : int or callable, optional
        Evaluation budget per run, a count or a function of the dimension, as
        for ``BenchmarkRunner``. A run that hits the budget is scored on the
        non-dominated set of every objective vector it evaluated
        (``status="budget_exhausted"``).
    verify : bool, default=True
        Re-evaluate the problem at every returned decision vector (not counted
        against the budget) and score those objective values instead of the
        reported ``F``, as ``BenchmarkRunner`` does for ``best_cost``.
        ``n_mismatched`` counts the points whose reported objectives disagreed.
        This costs one evaluation per returned point. With ``verify=False`` the
        reported ``F`` is scored unchecked and ``X`` is ignored.

    Attributes
    ----------
    results : list
        List of result dictionaries for each run, each with ``n_evals``.

    Examples
    --------
    >>> def my_mo_algo(func, bounds, n_objectives, pop_size=100):
    ...     # Your multi-objective optimization code
    ...     return X, F
    >>>
    >>> runner = MOBenchmarkRunner(my_mo_algo, algorithm_name='MyMOAlgo')
    >>> results = runner.run_suite(functions=['zdt1', 'dtlz2'])
    """

    def __init__(
        self,
        algorithm: Callable,
        algorithm_name: str | None = None,
        seed: int | None = None,
        verbose: bool = True,
        n_objectives: int | None = None,
        max_evals: Budget | None = None,
        verify: bool = True,
    ):
        self.algorithm = algorithm
        self.algorithm_name = algorithm_name or "UnnamedMOAlgorithm"
        self.seed = seed
        self.verbose = verbose
        # A runner-wide setting no problem can take is a setup error: raise once here
        # rather than fail every function quietly as invalid_problem.
        self.n_objectives = (
            None if n_objectives is None else _as_int(n_objectives, "n_objectives", 2)
        )
        self.max_evals = max_evals
        self.verify = verify
        self.results: list[dict[str, Any]] = []
        self._problems: dict[str, dict[str, Any]] = {}

    def _resolve(
        self, function: str | MultiObjectiveProblem, dim: int | None
    ) -> MultiObjectiveProblem:
        if isinstance(function, MultiObjectiveProblem):
            if dim is not None and dim != function.dim:
                raise ValueError(
                    f"dim={dim} doesn't match problem {function.name!r} (dim={function.dim})."
                )
            return function
        if not isinstance(function, str):
            raise TypeError(
                "Expected a problem name or a MultiObjectiveProblem, got "
                f"{type(function).__name__}."
            )
        if function not in get_mo_function_list():
            raise KeyError(function)
        n_objectives = get_mo_n_objectives(function, self.n_objectives)
        problem = get_problem(function, dim, suite="multiobjective", n_objectives=n_objectives)
        assert isinstance(problem, MultiObjectiveProblem)
        return problem

    def metadata(self) -> dict[str, Any]:
        """Provenance of this runner's results, as ``BenchmarkRunner.metadata``."""
        record = _environment_metadata()
        record.update(
            runner="MOBenchmarkRunner",
            algorithm=self.algorithm_name,
            seed=self.seed,
            n_objectives=self.n_objectives,
            max_evals=_budget_description(self.max_evals),
            verify=self.verify,
            n_results=len(self.results),
            problems=dict(self._problems),
        )
        return record

    def run_single(
        self,
        function_name: str | MultiObjectiveProblem,
        dim: int | None = None,
        reference_point: np.ndarray | None = None,
        **algorithm_kwargs,
    ) -> dict[str, Any]:
        """
        Run the algorithm on a single multi-objective problem.

        Parameters
        ----------
        function_name : str or MultiObjectiveProblem
            Name of a problem in ``multiobjective.MO_SUITE``, or any
            multi-objective problem. IGD needs the problem's true front;
            hypervolume needs the front or an explicit ``reference_point``.
        dim : int, optional
            Dimension to use (if None, uses the problem's default: 30 or 10 for
            ZDT, ``M + k - 1`` for DTLZ). Must match a given problem's own.
        reference_point : ndarray, optional
            Reference point for the hypervolume indicator (if None, uses
            1.1x the true front's per-objective max, the common convention).
        **algorithm_kwargs
            Additional arguments passed to the algorithm.

        Returns
        -------
        dict
            Result dictionary with IGD, hypervolume, evaluations and timing.
        """
        try:
            problem = self._resolve(function_name, dim)
        except (TypeError, ValueError) as e:
            # A bad size or objective count fails this function only, not the suite.
            # A wrong argument type and an unknown name (KeyError) still raise, as in
            # BenchmarkRunner.
            if isinstance(function_name, str):
                name = function_name
            elif isinstance(function_name, MultiObjectiveProblem):
                name = function_name.name
            else:
                raise
            return {
                "function": name,
                "dimension": dim,
                "algorithm": self.algorithm_name,
                "status": "invalid_problem",
                "error_message": str(e),
                "success": False,
            }
        self._problems[problem.name] = problem.to_dict()
        n_objectives = problem.n_objectives
        func = problem.evaluate
        dim = problem.dim
        bounds = problem.bounds_list()
        archive = _ObjectiveArchive(func, _resolve_budget(self.max_evals, dim))
        base = {
            "function": problem.name,
            "dimension": dim,
            "n_objectives": n_objectives,
            "algorithm": self.algorithm_name,
        }

        if self.seed is not None:
            np.random.seed(self.seed)

        # Isolate one function's failure from the rest of the suite, mirroring
        # BenchmarkRunner.run_single -- without this, run_suite (which calls
        # run_single once per function with no try/except of its own) would let a
        # single bad algorithm call take down the entire batch instead of just
        # that one function's result.
        start_time = time.time()
        status = "success"
        X: Any = None
        try:
            try:
                X, F = self.algorithm(archive, bounds, n_objectives, **algorithm_kwargs)
            except BudgetExhausted:
                # The archive holds what the problem actually returned, so there's
                # nothing to verify.
                status = "budget_exhausted"
                F = archive.objectives
                X = None
            elapsed = time.time() - start_time
        except Exception as e:
            return {
                **base,
                "status": "exception",
                "error_message": str(e),
                "time": float(time.time() - start_time),
                "success": False,
                "n_evals": archive.n_evals,
            }

        def failure(status: str, message: str | None = None) -> dict[str, Any]:
            result = {
                **base,
                "status": status,
                "time": float(elapsed),
                "success": False,
                "n_evals": archive.n_evals,
            }
            if message is not None:
                result["error_message"] = message
            return result

        # Validate inside try: a malformed (X, F) must fail this function only, not
        # raise out of run_suite.
        try:
            F = np.atleast_2d(np.asarray(F, dtype=float))
        except (TypeError, ValueError) as e:
            return failure("invalid_result", f"malformed F: {e}")
        if F.size == 0:
            return failure("failed")
        if F.ndim != 2 or F.shape[1] != n_objectives:
            return failure(
                "invalid_result",
                f"F has shape {F.shape}, expected (n_points, {n_objectives})",
            )

        n_mismatched: int | None = None
        if self.verify and X is not None:
            try:
                X = np.atleast_2d(np.asarray(X, dtype=float))
            except (TypeError, ValueError) as e:
                return failure("invalid_result", f"malformed X: {e}")
            if X.shape != (F.shape[0], dim):
                return failure(
                    "invalid_result",
                    f"X has shape {X.shape}, expected ({F.shape[0]}, {dim}) to match F",
                )
            try:
                verified = np.array([np.asarray(func(x), dtype=float) for x in X])
            except Exception as e:
                return failure("exception", f"evaluating the returned X failed: {e}")
            n_mismatched = int(
                np.sum(
                    ~np.all(np.isclose(F, verified, rtol=_VERIFY_RTOL, atol=_VERIFY_ATOL), axis=1)
                )
            )
            F = verified
        if not np.all(np.isfinite(F)):
            return failure("invalid_result", "F contains NaN or infinite objective values")
        front = non_dominated_front(F)
        true_front = problem.pareto_front() if problem.has_front else None
        ref = (
            np.asarray(reference_point, dtype=float)
            if reference_point is not None
            else (np.max(true_front, axis=0) * 1.1 if true_front is not None else None)
        )

        return {
            **base,
            "n_solutions": int(F.shape[0]),
            "n_nondominated": int(front.shape[0]),
            "igd": igd(front, true_front) if true_front is not None else None,
            "hypervolume": hypervolume(front, ref, seed=self.seed) if ref is not None else None,
            "n_mismatched": n_mismatched,
            "n_evals": archive.n_evals,
            "max_evals": archive.max_evals,
            "time": float(elapsed),
            "status": status,
            "success": True,
        }

    def run_suite(
        self,
        functions: Sequence[str | MultiObjectiveProblem] | None = None,
        dimensions: dict[str, int] | None = None,
        **algorithm_kwargs,
    ) -> list[dict[str, Any]]:
        """
        Run the algorithm across multiple multi-objective problems.

        Parameters
        ----------
        functions : list of str, optional
            Problem names to test (if None, uses every problem in MO_SUITE).
        dimensions : dict, optional
            Custom dimensions per function {function_name: dim}.
        **algorithm_kwargs
            Additional arguments passed to the algorithm.

        Returns
        -------
        list of dict
            List of result dictionaries.
        """
        if functions is None:
            functions = get_mo_function_list()
        dimensions = dimensions or {}

        if self.verbose:
            print("=" * 82)
            print(f"MULTI-OBJECTIVE BENCHMARK: {self.algorithm_name}")
            print("=" * 82)
            print(
                f"{'Function':<10} | {'Dim':>4} | {'M':>2} | {'IGD':>12} | "
                f"{'Hypervolume':>12} | {'Evals':>8} | {'Time':>7}"
            )
            print("-" * 82)

        all_results = []
        for function_name in functions:
            key = function_name if isinstance(function_name, str) else function_name.name
            dim = dimensions.get(key, None)
            result = self.run_single(function_name, dim=dim, **algorithm_kwargs)
            all_results.append(result)
            self.results.append(result)

            if self.verbose and result["status"] == "invalid_problem":
                print(f"{result['function']:<10} | INVALID: {result['error_message']}")
            elif self.verbose:
                prefix = (
                    f"{result['function']:<10} | {result['dimension']:4d} | "
                    f"{result['n_objectives']:2d} | "
                )
                if result.get("success", True) is False:
                    print(
                        f"{prefix}{'FAILED':>12} | {'N/A':>12} | "
                        f"{result['n_evals']:>8d} | {result['time']:6.2f}s"
                    )
                else:
                    print(
                        f"{prefix}{_format_optional(result['igd'], 12, 6)} | "
                        f"{_format_optional(result['hypervolume'], 12, 6)} | "
                        f"{result['n_evals']:>8d} | {result['time']:6.2f}s"
                    )

        if self.verbose:
            print("=" * 82)

        return all_results

    def save_results(self, filepath: str | Path, format: str = "csv", metadata: bool = True):
        """
        Save results to file, in the same formats as ``BenchmarkRunner.save_results``.

        Parameters
        ----------
        filepath : str or Path
            Output file path
        format : str, default='csv'
            Output format ('csv' or 'json')
        metadata : bool, default=True
            Also write :meth:`metadata` to ``<name>.meta.json`` beside the results.
        """
        filepath = Path(filepath)
        _write_results(self.results, filepath, format)
        if metadata:
            _write_metadata(self.metadata(), filepath)
        if self.verbose:
            print(f"\nResults saved to: {filepath}")

    def get_summary_stats(self) -> dict[str, Any]:
        """
        Get summary statistics across every result so far.

        Hypervolume is left out: each problem uses its own reference point, so
        hypervolumes from different problems aren't on a common scale and their mean
        means nothing. Compare it per problem from ``results`` instead.

        Returns
        -------
        dict
            Summary statistics (IGD, time and evaluation counts over successful runs).
        """
        successful = [r for r in self.results if r.get("success", False)]

        if not successful:
            return {"n_results": len(self.results), "n_successful": 0}

        igds = [r["igd"] for r in successful if r.get("igd") is not None]
        times = [r["time"] for r in successful]

        stats: dict[str, Any] = {
            "algorithm": self.algorithm_name,
            "n_results": len(self.results),
            "n_successful": len(successful),
            "success_rate": len(successful) / len(self.results),
        }
        if igds:  # left out when no problem had a true front
            stats.update(
                igd_mean=float(np.mean(igds)),
                igd_median=float(np.median(igds)),
                igd_std=float(np.std(igds)),
                igd_min=float(np.min(igds)),
                igd_max=float(np.max(igds)),
            )
        return stats | {
            "time_total": float(np.sum(times)),
            "time_mean": float(np.mean(times)),
            "n_evals_mean": float(np.mean([r["n_evals"] for r in successful])),
            "n_budget_exhausted": sum(
                1 for r in successful if r.get("status") == "budget_exhausted"
            ),
        }


def quick_benchmark(
    algorithm: Callable,
    function_names: list[str] | None = None,
    n_runs: int = 1,
    show_progress: bool = True,
    max_evals: Budget | None = None,
    verify: bool = True,
    **algorithm_kwargs,
) -> list[dict[str, Any]]:
    """
    Quick benchmark helper function.

    Parameters
    ----------
    algorithm : callable
        Optimization algorithm
    function_names : list of str, optional
        Functions to test (if None, tests common subset)
    n_runs : int, default=1
        Number of runs per function
    show_progress : bool, default=True
        Show progress bars
    max_evals : int or callable, optional
        Evaluation budget per run (see ``BenchmarkRunner``)
    verify : bool, default=True
        Score the re-evaluated f(best_x) instead of the reported cost (see
        ``BenchmarkRunner``)
    **algorithm_kwargs
        Additional arguments for the algorithm

    Returns
    -------
    list of dict
        Benchmark results

    Examples
    --------
    >>> def my_algo(func, bounds, max_iter=1000):
    ...     # optimization code
    ...     return best_x, best_cost
    >>> results = quick_benchmark(my_algo, function_names=['sphere', 'ackley'])
    """
    if function_names is None:
        # Default subset of common functions
        function_names = [
            "sphere",
            "ackley",
            "rastrigin",
            "rosenbrock",
            "griewank",
            "beale",
            "booth",
            "matyas",
            "himmelblau",
            "easom",
        ]

    runner = BenchmarkRunner(
        algorithm,
        algorithm_name="QuickBenchmark",
        n_runs=n_runs,
        verbose=True,
        show_progress=show_progress,
        max_evals=max_evals,
        verify=verify,
    )
    results = runner.run_suite(functions=function_names, **algorithm_kwargs)
    return results


def compare_algorithms(runners: list["BenchmarkRunner"]) -> str:
    """
    Build a side-by-side comparison table across multiple benchmarked algorithms.

    Each runner must have already had ``run_suite()`` called at least once, so
    ``get_summary_stats()`` has results to summarize. This is the direct
    replacement for looping over runners and saving separate result files by
    hand (see USER_GUIDE.md's "Comparing Multiple Algorithms") -- it produces
    one readable table instead.

    Parameters
    ----------
    runners : list of BenchmarkRunner
        At least two runners, each already benchmarked via ``run_suite()``.

    Returns
    -------
    str
        A formatted comparison table, one row per algorithm, ranked by mean
        error ascending (best first). An algorithm with zero successful runs
        has no error to rank by, so it always sorts last.

    Raises
    ------
    ValueError
        If fewer than two runners are given -- there's nothing to compare
        with only one.

    Examples
    --------
    >>> runner_a = BenchmarkRunner(algo_a, algorithm_name='AlgoA')
    >>> runner_a.run_suite(functions=['sphere', 'ackley'])
    >>> runner_b = BenchmarkRunner(algo_b, algorithm_name='AlgoB')
    >>> runner_b.run_suite(functions=['sphere', 'ackley'])
    >>> print(compare_algorithms([runner_a, runner_b]))
    """
    if len(runners) < 2:
        raise ValueError("compare_algorithms needs at least 2 runners to compare.")

    pairs = [(runner.algorithm_name, runner.get_summary_stats()) for runner in runners]
    pairs.sort(
        key=lambda pair: (
            pair[1].get("n_successful", 0) == 0,
            pair[1].get("error_mean", float("inf")),
        )
    )

    lines = [
        "=" * 102,
        "Algorithm Comparison",
        "=" * 102,
        f"{'Algorithm':<25} | {'Success Rate':>12} | {'Error Mean':>12} | "
        f"{'Error Median':>13} | {'Evals Mean':>10} | {'Time Mean':>10}",
        "-" * 102,
    ]
    for name, stats in pairs:
        if stats.get("n_successful", 0) == 0:
            lines.append(f"{name:<25} | {'no successful runs':^69}")
            continue
        # Problems without a known minimum have no error; show N/A rather than crash.
        error_mean = "N/A" if "error_mean" not in stats else f"{stats['error_mean']:.6g}"
        error_median = "N/A" if "error_median" not in stats else f"{stats['error_median']:.6g}"
        lines.append(
            f"{name:<25} | {stats['success_rate'] * 100:>11.1f}% | "
            f"{error_mean:>12} | {error_median:>13} | "
            f"{stats['n_evals_mean']:>10.0f} | {stats['time_mean']:>9.3f}s"
        )
    lines.append("=" * 102)

    return "\n".join(lines)
