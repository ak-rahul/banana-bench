"""
Performance analysis for benchmark results.

Implements the standard ways the optimization literature compares solvers
across a set of problems, rather than by one aggregate number:

- **Performance profiles** (Dolan & Moré 2002): for each solver, the fraction of
  problems it solves within a factor ``tau`` of the best solver's cost.
- **Data profiles** (Moré & Wild 2009): for each solver, the fraction of problems
  it solves within a budget of ``alpha`` simplex gradients, i.e. ``alpha * (n + 1)``
  function evaluations, under the convergence test
  ``f(x0) - f(x) >= (1 - tau) * (f(x0) - f_L)``.
- **Expected running time** (ERT, called aRT in COCO): evaluations spent across
  all runs before reaching a target, divided by the number of runs that reached it.
- **Runtime ECDFs** (COCO): the fraction of (problem, target) pairs solved within
  each evaluation budget.
- **Statistical comparison** (Demšar 2006): Friedman test with average ranks,
  Iman–Davenport correction and Nemenyi critical difference, plus pairwise
  Wilcoxon signed-rank tests with Holm's step-down correction. This part needs
  SciPy (``pip install 'banana-bench[stats]'``).
- **Center-bias test** (Kudela 2022): runs an algorithm on functions whose
  optimum sits at the center of the box, then on the same functions shifted by
  10% of the range. An algorithm that does much worse once the optimum moves is
  exploiting the benchmark's symmetry, not searching well.

The profile functions take plain mappings, so they work on any data, not only
``BenchmarkRunner`` output. The ``*_from_runners`` adapters build those inputs
from runners that used ``record_trace=True``.

References
----------
.. [1] Dolan, E. D., & Moré, J. J. (2002). Benchmarking optimization software
       with performance profiles. Mathematical Programming, 91(2), 201-213.
.. [2] Moré, J. J., & Wild, S. M. (2009). Benchmarking derivative-free
       optimization algorithms. SIAM Journal on Optimization, 20(1), 172-191.
.. [3] Hansen, N., Auger, A., Brockhoff, D., & Tušar, T. (2022). Anytime
       performance assessment in blackbox optimization benchmarking. IEEE
       Transactions on Evolutionary Computation, 26(6), 1293-1305.
       (COCO performance assessment; arXiv:1605.03560.)
.. [4] Auger, A., & Hansen, N. (2005). Performance evaluation of an advanced
       local search evolutionary algorithm. Proc. IEEE CEC 2005, 1777-1784.
       (Expected running time as "success performance".)
.. [5] Demšar, J. (2006). Statistical comparisons of classifiers over multiple
       data sets. Journal of Machine Learning Research, 7, 1-30.
.. [6] Holm, S. (1979). A simple sequentially rejective multiple test
       procedure. Scandinavian Journal of Statistics, 6(2), 65-70.
.. [7] Kudela, J. (2022). A critical problem in benchmarking and analysis of
       evolutionary computation methods. Nature Machine Intelligence, 4,
       1238-1245. doi:10.1038/s42256-022-00579-0
.. [8] Kudela, J. (2023). The evolutionary computation methods no one should
       use. arXiv:2301.01984. (The shifted-vs-unshifted protocol and the
       geometric-mean > 10 criterion used by ``center_bias_test``.)

License: MIT
"""

import importlib.util
import warnings
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

# Checked without importing: scipy.stats takes ~1.5 s to import, and `import bananabench`
# loads this module, so an eager import slowed every import and CLI call. Only
# statistical_comparison needs it, and it imports scipy.stats on first use.
SCIPY_AVAILABLE = importlib.util.find_spec("scipy") is not None

if TYPE_CHECKING:  # pragma: no cover
    from .benchmarking import BenchmarkRunner

__all__ = [
    "SCIPY_AVAILABLE",
    "COCO_TARGETS",
    "performance_profile",
    "data_profile",
    "evaluations_to_target",
    "expected_running_time",
    "runtime_ecdf",
    "histories_from_runners",
    "ert_from_runners",
    "performance_profile_from_runners",
    "best_so_far_at",
    "fixed_budget",
    "fixed_budget_from_runners",
    "statistical_comparison",
    "CENTER_BIAS_FUNCTIONS",
    "center_bias_test",
]

#: COCO's default target precisions: 51 values from 10^2 down to 10^-8, evenly
#: spaced on a log scale (ratio 10^0.2 between neighbours).
COCO_TARGETS = 10.0 ** np.linspace(2, -8, 51)

# Two-tailed Nemenyi critical values q_alpha for k = 2..10 classifiers
# (Demšar 2006, Table 5(a)): studentized range statistic divided by sqrt(2).
_NEMENYI_Q = {
    0.05: [1.960, 2.343, 2.569, 2.728, 2.850, 2.949, 3.031, 3.102, 3.164],
    0.10: [1.645, 2.052, 2.291, 2.459, 2.589, 2.693, 2.780, 2.855, 2.920],
}


class _ResultSet:
    """A named list of run results: what the analysis adapters read from a runner."""

    def __init__(self, algorithm_name: str, results: list[dict[str, Any]]) -> None:
        self.algorithm_name = algorithm_name
        self.results = results


def _as_result_sets(items: Any) -> list[Any]:
    """
    Normalize the adapters' input: runners (anything with ``algorithm_name`` and
    ``results``), or lists of result dicts such as ``load_results`` returns. A list
    is split by each result's ``algorithm`` field, so one saved file holding several
    algorithms gives one entry per algorithm.
    """
    if hasattr(items, "results") and hasattr(items, "algorithm_name"):
        items = [items]
    sets: list[Any] = []
    for item in items:
        if hasattr(item, "results") and hasattr(item, "algorithm_name"):
            sets.append(item)
            continue
        if isinstance(item, Mapping):
            raise TypeError("Pass a list of runners or of result lists, not a single result dict.")
        rows = list(item)
        if not all(isinstance(r, Mapping) for r in rows):
            raise TypeError("Expected a runner or a list of result dicts.")
        groups: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            groups.setdefault(str(r.get("algorithm", "UnnamedAlgorithm")), []).append(dict(r))
        sets.extend(_ResultSet(name, rs) for name, rs in groups.items())
    return sets


def _sorted_keys(mappings: Sequence[Mapping[Any, Any]]) -> list[Any]:
    keys: dict[Any, None] = {}
    for mapping in mappings:
        for key in mapping:
            keys.setdefault(key, None)
    try:
        return sorted(keys)
    except TypeError:
        return list(keys)


# ---------------------------------------------------------------------------
# Performance profiles
# ---------------------------------------------------------------------------


def performance_profile(
    costs: Mapping[str, Mapping[Any, float]],
    taus: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Dolan–Moré performance profiles.

    Parameters
    ----------
    costs : mapping
        ``{solver: {problem: cost}}`` where ``cost`` is a non-negative
        performance measure, lower is better (e.g. evaluations or expected
        running time to reach a target, or CPU time). ``inf``/``NaN``, or a
        problem missing for a solver, means that solver failed on it.
    taus : array_like, optional
        Ratio thresholds (>= 1) at which to evaluate the profiles. Defaults to
        every distinct finite performance ratio, so the step function is exact.

    Returns
    -------
    taus : ndarray
        The thresholds used.
    profiles : dict
        ``{solver: rho}`` where ``rho[i]`` is the fraction of problems whose
        performance ratio ``r_{p,s} = t_{p,s} / min_s t_{p,s}`` is ``<= taus[i]``.
        ``rho(1)`` is the fraction of problems on which the solver is (jointly)
        best; ``rho`` as ``tau -> inf`` is the fraction it solves at all.

    Notes
    -----
    A failure never satisfies any ``tau``, which is equivalent to Dolan & Moré's
    ratio ``r_M`` exceeding every plotted threshold. When the best cost on a
    problem is exactly 0, solvers that also achieve 0 get ratio 1 and every
    other solver ratio ``inf``, since no finite multiple of 0 exceeds 0.
    """
    solvers = list(costs)
    if not solvers:
        raise ValueError("performance_profile needs at least one solver.")
    problems = _sorted_keys([costs[s] for s in solvers])
    if not problems:
        raise ValueError("performance_profile needs at least one problem.")

    t = np.array([[float(costs[s].get(p, np.inf)) for s in solvers] for p in problems], dtype=float)
    t[~np.isfinite(t)] = np.inf
    if np.any(t < 0):
        raise ValueError("Performance measures must be non-negative.")

    best = np.min(t, axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = t / best
    ratios[(best == 0) & (t == 0)] = 1.0
    ratios[(best == 0) & (t > 0)] = np.inf
    ratios[~np.isfinite(best[:, 0]), :] = np.inf

    if taus is None:
        finite = ratios[np.isfinite(ratios)]
        taus = np.unique(np.concatenate([[1.0], finite]))
    taus = np.asarray(taus, dtype=float)
    profiles = {
        s: np.array([np.mean(ratios[:, j] <= tau) for tau in taus]) for j, s in enumerate(solvers)
    }
    return taus, profiles


# ---------------------------------------------------------------------------
# Traces: evaluations to target, ERT
# ---------------------------------------------------------------------------


def evaluations_to_target(trace: Any, target: float) -> float:
    """
    Evaluations a run needed before its best-so-far value reached ``target``.

    Parameters
    ----------
    trace : array_like, shape (k, 2)
        Best-so-far trace from :class:`~bananabench.tracking.TrackedFunction`:
        ``[evaluation_index, best_so_far]`` rows.
    target : float
        Function value to reach (``best_so_far <= target``).

    Returns
    -------
    float
        The 1-based evaluation index, or ``inf`` if the run never reached it.
    """
    trace = np.asarray(trace, dtype=float).reshape(-1, 2)
    hit = np.nonzero(trace[:, 1] <= target)[0]
    return float(trace[hit[0], 0]) if hit.size else float("inf")


def expected_running_time(evals_to_target: Sequence[float], total_evals: Sequence[float]) -> float:
    """
    Expected running time (ERT; COCO's "average runtime", aRT).

    ``ERT = (sum of runtimes of successful runs + sum of all evaluations of
    unsuccessful runs) / number of successful runs``. This is the expected
    number of evaluations to reach the target if unsuccessful runs were
    restarted independently (Auger & Hansen 2005; Hansen et al. 2022).

    Parameters
    ----------
    evals_to_target : sequence of float
        Per run, the evaluations needed to reach the target (``inf`` if never
        reached), e.g. from :func:`evaluations_to_target`.
    total_evals : sequence of float
        Per run, the total evaluations the run performed.

    Returns
    -------
    float
        The ERT, or ``inf`` if no run reached the target.
    """
    rt = np.asarray(evals_to_target, dtype=float)
    total = np.asarray(total_evals, dtype=float)
    if rt.shape != total.shape:
        raise ValueError("evals_to_target and total_evals must have the same length.")
    success = np.isfinite(rt)
    n_success = int(np.sum(success))
    if n_success == 0:
        return float("inf")
    return float((np.sum(rt[success]) + np.sum(total[~success])) / n_success)


# ---------------------------------------------------------------------------
# Data profiles
# ---------------------------------------------------------------------------


def data_profile(
    histories: Mapping[str, Mapping[Any, tuple[float, Any]]],
    dims: Mapping[Any, int],
    tau: float = 1e-3,
    f_lowest: Mapping[Any, float] | None = None,
    alphas: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Moré–Wild data profiles.

    Parameters
    ----------
    histories : mapping
        ``{solver: {problem: (f_x0, trace)}}`` with ``f_x0`` the value at the
        starting point and ``trace`` a best-so-far trace (see
        :func:`evaluations_to_target`).
    dims : mapping
        ``{problem: n}``, the dimension of each problem.
    tau : float, default=1e-3
        Accuracy level of the convergence test. Moré & Wild report
        ``tau = 10^-1, 10^-3, 10^-5, 10^-7``.
    f_lowest : mapping, optional
        ``{problem: f_L}``. Defaults to Moré & Wild's choice: the smallest value
        any solver reached on that problem within its budget. Passing the known
        global minimum instead gives a stricter, absolute test.
    alphas : array_like, optional
        Budgets in units of simplex gradients (``n + 1`` evaluations). Defaults
        to every distinct finite ``t_{p,s} / (n_p + 1)``, so the step function
        is exact.

    Returns
    -------
    alphas : ndarray
    profiles : dict
        ``{solver: d}`` where ``d[i]`` is the fraction of problems solved within
        ``alphas[i] * (n_p + 1)`` evaluations.

    Notes
    -----
    Moré & Wild start every solver from the same ``x0``. When solvers choose
    their own starting points (as most benchmark algorithms do), pass each
    run's own first evaluation as ``f_x0``, as :func:`histories_from_runners`
    does. The convergence test is then relative to each run's own start.
    """
    if not 0 < tau < 1:
        raise ValueError("tau must be in (0, 1).")
    solvers = list(histories)
    problems = _sorted_keys([histories[s] for s in solvers])

    if f_lowest is None:
        f_lowest = {}
        for p in problems:
            finals = [
                np.asarray(histories[s][p][1], dtype=float).reshape(-1, 2)[:, 1].min()
                for s in solvers
                if p in histories[s] and np.asarray(histories[s][p][1]).size
            ]
            finite = [v for v in finals if np.isfinite(v)]
            f_lowest[p] = min(finite) if finite else np.nan

    ratios = np.full((len(problems), len(solvers)), np.inf)
    for i, p in enumerate(problems):
        f_l = float(f_lowest[p])
        for j, s in enumerate(solvers):
            if p not in histories[s] or not np.isfinite(f_l):
                continue
            f0, trace = histories[s][p]
            f0 = float(f0)
            if not np.isfinite(f0):
                continue
            # f(x0) - f(x) >= (1 - tau)(f(x0) - f_L)  <=>  f(x) <= f_L + tau (f(x0) - f_L)
            target = f_l + tau * (f0 - f_l)
            t = evaluations_to_target(trace, target)
            ratios[i, j] = t / (int(dims[p]) + 1)

    if alphas is None:
        finite = ratios[np.isfinite(ratios)]
        alphas = np.unique(np.concatenate([[0.0], finite]))
    alphas = np.asarray(alphas, dtype=float)
    profiles = {
        s: np.array([np.mean(ratios[:, j] <= a) for a in alphas]) for j, s in enumerate(solvers)
    }
    return alphas, profiles


# ---------------------------------------------------------------------------
# Runtime ECDF
# ---------------------------------------------------------------------------


def runtime_ecdf(
    histories: Mapping[str, Mapping[Any, Any]],
    f_opt: Mapping[Any, float],
    targets: Sequence[float] | None = None,
    dims: Mapping[Any, int] | None = None,
    budgets: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    COCO-style empirical cumulative distribution of runtimes.

    Every (problem, target) pair contributes one runtime: the evaluations a
    solver needed to reach ``f_opt[problem] + target``. The ECDF at budget
    ``b`` is the fraction of all pairs solved within ``b`` evaluations, with
    unsolved pairs kept in the denominator.

    Parameters
    ----------
    histories : mapping
        ``{solver: {problem: trace}}``, or ``{solver: {problem: (f_x0, trace)}}``
        as for :func:`data_profile` (the start value is ignored).
    f_opt : mapping
        ``{problem: optimal (or reference) value}``.
    targets : sequence of float, optional
        Absolute precisions ``f - f_opt``. Defaults to :data:`COCO_TARGETS`.
    dims : mapping, optional
        ``{problem: n}``. When given, budgets are evaluations divided by
        dimension, COCO's usual x-axis.
    budgets : array_like, optional
        Budgets at which to evaluate the ECDF. Defaults to every distinct
        finite runtime, so the step function is exact.

    Returns
    -------
    budgets : ndarray
    ecdfs : dict
        ``{solver: fraction}`` evaluated at each budget.

    Notes
    -----
    COCO additionally bootstraps "simulated restarts" of unsuccessful runs. This
    function reports the plain ECDF of the runs as executed, which is the
    honest view when a hard evaluation budget was imposed (simulated restarts
    can be too pessimistic then; see Hansen et al. 2022).
    """
    target_values: np.ndarray = (
        COCO_TARGETS if targets is None else np.asarray(targets, dtype=float)
    )
    runtimes: dict[str, np.ndarray] = {}
    problems = _sorted_keys(list(histories.values()))
    for solver, runs in histories.items():
        values = []
        for p in problems:
            if p not in runs:
                values.extend([np.inf] * len(target_values))
                continue
            entry = runs[p]
            trace = entry[1] if isinstance(entry, tuple) else entry
            scale = float(dims[p]) if dims is not None else 1.0
            values.extend(
                evaluations_to_target(trace, float(f_opt[p]) + float(target)) / scale
                for target in target_values
            )
        runtimes[solver] = np.asarray(values, dtype=float)

    if budgets is None:
        finite = np.concatenate([r[np.isfinite(r)] for r in runtimes.values()])
        budgets = np.unique(finite) if finite.size else np.array([1.0])
    budgets = np.asarray(budgets, dtype=float)
    ecdfs = {s: np.array([np.mean(r <= b) for b in budgets]) for s, r in runtimes.items()}
    return budgets, ecdfs


# ---------------------------------------------------------------------------
# Adapters for BenchmarkRunner results
# ---------------------------------------------------------------------------


# Why a run can lack a trace: the runner didn't record one, or the results were saved as
# CSV, which has no trace column.
_NO_TRACE_HINT = (
    "create the runners with record_trace=True, and save results as JSON (CSV files "
    "store no traces)"
)


def _multi_dimension_functions(result_sets: Sequence[Any]) -> set[str]:
    """Functions that appear at more than one dimension across the result sets."""
    dims: dict[str, set[int]] = {}
    for result_set in result_sets:
        for r in result_set.results:
            # An invalid_problem run records the dimension that was asked for and
            # couldn't be built; it must not split a function into a phantom data set.
            if r.get("status") == "invalid_problem":
                continue
            if r.get("dimension") is not None:
                dims.setdefault(str(r["function"]), set()).add(int(r["dimension"]))
    return {name for name, found in dims.items() if len(found) > 1}


def _run_keys(results: Sequence[Mapping[str, Any]], multi_dim: set[str]) -> list[str]:
    """
    One problem-instance key per result, aligned with ``results``.

    ``"<function>#<run>"``; ``"<function>/d<dim>#<run>"`` for a function run at several
    dimensions; and ``"~2"``, ``"~3"``... appended to a repeated key (``run_suite`` called
    twice on one function), so no run silently replaces another. Keys depend only on the
    order of the runs, so runners that followed the same protocol get the same keys.
    """
    seen: dict[str, int] = {}
    keys = []
    for r in results:
        label = str(r["function"])
        if label in multi_dim and r.get("dimension") is not None:
            label = f"{label}/d{int(r['dimension'])}"
        key = f"{label}#{r.get('run', 1)}"
        seen[key] = seen.get(key, 0) + 1
        keys.append(key if seen[key] == 1 else f"{key}~{seen[key]}")
    return keys


def _run_known_minimum(r: Mapping[str, Any]) -> float | None:
    """A run's known minimum: its own ``known_minimum``, or for results saved before 0.5.0
    (whose failed runs have no such key) the registry problem's at the run's dimension.

    ``get_problem`` knows which minima hold at a dimension: sphere's at any, schwefel2_26's
    scaled, michalewicz's only at its documented ones. The raw registry entry is only right
    at ``default_dim``.
    """
    if "known_minimum" in r:
        return None if r["known_minimum"] is None else float(r["known_minimum"])
    from .problems import get_problem

    try:
        problem = get_problem(str(r["function"]), r.get("dimension"), suite="scalar")
    except (KeyError, TypeError, ValueError):
        return None  # not a registry function, or not at this dimension
    known = getattr(problem, "known_minimum", None)
    return None if known is None else float(known)


def histories_from_runners(
    runners: Sequence["BenchmarkRunner"],
) -> tuple[dict[str, dict[str, tuple[float, np.ndarray]]], dict[str, float], dict[str, int]]:
    """
    Collect traces from runners that used ``record_trace=True``.

    Each (function, run) pair becomes one problem instance, keyed
    ``"<function>#<run>"``, the way COCO treats repeated runs as instances. A
    function run at several dimensions is keyed ``"<function>/d<dim>#<run>"``, and a
    repeated key gets ``"~2"``, ``"~3"``... appended, so no run replaces another.

    Returns
    -------
    histories : dict
        ``{algorithm_name: {problem: (first_cost, trace)}}``, the input format
        of :func:`data_profile` and :func:`runtime_ecdf`.
    f_opt : dict
        ``{problem: known_minimum}``.
    dims : dict
        ``{problem: dimension}``.

    Raises
    ------
    ValueError
        If a runner has no successful traced runs, or two runners share an
        algorithm name.
    """
    runners = _as_result_sets(runners)
    multi_dim = _multi_dimension_functions(runners)
    histories: dict[str, dict[str, tuple[float, np.ndarray]]] = {}
    f_opt: dict[str, float] = {}
    dims: dict[str, int] = {}
    for runner in runners:
        name = runner.algorithm_name
        if name in histories:
            raise ValueError(f"Two runners share the algorithm name {name!r}.")
        runs: dict[str, tuple[float, np.ndarray]] = {}
        for key, r in zip(_run_keys(runner.results, multi_dim), runner.results, strict=True):
            if "trace" not in r:
                continue
            runs[key] = (
                float(r["first_cost"]) if r.get("first_cost") is not None else np.nan,
                np.asarray(r["trace"], dtype=float).reshape(-1, 2),
            )
            # None (no known minimum) becomes NaN: no run reaches a NaN target.
            known = _run_known_minimum(r)
            f_opt[key] = np.nan if known is None else known
            dims[key] = int(r["dimension"])
        if not runs:
            raise ValueError(
                f"Runner {name!r} has no traced runs; call run_suite() first, and {_NO_TRACE_HINT}."
            )
        histories[name] = runs
    return histories, f_opt, dims


def ert_from_runners(
    runners: Sequence["BenchmarkRunner"], target: float = 1e-8
) -> dict[str, dict[str, float]]:
    """
    Expected running time per algorithm and function.

    Parameters
    ----------
    runners : sequence of BenchmarkRunner or of result lists
        Runners that used ``record_trace=True``.
    target : float, default=1e-8
        Absolute precision: a run succeeds once ``f - known_minimum <= target``.

    Returns
    -------
    dict
        ``{algorithm_name: {function: ERT}}`` (``inf`` where no run succeeded). A
        function run at several dimensions appears once per dimension, as
        ``"<function>/d<dim>"``.
    """
    runners = _as_result_sets(runners)
    histories, f_opt, _ = histories_from_runners(runners)
    multi_dim = _multi_dimension_functions(runners)
    totals = {
        runner.algorithm_name: {
            key: float(r.get("n_evals", np.nan))
            for key, r in zip(_run_keys(runner.results, multi_dim), runner.results, strict=True)
        }
        for runner in runners
    }
    table: dict[str, dict[str, float]] = {}
    for name, runs in histories.items():
        per_function: dict[str, tuple[list[float], list[float]]] = {}
        for key, (_, trace) in runs.items():
            function = key.rsplit("#", 1)[0]  # "<function>" or "<function>/d<dim>"
            rts, tots = per_function.setdefault(function, ([], []))
            rts.append(evaluations_to_target(trace, f_opt[key] + target))
            tots.append(totals[name][key])
        table[name] = {
            fn: expected_running_time(rts, tots) for fn, (rts, tots) in per_function.items()
        }
    return table


def performance_profile_from_runners(
    runners: Sequence["BenchmarkRunner"],
    target: float = 1e-8,
    taus: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Performance profiles using expected running time to ``target`` as the cost.

    The per-function ERT is the cost measure, the same choice COCO makes when
    it compares aRT ratios. A function no run of an algorithm solved counts as
    a failure for that algorithm.
    """
    return performance_profile(ert_from_runners(runners, target=target), taus=taus)


# ---------------------------------------------------------------------------
# Fixed-budget analysis
# ---------------------------------------------------------------------------


def best_so_far_at(trace: Any, budget: float) -> float:
    """
    Best value a run had reached after ``budget`` evaluations.

    Parameters
    ----------
    trace : array-like, shape (k, 2)
        Best-so-far trace: ``(evaluation_index, best_value)`` rows in increasing
        index order, as ``TrackedFunction.trace`` and ``record_trace=True`` store.
    budget : float
        Number of evaluations.

    Returns
    -------
    float
        The best value among rows with ``evaluation_index <= budget``. A run that
        stopped before ``budget`` keeps its final best: it can't improve after its
        last evaluation. NaN when the run had made no evaluation by ``budget``.

    Examples
    --------
    >>> best_so_far_at([[1, 9.0], [4, 3.0], [10, 1.0]], 5)
    3.0
    """
    trace = np.asarray(trace, dtype=float).reshape(-1, 2)
    if trace.shape[0] == 0:
        return float("nan")
    reached = trace[:, 0] <= budget
    if not np.any(reached):
        return float("nan")
    values = trace[reached, 1]
    finite = values[np.isfinite(values)]
    return float(np.min(finite)) if finite.size else float(values[-1])


def fixed_budget(
    traces: Sequence[Any],
    budgets: Sequence[float],
    f_opt: float | Sequence[float] | None = None,
    quantiles: Sequence[float] = (0.25, 0.5, 0.75),
) -> dict[str, Any]:
    """
    Fixed-budget view of repeated runs on one problem: the distribution of the
    best-so-far value (or error) at each budget.

    Fixed-target measures (ERT, runtime ECDFs) ask how long a solver takes to
    reach a target; fixed-budget measures ask how good its result is after a
    given number of evaluations. They answer different questions, and the
    second is the natural one when the budget is set in advance. IOHanalyzer
    (Wang, Vermetten, Ye, Doerr & Bäck 2022, ACM TELO 2(1); arXiv:2007.03953)
    offers both views; this is the fixed-budget one.

    Parameters
    ----------
    traces : sequence of array-like
        One best-so-far trace per run (see :func:`best_so_far_at`).
    budgets : sequence of float
        Evaluation counts to report at.
    f_opt : float or sequence of float, optional
        Known minimum, one value or one per run (instances can differ). When
        given, the values are errors ``best - f_opt``; otherwise raw values.
    quantiles : sequence of float, default=(0.25, 0.5, 0.75)
        Quantiles over runs to report at each budget.

    Returns
    -------
    dict
        ``budgets`` (array), ``mean`` (array over budgets), ``quantiles``
        (``{q: array}``), ``values`` (array of shape ``(n_runs, n_budgets)``)
        and ``n_runs``. Statistics ignore runs with no evaluation yet (NaN).

    Examples
    --------
    >>> res = fixed_budget([[[1, 4.0], [3, 1.0]], [[1, 2.0]]], budgets=[1, 3])
    >>> res["mean"].tolist()
    [3.0, 1.5]
    """
    budgets_array = np.asarray(budgets, dtype=float).reshape(-1)
    if budgets_array.size == 0:
        raise ValueError("budgets must not be empty.")
    if not traces:
        raise ValueError("fixed_budget needs at least one trace.")
    for q in quantiles:
        if not 0.0 <= q <= 1.0:
            raise ValueError(f"quantiles must be in [0, 1], got {q}.")
    values = np.array(
        [[best_so_far_at(trace, b) for b in budgets_array] for trace in traces], dtype=float
    )
    if f_opt is not None:
        offsets = np.broadcast_to(np.asarray(f_opt, dtype=float), (len(traces),))
        values = values - offsets[:, None]
    with warnings.catch_warnings():
        # All-NaN columns (a budget before every run's first evaluation) give NaN.
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(values, axis=0)
        quantile_values = {float(q): np.nanquantile(values, q, axis=0) for q in quantiles}
    return {
        "budgets": budgets_array,
        "mean": mean,
        "quantiles": quantile_values,
        "values": values,
        "n_runs": len(traces),
    }


def fixed_budget_from_runners(
    runners: Sequence[Any],
    function: str,
    budgets: Sequence[float] | None = None,
    error: bool = True,
    quantiles: Sequence[float] = (0.25, 0.5, 0.75),
    n_budgets: int = 20,
    dim: int | None = None,
) -> dict[str, dict[str, Any]]:
    """
    :func:`fixed_budget` for every algorithm, on one function.

    Parameters
    ----------
    runners : sequence of BenchmarkRunner or of result lists
        Runs recorded with ``record_trace=True``.
    function : str
        Function name (the results' ``function`` field).
    budgets : sequence of float, optional
        Evaluation counts. Defaults to ``n_budgets`` log-spaced counts from 1 to
        the largest ``n_evals`` any run on ``function`` used.
    error : bool, default=True
        Report errors ``best - known_minimum`` (each run's own minimum, so
        instances with offsets compare correctly) instead of raw values.
    quantiles : sequence of float, default=(0.25, 0.5, 0.75)
        Quantiles over runs.
    n_budgets : int, default=20
        Number of default budgets.
    dim : int, optional
        Keep only runs at this dimension. Required when ``function`` was run at more
        than one dimension: values at different dimensions don't belong in one
        distribution.

    Returns
    -------
    dict
        ``{algorithm_name: fixed_budget(...) result}``.

    Raises
    ------
    ValueError
        If no runner has a traced run on ``function`` (at ``dim``), the runs span
        several dimensions and ``dim`` is not given, or ``error=True`` and a run has no
        known minimum.
    """
    sets = _as_result_sets(runners)
    per_algorithm: dict[str, list[dict[str, Any]]] = {}
    n_untraced = 0
    for result_set in sets:
        runs = []
        for r in result_set.results:
            if r.get("function") != function:
                continue
            if dim is not None and r.get("dimension") != dim:
                continue
            if r.get("status") == "invalid_problem":
                continue  # never built, so never run: neither traced nor untraced
            if r.get("trace") is None:
                n_untraced += 1
                continue
            runs.append(r)
        if runs:
            per_algorithm[result_set.algorithm_name] = runs
    where = f"{function!r}" if dim is None else f"{function!r} at dim={dim}"
    if not per_algorithm:
        if n_untraced:
            raise ValueError(f"The runs on {where} have no trace; {_NO_TRACE_HINT}.")
        raise ValueError(f"No run on {where}.")
    found_dims = sorted(
        {
            int(r["dimension"])
            for runs in per_algorithm.values()
            for r in runs
            if r.get("dimension") is not None
        }
    )
    if len(found_dims) > 1:
        raise ValueError(f"{function!r} was run at dimensions {found_dims}; pass dim= to pick one.")
    if budgets is None:
        largest = max(
            max(int(r.get("n_evals") or 1), 1) for runs in per_algorithm.values() for r in runs
        )
        budget_values: Sequence[float] = np.unique(np.round(np.geomspace(1, largest, n_budgets)))
    else:
        budget_values = budgets
    table: dict[str, dict[str, Any]] = {}
    for name, runs in per_algorithm.items():
        offsets = None
        if error:
            minima = [_run_known_minimum(r) for r in runs]
            if any(m is None for m in minima):
                raise ValueError(
                    f"{function!r} has runs without a known minimum; pass error=False."
                )
            offsets = [m for m in minima if m is not None]  # all of them, after the check
        table[name] = fixed_budget(
            [r["trace"] for r in runs], budget_values, f_opt=offsets, quantiles=quantiles
        )
    return table


# ---------------------------------------------------------------------------
# Statistical comparison (SciPy)
# ---------------------------------------------------------------------------


def _check_scipy() -> None:
    if not SCIPY_AVAILABLE:
        raise ImportError(
            "statistical_comparison requires SciPy. Install with: pip install 'banana-bench[stats]'"
        )


def _holm(p_values: Sequence[float]) -> np.ndarray:
    """Holm (1979) step-down adjusted p-values (monotone, capped at 1)."""
    p = np.asarray(p_values, dtype=float)
    m = p.size
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(running, 1.0)
    return adjusted


def _per_function_metric(
    runner: "BenchmarkRunner", metric: str, multi_dim: set[str]
) -> dict[str, float]:
    """Mean ``metric`` per function, keyed ``"<function>/d<dim>"`` when it spans dimensions."""
    by_function: dict[str, list[float]] = {}
    for r in runner.results:
        if r.get("status") == "invalid_problem":
            continue  # never built, so it ran nowhere: not a data set
        label = str(r["function"])
        if label in multi_dim and r.get("dimension") is not None:
            label = f"{label}/d{int(r['dimension'])}"
        by_function.setdefault(label, [])
        if r.get("success") and metric in r and r[metric] is not None:
            by_function[label].append(float(r[metric]))
    return {fn: (float(np.mean(v)) if v else np.inf) for fn, v in by_function.items()}


def statistical_comparison(
    runners: Sequence["BenchmarkRunner"],
    metric: str = "error",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """
    Compare algorithms across functions with non-parametric tests (Demšar 2006).

    Each algorithm is summarized per function by the mean of ``metric`` over
    its successful runs (a function with no successful run counts as ``inf``,
    i.e. the worst). Functions are the "data sets" of Demšar's procedure; a
    function run at several dimensions gives one data set per dimension,
    labelled ``"<function>/d<dim>"``. Runs whose problem couldn't be built
    (``status="invalid_problem"``) are left out.

    - **Friedman test** (three or more algorithms) on per-function ranks, with
      the Iman–Davenport F correction Demšar recommends, average ranks, and the
      Nemenyi critical difference: two algorithms whose average ranks differ
      by more than ``critical_difference`` differ significantly.
    - **Wilcoxon signed-rank tests** for every pair, with Holm's step-down
      correction for multiple comparisons.

    Parameters
    ----------
    runners : sequence of BenchmarkRunner or of result lists
        At least two runners, benchmarked on the same functions.
    metric : str, default="error"
        Per-run result key to compare, lower is better (e.g. ``"error"``,
        ``"n_evals"``, ``"time"``).
    alpha : float, default=0.05
        Significance level (0.05 or 0.10 for the critical difference).

    Returns
    -------
    dict
        ``algorithms``, ``functions``, ``average_ranks``, ``friedman``
        (statistic, p-value, Iman–Davenport F and p-value; ``None`` for two
        algorithms), ``critical_difference`` (``None`` if unavailable),
        ``pairwise`` (list of dicts with ``a``, ``b``, ``statistic``,
        ``p_value``, ``p_holm``, ``significant``, ``better``), and ``report``,
        a formatted text summary.

    Raises
    ------
    ImportError
        If SciPy is not installed.
    ValueError
        If fewer than two runners are given or they share no function.
    """
    _check_scipy()
    from scipy import stats as _scipy_stats

    runners = _as_result_sets(runners)
    if len(runners) < 2:
        raise ValueError("statistical_comparison needs at least 2 runners.")
    names = [r.algorithm_name for r in runners]
    if len(set(names)) != len(names):
        raise ValueError("Every runner needs a distinct algorithm_name.")

    multi_dim = _multi_dimension_functions(runners)
    metrics = [_per_function_metric(r, metric, multi_dim) for r in runners]
    functions = sorted(set.intersection(*(set(m) for m in metrics)))
    if not functions:
        raise ValueError("The runners share no benchmarked function.")
    data = np.array([[m[fn] for m in metrics] for fn in functions], dtype=float)
    n, k = data.shape

    # Ranks per function (1 = best; ties get the average rank, as in Demšar).
    ranks = np.vstack([_scipy_stats.rankdata(row) for row in data])
    average_ranks = dict(zip(names, ranks.mean(axis=0).tolist(), strict=True))

    friedman = None
    critical_difference = None
    if k >= 3:
        chi2 = 12 * n / (k * (k + 1)) * (np.sum(ranks.mean(axis=0) ** 2) - k * (k + 1) ** 2 / 4)
        p_chi2 = float(_scipy_stats.chi2.sf(chi2, k - 1))
        denom = n * (k - 1) - chi2
        if denom > 0:
            f_stat = (n - 1) * chi2 / denom
            p_f = float(_scipy_stats.f.sf(f_stat, k - 1, (k - 1) * (n - 1)))
        else:  # every function ranks the algorithms identically
            f_stat, p_f = float("inf"), 0.0
        friedman = {
            "statistic": float(chi2),
            "p_value": p_chi2,
            "iman_davenport_f": float(f_stat),
            "iman_davenport_p": p_f,
        }
        q = _NEMENYI_Q.get(alpha)
        if q is not None and k <= len(q) + 1:
            critical_difference = float(q[k - 2] * np.sqrt(k * (k + 1) / (6 * n)))

    pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    raw_p: list[float] = []
    pairwise: list[dict[str, Any]] = []
    for i, j in pairs:
        diff = data[:, i] - data[:, j]
        both_inf = ~np.isfinite(data[:, i]) & ~np.isfinite(data[:, j])
        diff = np.where(both_inf, 0.0, diff)
        if np.all(diff == 0):
            stat, p = float("nan"), 1.0
        else:
            # An inf vs finite comparison has a well-defined sign but no magnitude;
            # signed ranks only need the order, so clip to a large finite value.
            finite_max = np.max(np.abs(diff[np.isfinite(diff)]), initial=1.0)
            diff = np.nan_to_num(diff, posinf=10 * finite_max, neginf=-10 * finite_max)
            res = _scipy_stats.wilcoxon(diff, zero_method="wilcox")
            stat, p = float(res.statistic), float(res.pvalue)
        raw_p.append(p)
        better = names[i] if np.median(diff) < 0 else names[j] if np.median(diff) > 0 else None
        pairwise.append(
            {"a": names[i], "b": names[j], "statistic": stat, "p_value": p, "better": better}
        )
    for entry, adjusted in zip(pairwise, _holm(raw_p), strict=True):
        entry["p_holm"] = float(adjusted)
        entry["significant"] = bool(adjusted < alpha)

    lines = [
        "=" * 78,
        f"Statistical comparison on {n} function(s), metric '{metric}' (lower is better)",
        "=" * 78,
        f"{'Algorithm':<30} | {'Average rank':>12}",
        "-" * 78,
    ]
    for name, rank in sorted(average_ranks.items(), key=lambda item: item[1]):
        lines.append(f"{name:<30} | {rank:>12.3f}")
    lines.append("-" * 78)
    if friedman is not None:
        lines.append(
            f"Friedman chi2 = {friedman['statistic']:.3f} (p = {friedman['p_value']:.3g}); "
            f"Iman-Davenport F = {friedman['iman_davenport_f']:.3f} "
            f"(p = {friedman['iman_davenport_p']:.3g})"
        )
        if critical_difference is not None:
            lines.append(f"Nemenyi critical difference (alpha={alpha}): {critical_difference:.3f}")
    else:
        lines.append("Friedman test needs at least 3 algorithms; showing pairwise tests only.")
    lines.append("-" * 78)
    lines.append(f"{'Pair':<40} | {'p (Holm)':>10} | Result")
    for e in pairwise:
        verdict = (
            f"{e['better']} better"
            if e["significant"] and e["better"]
            else "no significant difference"
        )
        lines.append(f"{e['a'] + ' vs ' + e['b']:<40} | {e['p_holm']:>10.3g} | {verdict}")
    lines.append("=" * 78)

    return {
        "algorithms": names,
        "functions": functions,
        "metric": metric,
        "alpha": alpha,
        "average_ranks": average_ranks,
        "friedman": friedman,
        "critical_difference": critical_difference,
        "pairwise": pairwise,
        "report": "\n".join(lines),
    }


# ---------------------------------------------------------------------------
# Center-bias test
# ---------------------------------------------------------------------------

#: The functions of Kudela's test set (2023, Table 1) that this package has:
#: optimum at or near the center of the box, except ``schwefel2_26`` (optimum near
#: 420.97 of [-500, 500]), which Kudela includes as a control. His quartic-with-noise
#: and two penalized functions aren't in the suite. None of these undercuts its
#: known minimum anywhere in the shifted region it's evaluated on (checked in
#: tests/test_analysis.py).
CENTER_BIAS_FUNCTIONS = (
    "sphere",
    "schwefel2_22",
    "schwefel1_2",
    "schwefel2_21",
    "rosenbrock",
    "step",
    "schwefel2_26",
    "rastrigin",
    "ackley",
    "griewank",
)

_CENTER_BIAS_ERROR_FLOOR = 1e-8


def center_bias_test(
    algorithm: Any,
    functions: Sequence[str] | None = None,
    dim: int | None = None,
    n_runs: int = 20,
    max_evals: Any | None = None,
    shift_fraction: float = 0.1,
    threshold: float = 10.0,
    seed: int | None = None,
    **algorithm_kwargs: Any,
) -> dict[str, Any]:
    """
    Kudela's center-bias test: does the algorithm only do well when the optimum
    is at the center of the search space?

    Most classic benchmark functions have their optimum at the origin, the center
    of a symmetric box. An algorithm that pulls its search toward the center
    (deliberately or through a flawed operator) looks excellent on them, and the
    advantage vanishes on real problems. Kudela (2022) showed several published
    methods do this, and his follow-up (2023) found 47 of 90 methods
    center-biased with this test.

    The test runs the algorithm on each function ``f`` and on ``f(x + s)``, with
    ``s`` equal to ``shift_fraction`` times each coordinate's range width, so the
    optimum moves by ``-s`` but stays inside the box. Search bounds are unchanged.
    For each function, the ratio is the mean error on the shifted function over
    the mean error on the original, with errors floored at 1e-8 as Kudela does.
    The statistic is the geometric mean of those ratios, which damps
    single-function flukes. An algorithm without center bias scores around 1, and
    a value above ``threshold`` (Kudela's 10) flags center bias.

    Parameters
    ----------
    algorithm : callable
        ``algorithm(func, bounds, **kwargs) -> (best_x, best_cost)``, as for
        ``BenchmarkRunner``. Each run is scored on the best value the algorithm
        actually evaluated (tracked, not reported), so a wrong report can't skew
        the test.
    functions : sequence of str, optional
        Names from ``BENCHMARK_SUITE``. Defaults to ``CENTER_BIAS_FUNCTIONS``.
        Only use functions that are defined, and don't undercut their known
        minimum, beyond their box: the shifted function is evaluated up to
        ``shift_fraction`` of the range outside it.
    dim : int, optional
        Dimension for every function (Kudela uses 30). Defaults to each
        function's ``default_dim``.
    n_runs : int, default=20
        Runs per function and variant (Kudela uses 20). Run ``i`` gets the same
        seed on both variants, so the comparison is paired.
    max_evals : int or callable, optional
        Evaluation budget per run, a count or a function of the dimension, as for
        ``BenchmarkRunner``. Kudela uses 50,000 at dimension 30.
    shift_fraction : float, default=0.1
        Shift as a fraction of each coordinate's range width. Must be in (0, 0.5)
        so a centered optimum stays inside the box.
    threshold : float, default=10.0
        Geometric-mean ratio above which the algorithm is reported center-biased.
    seed : int, optional
        Seeds the per-run seeds, which are set with ``np.random.seed`` before each
        run, as ``BenchmarkRunner`` does.
    **algorithm_kwargs
        Passed to the algorithm.

    Returns
    -------
    dict
        ``ratios``, ``unshifted_error`` and ``shifted_error`` (each
        ``{function: value}``), ``geometric_mean``, ``threshold``,
        ``center_biased`` and a printable ``report``.

    Examples
    --------
    >>> result = center_bias_test(my_optimizer, n_runs=5, max_evals=lambda d: 1000 * d)
    >>> print(result["report"])  # doctest: +SKIP
    """
    from .benchmarking import _resolve_budget
    from .metadata import get_function_info
    from .tracking import BudgetExhausted, TrackedFunction
    from .utils import normalize_bounds

    if not 0 < shift_fraction < 0.5:
        raise ValueError("shift_fraction must be in (0, 0.5).")
    if n_runs < 1:
        raise ValueError("n_runs must be at least 1.")
    names = list(functions) if functions is not None else list(CENTER_BIAS_FUNCTIONS)
    if not names:
        raise ValueError("center_bias_test needs at least one function.")
    from .problems import get_problem

    # The minimum at the dimension actually run: the registry's is the default
    # dimension's, which for schwefel2_26 or step at dim 30 is off by thousands.
    # Checked for every function before anything runs.
    known_minima: dict[str, float] = {}
    for name in names:
        d = dim or get_function_info(name)["default_dim"]
        known = getattr(get_problem(name, d, suite="scalar"), "known_minimum", None)
        if known is None:
            raise ValueError(
                f"{name!r} has no known minimum at dim={d}; center_bias_test needs one."
            )
        known_minima[name] = float(known)
    rng = np.random.default_rng(seed)
    run_seeds = [int(v) for v in rng.integers(0, 2**31 - 1, size=n_runs)]

    def mean_error(func: Any, bounds: Any, known_min: float, budget: int | None) -> float:
        errors = []
        for run_seed in run_seeds:
            np.random.seed(run_seed)
            tracked = TrackedFunction(func, max_evals=budget, record_trace=False)
            try:
                algorithm(tracked, bounds, **algorithm_kwargs)
            except BudgetExhausted:
                pass
            best = tracked.best_f
            error = np.inf if best is None else max(best - known_min, 0.0)
            errors.append(max(error, _CENTER_BIAS_ERROR_FLOOR))
        return float(np.mean(errors))

    unshifted: dict[str, float] = {}
    shifted: dict[str, float] = {}
    ratios: dict[str, float] = {}
    for name in names:
        info = get_function_info(name)
        d = dim or info["default_dim"]
        bounds = normalize_bounds(info["bounds"], d)
        box = np.asarray(bounds, dtype=float)
        shift = shift_fraction * (box[:, 1] - box[:, 0])
        base = info["function"]
        budget = _resolve_budget(max_evals, d)

        def shifted_func(x: Any, _f: Any = base, _s: Any = shift) -> float:
            return _f(np.asarray(x, dtype=float) + _s)

        known_min = known_minima[name]
        unshifted[name] = mean_error(base, bounds, known_min, budget)
        shifted[name] = mean_error(shifted_func, bounds, known_min, budget)
        ratios[name] = shifted[name] / unshifted[name]

    # A ratio is NaN only when both variants failed to evaluate anything (inf / inf);
    # that function carries no evidence either way, so it's left out. An infinite
    # ratio (only the shifted variant failed) is kept and makes the verdict biased.
    defined = [r for r in ratios.values() if not np.isnan(r)]
    with np.errstate(divide="ignore", invalid="ignore"):
        geometric_mean = float(np.exp(np.mean(np.log(defined)))) if defined else float("nan")
    center_biased = bool(geometric_mean > threshold)

    width = max(len("Function"), *(len(n) for n in names))
    lines = [
        "=" * 78,
        f"CENTER-BIAS TEST (Kudela 2022): shift = {shift_fraction:g} x range, {n_runs} runs",
        "=" * 78,
        f"{'Function':<{width}} | {'Mean error':>12} | {'Shifted':>12} | {'Ratio':>10}",
        "-" * 78,
    ]
    for name in names:
        lines.append(
            f"{name:<{width}} | {unshifted[name]:>12.4g} | {shifted[name]:>12.4g} | "
            f"{ratios[name]:>10.3g}"
        )
    lines.append("-" * 78)
    if np.isnan(geometric_mean):
        verdict = "inconclusive: the algorithm evaluated nothing on any function"
    elif center_biased:
        verdict = f"CENTER-BIASED (> {threshold:g}): results depend on the optimum being centered"
    else:
        verdict = f"no center bias detected (<= {threshold:g})"
    lines.append(f"Geometric mean ratio: {geometric_mean:.3g}, {verdict}")
    lines.append("=" * 78)

    return {
        "functions": names,
        "ratios": ratios,
        "unshifted_error": unshifted,
        "shifted_error": shifted,
        "geometric_mean": geometric_mean,
        "threshold": threshold,
        "center_biased": center_biased,
        "shift_fraction": shift_fraction,
        "n_runs": n_runs,
        "report": "\n".join(lines),
    }
