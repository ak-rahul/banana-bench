# API Reference

This document provides detailed API documentation for the core components of `banana-bench`.

## Core Components

### `BenchmarkRunner`

The `BenchmarkRunner` class is the main engine for systematically testing optimization algorithms.

```python
from bananabench import BenchmarkRunner
```

#### Constructor

```python
BenchmarkRunner(
    algorithm: Callable,
    algorithm_name: Optional[str] = None,
    n_runs: int = 1,
    seed: Optional[int] = None,
    verbose: bool = True,
    show_progress: bool = True,
    n_jobs: int = 1,
    max_evals: Optional[Union[int, Callable[[int], int]]] = None,
    record_trace: bool = False,
    verify: bool = True,
    instances: Optional[Union[bool, InstanceSpec]] = None,
)
```

**Parameters:**
- `algorithm`: Callable with signature `func(f, bounds, **kwargs) -> (best_x, best_cost)`. `f` is a
  `TrackedFunction` (see `tracking` below) that counts evaluations and enforces `max_evals`.
- `algorithm_name`: String name for the report.
- `n_runs`: Number of independent runs per function (default: 1).
- `seed`: Random seed for reproducibility.
- `verbose`: Print progress to stdout.
- `show_progress`: Show tqdm progress bars (default: True).
- `n_jobs`: Number of parallel jobs.
  - `None` or `1`: Serial execution.
  - `-1`: Use all available CPU cores.
  - `int > 1`: Use specific number of cores.
- `max_evals`: Evaluation budget per run, a fixed count or a function of the dimension
  (`lambda d: 10_000 * d`). When the algorithm reaches it, the runner catches `BudgetExhausted` and
  scores the best point evaluated so far (`status="budget_exhausted"`, still a success), so
  algorithms don't need to handle the budget. `None` (default) means unlimited.
- `record_trace`: Store each run's best-so-far `trace` (`[[evaluation, best], ...]`) and
  `first_cost`, which `analysis` needs for data profiles, ERT and runtime ECDFs.
- `verify`: Re-evaluate the function at the reported `best_x` (not counted against the budget) and
  score that value. The algorithm's own figure is kept as `reported_cost`, and `cost_mismatch` is
  `True` when the two disagree. `verify=False` scores reported costs unchecked (the pre-0.4.0
  behavior).
- `instances`: Run on problem instances instead of the plain functions. `True` shifts the optimum;
  `InstanceSpec(rotate=False, offset=False, split="train", ids=None, margin=0.2)` also rotates
  and offsets, and picks the split. Run `r` uses instance `r` unless `ids` says otherwise; `ids`
  needs at least `n_runs` entries, checked when the runner is built. See `instances` below.

Whatever `verify` is set to, a `best_x` without exactly `dim` entries, or containing NaN or inf, and
a `best_cost` that isn't a finite number, give `status="invalid_result"` instead of a score. A
`best_x` outside the search bounds is still scored, but gets `out_of_bounds=True`, because it
isn't comparable with in-bounds results. `print_summary` warns about such runs.

**Per-run result keys** (`runner.results`): `function`, `dimension`, `algorithm`, `run`, `status`
(`success`, `budget_exhausted`, `failed`, `invalid_result`, `invalid_problem`, `exception`),
`success`, `best_cost`, `reported_cost`, `cost_mismatch`, `out_of_bounds`, `known_minimum`, `error`,
`distance_to_optimum`, `n_evals`, `max_evals`, `time`, with `record_trace` also `trace`,
`trace_best_x` and `first_cost`, and with `instances` also `instance` and `split`. Failed runs
carry only the keys that apply; `known_minimum` is on every run whose problem could be built.
`invalid_problem` means the problem couldn't be built at the requested dimension (or instance),
and fails that function only. For a problem with no known minimum, `error` and
`distance_to_optimum` are `None` and runs are compared on `best_cost`.

#### Methods

**`run_suite(functions=None, dimensions=None, **kwargs)`**

Run the benchmark suite on selected functions.

- `functions`: List of function names (e.g., `['sphere', 'ackley']`) or `ScalarProblem`s, mixed
  freely. If None, runs all 70+ functions.
- `dimensions`: Dictionary mapping function names to custom dimensions (e.g., `{'sphere': 10}`).
- `**kwargs`: Additional arguments passed to your optimization algorithm.

**Returns:** A list of per-function aggregate dictionaries (`error_mean`/`_std`/`_min`/`_max`,
`time_mean`, `n_evals_mean`, `n_budget_exhausted`, `n_cost_mismatch`, `n_out_of_bounds`,
`success_rate`, ...).

**`save_results(filepath, format='csv', metadata=True)`**

Save benchmark results to a file.
- `format`: 'csv' or 'json'.
- `metadata`: also write `runner.metadata()` beside the results as `<name>.meta.json`.

**`metadata()`**

The provenance of this runner's results: `results_format_version`, `created` (UTC),
`banana_bench_version`, NumPy and Python versions, platform, the runner's settings (algorithm,
seed, runs, budget, verification, instances) and each problem's description and provenance.

**`load_results(filepath) -> (results, metadata)`** (module-level, `from bananabench import
load_results`)

Read results written by either runner's `save_results`. `metadata` is the sidecar's content, or
`None` when there is none. The `analysis` adapters accept the returned list wherever they take a
runner.

A run mixing successes and failures saves correctly under either format — a failed run's result
dict has fewer keys than a successful one's, and the CSV writer accounts for that (blank cells for
keys a given row doesn't have) rather than requiring every row to share one key set. Traces
(`record_trace=True`) are kept in JSON output only, since they don't fit a CSV cell.

**`get_summary_stats()`**

Returns a dictionary containing aggregate statistics (mean error, success rate, etc.).

### `Wrappers`

Wrappers modify the behavior of benchmark functions. They follow the decorator pattern and are callable like normal functions.

**`NoisyFunction(func, noise_type='gaussian', scale=0.1, seed=None)`**
- `func`: The benchmark function to wrap.
- `noise_type`: 'gaussian' (normal distribution) or 'uniform'.
- `scale`: Standard deviation (for gaussian) or half-width (for uniform).
- `seed`: Integer seed for reproducible noise. Uses a local random number generator.

**`ShiftedFunction(func, shift)`**
- `func`: The benchmark function to wrap.
- `shift`: List or array of shift values. Must match function dimension.
  - New global minimum location: $x^* + \text{shift}$

**`RotatedFunction(func, matrix)`**
- `func`: The benchmark function to wrap.
- `matrix`: An orthogonal rotation matrix ($n \times n$).
  - Evaluates $f(M \cdot x)$.

**Composing wrappers**: since each one just takes `Callable[[np.ndarray], float]` (including
another wrapper instance), they stack by nesting —
`NoisyFunction(RotatedFunction(ShiftedFunction(f, shift), matrix), scale=0.05)`. Nesting order
changes the result (a shift applied before vs. after a rotation are different transforms); see
`USER_GUIDE.md`'s "Composing Wrappers" for the exact semantics.

### `MOBenchmarkRunner`

The multi-objective counterpart to `BenchmarkRunner`, run against
`bananabench.multiobjective.MO_SUITE` (ZDT and DTLZ). A multi-objective algorithm returns a whole
Pareto-front approximation rather than a single best cost, so quality is measured against the true
front via IGD and hypervolume (any number of objectives).

```python
from bananabench import MOBenchmarkRunner
```

#### Constructor

```python
MOBenchmarkRunner(
    algorithm: Callable,
    algorithm_name: Optional[str] = None,
    seed: Optional[int] = None,
    verbose: bool = True,
    n_objectives: Optional[int] = None,
    max_evals: Optional[Union[int, Callable[[int], int]]] = None,
)
```

**Parameters:**
- `algorithm`: Callable with signature `func(f, bounds, n_objectives, **kwargs) -> (X, F)`, where
  `X` is an `(n_points, dim)` array of decision vectors and `F` is the corresponding
  `(n_points, n_objectives)` array of objective values.
- `algorithm_name`: String name for the report.
- `seed`: Random seed for reproducibility.
- `verbose`: Print progress to stdout.
- `n_objectives`: Number of objectives M for DTLZ problems (default 3). ZDT is always bi-objective;
  passing another value for a ZDT problem raises `ValueError`.
- `max_evals`: Evaluation budget per run, as for `BenchmarkRunner`. A run that reaches it is scored
  on the non-dominated set of every objective vector it evaluated (`status="budget_exhausted"`).
- `verify`: Re-evaluate the problem at every returned decision vector in `X` (not counted against
  the budget) and score those objective values, not the reported `F`. `n_mismatched` counts the
  points whose reported objectives disagreed. This costs one evaluation per returned point.
  `verify=False` scores `F` unchecked and ignores `X`.

#### Methods

**`run_suite(functions=None, dimensions=None, **kwargs)`**

Run the algorithm across multiple multi-objective problems.

- `functions`: List of function names (e.g., `['zdt1', 'dtlz2']`). If None, runs every problem in
  `MO_SUITE`.
- `dimensions`: Dictionary mapping function names to custom dimensions.
- `**kwargs`: Additional arguments passed to your optimization algorithm.

**Returns:** A list of result dictionaries. On success: `status` (`"success"` or
`"budget_exhausted"`), `success=True`, `n_objectives`, `igd`, `hypervolume`, `n_solutions`,
`n_nondominated`, `n_mismatched` (`None` without verification), `n_evals`, `max_evals`, and
`time`. If your algorithm raises for a given function, that function's dict instead carries
`status="exception"`, `success=False`, and `error_message` — one failing function doesn't abort
the rest of the suite. An `F` that isn't `(n_points, n_objectives)`, an `X` that doesn't match it,
or non-finite objective values give `status="invalid_result"` with an `error_message`. A size or
objective count the problem can't take, such as a DTLZ dimension below `n_objectives` or a ZDT
problem asked for three objectives, gives `status="invalid_problem"` for that function only.

**`run_single(function_name, dim=None, reference_point=None, **kwargs)`**

Run the algorithm on a single problem. `reference_point` overrides the default hypervolume
reference point (1.1x the true front's per-objective max). Isolates an exception from your
algorithm into a failure result dict rather than raising, matching `BenchmarkRunner.run_single`.

**`save_results(filepath, format='csv')`**

Save every result so far as `'csv'` or `'json'`, as `BenchmarkRunner.save_results` does. The CSV
header is the union of keys across all results, so a suite mixing successes and failures still
saves.

**`get_summary_stats()`**

Summary over successful runs: `n_results`, `n_successful`, `success_rate`, `igd_mean`,
`igd_median`, `igd_std`, `igd_min`, `igd_max`, `time_total`, `time_mean`, `n_evals_mean`,
`n_budget_exhausted`. There's no mean hypervolume: each problem has its own reference point, so
hypervolumes from different problems aren't comparable. Compare them per problem instead.

### Extended Modules

These modules are imported eagerly (`bananabench.analysis`, `.audit`, `.baselines`, `.cec`,
`.constraints`, `.engineering`, `.export`, `.g_suite`, `.generators`, `.gradients`, `.instances`,
`.multiobjective`, `.plotly_viz`, `.problems`, `.provenance`, `.tracking`). Nearly all need nothing
beyond NumPy; `generators.load_gnbg_mat` needs SciPy. `plotly_viz` degrades gracefully if `plotly` is not installed
(`pip install 'banana-bench[interactive]'`), and `analysis.statistical_comparison` needs SciPy
(`pip install 'banana-bench[stats]'`).

**`tracking` — evaluation counting and budgets**
- `TrackedFunction(func, max_evals=None, record_trace=True)`: wraps any objective and returns
  exactly `func(x)`. Attributes: `n_evals`, `best_f`, `best_x` (a copy), `first_f`, `budget_left`,
  and `trace`, an `(k, 2)` array of `[evaluation_index, best_so_far]` holding the first evaluation
  and every strict improvement. NaN/inf values count as evaluations but never as improvements.
  `reset()` clears it. Picklable, and composes with `wrappers`/`cec`.
- `BudgetExhausted`: raised instead of performing evaluation `max_evals + 1`.

**`analysis` — comparing solvers across problems**
- `performance_profile(costs, taus=None) -> (taus, {solver: rho})`: Dolan & Moré (2002).
  `costs` is `{solver: {problem: cost}}`, lower is better; `inf`/missing means failure.
- `data_profile(histories, dims, tau=1e-3, f_lowest=None, alphas=None) -> (alphas, {solver: d})`:
  Moré & Wild (2009). `histories` is `{solver: {problem: (f_x0, trace)}}`; the convergence test is
  `f(x0) - f(x) >= (1 - tau)(f(x0) - f_L)`, and budgets are in simplex gradients (`n + 1`
  evaluations).
- `expected_running_time(evals_to_target, total_evals)`: COCO's aRT. All evaluations of
  unsuccessful runs plus the runtimes of successful runs, divided by the number of successes.
- `runtime_ecdf(histories, f_opt, targets=None, dims=None, budgets=None)`: fraction of
  (problem, target) pairs solved within each budget. Defaults to `COCO_TARGETS` (51 targets from
  1e2 to 1e-8), with evaluations per dimension when `dims` is given.
- `evaluations_to_target(trace, target)`: first evaluation whose best-so-far is `<= target`
  (`inf` if never).
- Adapters for `BenchmarkRunner(record_trace=True)` output: `histories_from_runners(runners) ->
  (histories, f_opt, dims)` (each function/run pair is one problem instance, keyed
  `"<function>#<run>"`; `"<function>/d<dim>#<run>"` when a function ran at several dimensions,
  and a `~2`, `~3`... suffix on a repeated key, so no run replaces another),
  `ert_from_runners(runners, target=1e-8)`, and `performance_profile_from_runners(runners,
  target=1e-8)`. Each accepts runners or result lists (from `load_results`).
- Fixed-budget analysis: `best_so_far_at(trace, budget)`, `fixed_budget(traces, budgets,
  f_opt=None, quantiles=(0.25, 0.5, 0.75))` returning `budgets`, `mean`, `quantiles`, `values`
  and `n_runs`, and `fixed_budget_from_runners(runners, function, budgets=None, error=True,
  quantiles=..., n_budgets=20, dim=None)` returning one such table per algorithm (`dim` is
  required when the function ran at several dimensions). Plot it with
  `visualization.plot_fixed_budget(table, quantile_band=(0.25, 0.75), log_x=True, log_y=True)`.
- `statistical_comparison(runners, metric="error", alpha=0.05) -> dict`: Demšar (2006).
  - Average ranks, the Friedman test with the Iman–Davenport correction, and the Nemenyi critical
    difference (3 or more algorithms).
  - Pairwise Wilcoxon signed-rank tests with Holm's correction.
  - Each function is one data set; a function run at several dimensions gives one per dimension
    (`"<function>/d<dim>"`).
  - Returns structured results plus a text `report`.
- `center_bias_test(algorithm, functions=None, dim=None, n_runs=20, max_evals=None,
  shift_fraction=0.1, threshold=10.0, seed=None, **kwargs) -> dict`: Kudela's (2022) test for
  an algorithm that only does well because the optimum is at the center of the box.
  - Runs the algorithm on each function and on `f(x + s)`, with `s` equal to `shift_fraction`
    times the range width. The optimum moves but stays inside the box, and the bounds don't
    change.
  - Per function, the ratio is the shifted mean error over the unshifted one (errors floored at
    1e-8). The verdict uses the geometric mean of the ratios: above `threshold` (Kudela's 10) is
    `center_biased=True`.
  - Scores the best value each run actually evaluated, not its report. Runs share seeds across
    the two variants.
  - `CENTER_BIAS_FUNCTIONS` is the default set: the 10 functions of Kudela's test set that the
    suite has, including `schwefel2_26` as an off-center control.
  - Returns `ratios`, `unshifted_error`, `shifted_error`, `geometric_mean`, `center_biased` and a
    text `report`.

**`cec` — CEC-style composition framework**
- `CECFunction(base_func, shift_vector=None, rotation_matrix=None, bias=0.0)`: wraps any
  callable — the bundled suite or your own function, `base_func` isn't restricted to
  `bananabench`'s functions — with an optional shift, rotation, and additive bias, evaluated as
  `base_func(rotation @ (x - shift)) + bias`. See `examples/09_cec_style_composition.py` for
  wrapping/composing a user-defined function this way.
- `CECCompositionFunction(functions, sigma, biases)`: combines several `CECFunction` instances
  into a single weighted composition, a hallmark of the CEC 2017/2020 benchmark suites.

**`problems` — one interface for every problem**
- `Problem(name, function, bounds, dim=None, properties=None, provenance=None, description=None)`:
  base class with `kind`, `dim`, a read-only `(dim, 2)` `bounds` array, `lower`/`upper`,
  `properties` (frozenset), `provenance`, `evaluate(x)`/`__call__`, and `to_dict()`.
- `ScalarProblem(..., known_minimum=None, optimal_points=None)`: one objective; `optimal_point` is
  the first minimizer. Wrap any function in one to give it bounds, a minimum and a provenance.
- `ConstrainedProblem(..., n_inequality, n_equality, known_minimum=None, optimal_points=None)`:
  `evaluate(x) -> (f, g, h)`, as `g_suite` and `engineering` return.
- `MultiObjectiveProblem(..., n_objectives, front=None)`: `evaluate(x)` returns the objective
  vector; `pareto_front(n_points=200)` samples the true front when one is known.
- `get_problem(name, dim=None, *, suite=None, n_objectives=None)` builds a registered problem;
  `list_problems(suite=None, kind=None)` lists names. `SUITES` is `("scalar", "constrained",
  "engineering", "multiobjective")`.

**`provenance` — where a problem comes from**
- `Provenance(sources=(), cross_checks=(), minimum_status="unknown", notes="")`: frozen record;
  `to_dict()`. `MINIMUM_STATUSES` lists the statuses, strongest first: `certified`, `proven`,
  `by-construction`, `analytic`, `documented`, `best-known`, `unknown`.
- `metadata.get_provenance(name)` gives a scalar function's record.

**`audit` — correctness checks for any problem**
- `audit_problem(problem, *, n_samples=2000, seed=0, extend=0.0, rtol=1e-9, feasibility_tol=1e-6)
  -> AuditReport`. `problem` is a `Problem` or a registered name.
- `AuditReport`: `passed`, `failures`, `warnings`, `report["check_name"]`, `to_dict()`, and a
  table from `print(report)`. Each `AuditCheck` has `name`, `status` (`pass`, `fail`, `warn`,
  `skip`), `message` and `details`.

**`instances` — shifted, rotated and offset instances**
- `make_instance(problem, instance_id, *, rotate=False, offset=False, split="train", margin=0.2,
  dim=None, force=False) -> ScalarProblem`: `f(R(x - o) + x*) + c`, with `o` uniform in the box
  shrunk by `margin`, `R` Haar-random (Mezzadri 2007), and `c` in [-1000, 1000] in steps of 0.25.
  The same arguments always give the same instance; `train` and `test` never overlap.
  `instance_id` must be a non-negative integer. A problem passed directly to
  `BenchmarkRunner` keeps its `instance` and `split` in the results.
- `make_instances(problem, instance_ids, **kwargs)`, `InstanceSpec`,
  `instance_rng(name, dim, instance_id, split)`, `random_rotation(dim, rng)`.
- `INSTANCE_SAFE_FUNCTIONS`: the functions whose minimum is global on all of R^n, so moving it
  keeps it the minimum. A problem qualifies only if it evaluates the registry's own function of
  that name; anything else needs `force=True`.

**`generators` — the GNBG landscape generator**
- `GNBG(min_positions, sigmas, h=1.0, mu=0.0, omega=0.0, lambdas=1.0, rotations=None,
  bounds=(-100, 100), *, name="gnbg", max_evals=None, acceptance_threshold=None, ...)`:
  `f(x) = min_k {sigma_k + (T(R_k (x - m_k))^T H_k T(R_k (x - m_k)))^lambda_k}` (Gandomi et al.
  2023). A `ScalarProblem` with `known_minimum = min(sigmas)`; `evaluate_batch(X)`,
  `component_values(x)`, `parameters()`.
- `random_gnbg(dim, n_components=1, seed=0, split="train", ...)`: a random instance from the
  paper's parameter ranges.
- `load_gnbg_mat(path, name=None, *, check=True)`: an official competition `.mat` file (needs
  SciPy).
- `gnbg_transform(y, mu, omega)`, `gnbg_rotation(theta)` (the paper's Algorithm 1).

**`baselines` — reference algorithms**
- `random_search(func, bounds, max_evals=None, seed=None)` and
  `one_plus_one_es(func, bounds, max_evals=None, seed=None, sigma0=0.2, min_sigma=1e-12)`. Both
  return `(best_x, best_f)`, use `max_evals` or the tracked function's budget, and stop on
  `BudgetExhausted`. The ES accepts an equally good offspring but counts only strict
  improvements as successes, and caps its step size at `max(1, sigma0)` box widths.

**`export` — interoperability**
- `to_iohprofiler(runs, directory, *, suite="banana-bench", algorithm_info="", ids=None) ->
  list[Path]`: IOHprofiler files (format `IOH_FORMAT_VERSION`), one folder per algorithm. Runs
  need `record_trace=True`.
- `function_ids(names)`: the function ids it uses (registry position, user problems from 1001).

**`g_suite` — constrained G-function suite**
- `g01(x)` ... `g24(x)`: the complete classic G-suite (all 24 problems) from the 2006 CEC Special
  Session on Constrained Real-Parameter Optimization. Each returns
  `(objective, inequality_violations, equality_violations)` as `(float, np.ndarray, np.ndarray)`.
  `g20`'s documented "best known" point is itself acknowledged as slightly infeasible in the
  source report — treat its `known_minimum` as indicative, not a strict target.
- `G_SUITE`: registry dict keyed by function name, with `function`, `dim`, `n_inequality`,
  `n_equality`, `known_minimum` and `bounds` (one `(min, max)` per variable, from the CEC 2006
  report). `get_problem(name, suite="constrained")` adds the best-known point and provenance.
- `get_g_function_list()`: registry accessor, analogous to `get_mo_function_list()`.

**`engineering` — classic engineering design suite**
- `spring_design(x)`, `pressure_vessel(x)`, `welded_beam(x)`, `gear_train(x)`: four widely-used
  mechanical/structural design benchmarks (tension/compression spring, pressure vessel, welded
  beam, gear train), each from its own original paper rather than a shared suite report — see
  `bananabench.engineering`'s module docstring and each function's docstring for sources. Follows
  `g_suite`'s convention: each returns `(objective, inequality_violations, equality_violations)`
  as `(float, np.ndarray, np.ndarray)`; none of the four has an equality constraint.
  `gear_train` has no constraints at all beyond its box bounds.
- `ENGINEERING_SUITE`: registry dict keyed by function name, with the same keys as `G_SUITE`
  plus `optimal_point`, `minimum_status` and `sources`.
- `get_engineering_function_list()`: registry accessor, analogous to `get_g_function_list()`.

**`constraints` — feasibility-comparison helper for the G-suite/engineering suites**
- `feasibility_compare(a, b, tol=1e-6) -> int`: ranks two
  `(objective, inequality_violations, equality_violations)` results (the return shape of every
  `g_suite`/`engineering` function) using Deb (2000)'s feasibility rule — feasible beats infeasible,
  then lower objective among feasible pairs, then smaller total violation among infeasible pairs.
  Returns `-1` if `a` is preferred, `1` if `b` is preferred, `0` on an exact tie. `BenchmarkRunner`
  assumes a scalar cost, so it doesn't fit this tuple shape directly — use this to rank results from
  the constrained suites instead of hand-rolling the comparison.
- `is_feasible(inequality_violations, equality_violations=(), tol=1e-6) -> bool`: `True` iff every
  inequality entry is `<= tol` and every equality entry's absolute value is `<= tol`.
- `constraint_violation(inequality_violations, equality_violations=(), tol=1e-6) -> float`: total
  violation magnitude — the sum of each violated inequality's positive excess plus each violated
  equality constraint's absolute deviation from zero. `0.0` exactly when `is_feasible` is `True`.

**`multiobjective` — ZDT, DTLZ and WFG multi-objective suites**
- `zdt1(x)` ... `zdt4(x)`, `zdt6(x)`: the five real-valued ZDT problems (ZDT5 is binary-encoded and
  not included). Each returns a 2-element objective array `[f1, f2]` (both minimized) instead of a
  single float.
- `dtlz1(x, n_objectives=3)` ... `dtlz7(x, n_objectives=3)`: the DTLZ suite (Deb, Thiele, Laumanns
  & Zitzler 2005), for any number of objectives M >= 2, with `n = M + k - 1` variables
  (`k` = 5 for DTLZ1, 10 for DTLZ2–6, 20 for DTLZ7). `dtlz4` also takes `alpha=100`.
- `wfg1(x, n_objectives=3, k=None)` ... `wfg9(...)`: the WFG toolkit problems (Huband,
  Hingston, Barone & While 2006), for any M >= 2. `k` position parameters (default
  `wfg_default_k(M)`: 4 for M = 2, else `2(M - 1)`), `l = n - k` distance parameters (default
  `WFG_DEFAULT_L = 20`; even for WFG2/3), and variable `i` in `[0, 2i]`.
  `wfg_optimal_solution(name, positions, n_objectives=3, dim=None, k=None)` returns a
  Pareto-optimal `x` for position values in `[0, 1]^k`.
- `ZDT_SUITE`, `DTLZ_SUITE`, `WFG_SUITE`, `MO_SUITE` (all three) and `SCALABLE_OBJECTIVE_SUITE`
  (DTLZ and WFG). Entries have `function`, `n_objectives`, `default_dim`, `bounds` (a
  `dim -> [(min, max), ...]` callable) and `properties`; DTLZ entries also have `k` and
  `optimal_distance_value`. `get_mo_provenance(name)` gives each problem's provenance.
- `get_mo_function_list()`, `get_mo_bounds(name, dim=None, n_objectives=None)`,
  `get_mo_default_dim(name, n_objectives=None)`, `get_mo_n_objectives(name, n_objectives=None)`,
  `get_mo_function(name, n_objectives=None)`: registry accessors. `get_mo_function` binds M for
  DTLZ and WFG.
- `get_pareto_front(name, n_points=200, n_objectives=None)`: a sample of the true Pareto front, for
  use as the reference front in quality indicators. For DTLZ5/6 with M >= 4 and WFG3 with M >= 3
  it is the degenerate part of the front only (Ishibuchi, Masuda & Nojima 2016).
- `das_dennis(n_objectives, n_partitions)`: Das–Dennis uniform points on the simplex,
  `C(H + M - 1, M - 1)` of them.
- `igd(front, reference_front)`: Inverted Generational Distance between an approximation front and
  the true front (lower is better).
- `hypervolume(front, reference_point, method="auto", n_samples=100_000, seed=None)`: hypervolume
  indicator for any number of objectives (higher is better).
  - `"exact"` uses a sweep for 2 objectives, slicing for 3, and WFG (While, Bradstreet & Barone 2012)
    beyond that.
  - `"monte_carlo"` gives a seeded estimate.
  - `"auto"` is exact except for more than 100 points in 4+ objectives.
- `non_dominated_front(points)`: filters a point set down to its Pareto-non-dominated subset.

**`gradients` — finite-difference gradient estimation**
- `approximate_gradient(func, x, method='central', epsilon=1e-8)`: estimates the gradient of a
  black-box function via `'forward'`, `'backward'`, or `'central'` finite differences.
- `GradientWrapper(func, method='central', epsilon=1e-8)`: equips a black-box function with
  `.gradient(x)` and `.fun_and_grad(x)` methods (useful as a SciPy `jac`), and tracks
  `.evaluations` / `.grad_evaluations` counts.

**`plotly_viz` — interactive Plotly visualizations** (requires `plotly`)
- `plot_surface_interactive(func, bounds, resolution=100, log_scale=False, show=True)`: interactive
  3D surface plot of a 2D function.
- `plot_contour_interactive(func, bounds, resolution=100, log_scale=False, show=True)`: interactive
  2D contour plot.
- Both raise `ImportError` with an install hint if `plotly` is not available.

### Command-line interface

The `banana-bench` entry point (equivalently `python -m bananabench`) supports `--list`, `--info
FUNCTION` (documentation, metadata and provenance), `--metadata FUNCTION`, `--audit FUNCTION`
(runs `audit_problem`, with `--samples N`, `--seed S` and `--output FILE` for a JSON report, and
exits with status 1 if a check fails; it looks the name up in every suite unless `--suite` is
given), and `--function FUNCTION --values ...` / `--input FILE.csv
--output results.json`. All of these accept `--suite {scalar,constrained,engineering,multiobjective}`
(default `scalar`) to resolve the function name against `BENCHMARK_SUITE`, `g_suite.G_SUITE`
(`g01`-`g24`), `engineering.ENGINEERING_SUITE` (`spring_design`, `pressure_vessel`, `welded_beam`,
`gear_train`), or `multiobjective.MO_SUITE` (`zdt1`-`zdt4`, `zdt6`, `dtlz1`-`dtlz7`,
`wfg1`-`wfg9`)
respectively. Evaluation output is shaped per suite: `scalar` returns a plain number,
`constrained`/`engineering` return
`{"objective": ..., "inequality_violations": [...], "equality_violations": [...]}`, and
`multiobjective` returns `{"objectives": [f1, ..., fM]}`. `--objectives M` sets the number of
objectives for DTLZ and WFG problems (default 3); it's only valid with `--suite multiobjective`, and ZDT
problems reject anything but 2. `--version` prints the installed version.
Run `banana-bench --help` for the full flag reference and examples.

```bash
banana-bench --list --suite constrained
banana-bench --function g01 --suite constrained --values 1 1 1 1 1 1 1 1 1 3 3 3 1
banana-bench --function spring_design --suite engineering --values 0.05 0.25 2.0
banana-bench --function zdt1 --suite multiobjective --values 0.5 0 0
banana-bench --function dtlz2 --suite multiobjective --objectives 3 --values 0.5 0.5 0.5 0.5
banana-bench --audit rastrigin
banana-bench --audit wfg4 --objectives 4
```

### `quick_benchmark`

A helper function for rapid testing without creating a class instance.

```python
from bananabench import quick_benchmark

results = quick_benchmark(
    my_optimizer,
    function_names=['sphere', 'ackley'],
    n_runs=5,
    max_evals=lambda d: 1000 * d,  # optional; verify=True by default, as for BenchmarkRunner
    max_iter=100,
)
```

### `compare_algorithms(runners)`

Builds a side-by-side text comparison table across multiple already-benchmarked
`BenchmarkRunner` instances (each must have had `run_suite()` called at least once), ranked by
mean error ascending, with mean evaluations per run alongside error and time. An algorithm with
zero successful runs sorts last rather than raising. Raises `ValueError` if fewer than two runners
are given. For significance tests rather than a table, see `analysis.statistical_comparison`.

```python
from bananabench import BenchmarkRunner, compare_algorithms

runner_a = BenchmarkRunner(algo_a, algorithm_name='AlgoA')
runner_a.run_suite(functions=['sphere', 'ackley'])
runner_b = BenchmarkRunner(algo_b, algorithm_name='AlgoB')
runner_b.run_suite(functions=['sphere', 'ackley'])

print(compare_algorithms([runner_a, runner_b]))
```

## Utility Functions

### Bounds & Geometry

**`normalize_bounds(bounds, dim)`**
Converts various bound formats into a standard list of `(min, max)` tuples: a single `(min, max)`
replicated across `dim` dimensions, or an explicit per-dimension list of length `dim`. Raises
`ValueError` for anything else, rather than guessing — e.g. an explicit bounds list whose length
doesn't match `dim`.

**`check_bounds(point, bounds)`**
Returns `True` if point is within bounds.

**`clip_to_bounds(point, bounds)`**
Constrains a point to lie within the specified bounds.

**`generate_random_point(bounds, method='uniform')`**
Generates a random point within bounds. Methods: `'uniform'`, `'normal'`, `'center_biased'`.

### Metadata Access

**`get_all_functions()`**
Returns a list of all available function names.

**`get_function_info(name)`**
Returns a dictionary with keys: `function`, `properties`, `bounds`, `default_dim`, `known_minimum`, `optimal_point`.
`properties` is a list of tags such as `continuous`/`discontinuous`, `differentiable`/`non-differentiable`,
`separable`/`non-separable`, `scalable`, and `unimodal`/`multimodal`/`convex`/`non-convex` where established.

**`query_functions(separable=None, scalable=None, differentiable=None, continuous=None, unimodal=None, convex=None)`**
Finds function names by combining `properties` tags declaratively instead of hand-filtering
`BENCHMARK_SUITE` yourself — e.g. `query_functions(separable=False, unimodal=False, scalable=True)`
returns every non-separable, multimodal, scalable function. Each parameter is `True`/`False`/`None`
(don't filter on that axis); a function carrying neither tag on a requested axis (modality/convexity
aren't always asserted — see `get_function_info`) matches neither `True` nor `False` for it. `scalable`
has no opposite tag in the schema, so `scalable=False` means the tag's *absence* (fixed-dimension).
Scoped to the scalar suite only — `g_suite`/`engineering`/`multiobjective` don't carry this schema.

## Type Hints

The package is fully typed. You can import types for static analysis:

```python
from typing import Callable, List, Tuple
import numpy as np

OptimizerType = Callable[
    [Callable[[np.ndarray], float], List[Tuple[float, float]]],
    Tuple[np.ndarray, float],
]
```
