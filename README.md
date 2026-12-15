# banana-bench

[![PyPI version](https://img.shields.io/pypi/v/banana-bench)](https://pypi.org/project/banana-bench/)
[![Python](https://img.shields.io/pypi/pyversions/banana-bench)](https://pypi.org/project/banana-bench/)
[![Downloads](https://pepy.tech/badge/banana-bench)](https://pepy.tech/project/banana-bench)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/ak-rahul/banana-bench/blob/main/LICENSE.md)
[![Build Status](https://github.com/ak-rahul/banana-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/ak-rahul/banana-bench/actions/workflows/ci.yml)
[![Docs](https://app.readthedocs.org/projects/banana-bench/badge/?version=latest)](https://banana-bench.readthedocs.io/en/latest/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

A comprehensive collection of 70+ standard mathematical benchmark functions for testing and evaluating optimization algorithms.

> **Why "banana-bench"?** Rosenbrock's function — one of the most famous test functions in
> optimization, and part of this suite (`rosenbrock`) — is nicknamed the "banana function" for its
> curved, banana-shaped valley. This is the bench you run your optimizer through.

## 📚 Documentation

Full documentation is published at **[banana-bench.readthedocs.io](https://banana-bench.readthedocs.io/)**, built from the sources in the `docs/` directory:

- **[User Guide & Examples](https://github.com/ak-rahul/banana-bench/blob/main/docs/USER_GUIDE.md)**: Detailed tutorials on metadata, benchmarking, and utilities.
- **[Function Reference](https://github.com/ak-rahul/banana-bench/blob/main/docs/BENCHMARK_FUNCTIONS.md)**: Complete guide to all 70+ functions with domains and global minima.
- **[Visualization Gallery](https://github.com/ak-rahul/banana-bench/blob/main/docs/VISUALIZATION.md)**: Examples of all plotting and analysis tools.
- **[API Reference](https://github.com/ak-rahul/banana-bench/blob/main/docs/API_REFERENCE.md)**: Class and function definitions.

## 🎯 Features

- **70+ Benchmark Functions**: Multimodal, Unimodal, and Special functions.
- **Constrained Suites**: The complete CEC2006 G-suite (`g01`-`g24`) and four classic
  engineering design problems (`spring_design`, `pressure_vessel`, `welded_beam`, `gear_train`),
  plus Deb's feasibility rule (`feasibility_compare`) for ranking constrained results.
- **Multi- and Many-Objective Suites**: ZDT1-4 and ZDT6, plus DTLZ1-7 and WFG1-9 for any number
  of objectives, with true Pareto fronts, Das-Dennis reference points, IGD, and exact hypervolume in
  any number of objectives, all scored by `MOBenchmarkRunner`.
- **One Problem Interface, with Provenance**: every function is a `Problem` that knows its
  bounds, known minimum and where that minimum comes from (certified, proven, by construction,
  documented...). Wrap your own function the same way, and run the project's own correctness
  checks on it with `audit_problem` (or `banana-bench --audit NAME`).
- **Instances and Generators**: COCO-style shifted, rotated and offset instances with held-out
  train/test splits, and the GNBG landscape generator, all with minima known exactly.
- **Rich Metadata**: Access bounds, dimensions, known minima programmatically, and query
  functions by property (`query_functions(separable=False, unimodal=False)`).
- **Wrappers & CEC-Style Composition**: Noise, shift, rotation, and CEC 2017/2020-style
  composition on any callable, including your own functions.
- **Fair Benchmarking**: `BenchmarkRunner` counts every evaluation, enforces evaluation budgets
  (`max_evals=lambda d: 1000 * d`), and re-checks each reported result against `f(best_x)`, serial
  or parallel.
- **Reproducible Results**: saved results carry a metadata sidecar (versions, seeds, budgets,
  provenance), reload with `load_results`, and export to IOHanalyzer with `to_iohprofiler`.
- **Performance Analysis**: Dolan-More performance profiles, More-Wild data profiles, expected
  running time, COCO-style runtime ECDFs, fixed-budget analysis, Friedman / Wilcoxon-Holm
  significance tests, and Kudela's center-bias test, which catches optimizers that only do well
  because most classic functions have their optimum at the center of the box
  (`bananabench.analysis`).
- **Visualization**: 2D/3D plots, convergence tracking, heatmaps, and profile/ECDF plots
  (Matplotlib or Plotly).
- **Command-Line Interface**: `banana-bench --list`, `--info`, `--audit`, and `--function` across
  every suite.
- **Minimal Core Dependencies**: Only NumPy is required; everything else is optional.

## 📦 Installation

### From PyPI
```bash
pip install banana-bench
```

### From Source
```bash
git clone https://github.com/ak-rahul/banana-bench.git
cd banana-bench
pip install -e .
```

Optional extras:
```bash
pip install "banana-bench[viz]"          # Matplotlib plotting
pip install "banana-bench[interactive]"  # Plotly plotting
pip install "banana-bench[parallel]"     # parallel benchmarking (joblib)
pip install "banana-bench[progress]"     # progress bars (tqdm)
pip install "banana-bench[stats]"        # statistical comparison (SciPy)
pip install "banana-bench[all]"          # everything above, plus Optuna
```

## 🚀 Quick Start

```python
import numpy as np
from bananabench import BenchmarkRunner, ackley

# 1. Use a single function
print(f"Ackley(0) = {ackley(np.zeros(5))}")

# 2. Benchmark an optimizer, here a random search
def random_search(func, bounds):
    """Samples until the runner's evaluation budget stops it."""
    low, high = np.array(bounds).T
    best_x, best_f = None, np.inf
    while True:
        x = np.random.uniform(low, high)
        fx = func(x)
        if fx < best_f:
            best_x, best_f = x, fx

runner = BenchmarkRunner(random_search, "RandomSearch", n_runs=5,
                         max_evals=lambda dim: 1000 * dim)
results = runner.run_suite(functions=['sphere', 'ackley'])
```

The runner counts every evaluation, stops each run at its budget, and scores the best point the
run evaluated. An optimizer that returns normally is scored on its reported `best_x`, re-checked
against `f(best_x)`.

For detailed usage, see the **[User Guide](https://github.com/ak-rahul/banana-bench/blob/main/docs/USER_GUIDE.md)**
and the runnable **[examples](https://github.com/ak-rahul/banana-bench/tree/main/examples)**.
