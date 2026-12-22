"""
Fixed-budget analysis: how good is each optimizer after a given number of evaluations?

Fixed-target measures (ERT, runtime ECDFs) ask how long a solver takes to reach a
target. Fixed-budget measures ask the other question, which is the natural one when
the budget is set in advance: the distribution of the best error after each budget.

This example compares random search with a (1+1)-ES on Rosenbrock and prints the
median and quartiles at a few budgets. With matplotlib installed it also saves
the plot to `fixed_budget.png` in the system's temporary folder.
"""

import tempfile
from pathlib import Path

from bananabench import BenchmarkRunner
from bananabench.analysis import fixed_budget_from_runners
from bananabench.baselines import one_plus_one_es, random_search


def main():
    runners = []
    for algorithm, name in ((random_search, "random search"), (one_plus_one_es, "(1+1)-ES")):
        runner = BenchmarkRunner(
            algorithm,
            name,
            n_runs=15,
            seed=0,
            verbose=False,
            show_progress=False,
            max_evals=3000,
            record_trace=True,
        )
        runner.run_suite(["rosenbrock"], dimensions={"rosenbrock": 5})
        runners.append(runner)

    budgets = [10, 100, 1000, 3000]
    table = fixed_budget_from_runners(runners, "rosenbrock", budgets=budgets)
    print(f"{'algorithm':<14} " + " ".join(f"{b:>22}" for b in budgets))
    for algorithm, stats in table.items():
        cells = [
            f"{stats['quantiles'][0.5][i]:9.3g} [{stats['quantiles'][0.25][i]:.2g}, "
            f"{stats['quantiles'][0.75][i]:.2g}]"
            for i in range(len(budgets))
        ]
        print(f"{algorithm:<14} " + " ".join(f"{c:>22}" for c in cells))

    try:
        from bananabench.visualization import plot_fixed_budget
    except ImportError:
        print("\n(install banana-bench[viz] to plot)")
        return
    path = Path(tempfile.gettempdir()) / "fixed_budget.png"
    try:
        plot_fixed_budget(
            fixed_budget_from_runners(runners, "rosenbrock"),
            title="Rosenbrock, 5-D: median and quartiles",
            save_path=str(path),
        )
        print(f"\nsaved {path}")
    except ImportError:
        print("\n(install banana-bench[viz] to plot)")


if __name__ == "__main__":
    main()
