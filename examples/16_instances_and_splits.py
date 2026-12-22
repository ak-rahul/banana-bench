"""
Problem instances and held-out train/test splits.

Classic functions put their optimum at a fixed, often central, point. An optimizer
tuned on them can learn that point instead of learning to optimize. Instances move
the optimum (and optionally rotate the landscape and offset the value), COCO-style,
so f_I(x) = f(R(x - o) + x*) + c, with the minimum still known exactly.

Instances are deterministic and seeded by (function, dim, id, split): every algorithm
sees the same instance, and the "train" and "test" streams never overlap. Tune on
train, report on test.
"""

import numpy as np

from bananabench import BenchmarkRunner
from bananabench.baselines import one_plus_one_es
from bananabench.instances import InstanceSpec, make_instance


def main():
    base = make_instance("rastrigin", 0, dim=2)  # instance 0 of the train split
    rotated = make_instance("rastrigin", 0, dim=2, rotate=True, offset=True)
    test = make_instance("rastrigin", 0, dim=2, split="test")
    for label, problem in (("shifted", base), ("shift+rotate+offset", rotated), ("test", test)):
        x_star = problem.optimal_point
        print(
            f"{label:<20} optimum at {np.round(x_star, 3)}, "
            f"f* = {problem.known_minimum:.2f}, f(x*) = {problem(x_star):.2f}"
        )

    # Instances in a runner: run r uses instance r. Tune on train, evaluate on test.
    for split in ("train", "test"):
        runner = BenchmarkRunner(
            one_plus_one_es,
            "(1+1)-ES",
            n_runs=5,
            seed=1,
            verbose=False,
            show_progress=False,
            max_evals=2000,
            instances=InstanceSpec(rotate=True, split=split),
        )
        runner.run_suite(["rastrigin", "ackley"], dimensions={"rastrigin": 5, "ackley": 5})
        errors = {r["function"]: [] for r in runner.results}
        for r in runner.results:
            errors[r["function"]].append(r["error"])
        summary = ", ".join(f"{f}: {np.median(e):.3g}" for f, e in errors.items())
        print(f"{split:<5} median errors over 5 instances -> {summary}")


if __name__ == "__main__":
    main()
