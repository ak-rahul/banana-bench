"""
GNBG: the Generalized Numerical Benchmark Generator (Gandomi et al. 2023).

GNBG builds a landscape as the minimum of several components, each with its own
centre, depth, conditioning, rotation and ruggedness. Because the generator places
the global optimum, its value is known exactly, by construction, for every instance.

This example builds a single-component instance by hand, draws random multi-component
instances from held-out train/test streams, and audits them. To use the 24 official
competition instances, download their .mat files and load one with
`load_gnbg_mat(path)` (needs SciPy); the files are not bundled because they carry no
licence.
"""

import numpy as np

from bananabench import GNBG, random_gnbg
from bananabench.audit import audit_problem


def main():
    # One rotated, ill-conditioned, rugged component with its optimum at (10, -20).
    hand_made = GNBG(
        min_positions=[[10.0, -20.0]],
        sigmas=[-5.0],
        h=[[1.0, 1e3]],
        mu=[[0.3, 0.3]],
        omega=[[10.0, 20.0, 10.0, 20.0]],
        lambdas=[0.5],
        rotations=np.array([[[np.cos(0.5), -np.sin(0.5)], [np.sin(0.5), np.cos(0.5)]]]),
    )
    print(
        f"hand-made: f* = {hand_made.known_minimum}, f(x*) = {hand_made(hand_made.optimal_point)}"
    )
    print(f"           properties: {sorted(hand_made.properties)}")

    for split in ("train", "test"):
        problem = random_gnbg(dim=10, n_components=5, seed=3, split=split)
        report = audit_problem(problem, n_samples=1000)
        print(
            f"{problem.name:<18} f* = {problem.known_minimum:.4f}, audit "
            f"{'passed' if report.passed else 'FAILED'}"
        )

    # The same seed and split always give the same instance.
    a = random_gnbg(dim=10, n_components=5, seed=3)
    b = random_gnbg(dim=10, n_components=5, seed=3)
    x = np.zeros(10)
    print(f"reproducible: {a(x) == b(x)}")


if __name__ == "__main__":
    main()
