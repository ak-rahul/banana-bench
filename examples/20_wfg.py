"""
The WFG toolkit problems (Huband, Hingston, Barone & While 2006).

WFG1-WFG9 combine shapes (linear, convex, concave, mixed, disconnected) with
transformations that add bias, multimodality, deception and non-separability, for
any number of objectives. This example evaluates Pareto-optimal solutions built with
`wfg_optimal_solution`, scores a crude random search with IGD and hypervolume, and
shows the WFG3 caveat: its intended degenerate front is only part of the true one
(Ishibuchi, Masuda & Nojima 2016).
"""

import numpy as np

from bananabench import multiobjective as mo
from bananabench.problems import get_problem


def main():
    m = 3
    k = mo.wfg_default_k(m)
    print(f"{m} objectives: k = {k} position and {mo.WFG_DEFAULT_L} distance variables")

    # Optimal solutions of the concave problems lie on sum (f_m / 2m)^2 = 1.
    rng = np.random.default_rng(0)
    positions = rng.random(k)
    for name in ("wfg4", "wfg7", "wfg9"):
        f = mo.get_mo_function(name, m)(mo.wfg_optimal_solution(name, positions, m))
        print(f"{name}: f = {np.round(f, 4)}, sum (f/2m)^2 = {np.sum((f / [2, 4, 6]) ** 2):.12f}")

    # Random search against the true front.
    for name in ("wfg1", "wfg2", "wfg4", "wfg9"):
        problem = get_problem(name, n_objectives=m)
        x = rng.uniform(problem.lower, problem.upper, (2000, problem.dim))
        found = mo.non_dominated_front(np.array([problem(xi) for xi in x]))
        front = problem.pareto_front(500)
        reference = front.max(axis=0) * 1.1 + 1.0
        print(
            f"{name}: {len(found):3d} non-dominated samples, IGD {mo.igd(found, front):.3f}, "
            f"HV {mo.hypervolume(found, reference):.2f} of {mo.hypervolume(front, reference):.2f}"
        )

    print("\nWFG3:", mo.get_mo_provenance("wfg3").notes)


if __name__ == "__main__":
    main()
