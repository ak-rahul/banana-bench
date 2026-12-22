"""
Problems, provenance and the correctness audit.

Every registered function is available as a `Problem`: a named function on a box
that knows its bounds, its known minimum (when there is one) and where that minimum
comes from. `get_problem` builds one by name, and you can wrap your own function the
same way, so runners and analysis treat it like a built-in.

`audit_problem` runs the project's own correctness checks on any problem: the
optimum lies inside the box, f(x*) matches the documented minimum to 1e-9, and no
sampled point (uniform, corners, face centres) does better. This example audits a
built-in, then catches a deliberately wrong minimum in a user-defined problem.
"""

import numpy as np

from bananabench.audit import audit_problem
from bananabench.problems import Provenance, ScalarProblem, get_problem, list_problems


def main():
    print(f"{len(list_problems())} registered problems; first scalar ones:")
    print("  ", ", ".join(list_problems(kind="scalar")[:8]), "...")

    problem = get_problem("michalewicz", dim=10)
    print(f"\n{problem.name}: dim={problem.dim}, known minimum {problem.known_minimum}")
    print(f"  minimum status: {problem.provenance.minimum_status}")
    print(f"  cross-checked against: {problem.provenance.cross_checks[0][:60]}...")

    print("\n" + str(audit_problem(problem, n_samples=500)))

    # A user problem whose documented minimum is wrong: the shifted sphere's true
    # minimum is 0 at x = 1, not 0.5 at the origin.
    claimed = ScalarProblem(
        "my_shifted_sphere",
        lambda x: float(np.sum((x - 1.0) ** 2)),
        bounds=(-5.0, 5.0),
        dim=4,
        known_minimum=0.5,
        optimal_points=np.zeros(4),
        provenance=Provenance(sources=("my notes",), minimum_status="documented"),
    )
    report = audit_problem(claimed, n_samples=500)
    print("\n" + str(report))
    print("\nFailed checks:", ", ".join(check.name for check in report.failures))


if __name__ == "__main__":
    main()
