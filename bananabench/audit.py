"""
Audit a problem with the checks banana-bench applies to its own suites.

Benchmark definitions are wrong surprisingly often: transcription errors in formulas, rounded
or mis-rounded minima, optimal points outside the box, minima undercut elsewhere in the domain.
banana-bench's test suite catches these for the problems it ships. :func:`audit_problem` exposes
the same checks for *any* :class:`~bananabench.problems.Problem`: your own, a generated instance,
or one adapted from another library.

Checks, in order:

``evaluate``
    The problem evaluates at the box centre and at a random point, returns finite values of the
    right shape, and returns the same value twice (deterministic).
``optimum_in_bounds``
    Every documented minimizer lies inside the box.
``minimum_value``
    ``f(x*)`` matches ``known_minimum`` to ``rtol`` relative (1e-9 by default, the tolerance the
    package pins its own minima to).
``no_undercut``
    No sampled point is better than the documented optimum: uniform samples, every box corner
    (or a random subset in high dimension) and every face centre. For constrained problems only
    feasible samples count. For multi-objective problems no sample may dominate a point of the
    true front, and the front must be mutually non-dominated.

Each check passes, fails, warns or is skipped. A warning marks something worth knowing that
the problem's own provenance already admits, such as a best-known (not proven) constrained
optimum that is slightly infeasible at its rounded documented point.

License: MIT
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .problems import ConstrainedProblem, MultiObjectiveProblem, Problem, ScalarProblem, get_problem
from .utils import _format_value

__all__ = ["AuditCheck", "AuditReport", "audit_problem"]

_STATUSES = ("pass", "fail", "warn", "skip")
_EXACT_STATUSES = ("certified", "proven", "by-construction", "documented")
_MAX_CORNERS = 1024


@dataclass
class AuditCheck:
    """Outcome of one audit check: ``status`` is ``pass``, ``fail``, ``warn`` or ``skip``."""

    name: str
    status: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "message": self.message,
            "details": _plain(self.details),
        }


@dataclass
class AuditReport:
    """Every check run on one problem. ``passed`` is true when no check failed."""

    problem: str
    kind: str
    dim: int
    checks: list[AuditCheck]

    @property
    def passed(self) -> bool:
        return all(check.status != "fail" for check in self.checks)

    @property
    def failures(self) -> list[AuditCheck]:
        return [check for check in self.checks if check.status == "fail"]

    @property
    def warnings(self) -> list[AuditCheck]:
        return [check for check in self.checks if check.status == "warn"]

    def __getitem__(self, name: str) -> AuditCheck:
        for check in self.checks:
            if check.name == name:
                return check
        raise KeyError(name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "problem": self.problem,
            "kind": self.kind,
            "dim": self.dim,
            "passed": self.passed,
            "checks": [check.to_dict() for check in self.checks],
        }

    def __str__(self) -> str:
        width = max(len(c.name) for c in self.checks) if self.checks else 5
        lines = [f"Audit of {self.problem} ({self.kind}, dim={self.dim})", "-" * 72]
        for check in self.checks:
            lines.append(f"{check.name:<{width}} | {check.status.upper():<4} | {check.message}")
        lines.append("-" * 72)
        verdict = "PASSED" if self.passed else f"FAILED ({len(self.failures)} check(s))"
        if self.warnings:
            verdict += f", {len(self.warnings)} warning(s)"
        lines.append(verdict)
        return "\n".join(lines)


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _tolerance(value: float, rtol: float) -> float:
    return rtol * max(1.0, abs(value))


def _sample_points(problem: Problem, n_samples: int, seed: int, extend: float) -> np.ndarray:
    """Uniform samples, corners and face centres of the (optionally extended) box."""
    rng = np.random.default_rng(seed)
    lower, upper = problem.lower, problem.upper
    width = upper - lower
    lo, hi = lower - extend * width, upper + extend * width
    blocks = [rng.uniform(lo, hi, size=(n_samples, problem.dim))]
    if problem.dim <= int(np.log2(_MAX_CORNERS)):
        corners = np.array(list(itertools.product((0, 1), repeat=problem.dim)), dtype=float)
    else:
        corners = rng.integers(0, 2, size=(_MAX_CORNERS, problem.dim)).astype(float)
    blocks.append(lo + corners * (hi - lo))
    centre = (lo + hi) / 2.0
    faces = np.repeat(centre[None, :], 2 * problem.dim, axis=0)
    for i in range(problem.dim):
        faces[2 * i, i] = lo[i]
        faces[2 * i + 1, i] = hi[i]
    blocks.append(faces)
    return np.vstack(blocks)


def _check_evaluate(problem: Problem, seed: int) -> AuditCheck:
    rng = np.random.default_rng(seed + 1)
    centre = (problem.lower + problem.upper) / 2.0
    point = rng.uniform(problem.lower, problem.upper)
    try:
        values = [problem.evaluate(x) for x in (centre, point, point)]
    except Exception as e:  # report, don't raise: an audit must describe the problem
        return AuditCheck("evaluate", "fail", f"evaluation raised {type(e).__name__}: {e}")

    def flat(value: Any) -> np.ndarray:
        if isinstance(value, tuple):
            return np.concatenate([np.atleast_1d(np.asarray(v, dtype=float)) for v in value])
        return np.atleast_1d(np.asarray(value, dtype=float))

    arrays = [flat(v) for v in values]
    if not np.array_equal(arrays[1], arrays[2], equal_nan=True):
        return AuditCheck("evaluate", "fail", "two evaluations at the same point differ")
    if not all(np.all(np.isfinite(a)) for a in arrays):
        return AuditCheck(
            "evaluate", "warn", "non-finite value at the box centre or a random point"
        )
    return AuditCheck("evaluate", "pass", "finite and deterministic")


def _check_optimum_in_bounds(points: tuple[np.ndarray, ...], problem: Problem) -> AuditCheck:
    if not points:
        return AuditCheck("optimum_in_bounds", "skip", "no documented minimizer")
    tol = 1e-12 * (problem.upper - problem.lower)
    outside = [
        i
        for i, p in enumerate(points)
        if np.any(p < problem.lower - tol) or np.any(p > problem.upper + tol)
    ]
    if outside:
        return AuditCheck(
            "optimum_in_bounds",
            "fail",
            f"{len(outside)} of {len(points)} documented minimizer(s) lie outside the box",
            {"indices": outside},
        )
    return AuditCheck("optimum_in_bounds", "pass", f"{len(points)} minimizer(s) inside the box")


def _exact(problem: Problem) -> bool:
    return problem.provenance.minimum_status in _EXACT_STATUSES


def _check_minimum_value(
    problem: ScalarProblem | ConstrainedProblem, rtol: float, feasibility_tol: float
) -> AuditCheck:
    if problem.known_minimum is None:
        return AuditCheck("minimum_value", "skip", "no known minimum")
    if not problem.optimal_points:
        return AuditCheck("minimum_value", "skip", "known minimum but no documented minimizer")
    f_star = problem.known_minimum
    tol = _tolerance(f_star, rtol)
    worst = 0.0
    infeasible = 0
    for point in problem.optimal_points:
        # Report, don't raise: a minimizer that fails to evaluate fails this check only.
        try:
            if isinstance(problem, ConstrainedProblem):
                value = float(problem.evaluate(point)[0])
                if not problem.is_feasible(point, tol=feasibility_tol):
                    infeasible += 1
            else:
                value = float(problem.evaluate(point))
        except Exception as e:
            return AuditCheck(
                "minimum_value",
                "fail",
                f"evaluating a documented minimizer raised: {e}",
                {"max_deviation": float("nan"), "tolerance": tol},
            )
        if not np.isfinite(value):
            # max() would drop a NaN deviation (nan > x is False) and report a pass.
            return AuditCheck(
                "minimum_value",
                "fail",
                f"f(x*) is {value} at a documented minimizer",
                {"max_deviation": float("nan"), "tolerance": tol},
            )
        worst = max(worst, abs(value - f_star))
    details = {"max_deviation": worst, "tolerance": tol}
    soft = not _exact(problem)
    if worst > tol:
        status = "warn" if soft else "fail"
        return AuditCheck(
            "minimum_value",
            status,
            f"f(x*) differs from known_minimum by {worst:.3g} (tolerance {tol:.3g})",
            details,
        )
    if infeasible:
        status = "warn" if soft else "fail"
        return AuditCheck(
            "minimum_value",
            status,
            f"{infeasible} documented minimizer(s) infeasible at tol={feasibility_tol:g}",
            details,
        )
    return AuditCheck("minimum_value", "pass", f"f(x*) matches to {worst:.3g}", details)


def _check_scalar_undercut(
    problem: ScalarProblem, samples: np.ndarray, rtol: float, extend: float
) -> AuditCheck:
    if problem.known_minimum is None:
        return AuditCheck("no_undercut", "skip", "no known minimum")
    f_star = problem.known_minimum
    values = np.full(len(samples), np.nan)
    errors = 0
    for i, x in enumerate(samples):
        try:
            values[i] = problem.evaluate(x)
        except Exception:
            errors += 1
    return _undercut_verdict(values, f_star, _tolerance(f_star, rtol), samples, errors, extend)


def _check_constrained_undercut(
    problem: ConstrainedProblem, samples: np.ndarray, rtol: float, feasibility_tol: float
) -> AuditCheck:
    if problem.known_minimum is None:
        return AuditCheck("no_undercut", "skip", "no known minimum")
    from .constraints import constraint_violation

    f_star = problem.known_minimum
    values: list[float] = []
    feasible: list[np.ndarray] = []
    errors = 0
    for x in samples:
        try:
            f, g, h = problem.evaluate(x)
        except Exception:
            errors += 1
            continue
        # A sample with non-finite constraints can't be called feasible.
        if np.all(np.isfinite(g)) and np.all(np.isfinite(h)):
            if constraint_violation(g, h, tol=feasibility_tol) == 0.0:
                values.append(f)
                feasible.append(x)
    if not feasible:
        return AuditCheck(
            "no_undercut", "skip", f"none of {len(samples)} samples is feasible", {"errors": errors}
        )
    check = _undercut_verdict(
        np.asarray(values), f_star, _tolerance(f_star, rtol), np.asarray(feasible), errors, 0.0
    )
    check.message += f" ({len(feasible)} feasible of {len(samples)} samples)"
    return check


def _undercut_verdict(
    values: np.ndarray,
    f_star: float,
    tol: float,
    samples: np.ndarray,
    errors: int,
    extend: float,
) -> AuditCheck:
    finite = np.isfinite(values)
    region = "box" if extend == 0 else f"box extended by {extend:g} of its width"
    details: dict[str, Any] = {
        "n_samples": int(len(samples)),
        "n_nonfinite": int(np.sum(~finite)),
        "errors": int(errors),
    }
    if np.any(finite):
        best = int(np.nanargmin(np.where(finite, values, np.inf)))
        details["best_sample_value"] = float(values[best])
        if values[best] < f_star - tol:
            details["best_sample_point"] = samples[best].tolist()
            return AuditCheck(
                "no_undercut",
                "fail",
                f"a sampled point reaches {_format_value(values[best], precision=10)}, "
                f"below known_minimum {_format_value(f_star, precision=10)}",
                details,
            )
    message = f"no sample in the {region} beats known_minimum"
    if details["n_nonfinite"] or errors:
        return AuditCheck(
            "no_undercut",
            "warn",
            message + f" ({details['n_nonfinite']} non-finite sample(s), {errors} error(s))",
            details,
        )
    return AuditCheck("no_undercut", "pass", message, details)


def _check_front(problem: MultiObjectiveProblem, samples: np.ndarray) -> list[AuditCheck]:
    if not problem.has_front:
        return [AuditCheck("no_undercut", "skip", "no known Pareto front")]
    front = problem.pareto_front()
    checks = []
    # The front itself must be mutually non-dominated.
    le = np.all(front[:, None, :] <= front[None, :, :], axis=2)
    lt = np.any(front[:, None, :] < front[None, :, :], axis=2)
    dominated = np.any(le & lt, axis=0)
    if np.any(dominated):
        checks.append(
            AuditCheck(
                "front_nondominated",
                "fail",
                f"{int(np.sum(dominated))} of {len(front)} front points are dominated",
            )
        )
    else:
        checks.append(
            AuditCheck("front_nondominated", "pass", f"{len(front)} front points, none dominated")
        )
    values = []
    errors = 0
    for x in samples:
        try:
            values.append(problem.evaluate(x))
        except Exception:
            errors += 1
    if not values:
        checks.append(AuditCheck("no_undercut", "fail", "no sample could be evaluated"))
        return checks
    objectives = np.asarray(values, dtype=float)
    objectives = objectives[np.all(np.isfinite(objectives), axis=1)]
    tol = 1e-9 * np.maximum(1.0, np.abs(front))
    beats = np.zeros(len(front), dtype=bool)
    for start in range(0, len(objectives), 256):
        block = objectives[start : start + 256]
        le = np.all(block[:, None, :] <= front[None, :, :] + tol[None, :, :], axis=2)
        lt = np.any(block[:, None, :] < front[None, :, :] - tol[None, :, :], axis=2)
        beats |= np.any(le & lt, axis=0)
    if np.any(beats):
        checks.append(
            AuditCheck(
                "no_undercut",
                "fail",
                f"sampled points dominate {int(np.sum(beats))} of {len(front)} true-front points",
            )
        )
    else:
        checks.append(
            AuditCheck(
                "no_undercut",
                "pass",
                f"no sample dominates the true front ({len(objectives)} samples)",
                {"errors": errors},
            )
        )
    return checks


def audit_problem(
    problem: Problem | str,
    *,
    n_samples: int = 2000,
    seed: int = 0,
    extend: float = 0.0,
    rtol: float = 1e-9,
    feasibility_tol: float = 1e-6,
) -> AuditReport:
    """
    Run banana-bench's correctness checks on a problem.

    Parameters
    ----------
    problem : Problem or str
        A problem, or a registered name (resolved with :func:`~bananabench.problems.get_problem`
        at its default dimension).
    n_samples : int, default=2000
        Uniform samples for the undercut check, on top of corners and face centres.
    seed : int, default=0
        Seed for the samples, so an audit is reproducible.
    extend : float, default=0.0
        Also sample outside the box, by this fraction of each coordinate's width on every side.
        Use it to check a function is safe to shift or rotate (see :mod:`bananabench.instances`);
        a scalar function then must not beat its minimum anywhere in the extended box.
    rtol : float, default=1e-9
        Relative tolerance (on ``max(1, |f*|)``) for ``f(x*)`` against ``known_minimum`` and for
        the undercut check.
    feasibility_tol : float, default=1e-6
        Constraint tolerance for constrained problems.

    Returns
    -------
    AuditReport
        ``report.passed`` is true when no check failed; ``print(report)`` gives a table.

    Examples
    --------
    >>> from bananabench.audit import audit_problem
    >>> audit_problem("rastrigin", n_samples=200).passed
    True
    """
    if isinstance(problem, str):
        problem = get_problem(problem)
    with np.errstate(all="ignore"):
        return _audit(problem, n_samples, seed, extend, rtol, feasibility_tol)


def _audit(
    problem: Problem,
    n_samples: int,
    seed: int,
    extend: float,
    rtol: float,
    feasibility_tol: float,
) -> AuditReport:
    # Floating-point warnings are silenced by the caller: the checks count and report
    # non-finite values themselves, so a warning per sample would only be noise.
    if n_samples < 0:
        raise ValueError("n_samples must be non-negative.")
    if extend < 0:
        raise ValueError("extend must be non-negative.")

    checks = [_check_evaluate(problem, seed)]
    if isinstance(problem, (ScalarProblem, ConstrainedProblem)):
        checks.append(_check_optimum_in_bounds(problem.optimal_points, problem))
        checks.append(_check_minimum_value(problem, rtol, feasibility_tol))
        if isinstance(problem, ConstrainedProblem):
            samples = _sample_points(problem, n_samples, seed, 0.0)
            checks.append(_check_constrained_undercut(problem, samples, rtol, feasibility_tol))
        else:
            samples = _sample_points(problem, n_samples, seed, extend)
            checks.append(_check_scalar_undercut(problem, samples, rtol, extend))
    elif isinstance(problem, MultiObjectiveProblem):
        samples = _sample_points(problem, n_samples, seed, 0.0)
        checks.extend(_check_front(problem, samples))
    else:
        raise TypeError(f"Cannot audit {type(problem).__name__}; expected a Problem subclass.")
    return AuditReport(problem.name, problem.kind, problem.dim, checks)
