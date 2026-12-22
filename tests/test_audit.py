"""
Tests for bananabench.audit: the correctness checks, run on the whole registry and on
problems built to fail each check.
"""

import json

import numpy as np
import pytest

# maxmod is a deprecated alias that stays registered; auditing it calls it thousands of times.
from bananabench.audit import AuditReport, audit_problem
from bananabench.problems import (
    ConstrainedProblem,
    MultiObjectiveProblem,
    ScalarProblem,
    list_problems,
)
from bananabench.provenance import Provenance

pytestmark = pytest.mark.filterwarnings("ignore:maxmod is deprecated:DeprecationWarning")

_DOCUMENTED = Provenance(sources=("test",), minimum_status="documented")


def _sphere(**kwargs):
    defaults = dict(bounds=[(-5, 5)], dim=2, known_minimum=0.0, optimal_points=[0.0, 0.0])
    defaults.update(kwargs)
    return ScalarProblem(
        "sphere_like", lambda x: float(np.sum(x**2)), provenance=_DOCUMENTED, **defaults
    )


class TestRegistryAudit:
    """Every shipped problem passes its own audit. Warnings are allowed only where the
    problem's provenance or definition explains them."""

    # lennard_jones is non-finite where atoms coincide; spring_design's documented point is
    # rounded; welded_beam's documented point violates buckling by ~8e-6 relative. All three
    # optima are best-known or documented as such, so these are warnings, not failures.
    _EXPECTED_WARNINGS = {"lennard_jones", "spring_design", "welded_beam"}

    @pytest.mark.parametrize("name", list_problems())
    def test_registry_problem_passes(self, name):
        report = audit_problem(name, n_samples=300)
        assert report.passed, str(report)
        if name not in self._EXPECTED_WARNINGS:
            assert not report.warnings, str(report)


class TestScalarChecks:
    def test_clean_problem_passes_every_check(self):
        report = audit_problem(_sphere(), n_samples=200)
        assert report.passed and not report.warnings
        assert [c.status for c in report.checks] == ["pass"] * 4

    def test_wrong_minimum_value_fails(self):
        report = audit_problem(_sphere(known_minimum=1e-6), n_samples=10)
        assert report["minimum_value"].status == "fail"
        assert not report.passed

    def test_nan_at_the_minimizer_fails(self):
        """max() drops a NaN deviation, so a NaN at x* once reported a pass."""

        def nan_at_one(x):
            return float("nan") if np.allclose(x, 1.0) else float(np.sum((x - 1) ** 2))

        p = ScalarProblem(
            "bad",
            nan_at_one,
            [(-5, 5)],
            dim=2,
            known_minimum=0.0,
            optimal_points=[1, 1],
            provenance=_DOCUMENTED,
        )
        check = audit_problem(p, n_samples=10)["minimum_value"]
        assert check.status == "fail" and "nan" in check.message

    def test_minimizer_that_raises_is_reported(self):
        def raises_at_zero(x):
            if not np.any(x):
                raise ArithmeticError("singular")
            return float(np.sum(x**2))

        p = ScalarProblem(
            "raises",
            raises_at_zero,
            [(-5, 5)],
            dim=2,
            known_minimum=0.0,
            optimal_points=[0, 0],
            provenance=_DOCUMENTED,
        )
        check = audit_problem(p, n_samples=10)["minimum_value"]
        assert check.status == "fail" and "singular" in check.message

    def test_rounded_best_known_minimum_only_warns(self):
        p = _sphere(known_minimum=1e-6)
        p.provenance = Provenance(sources=("test",), minimum_status="best-known")
        assert audit_problem(p, n_samples=10)["minimum_value"].status == "warn"

    def test_optimum_outside_box_fails(self):
        report = audit_problem(_sphere(optimal_points=[6.0, 0.0], known_minimum=36.0), n_samples=10)
        assert report["optimum_in_bounds"].status == "fail"

    def test_undercut_is_found_and_reported(self):
        """The check that found step2/plateau's wrong minimum: a sampled point beats f*."""
        report = audit_problem(_sphere(known_minimum=0.0, optimal_points=None), n_samples=50)
        assert report["no_undercut"].status == "pass"
        shifted = ScalarProblem(
            "dip",
            lambda x: -5.0 if x[0] > 4.5 else float(np.sum(x**2)),
            [(-5, 5)],
            dim=2,
            known_minimum=0.0,
            optimal_points=[0.0, 0.0],
            provenance=_DOCUMENTED,
        )
        report = audit_problem(shifted, n_samples=2000)
        check = report["no_undercut"]
        assert check.status == "fail" and check.details["best_sample_point"][0] > 4.5

    def test_corners_are_always_sampled(self):
        """A function that undercuts only at a box corner is caught even with no uniform
        samples (the step2/plateau minimum sat on a corner plateau)."""
        corner = ScalarProblem(
            "corner",
            lambda x: -1.0 if np.all(x == 5.0) else float(np.sum(x**2)),
            [(-5, 5)],
            dim=3,
            known_minimum=0.0,
            optimal_points=[0.0, 0.0, 0.0],
            provenance=_DOCUMENTED,
        )
        assert audit_problem(corner, n_samples=0)["no_undercut"].status == "fail"

    def test_extend_samples_outside_the_box(self):
        """schwefel2_26's minimum holds in its box but not beyond it: extend finds that."""
        assert audit_problem("schwefel2_26", n_samples=500)["no_undercut"].status == "pass"
        report = audit_problem("schwefel2_26", n_samples=500, extend=1.0)
        assert report["no_undercut"].status == "fail"

    def test_non_deterministic_problem_fails(self):
        rng = np.random.default_rng(0)
        noisy = _sphere()
        noisy.function = lambda x: float(np.sum(x**2) + rng.normal())
        assert audit_problem(noisy, n_samples=5)["evaluate"].status == "fail"

    def test_raising_problem_fails_evaluate(self):
        def broken(x):
            raise RuntimeError("boom")

        p = ScalarProblem("broken", broken, [(-1, 1)], dim=2)
        report = audit_problem(p, n_samples=5)
        assert report["evaluate"].status == "fail" and "boom" in report["evaluate"].message

    def test_unknown_minimum_skips(self):
        p = ScalarProblem("f", lambda x: float(np.sum(x)), [(-1, 1)], dim=2)
        report = audit_problem(p, n_samples=5)
        assert report["minimum_value"].status == "skip"
        assert report["no_undercut"].status == "skip"
        assert report.passed


class TestConstrainedAndMultiObjective:
    def test_constrained_undercut_counts_feasible_points_only(self):
        def f(x):
            # Unconstrained minimum at x = -1 is infeasible; feasible minimum 0 at x = 0.
            return float(x[0]), np.array([-x[0]]), np.array([])

        p = ConstrainedProblem(
            "ray",
            f,
            [(-1, 1)],
            dim=1,
            n_inequality=1,
            n_equality=0,
            known_minimum=0.0,
            optimal_points=[0.0],
            provenance=_DOCUMENTED,
        )
        report = audit_problem(p, n_samples=200)
        assert report.passed and report["no_undercut"].status == "pass"

    def test_infeasible_documented_optimum_fails_when_exact(self):
        p = ConstrainedProblem(
            "bad",
            lambda x: (float(x[0]), np.array([1.0]), np.array([])),
            [(-1, 1)],
            dim=1,
            n_inequality=1,
            n_equality=0,
            known_minimum=0.0,
            optimal_points=[0.0],
            provenance=_DOCUMENTED,
        )
        assert audit_problem(p, n_samples=5)["minimum_value"].status == "fail"

    def test_wrong_front_is_dominated_by_samples(self):
        """A 'front' that sits above the true one is beaten by sampled points."""
        p = MultiObjectiveProblem(
            "lifted",
            lambda x: np.array([x[0], 1.0 - x[0] + x[1]]),
            [(0, 1), (0, 1)],
            n_objectives=2,
            front=lambda n: np.column_stack([np.linspace(0, 1, n), 1.5 - np.linspace(0, 1, n)]),
        )
        assert audit_problem(p, n_samples=200)["no_undercut"].status == "fail"

    def test_dominated_front_points_fail(self):
        p = MultiObjectiveProblem(
            "messy",
            lambda x: np.array([x[0], 1.0 - x[0]]),
            [(0, 1), (0, 1)],
            n_objectives=2,
            front=lambda n: np.array([[0.0, 1.0], [0.5, 0.5], [0.6, 0.6]]),
        )
        assert audit_problem(p, n_samples=10)["front_nondominated"].status == "fail"


class TestReport:
    def test_report_formats_and_serializes(self):
        report = audit_problem("sphere", n_samples=20)
        assert isinstance(report, AuditReport)
        text = str(report)
        assert "Audit of sphere" in text and "PASSED" in text
        json.dumps(report.to_dict())
        with pytest.raises(KeyError):
            report["no_such_check"]

    def test_input_validation(self):
        with pytest.raises(ValueError):
            audit_problem("sphere", n_samples=-1)
        with pytest.raises(ValueError):
            audit_problem("sphere", extend=-0.1)
