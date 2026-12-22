"""
Tests for the ``banana-bench`` command-line interface.

Runs the CLI as a subprocess (rather than calling functions directly) so that
these tests actually exercise stdout/stderr encoding, which is where the
CLI has broken before on Windows consoles using a non-UTF-8 codepage.
"""

import csv
import json
import subprocess
import sys

import pytest

from bananabench import engineering, g_suite, get_all_functions
from bananabench import multiobjective as mo


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "bananabench.cli", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def test_python_dash_m_bananabench_is_equivalent_to_the_cli_module():
    """python -m bananabench should work the same as python -m bananabench.cli."""
    result = subprocess.run(
        [sys.executable, "-m", "bananabench", "--list"],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert result.returncode == 0
    assert "sphere" in result.stdout


class TestList:
    def test_list_runs_successfully(self):
        result = run_cli("--list")
        assert result.returncode == 0
        assert "sphere" in result.stdout

    def test_list_includes_every_registered_function(self):
        result = run_cli("--list")
        for name in get_all_functions():
            assert name in result.stdout

    def test_list_does_not_round_a_tiny_known_minimum_to_zero(self):
        # `gear`'s known_minimum (~2.7e-12) rounds to "0.0000" under plain fixed-point
        # formatting, which reads as an exact zero -- the table should fall back to
        # scientific notation instead of losing the value entirely.
        result = run_cli("--list")
        for line in result.stdout.splitlines():
            if line.startswith("gear "):
                assert "0.0000" not in line
                assert "e-12" in line
                break
        else:
            pytest.fail("gear row not found in --list output")


class TestInfo:
    @pytest.mark.parametrize("name", get_all_functions())
    def test_info_handles_unicode_docstrings(self, name):
        # Regression test: function docstrings contain Unicode math symbols
        # (e.g. ≤, π) that previously raised UnicodeEncodeError on
        # Windows consoles using a legacy (non-UTF-8) codepage.
        result = run_cli("--info", name)
        assert result.returncode == 0, result.stderr
        assert "UnicodeEncodeError" not in result.stderr

    def test_unknown_function_fails_gracefully(self):
        result = run_cli("--info", "not_a_real_function")
        assert result.returncode != 0


class TestMetadata:
    def test_outputs_valid_json(self):
        result = run_cli("--metadata", "sphere")
        assert result.returncode == 0
        data = json.loads(result.stdout)
        assert data["default_dimension"] == 10

    def test_unknown_function_fails_gracefully(self):
        result = run_cli("--metadata", "not_a_real_function")
        assert result.returncode != 0


class TestFunctionEvaluation:
    def test_evaluates_single_point(self):
        result = run_cli("--function", "sphere", "--values", "1", "2", "3")
        assert result.returncode == 0
        assert "14" in result.stdout  # 1^2 + 2^2 + 3^2

    def test_requires_values_or_input(self):
        result = run_cli("--function", "sphere")
        assert result.returncode != 0

    def test_values_and_input_together_is_an_error(self, tmp_path):
        csv_path = tmp_path / "points.csv"
        csv_path.write_text("0,0,0\n")
        result = run_cli("--function", "sphere", "--values", "1", "2", "--input", str(csv_path))
        assert result.returncode != 0


class TestBatchEvaluation:
    def test_batch_from_csv_writes_json_output(self, tmp_path):
        input_path = tmp_path / "points.csv"
        output_path = tmp_path / "results.json"
        with open(input_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([0, 0, 0])
            writer.writerow([1, 1, 1])

        result = run_cli(
            "--function", "sphere", "--input", str(input_path), "--output", str(output_path)
        )
        assert result.returncode == 0, result.stderr
        assert output_path.exists()

        data = json.loads(output_path.read_text())
        assert data["function"] == "sphere"
        assert len(data["results"]) == 2
        assert data["results"][0]["result"] == pytest.approx(0.0)
        assert data["results"][1]["result"] == pytest.approx(3.0)

    def test_batch_rejects_non_numeric_row(self, tmp_path):
        input_path = tmp_path / "bad.csv"
        input_path.write_text("0,not_a_number,0\n")
        result = run_cli("--function", "sphere", "--input", str(input_path))
        assert result.returncode != 0


class TestConstrainedSuite:
    def test_list_shows_every_g_function(self):
        result = run_cli("--list", "--suite", "constrained")
        assert result.returncode == 0
        for name in g_suite.get_g_function_list():
            assert name in result.stdout

    def test_scalar_list_mentions_other_suites(self):
        result = run_cli("--list")
        assert "constrained" in result.stdout
        assert "engineering" in result.stdout
        assert "multiobjective" in result.stdout

    def test_info_shows_docstring_and_constraint_counts(self):
        result = run_cli("--info", "g01", "--suite", "constrained")
        assert result.returncode == 0, result.stderr
        assert "Inequality constraints: 9" in result.stdout
        assert "Equality constraints:   0" in result.stdout

    def test_info_unknown_function_fails_gracefully(self):
        result = run_cli("--info", "sphere", "--suite", "constrained")
        assert result.returncode != 0

    def test_metadata_outputs_valid_json(self):
        result = run_cli("--metadata", "g01", "--suite", "constrained")
        assert result.returncode == 0
        data = json.loads(result.stdout)
        assert data["suite"] == "constrained"
        assert data["dimension"] == 13
        assert data["n_inequality"] == 9

    def test_evaluates_at_known_optimum(self):
        result = run_cli(
            "--function",
            "g01",
            "--suite",
            "constrained",
            "--values",
            *"1 1 1 1 1 1 1 1 1 3 3 3 1".split(),
        )
        assert result.returncode == 0, result.stderr
        data = json.loads(result.stdout)
        assert data["result"]["objective"] == pytest.approx(-15.0)
        assert all(v <= 1e-6 for v in data["result"]["inequality_violations"])
        assert data["result"]["equality_violations"] == []

    def test_batch_from_csv(self, tmp_path):
        input_path = tmp_path / "points.csv"
        with open(input_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([13.0, 0.0])

        result = run_cli("--function", "g06", "--suite", "constrained", "--input", str(input_path))
        assert result.returncode == 0, result.stderr
        data = json.loads(result.stdout)
        assert "objective" in data["results"][0]["result"]

    def test_unknown_function_fails_gracefully(self):
        result = run_cli("--function", "g99", "--suite", "constrained", "--values", "1")
        assert result.returncode != 0


class TestEngineeringSuite:
    def test_list_shows_every_engineering_function(self):
        result = run_cli("--list", "--suite", "engineering")
        assert result.returncode == 0
        for name in engineering.get_engineering_function_list():
            assert name in result.stdout

    def test_list_does_not_round_a_tiny_known_minimum_to_zero(self):
        # gear_train's known_minimum (~2.7e-12) rounds to "0.000000" under plain
        # fixed-point formatting, which reads as an exact zero -- the list should
        # fall back to scientific notation instead of losing the value entirely.
        result = run_cli("--list", "--suite", "engineering")
        assert result.returncode == 0
        for line in result.stdout.splitlines():
            if line.startswith("gear_train"):
                assert "0.000000" not in line
                assert "e-12" in line
                break
        else:
            pytest.fail("gear_train row not found in --list output")

    def test_info_shows_docstring_and_constraint_counts(self):
        result = run_cli("--info", "welded_beam", "--suite", "engineering")
        assert result.returncode == 0, result.stderr
        assert "Inequality constraints: 7" in result.stdout
        assert "Equality constraints:   0" in result.stdout

    def test_info_unknown_function_fails_gracefully(self):
        result = run_cli("--info", "sphere", "--suite", "engineering")
        assert result.returncode != 0

    def test_metadata_outputs_valid_json(self):
        result = run_cli("--metadata", "gear_train", "--suite", "engineering")
        assert result.returncode == 0
        data = json.loads(result.stdout)
        assert data["suite"] == "engineering"
        assert data["dimension"] == 4
        assert data["n_inequality"] == 0

    def test_evaluates_at_known_optimum(self):
        result = run_cli(
            "--function",
            "gear_train",
            "--suite",
            "engineering",
            "--values",
            "19",
            "16",
            "43",
            "49",
        )
        assert result.returncode == 0, result.stderr
        data = json.loads(result.stdout)
        assert data["result"]["objective"] == pytest.approx(2.7e-12, abs=1e-13)
        assert data["result"]["inequality_violations"] == []
        assert data["result"]["equality_violations"] == []

    def test_batch_from_csv(self, tmp_path):
        input_path = tmp_path / "points.csv"
        with open(input_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([0.05, 0.25, 2.0])

        result = run_cli(
            "--function", "spring_design", "--suite", "engineering", "--input", str(input_path)
        )
        assert result.returncode == 0, result.stderr
        data = json.loads(result.stdout)
        assert "objective" in data["results"][0]["result"]

    def test_unknown_function_fails_gracefully(self):
        result = run_cli("--function", "nonexistent", "--suite", "engineering", "--values", "1")
        assert result.returncode != 0


class TestMultiobjectiveSuite:
    def test_list_shows_every_mo_function(self):
        result = run_cli("--list", "--suite", "multiobjective")
        assert result.returncode == 0
        for name in mo.get_mo_function_list():
            assert name in result.stdout
        assert "zdt5" not in result.stdout

    def test_info_shows_docstring_and_metadata(self):
        result = run_cli("--info", "zdt1", "--suite", "multiobjective")
        assert result.returncode == 0, result.stderr
        assert "Objectives:         2" in result.stdout

    def test_metadata_outputs_valid_json(self):
        result = run_cli("--metadata", "zdt1", "--suite", "multiobjective")
        assert result.returncode == 0
        data = json.loads(result.stdout)
        assert data["suite"] == "multiobjective"
        assert data["n_objectives"] == 2
        assert len(data["bounds"]) == 30

    def test_evaluate_matches_analytic_front(self):
        # x1=1, x[1:]=0 -> g=1, f2 = 1 - sqrt(f1/g) = 0 for zdt1.
        values = ["1"] + ["0"] * 29
        result = run_cli("--function", "zdt1", "--suite", "multiobjective", "--values", *values)
        assert result.returncode == 0, result.stderr
        data = json.loads(result.stdout)
        f1, f2 = data["result"]["objectives"]
        assert f1 == pytest.approx(1.0)
        assert f2 == pytest.approx(0.0, abs=1e-9)

    def test_unknown_function_fails_gracefully(self):
        result = run_cli("--function", "zdt5", "--suite", "multiobjective", "--values", "1")
        assert result.returncode != 0


class TestDTLZCli:
    def test_evaluate_dtlz2_on_its_front(self):
        # Distance variables at 0.5 put DTLZ2 on the unit sphere.
        result = run_cli(
            "--function", "dtlz2", "--suite", "multiobjective", "--values", *["0.5"] * 12
        )
        assert result.returncode == 0, result.stderr
        objectives = json.loads(result.stdout)["result"]["objectives"]
        assert len(objectives) == 3
        assert sum(f * f for f in objectives) == pytest.approx(1.0)

    def test_objectives_flag_sets_m(self):
        result = run_cli(
            "--function",
            "dtlz1",
            "--suite",
            "multiobjective",
            "--objectives",
            "5",
            "--values",
            *["0.5"] * 9,
        )
        assert result.returncode == 0, result.stderr
        objectives = json.loads(result.stdout)["result"]["objectives"]
        assert len(objectives) == 5
        assert sum(objectives) == pytest.approx(0.5)

    def test_objectives_rejected_for_zdt(self):
        result = run_cli(
            "--function",
            "zdt1",
            "--suite",
            "multiobjective",
            "--objectives",
            "3",
            "--values",
            "0.5",
            "0",
            "0",
        )
        assert result.returncode != 0
        assert "bi-objective" in result.stderr

    def test_objectives_requires_multiobjective_suite(self):
        result = run_cli("--function", "ackley", "--objectives", "3", "--values", "0", "0")
        assert result.returncode != 0
        assert "--suite multiobjective" in result.stderr

    def test_too_few_values_fails_gracefully(self):
        result = run_cli("--function", "dtlz2", "--suite", "multiobjective", "--values", "0.5")
        assert result.returncode != 0
        assert "Traceback" not in result.stderr

    def test_metadata_reports_scalable_objectives(self):
        result = run_cli("--metadata", "dtlz7", "--suite", "multiobjective")
        data = json.loads(result.stdout)
        assert data["scalable_objectives"] is True
        assert data["k"] == 20


class TestWFGCli:
    @staticmethod
    def _optimal_values(n, k):
        # Positions at the middle of their range, distance variables at 0.35 * 2i.
        return [repr((0.5 if i <= k else 0.35) * 2 * i) for i in range(1, n + 1)]

    def test_evaluate_wfg4_on_its_front(self):
        result = run_cli(
            "--function",
            "wfg4",
            "--suite",
            "multiobjective",
            "--values",
            *self._optimal_values(24, 4),
        )
        assert result.returncode == 0, result.stderr
        objectives = json.loads(result.stdout)["result"]["objectives"]
        assert len(objectives) == 3
        assert sum((f / (2 * m)) ** 2 for m, f in enumerate(objectives, 1)) == pytest.approx(1.0)

    def test_objectives_flag_sets_m(self):
        result = run_cli(
            "--function",
            "wfg6",
            "--suite",
            "multiobjective",
            "--objectives",
            "4",
            "--values",
            *self._optimal_values(26, 6),
        )
        assert result.returncode == 0, result.stderr
        assert len(json.loads(result.stdout)["result"]["objectives"]) == 4

    def test_invalid_configuration_fails_gracefully(self):
        # WFG2 needs an even number of distance variables.
        result = run_cli("--function", "wfg2", "--suite", "multiobjective", "--values", *["1"] * 23)
        assert result.returncode != 0
        assert "Traceback" not in result.stderr

    def test_metadata_reports_k_and_l(self):
        result = run_cli("--metadata", "wfg9", "--suite", "multiobjective")
        data = json.loads(result.stdout)
        assert data["scalable_objectives"] is True
        assert (data["k"], data["l"]) == (4, 20)
        assert data["bounds"][2] == [0.0, 6.0]

    def test_info_and_list(self):
        info = run_cli("--info", "wfg1", "--suite", "multiobjective")
        assert info.returncode == 0, info.stderr
        assert "multiobjective / WFG" in info.stdout
        assert "[0, 2i]" in info.stdout
        listing = run_cli("--list", "--suite", "multiobjective")
        assert "wfg9" in listing.stdout and "dim = k + 20" in listing.stdout


class TestProvenanceInfo:
    def test_scalar_info_shows_provenance(self):
        result = run_cli("--info", "michalewicz")
        assert result.returncode == 0, result.stderr
        assert "Provenance:" in result.stdout
        assert "Minimum status: certified" in result.stdout
        assert "Vanaret" in result.stdout

    @pytest.mark.parametrize(
        "name,suite",
        [("g01", "constrained"), ("spring_design", "engineering"), ("wfg3", "multiobjective")],
    )
    def test_other_suites_show_provenance(self, name, suite):
        result = run_cli("--info", name, "--suite", suite)
        assert result.returncode == 0, result.stderr
        assert "Provenance:" in result.stdout
        assert "Source:" in result.stdout

    def test_unregistered_scalar_function_has_no_provenance_block(self):
        # The spelling alias is importable but not registered in BENCHMARK_SUITE.
        result = run_cli("--info", "freudenstein_roth")
        assert result.returncode == 0, result.stderr
        assert "Provenance:" not in result.stdout


class TestAuditCli:
    def test_audit_passes_and_exits_zero(self):
        result = run_cli("--audit", "rastrigin", "--samples", "200")
        assert result.returncode == 0, result.stderr
        assert "Audit of rastrigin" in result.stdout
        assert "PASSED" in result.stdout

    def test_audit_writes_json_report(self, tmp_path):
        out = tmp_path / "audit.json"
        result = run_cli(
            "--audit", "g06", "--suite", "constrained", "--samples", "100", "--output", str(out)
        )
        assert result.returncode == 0, result.stderr
        report = json.loads(out.read_text(encoding="utf-8"))
        assert report["problem"] == "g06" and report["passed"] is True
        assert {c["name"] for c in report["checks"]} >= {"evaluate", "minimum_value"}

    def test_audit_multiobjective_with_objectives(self):
        result = run_cli(
            "--audit", "dtlz2", "--suite", "multiobjective", "--objectives", "4", "--samples", "100"
        )
        assert result.returncode == 0, result.stderr
        assert "dim=13" in result.stdout

    def test_audit_is_reproducible_with_seed(self):
        first = run_cli("--audit", "ackley", "--samples", "50", "--seed", "3")
        second = run_cli("--audit", "ackley", "--samples", "50", "--seed", "3")
        assert first.stdout == second.stdout

    def test_unknown_name_fails_gracefully(self):
        result = run_cli("--audit", "not_a_function")
        assert result.returncode == 1
        assert "cannot audit" in result.stderr
        assert "Traceback" not in result.stderr

    def test_audit_finds_the_suite_itself(self):
        result = run_cli("--audit", "g06", "--samples", "100")
        assert result.returncode == 0, result.stderr
        assert "Audit of g06 (constrained" in result.stdout

    def test_audit_objectives_without_suite(self):
        result = run_cli("--audit", "wfg4", "--objectives", "4", "--samples", "100")
        assert result.returncode == 0, result.stderr
        assert "multiobjective" in result.stdout

    def test_explicit_suite_still_restricts_the_lookup(self):
        result = run_cli("--audit", "g06", "--suite", "scalar")
        assert result.returncode == 1
        assert "in the scalar suite" in result.stderr

    def test_objectives_on_a_scalar_problem_fail_gracefully(self):
        result = run_cli("--audit", "rastrigin", "--objectives", "3")
        assert result.returncode == 1
        assert "multi-objective problems only" in result.stderr
        assert "Traceback" not in result.stderr

    def test_objectives_still_need_suite_outside_audit(self):
        result = run_cli("--function", "sphere", "--values", "1", "2", "--objectives", "3")
        assert result.returncode == 1
        assert "--objectives requires --suite multiobjective" in result.stderr

    def test_audit_cannot_be_combined(self):
        result = run_cli("--audit", "ackley", "--info", "ackley")
        assert result.returncode == 1
        assert "cannot be combined" in result.stderr

    def test_negative_samples_rejected(self):
        result = run_cli("--audit", "ackley", "--samples", "-1")
        assert result.returncode == 1
        assert "non-negative" in result.stderr
