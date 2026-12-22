"""
Tests for bananabench.export: the IOHprofiler files are parsed back and checked against the
rules IOHanalyzer's reader applies (meta keys, version >= 0.3.3, one ``evaluations raw_y``
header per run, improvements only, the last row at the last evaluation).
"""

import json

import numpy as np
import pytest

from bananabench import BENCHMARK_SUITE
from bananabench.baselines import one_plus_one_es, random_search
from bananabench.benchmarking import BenchmarkRunner, load_results
from bananabench.export import IOH_FORMAT_VERSION, function_ids, to_iohprofiler
from bananabench.instances import InstanceSpec
from bananabench.problems import ScalarProblem


def _runner(algorithm, name, **kwargs):
    options = {
        "n_runs": 3,
        "seed": 0,
        "max_evals": 200,
        "record_trace": True,
        "verbose": False,
        "show_progress": False,
    }
    options.update(kwargs)
    return BenchmarkRunner(algorithm, name, **options)


def _read_dat(path):
    """Split a .dat file into runs: a list of (evaluations, raw_y) arrays."""
    runs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line == "evaluations raw_y":
            runs.append([])
            continue
        evaluation, value = line.split(" ")
        runs[-1].append((int(evaluation), float(value)))
    return [np.array(r, dtype=float) for r in runs]


@pytest.fixture
def exported(tmp_path):
    runners = [_runner(random_search, "Random search"), _runner(one_plus_one_es, "(1+1)-ES")]
    for runner in runners:
        runner.run_suite(["sphere", "rastrigin"], dimensions={"sphere": 3, "rastrigin": 2})
    files = to_iohprofiler(runners, tmp_path, algorithm_info={"(1+1)-ES": "1/5th rule"})
    return runners, files, tmp_path


class TestLayout:
    def test_one_folder_per_algorithm(self, exported):
        _, files, root = exported
        assert sorted(p.parent.name for p in files) == [
            "1_1_-ES",
            "1_1_-ES",
            "Random_search",
            "Random_search",
        ]
        sphere_id = function_ids(["sphere"])["sphere"]
        assert (root / "Random_search" / f"IOHprofiler_f{sphere_id}_sphere.json").exists()

    def test_meta_file(self, exported):
        _, files, _ = exported
        meta = json.loads(files[0].read_text(encoding="utf-8"))
        assert set(meta) == {
            "version",
            "suite",
            "function_id",
            "function_name",
            "maximization",
            "algorithm",
            "attributes",
            "scenarios",
        }
        version = tuple(int(v) for v in meta["version"].split("."))
        assert version >= (0, 3, 3) and meta["version"] == IOH_FORMAT_VERSION
        assert meta["maximization"] is False
        assert meta["attributes"] == ["evaluations", "raw_y"]
        assert meta["suite"] == "banana-bench"

    def test_algorithm_info(self, exported):
        _, files, _ = exported
        infos = {
            json.loads(p.read_text(encoding="utf-8"))["algorithm"]["name"]: json.loads(
                p.read_text(encoding="utf-8")
            )["algorithm"]["info"]
            for p in files
        }
        assert infos == {"(1+1)-ES": "1/5th rule", "Random search": ""}

    def test_function_ids_follow_the_registry(self):
        names = list(BENCHMARK_SUITE)
        ids = function_ids(["rastrigin", "zz_mine", "aa_mine", "sphere"])
        assert ids["sphere"] == names.index("sphere") + 1
        assert ids["aa_mine"] == 1001 and ids["zz_mine"] == 1002


class TestData:
    def test_runs_match_the_results(self, exported):
        runners, files, _ = exported
        for path in files:
            meta = json.loads(path.read_text(encoding="utf-8"))
            (scenario,) = meta["scenarios"]
            runs = _read_dat(path.parent / scenario["path"])
            results = [
                r
                for runner in runners
                if runner.algorithm_name == meta["algorithm"]["name"]
                for r in runner.results
                if r["function"] == meta["function_name"]
            ]
            assert len(runs) == len(scenario["runs"]) == len(results) == 3
            assert scenario["dimension"] == results[0]["dimension"]
            for rows, run_meta, result in zip(runs, scenario["runs"], results, strict=True):
                evals, values = rows[:, 0], rows[:, 1]
                # Improvements only: evaluation numbers rise, values fall, until the last row.
                assert np.all(np.diff(evals) > 0)
                assert np.all(np.diff(values[:-1]) < 0)
                assert evals[-1] == run_meta["evals"] == result["n_evals"]
                assert values[-1] == pytest.approx(min(v for _, v in result["trace"]))
                assert run_meta["best"]["y"] == values.min()
                assert run_meta["best"]["evals"] == evals[np.argmin(values)]
                assert len(run_meta["best"]["x"]) == result["dimension"]
                assert run_meta["instance"] == 1

    def test_best_point_matches_its_value(self, exported):
        _, files, _ = exported
        from bananabench.problems import get_problem

        for path in files:
            meta = json.loads(path.read_text(encoding="utf-8"))
            (scenario,) = meta["scenarios"]
            problem = get_problem(meta["function_name"], scenario["dimension"])
            for run in scenario["runs"]:
                assert problem(run["best"]["x"]) == pytest.approx(run["best"]["y"])

    def test_values_round_trip_exactly(self, tmp_path):
        runner = _runner(random_search, "RS", n_runs=1)
        runner.run_suite(["sphere"], dimensions={"sphere": 2})
        (path,) = to_iohprofiler(runner, tmp_path)
        meta = json.loads(path.read_text(encoding="utf-8"))
        (rows,) = _read_dat(path.parent / meta["scenarios"][0]["path"])
        assert rows[-2, 1] == min(v for _, v in runner.results[0]["trace"])

    def test_several_dimensions_are_scenarios(self, tmp_path):
        runner = _runner(random_search, "RS", n_runs=1)
        runner.run_suite(["sphere"], dimensions={"sphere": 2})
        runner.run_suite(["sphere"], dimensions={"sphere": 5})
        (path,) = to_iohprofiler(runner, tmp_path)
        meta = json.loads(path.read_text(encoding="utf-8"))
        assert [s["dimension"] for s in meta["scenarios"]] == [2, 5]
        for scenario in meta["scenarios"]:
            assert (path.parent / scenario["path"]).exists()

    def test_instances_are_kept(self, tmp_path):
        runner = _runner(random_search, "RS", instances=InstanceSpec(ids=(4, 5, 6)))
        runner.run_suite(["sphere"], dimensions={"sphere": 2})
        (path,) = to_iohprofiler(runner, tmp_path)
        runs = json.loads(path.read_text(encoding="utf-8"))["scenarios"][0]["runs"]
        assert [r["instance"] for r in runs] == [4, 5, 6]

    def test_mixed_splits_rejected(self, tmp_path):
        train = _runner(random_search, "RS", n_runs=1, instances=True)
        test = _runner(random_search, "RS", n_runs=1, instances=InstanceSpec(split="test"))
        train.run_suite(["sphere"], dimensions={"sphere": 2})
        test.run_suite(["sphere"], dimensions={"sphere": 2})
        with pytest.raises(ValueError, match="split"):
            to_iohprofiler([train.results + test.results], tmp_path)


class TestInputs:
    def test_saved_results(self, tmp_path):
        runner = _runner(random_search, "RS")
        runner.run_suite(["sphere"], dimensions={"sphere": 2})
        runner.save_results(tmp_path / "r.json", format="json")
        results, _ = load_results(tmp_path / "r.json")
        direct = to_iohprofiler(runner, tmp_path / "a")
        loaded = to_iohprofiler([results], tmp_path / "b")
        assert direct[0].read_text(encoding="utf-8") == loaded[0].read_text(encoding="utf-8")

    def test_user_problem(self, tmp_path):
        problem = ScalarProblem("my bowl", lambda x: float(np.sum(x**2)), [(-1, 1)], dim=2)
        runner = _runner(random_search, "RS", n_runs=1)
        runner.run_suite([problem])
        (path,) = to_iohprofiler(runner, tmp_path)
        assert path.name == "IOHprofiler_f1001_my_bowl.json"
        assert json.loads(path.read_text(encoding="utf-8"))["function_name"] == "my bowl"

    def test_id_override_and_clash(self, tmp_path):
        runner = _runner(random_search, "RS", n_runs=1)
        runner.run_suite(["sphere", "ackley"], dimensions={"sphere": 2, "ackley": 2})
        (path, _) = to_iohprofiler(runner, tmp_path, ids={"ackley": 7, "sphere": 8})
        assert json.loads(path.read_text(encoding="utf-8"))["function_id"] == 7
        with pytest.raises(ValueError, match="used by"):
            to_iohprofiler(runner, tmp_path, ids={"ackley": 7, "sphere": 7})

    def test_untraced_runs(self, tmp_path):
        runner = _runner(random_search, "RS", record_trace=False)
        runner.run_suite(["sphere"])
        with pytest.raises(ValueError, match="record_trace"):
            to_iohprofiler(runner, tmp_path)

    def test_failed_runs_are_left_out_with_a_warning(self, tmp_path):
        def failing(func, bounds):
            raise RuntimeError("boom")

        good = _runner(random_search, "RS", n_runs=1)
        bad = _runner(failing, "Bad", n_runs=1)
        good.run_suite(["sphere"])
        bad.run_suite(["sphere"])
        with pytest.warns(UserWarning, match="left out 1 run"):
            files = to_iohprofiler([good, bad], tmp_path)
        assert [p.parent.name for p in files] == ["RS"]

    def test_algorithm_names_that_clash_as_folders(self, tmp_path):
        a, b = _runner(random_search, "A/B", n_runs=1), _runner(random_search, "A B", n_runs=1)
        a.run_suite(["sphere"])
        b.run_suite(["sphere"])
        files = to_iohprofiler([a, b], tmp_path)
        assert len({p.parent for p in files}) == 2
