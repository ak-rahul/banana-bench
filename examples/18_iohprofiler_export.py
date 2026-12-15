"""
Exporting runs for IOHanalyzer, and reproducing an analysis from saved files.

`to_iohprofiler` writes runs recorded with `record_trace=True` in the IOHprofiler
format (JSON meta files plus .dat traces), one folder per algorithm. Zip a folder and
upload it to https://iohanalyzer.liacs.nl, or load it in a local IOHanalyzer.

`save_results` also writes a `<name>.meta.json` sidecar (versions, platform, seed,
budget, and each problem's provenance), and `load_results` reads both back, so the
analysis functions run on saved files as well as on live runners.
"""

import tempfile
from pathlib import Path

from bananabench import BenchmarkRunner, load_results, to_iohprofiler
from bananabench.analysis import ert_from_runners
from bananabench.baselines import one_plus_one_es, random_search


def main():
    runners = []
    for algorithm, name in ((random_search, "RandomSearch"), (one_plus_one_es, "OnePlusOneES")):
        runner = BenchmarkRunner(
            algorithm,
            name,
            n_runs=5,
            seed=0,
            verbose=False,
            show_progress=False,
            max_evals=lambda d: 300 * d,
            record_trace=True,
        )
        runner.run_suite(["sphere", "rosenbrock"], dimensions={"sphere": 5, "rosenbrock": 5})
        runners.append(runner)

    with tempfile.TemporaryDirectory() as tmp:
        written = to_iohprofiler(runners, Path(tmp) / "ioh")
        print("IOHprofiler files:")
        for path in written:
            print("  ", path.relative_to(tmp))

        # Save one runner's results, then reproduce an analysis from the files alone.
        target = Path(tmp) / "es.json"
        runners[1].save_results(target, format="json")
        results, metadata = load_results(target)
        print(
            f"\nloaded {len(results)} results; the sidecar records banana-bench "
            f"{metadata['banana_bench_version']} and seed {metadata['seed']}"
        )
        print("ERT to 1e-2 from the saved file:", ert_from_runners([results], target=1e-2))


if __name__ == "__main__":
    main()
