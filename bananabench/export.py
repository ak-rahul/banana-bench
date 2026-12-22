"""
Export benchmark results to other tools' formats.

:func:`to_iohprofiler` writes runs in the IOHprofiler format, so that IOHanalyzer
(https://iohanalyzer.liacs.nl, or the ``IOHanalyzer`` R package) can analyse them: fixed-target
and fixed-budget views, ERT, ECDFs and statistical tests, with interactive plots.

The format (IOHexperimenter's, version 0.3.3 onwards) has, per algorithm and function:

- a JSON meta file, ``IOHprofiler_f<id>_<name>.json``, naming the suite, function,
  algorithm and the logged attributes, and listing one scenario per dimension with each run's
  instance, evaluation count and best point;
- a data file per dimension, ``data_f<id>_<name>/IOHprofiler_f<id>_DIM<d>.dat``. Each run
  starts with the header line ``evaluations raw_y`` and then lists one row per improvement:
  the evaluation number and the best value so far. The last row of a run is its last
  evaluation, so the analyzer knows how long the run went on.

IOHanalyzer is published under BSD-3-Clause; nothing of it is used here except the file
format, which this module writes from its description (Wang, Vermetten, Ye, Doerr & Bäck 2022,
ACM TELO 2(1); arXiv:2007.03953; and the IOHprofiler documentation of the data format).

License: MIT
"""

from __future__ import annotations

import json
import math
import re
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .metadata import BENCHMARK_SUITE

__all__ = ["IOH_FORMAT_VERSION", "function_ids", "to_iohprofiler"]

#: The IOHexperimenter format version written into the meta files. IOHanalyzer reads files
#: from 0.3.3 onwards in this layout.
IOH_FORMAT_VERSION = "0.3.3"

#: Functions not in the registry get ids from here up, in name order.
_USER_ID_START = 1001

_REGISTRY_IDS = {name: i + 1 for i, name in enumerate(BENCHMARK_SUITE)}


def function_ids(names: Sequence[str]) -> dict[str, int]:
    """
    The IOHprofiler function ids :func:`to_iohprofiler` uses.

    A registry function keeps its position in ``BENCHMARK_SUITE`` (1-based), so its id is
    the same in every export. Other names (user problems) get ids from 1001 up, in
    alphabetical order of the names passed.

    Examples
    --------
    >>> function_ids(["sphere", "my_problem"])["my_problem"]
    1001
    """
    ids = {name: _REGISTRY_IDS[name] for name in names if name in _REGISTRY_IDS}
    others = sorted({name for name in names if name not in _REGISTRY_IDS})
    ids.update({name: _USER_ID_START + i for i, name in enumerate(others)})
    return ids


def _safe(text: str) -> str:
    """A file-name-safe version of ``text``."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._")
    return cleaned or "unnamed"


def _result_groups(items: Any) -> dict[str, list[dict[str, Any]]]:
    """``{algorithm: results}`` from runners, result lists, or a mix."""
    from .analysis import _as_result_sets

    groups: dict[str, list[dict[str, Any]]] = {}
    for result_set in _as_result_sets(items):
        groups.setdefault(str(result_set.algorithm_name), []).extend(
            dict(r) for r in result_set.results
        )
    return groups


def _run_rows(result: Mapping[str, Any]) -> list[tuple[int, float]]:
    """A run's data rows: improvements, then the last evaluation."""
    rows: list[tuple[int, float]] = []
    best = math.inf
    for evaluation, value in result["trace"]:
        value = float(value)
        # Non-finite values aren't valid JSON or improvements an analyzer can use.
        if math.isfinite(value) and value < best:
            best = value
            rows.append((int(evaluation), value))
    n_evals = int(result.get("n_evals") or 0)
    if rows and n_evals > rows[-1][0]:
        rows.append((n_evals, rows[-1][1]))
    return rows


def _number(value: float) -> str:
    return repr(float(value))


def to_iohprofiler(
    runs: Any,
    directory: str | Path,
    *,
    suite: str = "banana-bench",
    algorithm_info: str | Mapping[str, str] = "",
    ids: Mapping[str, int] | None = None,
) -> list[Path]:
    """
    Write runs in the IOHprofiler format, one folder per algorithm.

    Parameters
    ----------
    runs : BenchmarkRunner, or a sequence of runners or result lists
        Runs recorded with ``record_trace=True`` (the format is built from the traces). Result
        lists, such as :func:`bananabench.load_results` returns, are split by their
        ``algorithm`` field.
    directory : str or Path
        Where to write. Each algorithm gets ``directory/<algorithm>/``, the unit IOHanalyzer
        loads (zip a folder to upload it).
    suite : str, default="banana-bench"
        The ``suite`` field of the meta files.
    algorithm_info : str or mapping, default=""
        Free text for the ``algorithm.info`` field: one string for every algorithm, or
        ``{algorithm: info}``.
    ids : mapping, optional
        ``{function: id}`` overrides for the function ids; see :func:`function_ids` for the
        defaults.

    Returns
    -------
    list of Path
        The meta files written.

    Raises
    ------
    ValueError
        If no run has a trace, a function id is used by two functions, or a function's runs
        mix train and test instances (the format has no splits, so they would merge).

    Warns
    -----
    UserWarning
        For runs left out: failed runs and runs without a trace or an evaluation. Problem
        instances keep their instance id (``instance``, default 1); IOHanalyzer averages over
        instances the same way it does for COCO and IOHexperimenter data.
    """
    groups = _result_groups(runs)
    directory = Path(directory)
    usable: dict[str, list[dict[str, Any]]] = {}
    skipped = 0
    for algorithm, results in groups.items():
        kept = []
        for r in results:
            if r.get("success") and r.get("trace") and _run_rows(r):
                kept.append(r)
            else:
                skipped += 1
        if kept:
            usable[algorithm] = kept
    if not usable:
        raise ValueError("No run has a trace to export; create the runners with record_trace=True.")
    if skipped:
        warnings.warn(
            f"to_iohprofiler left out {skipped} run(s) that failed or have no trace.",
            UserWarning,
            stacklevel=2,
        )

    splits: dict[str, set[str]] = {}
    for results in usable.values():
        for r in results:
            splits.setdefault(r["function"], set()).add(str(r.get("split", "train")))
    mixed = sorted(name for name, found in splits.items() if len(found) > 1)
    if mixed:
        # IOHprofiler has instances but no splits: train and test instance k would merge.
        raise ValueError(
            f"Runs on {mixed} mix train and test instances; export each split separately."
        )

    names = sorted(splits)
    id_map = function_ids(names)
    if ids:
        id_map.update({str(k): int(v) for k, v in ids.items()})
    used: dict[int, str] = {}
    for name in names:
        other = used.setdefault(id_map[name], name)
        if other != name:
            raise ValueError(f"Function id {id_map[name]} is used by {other!r} and {name!r}.")

    written: list[Path] = []
    folders: dict[str, str] = {}
    for algorithm, results in usable.items():
        folder = _safe(algorithm)
        if folder in folders.values():
            folder = f"{folder}_{len(folders) + 1}"
        folders[algorithm] = folder
        info = (
            algorithm_info.get(algorithm, "")
            if isinstance(algorithm_info, Mapping)
            else str(algorithm_info)
        )
        by_function: dict[str, list[dict[str, Any]]] = {}
        for r in results:
            by_function.setdefault(r["function"], []).append(r)
        for function, function_runs in sorted(by_function.items()):
            written.append(
                _write_function(
                    directory / folder,
                    function,
                    id_map[function],
                    function_runs,
                    algorithm,
                    info,
                    suite,
                )
            )
    return written


def _write_function(
    folder: Path,
    function: str,
    function_id: int,
    runs: list[dict[str, Any]],
    algorithm: str,
    info: str,
    suite: str,
) -> Path:
    stem = f"f{function_id}_{_safe(function)}"
    data_folder = folder / f"data_{stem}"
    data_folder.mkdir(parents=True, exist_ok=True)
    by_dim: dict[int, list[dict[str, Any]]] = {}
    for r in runs:
        by_dim.setdefault(int(r["dimension"]), []).append(r)

    scenarios = []
    for dim, dim_runs in sorted(by_dim.items()):
        data_path = data_folder / f"IOHprofiler_f{function_id}_DIM{dim}.dat"
        meta_runs = []
        with open(data_path, "w", encoding="utf-8", newline="\n") as f:
            for r in dim_runs:
                rows = _run_rows(r)
                f.write("evaluations raw_y\n")
                for evaluation, value in rows:
                    f.write(f"{evaluation} {_number(value)}\n")
                best_evals, best_y = min(
                    ((e, v) for e, v in rows), key=lambda row: (row[1], row[0])
                )
                best: dict[str, Any] = {"evals": best_evals, "y": best_y}
                if r.get("trace_best_x") is not None:
                    best["x"] = [float(v) for v in r["trace_best_x"]]
                meta_runs.append(
                    {
                        "instance": 1 if r.get("instance") is None else int(r["instance"]),
                        "evals": int(r.get("n_evals") or rows[-1][0]),
                        "best": best,
                    }
                )
        scenarios.append(
            {
                "dimension": dim,
                "path": f"data_{stem}/{data_path.name}",
                "runs": meta_runs,
            }
        )

    meta = {
        "version": IOH_FORMAT_VERSION,
        "suite": suite,
        "function_id": function_id,
        "function_name": function,
        "maximization": False,
        "algorithm": {"name": algorithm, "info": info},
        "attributes": ["evaluations", "raw_y"],
        "scenarios": scenarios,
    }
    meta_path = folder / f"IOHprofiler_{stem}.json"
    meta_path.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return meta_path
