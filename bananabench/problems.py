"""
One interface for every problem: the ``Problem`` classes and the cross-suite registry.

banana-bench's suites grew up with different shapes: scalar functions with a rich metadata
entry, constrained problems returning ``(f, g, h)``, multi-objective problems returning a
vector and scored against a Pareto front. A :class:`Problem` puts every one of them, and any
problem a user or an adapter brings, behind the same object:

- ``name``, ``kind`` (``"scalar"``, ``"constrained"`` or ``"multiobjective"``), ``dim``;
- ``bounds``, a read-only ``(dim, 2)`` array, with ``lower``/``upper``;
- ``evaluate(x)`` (also ``problem(x)``), which checks ``x`` has ``dim`` entries;
- ``properties`` (a frozenset of tags) and ``provenance`` (a
  :class:`~bananabench.provenance.Provenance`: sources, cross-checks, minimum status);
- per kind: ``known_minimum``/``optimal_points`` (scalar, constrained),
  constraint counts (constrained), ``n_objectives``/``pareto_front()`` (multi-objective).

The name-based API is unchanged: ``get_problem("rastrigin", dim=5)`` builds the problem from
``BENCHMARK_SUITE``, and every runner accepts either a name or a ``Problem``. Wrapping your own
function is one line::

    >>> import numpy as np
    >>> from bananabench.problems import ScalarProblem
    >>> p = ScalarProblem("shifted_sphere", lambda x: float(np.sum((x - 1) ** 2)),
    ...                   bounds=[(-5, 5)], dim=3, known_minimum=0.0, optimal_points=[1, 1, 1])
    >>> p(np.ones(3))
    0.0

License: MIT
"""

from __future__ import annotations

import functools
import operator
from collections.abc import Callable, Iterable
from typing import Any, ClassVar

import numpy as np

from .provenance import Provenance
from .utils import normalize_bounds

__all__ = [
    "KINDS",
    "SUITES",
    "ConstrainedProblem",
    "MultiObjectiveProblem",
    "Problem",
    "ScalarProblem",
    "get_problem",
    "list_problems",
]

#: Problem kinds, the value of :attr:`Problem.kind`.
KINDS = ("scalar", "constrained", "multiobjective")

#: Registry suites :func:`get_problem` resolves names against, in lookup order.
SUITES = ("scalar", "constrained", "engineering", "multiobjective")


def _as_int(value: Any, label: str, minimum: int) -> int:
    """``value`` as an int of at least ``minimum``; floats and bools are refused, not truncated."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{label} must be an integer, got {value!r}.")
    try:
        number = operator.index(value)
    except TypeError:
        raise TypeError(f"{label} must be an integer, got {value!r}.") from None
    if number < minimum:
        raise ValueError(f"{label} must be at least {minimum}, got {number}.")
    return number


def _as_minimum(value: Any) -> float | None:
    """A known minimum as a finite float, or ``None``."""
    if value is None:
        return None
    number = float(value)
    if not np.isfinite(number):
        raise ValueError("known_minimum must be finite or None.")
    return number


def _as_bounds(bounds: Any, dim: int | None) -> np.ndarray:
    """Turn any accepted bounds shape into a validated, read-only ``(dim, 2)`` float array."""
    if isinstance(bounds, np.ndarray) and bounds.ndim == 2:
        array = np.array(bounds, dtype=float)
        if dim is not None and array.shape[0] != dim:
            raise ValueError(f"bounds have {array.shape[0]} rows, expected dim={dim}.")
    else:
        if dim is None:
            seq = list(bounds)
            pairs = all(isinstance(b, (tuple, list, np.ndarray)) and len(b) == 2 for b in seq)
            if not seq or not pairs:
                raise ValueError(
                    f"Pass dim, or bounds as one (min, max) pair per dimension; got {bounds!r}."
                )
            if len(seq) == 1:
                raise ValueError("A single (min, max) pair needs an explicit dim.")
            dim = len(seq)
        array = np.asarray(normalize_bounds(bounds, int(dim)), dtype=float)
    if array.ndim != 2 or array.shape[1] != 2 or array.shape[0] < 1:
        raise ValueError(f"bounds must have shape (dim, 2), got {array.shape}.")
    if not np.all(np.isfinite(array)):
        raise ValueError("bounds must be finite.")
    if np.any(array[:, 0] >= array[:, 1]):
        raise ValueError("every lower bound must be strictly below its upper bound.")
    array.setflags(write=False)
    return array


def _as_points(points: Any, dim: int) -> tuple[np.ndarray, ...]:
    """Turn ``None``, one point, or a ``(k, dim)`` array into a tuple of read-only points."""
    if points is None:
        return ()
    array = np.asarray(points, dtype=float)
    if array.size == 0:
        return ()
    if array.ndim == 1:
        array = array[None, :]
    if array.ndim != 2 or array.shape[1] != dim:
        raise ValueError(
            f"optimal points must have {dim} coordinates each, got shape {np.shape(points)}."
        )
    result = []
    for row in array:
        point = row.copy()
        point.setflags(write=False)
        result.append(point)
    return tuple(result)


class Problem:
    """
    Base class of every problem: a named function on a box.

    Use one of the concrete subclasses, :class:`ScalarProblem`,
    :class:`ConstrainedProblem` or :class:`MultiObjectiveProblem`.

    Parameters
    ----------
    name : str
        Problem name, used as the ``function`` field of runner results.
    function : callable
        The underlying ``function(x)``. It receives a float array of shape ``(dim,)``.
    bounds : array-like
        One ``(min, max)`` pair replicated (with ``dim``), one pair per dimension, or a
        ``(dim, 2)`` array.
    dim : int, optional
        Number of variables. Inferred from per-dimension bounds when omitted.
    properties : iterable of str, optional
        Tags such as ``"multimodal"`` or ``"separable"``.
    provenance : Provenance, optional
        Where the problem comes from. Defaults to an empty record (``minimum_status``
        ``"unknown"``).
    description : str, optional
        Human-readable description; defaults to ``function.__doc__``.
    """

    kind: ClassVar[str] = "abstract"

    def __init__(
        self,
        name: str,
        function: Callable[..., Any],
        bounds: Any,
        *,
        dim: int | None = None,
        properties: Iterable[str] = (),
        provenance: Provenance | None = None,
        description: str | None = None,
    ) -> None:
        if not callable(function):
            raise TypeError("function must be callable.")
        self.name = str(name)
        self.function = function
        self._bounds = _as_bounds(bounds, None if dim is None else _as_int(dim, "dim", 1))
        self.dim = int(self._bounds.shape[0])
        self.properties = frozenset(str(p) for p in properties)
        self.provenance = provenance if provenance is not None else Provenance()
        self.description = description if description is not None else function.__doc__
        # Wrappers (wrappers.BenchmarkWrapper) and trackers read these from any callable.
        self.__name__ = self.name
        self.__doc__ = self.description

    @property
    def bounds(self) -> np.ndarray:
        """Read-only ``(dim, 2)`` array of ``(lower, upper)`` per variable."""
        return self._bounds

    @property
    def lower(self) -> np.ndarray:
        """Lower bounds, shape ``(dim,)``."""
        return self._bounds[:, 0]

    @property
    def upper(self) -> np.ndarray:
        """Upper bounds, shape ``(dim,)``."""
        return self._bounds[:, 1]

    def bounds_list(self) -> list[tuple[float, float]]:
        """Bounds as ``[(min, max), ...]``, the form runners pass to algorithms."""
        return [(float(lo), float(hi)) for lo, hi in self._bounds]

    def contains(self, x: Any, tol: float = 0.0) -> bool:
        """Whether ``x`` lies in the box, up to ``tol`` per coordinate."""
        x = self._check_x(x)
        return bool(np.all(x >= self.lower - tol) and np.all(x <= self.upper + tol))

    def _check_x(self, x: Any) -> np.ndarray:
        array = np.asarray(x, dtype=float)
        if array.shape != (self.dim,):
            if array.size != self.dim:
                raise ValueError(
                    f"{self.name} expects {self.dim} variables, got an input of shape "
                    f"{array.shape}."
                )
            array = array.reshape(self.dim)
        return array

    def evaluate(self, x: Any) -> Any:
        """Evaluate the problem at ``x``."""
        raise NotImplementedError

    def __call__(self, x: Any) -> Any:
        return self.evaluate(x)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready description (without the function itself)."""
        return {
            "name": self.name,
            "kind": self.kind,
            "dim": self.dim,
            "bounds": self._bounds.tolist(),
            "properties": sorted(self.properties),
            "provenance": self.provenance.to_dict(),
        }

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name!r}, dim={self.dim})"


class ScalarProblem(Problem):
    """
    A box-constrained problem with one objective: ``evaluate(x) -> float``.

    Parameters
    ----------
    name, function, bounds, dim, properties, provenance, description
        As for :class:`Problem`.
    known_minimum : float, optional
        The global minimum value, if known. Runners score ``|f - known_minimum|``.
    optimal_points : array-like, optional
        One minimizer (shape ``(dim,)``) or several (shape ``(k, dim)``).

    Examples
    --------
    >>> from bananabench.problems import get_problem
    >>> p = get_problem("sphere", dim=3)
    >>> p.known_minimum, p.optimal_point.tolist()
    (0.0, [0.0, 0.0, 0.0])
    """

    kind: ClassVar[str] = "scalar"

    def __init__(
        self,
        name: str,
        function: Callable[[np.ndarray], Any],
        bounds: Any,
        *,
        dim: int | None = None,
        known_minimum: float | None = None,
        optimal_points: Any = None,
        properties: Iterable[str] = (),
        provenance: Provenance | None = None,
        description: str | None = None,
    ) -> None:
        super().__init__(
            name,
            function,
            bounds,
            dim=dim,
            properties=properties,
            provenance=provenance,
            description=description,
        )
        self.known_minimum: float | None = _as_minimum(known_minimum)
        self.optimal_points = _as_points(optimal_points, self.dim)

    @property
    def optimal_point(self) -> np.ndarray | None:
        """The first documented minimizer, or ``None``."""
        return self.optimal_points[0] if self.optimal_points else None

    def evaluate(self, x: Any) -> float:
        """``f(x)`` as a Python float."""
        return float(self.function(self._check_x(x)))

    def to_dict(self) -> dict[str, Any]:
        record = super().to_dict()
        record["known_minimum"] = self.known_minimum
        record["optimal_points"] = [p.tolist() for p in self.optimal_points]
        return record


class ConstrainedProblem(Problem):
    """
    A constrained problem: ``evaluate(x) -> (f, g, h)``.

    ``g`` holds inequality values (feasible when ``g_i <= 0``) and ``h`` equality values
    (feasible when ``h_j == 0`` within a tolerance), the convention of
    :mod:`bananabench.g_suite`, :mod:`bananabench.engineering` and
    :mod:`bananabench.constraints`.

    Parameters
    ----------
    name, function, bounds, dim, properties, provenance, description
        As for :class:`Problem`.
    n_inequality, n_equality : int
        Constraint counts. ``evaluate`` checks the function returns exactly these.
    known_minimum : float, optional
        Best known feasible objective value.
    optimal_points : array-like, optional
        Documented minimizer(s).
    """

    kind: ClassVar[str] = "constrained"

    def __init__(
        self,
        name: str,
        function: Callable[[np.ndarray], Any],
        bounds: Any,
        *,
        n_inequality: int,
        n_equality: int,
        dim: int | None = None,
        known_minimum: float | None = None,
        optimal_points: Any = None,
        properties: Iterable[str] = (),
        provenance: Provenance | None = None,
        description: str | None = None,
    ) -> None:
        super().__init__(
            name,
            function,
            bounds,
            dim=dim,
            properties=properties,
            provenance=provenance,
            description=description,
        )
        self.n_inequality = _as_int(n_inequality, "n_inequality", 0)
        self.n_equality = _as_int(n_equality, "n_equality", 0)
        self.known_minimum: float | None = _as_minimum(known_minimum)
        self.optimal_points = _as_points(optimal_points, self.dim)

    @property
    def optimal_point(self) -> np.ndarray | None:
        """The first documented minimizer, or ``None``."""
        return self.optimal_points[0] if self.optimal_points else None

    def evaluate(self, x: Any) -> tuple[float, np.ndarray, np.ndarray]:
        """``(f, g, h)`` with ``g`` and ``h`` as 1-D float arrays."""
        f, g, h = self.function(self._check_x(x))
        g = np.atleast_1d(np.asarray(g, dtype=float)).reshape(-1)
        h = np.atleast_1d(np.asarray(h, dtype=float)).reshape(-1)
        if g.size != self.n_inequality or h.size != self.n_equality:
            raise ValueError(
                f"{self.name} returned {g.size} inequality and {h.size} equality values, "
                f"expected {self.n_inequality} and {self.n_equality}."
            )
        return float(f), g, h

    def violation(self, x: Any, tol: float = 1e-6) -> float:
        """Total constraint violation at ``x`` (Deb 2000; see :mod:`bananabench.constraints`)."""
        from .constraints import constraint_violation

        _, g, h = self.evaluate(x)
        return constraint_violation(g, h, tol=tol)

    def is_feasible(self, x: Any, tol: float = 1e-6) -> bool:
        """Whether every constraint holds at ``x`` within ``tol``."""
        return self.violation(x, tol=tol) == 0.0

    def to_dict(self) -> dict[str, Any]:
        record = super().to_dict()
        record.update(
            n_inequality=self.n_inequality,
            n_equality=self.n_equality,
            known_minimum=self.known_minimum,
            optimal_points=[p.tolist() for p in self.optimal_points],
        )
        return record


class MultiObjectiveProblem(Problem):
    """
    A box-constrained problem with ``n_objectives`` objectives:
    ``evaluate(x) -> ndarray`` of shape ``(n_objectives,)``.

    Parameters
    ----------
    name, function, bounds, dim, properties, provenance, description
        As for :class:`Problem`.
    n_objectives : int
        Number of objectives, M.
    front : callable, optional
        ``front(n_points) -> (k, M)`` sample of the true Pareto front, used by
        :meth:`pareto_front` and by ``MOBenchmarkRunner`` for IGD.
    """

    kind: ClassVar[str] = "multiobjective"

    def __init__(
        self,
        name: str,
        function: Callable[[np.ndarray], Any],
        bounds: Any,
        *,
        n_objectives: int,
        dim: int | None = None,
        front: Callable[[int], np.ndarray] | None = None,
        properties: Iterable[str] = (),
        provenance: Provenance | None = None,
        description: str | None = None,
    ) -> None:
        super().__init__(
            name,
            function,
            bounds,
            dim=dim,
            properties=properties,
            provenance=provenance,
            description=description,
        )
        self.n_objectives = _as_int(n_objectives, "n_objectives", 1)
        self._front = front

    def evaluate(self, x: Any) -> np.ndarray:
        """The objective vector, shape ``(n_objectives,)``."""
        value = np.asarray(self.function(self._check_x(x)), dtype=float).reshape(-1)
        if value.size != self.n_objectives:
            raise ValueError(
                f"{self.name} returned {value.size} objectives, expected {self.n_objectives}."
            )
        return value

    @property
    def has_front(self) -> bool:
        """Whether a true Pareto front is available."""
        return self._front is not None

    def pareto_front(self, n_points: int = 200) -> np.ndarray:
        """A sample of the true Pareto front, shape ``(k, n_objectives)``."""
        if self._front is None:
            raise ValueError(f"{self.name} has no known Pareto front.")
        return np.asarray(self._front(n_points), dtype=float)

    def to_dict(self) -> dict[str, Any]:
        record = super().to_dict()
        record["n_objectives"] = self.n_objectives
        return record


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def list_problems(suite: str | None = None, kind: str | None = None) -> list[str]:
    """
    Names of the registered problems.

    Parameters
    ----------
    suite : str, optional
        One of :data:`SUITES`. ``None`` lists every suite, in :data:`SUITES` order.
    kind : str, optional
        One of :data:`KINDS`, to keep only problems of that kind.

    Examples
    --------
    >>> from bananabench.problems import list_problems
    >>> "g01" in list_problems(kind="constrained")
    True
    """
    from .engineering import ENGINEERING_SUITE
    from .g_suite import G_SUITE
    from .metadata import BENCHMARK_SUITE
    from .multiobjective import MO_SUITE

    registries: dict[str, tuple[str, Iterable[str]]] = {
        "scalar": ("scalar", BENCHMARK_SUITE),
        "constrained": ("constrained", G_SUITE),
        "engineering": ("constrained", ENGINEERING_SUITE),
        "multiobjective": ("multiobjective", MO_SUITE),
    }
    if suite is not None and suite not in registries:
        raise ValueError(f"suite must be one of {SUITES}, got {suite!r}.")
    if kind is not None and kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}.")
    names: list[str] = []
    for name in SUITES:
        suite_kind, registry = registries[name]
        if (suite is None or suite == name) and (kind is None or kind == suite_kind):
            names.extend(registry)
    return names


def _suite_of(name: str) -> str:
    for suite in SUITES:
        if name in list_problems(suite):
            return suite
    raise ValueError(f"Unknown problem {name!r}. list_problems() gives every registered name.")


def get_problem(
    name: str,
    dim: int | None = None,
    *,
    suite: str | None = None,
    n_objectives: int | None = None,
) -> Problem:
    """
    Build a registered problem by name.

    Parameters
    ----------
    name : str
        A name from :func:`list_problems`.
    dim : int, optional
        Number of variables. Defaults to the problem's default dimension. Constrained
        problems have a fixed dimension.
    suite : str, optional
        Restrict the lookup to one of :data:`SUITES`.
    n_objectives : int, optional
        Number of objectives, for scalable multi-objective problems (DTLZ, WFG).

    Returns
    -------
    Problem
        A :class:`ScalarProblem`, :class:`ConstrainedProblem` or
        :class:`MultiObjectiveProblem`.

    Notes
    -----
    A scalar function at a dimension other than its default keeps a known minimum only
    when the minimum carries over: the function is ``scalable`` and its minimizer is the
    same value in every coordinate (``f(c, ..., c)``, evaluated at the new dimension).
    Otherwise ``known_minimum`` is ``None`` and the provenance says why: scoring against
    the default dimension's minimum would be wrong.

    Examples
    --------
    >>> from bananabench.problems import get_problem
    >>> get_problem("rastrigin", dim=5)
    ScalarProblem('rastrigin', dim=5)
    >>> get_problem("dtlz2", n_objectives=4).n_objectives
    4
    """
    if suite is None:
        suite = _suite_of(name)
    elif name not in list_problems(suite):
        raise ValueError(f"{name!r} is not in suite {suite!r}.")
    if n_objectives is not None and suite != "multiobjective":
        raise ValueError("n_objectives applies to multi-objective problems only.")
    if suite == "scalar":
        return _scalar_problem(name, dim)
    if suite in ("constrained", "engineering"):
        return _constrained_problem(name, suite, dim)
    return _multiobjective_problem(name, dim, n_objectives)


def _scalar_problem(name: str, dim: int | None) -> ScalarProblem:
    from .metadata import BENCHMARK_SUITE, get_provenance

    info = BENCHMARK_SUITE[name]
    default_dim = int(info["default_dim"])
    dim = default_dim if dim is None else _as_int(dim, "dim", 1)
    if dim != default_dim and "scalable" not in info["properties"]:
        raise ValueError(
            f"{name} has a fixed dimension of {default_dim} (it isn't scalable), got dim={dim}."
        )
    function = info["function"]
    provenance = get_provenance(name)
    known_minimum = info["known_minimum"]
    raw = info["optimal_point"]
    raw_array = None if raw is None else np.asarray(raw, dtype=float)
    replicated = raw_array is not None and raw_array.size == 1

    points: Any = None
    if raw_array is not None:
        if replicated:
            points = np.full(dim, float(raw_array.reshape(-1)[0]))
        elif raw_array.shape[-1] == dim:
            points = raw_array

    if dim != default_dim:
        if replicated and "scalable" in info["properties"]:
            try:
                known_minimum = float(function(points))
            except (ValueError, IndexError) as e:
                raise ValueError(f"{name} is not defined at dim={dim}: {e}") from e
            provenance = provenance.replace(
                notes=(provenance.notes + " " if provenance.notes else "")
                + f"Minimum at dim={dim} is f at the documented minimizer, replicated."
            )
        else:
            known_minimum = None
            points = None
            provenance = provenance.replace(
                minimum_status="unknown",
                notes=f"No minimum is documented at dim={dim} (default dim={default_dim}).",
            )

    return ScalarProblem(
        name,
        function,
        info["bounds"],
        dim=dim,
        known_minimum=known_minimum,
        optimal_points=points,
        properties=info["properties"],
        provenance=provenance,
    )


def _constrained_problem(name: str, suite: str, dim: int | None) -> ConstrainedProblem:
    if suite == "constrained":
        from .g_suite import G_SUITE, G_SUITE_CROSS_CHECKS, G_SUITE_SOURCE

        entry: Any = G_SUITE[name]
        notes = ""
        if name == "g20":
            notes = (
                "The report's best known point is slightly infeasible; the minimum is "
                "indicative. Bounds from pagmo only."
            )
        provenance = Provenance(
            sources=(G_SUITE_SOURCE,),
            cross_checks=G_SUITE_CROSS_CHECKS,
            minimum_status="best-known",
            notes=notes,
        )
        points = None
        properties: tuple[str, ...] = ("constrained",)
    else:
        from .engineering import ENGINEERING_SUITE

        entry = ENGINEERING_SUITE[name]
        sources = tuple(entry["sources"])
        notes = ""
        if name == "gear_train":
            notes = (
                "Integer optimum of the original problem. The function is evaluated at real "
                "x, where gear ratios matching 1/6.931 exactly reach 0."
            )
        provenance = Provenance(
            sources=sources[:1],
            cross_checks=sources[1:],
            minimum_status=entry["minimum_status"],
            notes=notes,
        )
        points = entry["optimal_point"]
        properties = ("constrained", "engineering")
    if dim is not None and _as_int(dim, "dim", 1) != entry["dim"]:
        raise ValueError(f"{name} has a fixed dimension of {entry['dim']}, got dim={dim}.")
    return ConstrainedProblem(
        name,
        entry["function"],
        entry["bounds"],
        dim=entry["dim"],
        n_inequality=entry["n_inequality"],
        n_equality=entry["n_equality"],
        known_minimum=entry["known_minimum"],
        optimal_points=points,
        properties=properties,
        provenance=provenance,
    )


def _multiobjective_problem(
    name: str, dim: int | None, n_objectives: int | None
) -> MultiObjectiveProblem:
    from .multiobjective import (
        MO_SUITE,
        get_mo_bounds,
        get_mo_default_dim,
        get_mo_function,
        get_mo_n_objectives,
        get_mo_provenance,
        get_pareto_front,
    )

    m = get_mo_n_objectives(name, n_objectives)
    dim = get_mo_default_dim(name, m) if dim is None else _as_int(dim, "dim", 1)
    function = get_mo_function(name, m)
    bounds = get_mo_bounds(name, dim, m)
    # Fail here, not at the first evaluation: DTLZ needs n >= M, WFG needs n > k (and an
    # even l for WFG2/3). The functions' own checks give the exact reason.
    try:
        function(np.asarray(bounds, dtype=float)[:, 0])
    except ValueError as e:
        raise ValueError(f"{name} is not defined at dim={dim}: {e}") from e
    return MultiObjectiveProblem(
        name,
        function,
        bounds,
        dim=dim,
        n_objectives=m,
        front=functools.partial(_front, get_pareto_front, name, m),
        properties=MO_SUITE[name]["properties"],
        provenance=get_mo_provenance(name),
    )


def _front(get_pareto_front: Callable[..., np.ndarray], name: str, m: int, n: int) -> np.ndarray:
    return get_pareto_front(name, n_points=n, n_objectives=m)
