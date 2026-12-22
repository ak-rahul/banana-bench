"""
Problem instances: shifted, optionally rotated copies with a relocated optimum.

Most classic benchmark functions have their optimum at or near the centre of the box, often at
the origin. An optimizer can exploit that, deliberately or through a flawed operator, and look
far better than it is (Kudela 2022; see :func:`bananabench.analysis.center_bias_test`). Tuning
an optimizer, or letting an LLM design one, on a fixed function set has the same problem: it
can overfit to the functions it has seen.

Instances answer both. :func:`make_instance` turns a scalar problem ``f`` into

    f_I(x) = f(R (x - o) + x*) + c

where ``x*`` is the function's documented minimizer, ``o`` a new optimum drawn uniformly from
the box (shrunk by ``margin`` on every side), ``R`` a random rotation (optional) and ``c`` a
random offset of the minimum value (optional, as COCO does with its ``f_opt``). ``f_I(o) = f(x*)
+ c`` exactly, so the instance's minimum is known to the same precision as the function's.

Instances are deterministic and algorithm-independent: instance ``k`` of a function at a given
dimension is the same object for every algorithm and every run, seeded from the function name,
the dimension, the instance id and the split. ``split="test"`` draws from a stream that never
meets ``split="train"``, which gives held-out instances for validating tuned or generated
optimizers on problems they have never seen.

Only functions whose documented minimum is provably the global minimum over all of R^n can be
transformed safely, because the instance evaluates ``f`` outside its box: those listed in
:data:`INSTANCE_SAFE_FUNCTIONS`, each with its proof in ``metadata.GLOBAL_MINIMUM_PROOFS``. Any
other problem needs ``force=True``, which makes the caller responsible for that guarantee.

References
----------
Hansen, N., Finck, S., Ros, R. & Auger, A. (2009). Real-Parameter Black-Box Optimization
Benchmarking 2009: Noiseless Functions Definitions. INRIA RR-6829. (Instances as shifted,
rotated, offset copies.)

Mezzadri, F. (2007). How to Generate Random Matrices from the Classical Compact Groups.
Notices of the AMS 54(5), 592-604. (Haar-uniform rotations by QR with a sign correction.)

License: MIT
"""

from __future__ import annotations

import operator
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .metadata import BENCHMARK_SUITE, GLOBAL_MINIMUM_PROOFS
from .problems import ScalarProblem, get_problem

__all__ = [
    "INSTANCE_SAFE_FUNCTIONS",
    "SPLITS",
    "InstanceSpec",
    "instance_rng",
    "make_instance",
    "make_instances",
    "random_rotation",
]

#: Functions that are safe to shift and rotate: their minimum is global on all of R^n.
INSTANCE_SAFE_FUNCTIONS: tuple[str, ...] = tuple(sorted(GLOBAL_MINIMUM_PROOFS))

#: Instance splits. Their random streams never overlap.
SPLITS = ("train", "test")
_SPLIT_CODES = {"train": 0, "test": 1}
# Distinguishes instance streams from any other SeedSequence use of the same entropy.
_INSTANCE_DOMAIN = 0x1A57A9CE


def _instance_id(value: Any, label: str = "instance_id") -> int:
    """``value`` as a non-negative int; floats and bools are refused, not truncated."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{label} must be an integer, got {value!r}.")
    try:
        number = operator.index(value)
    except TypeError:
        raise TypeError(f"{label} must be an integer, got {value!r}.") from None
    if number < 0:
        raise ValueError(f"{label} must be non-negative.")
    return number


def instance_rng(
    name: str, dim: int, instance_id: int, split: str = "train"
) -> np.random.Generator:
    """
    The random generator behind one instance.

    Seeded from ``crc32(name)``, ``dim``, ``instance_id`` and the split, so it is the same in
    every process and on every platform, and different splits never share a stream.
    """
    if split not in _SPLIT_CODES:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}.")
    instance_id = _instance_id(instance_id)
    dim = _instance_id(dim, "dim")
    entropy = [
        _INSTANCE_DOMAIN,
        zlib.crc32(name.encode("utf-8")),
        dim,
        instance_id,
        _SPLIT_CODES[split],
    ]
    return np.random.default_rng(np.random.SeedSequence(entropy))


def random_rotation(dim: int, rng: np.random.Generator) -> np.ndarray:
    """
    A Haar-uniform random rotation matrix (orthogonal, determinant +1).

    QR of a standard normal matrix, with the signs of ``R``'s diagonal moved into ``Q``
    (Mezzadri 2007), so the distribution is uniform; one column is then flipped if needed to
    make the determinant +1.
    """
    if dim < 1:
        raise ValueError("dim must be at least 1.")
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


@dataclass(frozen=True)
class InstanceSpec:
    """
    How a runner turns each run into an instance (see ``BenchmarkRunner(instances=...)``).

    Parameters
    ----------
    rotate : bool, default=False
        Also rotate the landscape about the new optimum.
    offset : bool, default=False
        Add a random offset in [-1000, 1000] (multiples of 0.25) to every value.
    split : {"train", "test"}, default="train"
        Which instance stream to draw from.
    ids : sequence of int, optional
        Instance id per run. Defaults to run ``r`` (1-based) using instance ``r``, the COCO
        convention.
    margin : float, default=0.2
        Fraction of each coordinate's width kept clear of the box edges when placing the new
        optimum.
    """

    rotate: bool = False
    offset: bool = False
    split: str = "train"
    ids: tuple[int, ...] | None = None
    margin: float = 0.2

    def __post_init__(self) -> None:
        if self.split not in _SPLIT_CODES:
            raise ValueError(f"split must be one of {SPLITS}, got {self.split!r}.")
        if not 0 <= self.margin < 0.5:
            raise ValueError("margin must be in [0, 0.5).")
        if self.ids is not None:
            object.__setattr__(self, "ids", tuple(_instance_id(i, "ids") for i in self.ids))

    def instance_id(self, run_index: int) -> int:
        """Instance id of 0-based run ``run_index``."""
        if self.ids is None:
            return run_index + 1
        if run_index >= len(self.ids):
            raise ValueError(
                f"InstanceSpec.ids has {len(self.ids)} ids, run {run_index + 1} needs more."
            )
        return self.ids[run_index]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rotate": self.rotate,
            "offset": self.offset,
            "split": self.split,
            "ids": None if self.ids is None else list(self.ids),
            "margin": self.margin,
        }


class _InstanceFunction:
    """``f(R (x - o) + x*) + c`` as a picklable callable (parallel runs pickle it)."""

    def __init__(
        self,
        base: ScalarProblem,
        new_optimum: np.ndarray,
        old_optimum: np.ndarray,
        rotation: np.ndarray | None,
        offset: float,
    ) -> None:
        self.base = base
        self.new_optimum = new_optimum
        self.old_optimum = old_optimum
        self.rotation = rotation
        self.offset = offset

    def __call__(self, x: np.ndarray) -> float:
        z = x - self.new_optimum
        if self.rotation is not None:
            z = self.rotation @ z
        # Evaluate the underlying function directly: the transformed point may lie outside
        # the base problem's box, which is the point of an instance.
        return float(self.base.function(z + self.old_optimum)) + self.offset


def make_instance(
    problem: ScalarProblem | str,
    instance_id: int,
    *,
    rotate: bool = False,
    offset: bool = False,
    split: str = "train",
    margin: float = 0.2,
    dim: int | None = None,
    force: bool = False,
) -> ScalarProblem:
    """
    Instance ``instance_id`` of a scalar problem: a shifted, optionally rotated and offset copy.

    Parameters
    ----------
    problem : ScalarProblem or str
        The base problem, or a name from ``BENCHMARK_SUITE`` (built at ``dim``).
    instance_id : int
        Non-negative instance number. The same id always gives the same instance.
    rotate : bool, default=False
        Rotate the landscape about the new optimum with a Haar-random rotation.
    offset : bool, default=False
        Add a random offset in [-1000, 1000] (multiples of 0.25, so exact in binary) to every
        value, so the minimum value is no longer a round number an optimizer could target.
    split : {"train", "test"}, default="train"
        Instance stream. ``"test"`` instances are held out: they never coincide with
        ``"train"`` ones.
    margin : float, default=0.2
        Fraction of each coordinate's width kept clear of the box edges when placing the new
        optimum.
    dim : int, optional
        Dimension, when ``problem`` is a name.
    force : bool, default=False
        Allow a problem outside :data:`INSTANCE_SAFE_FUNCTIONS`. Only do this for a problem
        whose minimum you know is global on all of R^n. Without it, a problem counts as
        instance-safe only if it evaluates the registry's own function for that name, so a
        user problem that merely shares a safe function's name is refused.

    Returns
    -------
    ScalarProblem
        Same name with ``@<id>`` (``@test<id>`` for the test split), the base box, the new
        minimizer and minimum, and provenance recording the transform. Its ``base_name``,
        ``instance_id`` and ``split`` attributes identify it.

    Raises
    ------
    TypeError
        If ``instance_id`` isn't an integer.
    ValueError
        If the problem isn't instance-safe (and ``force`` is false), or has no known minimum or
        no unique documented minimizer.

    Examples
    --------
    >>> from bananabench.instances import make_instance
    >>> inst = make_instance("rastrigin", 3, dim=4, rotate=True)
    >>> inst.name, inst.known_minimum
    ('rastrigin@3', 0.0)
    >>> inst(inst.optimal_point)
    0.0
    """
    instance_id = _instance_id(instance_id)
    if isinstance(problem, str):
        problem = get_problem(problem, dim, suite="scalar")  # type: ignore[assignment]
    elif dim is not None and dim != problem.dim:
        raise ValueError(f"dim={dim} doesn't match the problem's dim={problem.dim}.")
    if not isinstance(problem, ScalarProblem):
        raise TypeError("make_instance needs a ScalarProblem.")
    base_name = getattr(problem, "base_name", problem.name)
    if getattr(problem, "instance_id", None) is not None:
        raise ValueError("problem is already an instance; build instances from the base problem.")
    registered = BENCHMARK_SUITE.get(base_name, {}).get("function")
    safe = base_name in INSTANCE_SAFE_FUNCTIONS and problem.function is registered
    if not force and not safe:
        reason = (
            "it evaluates a different function than the registry's of that name"
            if base_name in INSTANCE_SAFE_FUNCTIONS
            else "its minimum isn't proven global outside its box"
        )
        raise ValueError(
            f"{base_name!r} isn't instance-safe: {reason}, and an instance evaluates it "
            "outside the box. See INSTANCE_SAFE_FUNCTIONS, or pass force=True if you know the "
            "minimum is global on R^n."
        )
    if problem.known_minimum is None:
        raise ValueError(f"{base_name!r} has no known minimum at dim={problem.dim}.")
    if len(problem.optimal_points) != 1:
        raise ValueError(
            f"{base_name!r} needs exactly one documented minimizer, has "
            f"{len(problem.optimal_points)}."
        )
    if not 0 <= margin < 0.5:
        raise ValueError("margin must be in [0, 0.5).")

    rng = instance_rng(base_name, problem.dim, instance_id, split)
    lower, upper = problem.lower, problem.upper
    width = upper - lower
    new_optimum = rng.uniform(lower + margin * width, upper - margin * width)
    # Draw the rotation and offset even when unused, so turning one on doesn't change the
    # optimum location of the same instance id.
    rotation_matrix = random_rotation(problem.dim, rng)
    offset_value = float(rng.integers(-4000, 4001)) / 4.0

    rotation = rotation_matrix if rotate else None
    shift = offset_value if offset else 0.0
    old_optimum = np.array(problem.optimal_points[0], dtype=float)
    function = _InstanceFunction(problem, new_optimum, old_optimum, rotation, shift)

    transform = "shifted" + (", rotated" if rotate else "") + (", offset" if offset else "")
    provenance = problem.provenance.replace(
        notes=(problem.provenance.notes + " " if problem.provenance.notes else "")
        + f"Instance {instance_id} ({split} split): {transform} copy of {base_name}.",
        extra={
            **problem.provenance.extra,
            "instance": {
                "base": base_name,
                "id": int(instance_id),
                "split": split,
                "rotate": bool(rotate),
                "offset": shift,
                "margin": float(margin),
            },
        },
    )
    suffix = f"@{instance_id}" if split == "train" else f"@{split}{instance_id}"
    instance = ScalarProblem(
        base_name + suffix,
        function,
        problem.bounds,
        known_minimum=problem.known_minimum + shift,
        optimal_points=new_optimum,
        # A rotation couples the variables, so a separable function no longer is.
        properties=(problem.properties - {"separable"}) | {"non-separable"}
        if rotate
        else problem.properties,
        provenance=provenance,
        description=problem.description,
    )
    instance.base_name = base_name  # type: ignore[attr-defined]
    instance.instance_id = int(instance_id)  # type: ignore[attr-defined]
    instance.split = split  # type: ignore[attr-defined]
    return instance


def make_instances(
    problem: ScalarProblem | str,
    instance_ids: Sequence[int],
    **kwargs: Any,
) -> list[ScalarProblem]:
    """:func:`make_instance` for several ids."""
    return [make_instance(problem, i, **kwargs) for i in instance_ids]
