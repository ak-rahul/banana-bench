"""
Problem generators: GNBG, the Generalized Numerical Benchmark Generator.

GNBG (Gandomi, Omidvar, Salgotra & Deb, arXiv:2312.07083) builds a problem from ``o``
components, each a transformed, rotated, scaled quadratic basin with its own minimum value:

    f(x) = min_k { sigma_k + ( T_k(R_k (x - m_k))^T H_k T_k(R_k (x - m_k)) )^lambda_k }

- ``m_k`` is the component's minimum position and ``sigma_k`` its minimum value;
- ``H_k`` is diagonal and positive: it sets the basin's conditioning, one entry per variable;
- ``R_k`` is a rotation, built from angles with Givens rotations (paper Algorithm 1);
- ``lambda_k > 0`` sets the basin's linearity: below 1 it narrows into a funnel, above 1 it
  flattens;
- ``T_k`` acts elementwise and adds local optima without moving the minimum::

      T(a) =  exp(log a   + mu_k1 (sin(omega_k1 log a)   + sin(omega_k2 log a)))    a > 0
      T(a) =  0                                                                    a = 0
      T(a) = -exp(log|a| + mu_k2 (sin(omega_k3 log|a|) + sin(omega_k4 log|a|)))    a < 0

Every component term is ``sigma_k`` plus a non-negative quantity that is zero only at ``m_k``,
so the global minimum over all of R^n is ``min_k sigma_k``, attained at the ``m_k`` of the
components that reach it. The minimum is known by construction, exactly, which makes GNBG
problems safe to audit, to relocate and to use for held-out testing.

What this module offers:

- :class:`GNBG`, a :class:`~bananabench.problems.ScalarProblem` built from explicit
  parameters, validated and evaluated with NumPy (:meth:`GNBG.evaluate_batch` evaluates many
  points at once);
- :func:`gnbg_rotation`, the paper's Givens construction of ``R`` from an angle matrix;
- :func:`random_gnbg`, reproducible random problems with separate ``train`` and ``test``
  streams, for tuning on one set of problems and testing on another;
- :func:`load_gnbg_mat`, a reader for the 24 instances of the GNBG test suite
  (Gandomi, Yazdani, Omidvar & Deb, arXiv:2312.07034) as the organizers distribute them, in
  MATLAB ``.mat`` files. It needs SciPy. The files are not bundled: they carry no licence
  statement, so download them from the organizers.

The formula, ``T`` and Algorithm 1 were checked against both papers. On all 24 official
instance files, the vectorized evaluator agrees with a term-by-term transcription of the
papers' equations to within 3e-15 relative, at random points and next to every component's
minimum, and reproduces each file's stored ``OptimumValue`` at its ``OptimumPosition``.

References
----------
Gandomi, A. H., Omidvar, M. N., Salgotra, R. & Deb, K. (2023). A Generalized and
Configurable Benchmark Generator for Continuous Unconstrained Numerical Optimization.
arXiv:2312.07083.

Gandomi, A. H., Yazdani, D., Omidvar, M. N. & Deb, K. (2023). GNBG-Generated Test Suite for
Box-Constrained Numerical Global Optimization. arXiv:2312.07034.

License: MIT
"""

from __future__ import annotations

import importlib.util
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .instances import SPLITS, instance_rng
from .problems import ScalarProblem
from .provenance import Provenance

__all__ = [
    "GNBG",
    "GNBG_SOURCE",
    "SCIPY_AVAILABLE",
    "gnbg_rotation",
    "gnbg_transform",
    "load_gnbg_mat",
    "random_gnbg",
]

# Checked without importing: only load_gnbg_mat needs SciPy, and it imports scipy.io then.
SCIPY_AVAILABLE = importlib.util.find_spec("scipy") is not None

GNBG_SOURCE = (
    "Gandomi, Omidvar, Salgotra & Deb (2023), A Generalized and Configurable Benchmark "
    "Generator for Continuous Unconstrained Numerical Optimization, arXiv:2312.07083"
)
_GNBG_SUITE_SOURCE = (
    "Gandomi, Yazdani, Omidvar & Deb (2023), GNBG-Generated Test Suite for Box-Constrained "
    "Numerical Global Optimization, arXiv:2312.07034"
)
_GNBG_PROOF = (
    "Each component is sigma_k plus a non-negative term that is zero only at m_k, so "
    "min_k sigma_k is the global minimum on R^n."
)
_ORTHOGONALITY_TOL = 1e-8


def _check_scipy() -> None:
    if not SCIPY_AVAILABLE:
        raise ImportError(
            "load_gnbg_mat requires SciPy. Install with: pip install 'banana-bench[stats]'"
        )


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def gnbg_transform(y: Any, mu: Any, omega: Any) -> np.ndarray:
    """
    GNBG's elementwise transformation ``T`` (arXiv:2312.07034, Eq. 2).

    Parameters
    ----------
    y : array-like
        Values to transform. The last axis runs over variables.
    mu : array-like, shape (..., 2)
        ``(mu_1, mu_2)``: amplitudes for positive and negative entries. Leading axes broadcast
        against ``y``'s leading axes.
    omega : array-like, shape (..., 4)
        ``(omega_1, ..., omega_4)``: frequencies, the first two for positive entries.

    Returns
    -------
    numpy.ndarray
        ``T(y)``, the same shape as ``y``. ``T(0) = 0`` and ``T`` keeps each entry's sign, so
        the quadratic form built on it is zero only where ``y`` is.

    Examples
    --------
    >>> import numpy as np
    >>> gnbg_transform(np.array([np.e, 0.0, -1.0]), [0.0, 0.0], [0, 0, 0, 0]).tolist()
    [2.718281828459045, 0.0, -1.0]
    """
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    omega = np.asarray(omega, dtype=float)
    if mu.shape[-1:] != (2,) or omega.shape[-1:] != (4,):
        raise ValueError("mu must end in an axis of 2 and omega in an axis of 4.")
    # Broadcast the per-component parameters over the variable axis.
    mu1, mu2 = mu[..., 0:1], mu[..., 1:2]
    w1, w2, w3, w4 = (omega[..., i : i + 1] for i in range(4))
    nonzero = y != 0
    log_abs = np.zeros_like(y)
    np.log(np.abs(y), out=log_abs, where=nonzero)
    positive = np.exp(log_abs + mu1 * (np.sin(w1 * log_abs) + np.sin(w2 * log_abs)))
    negative = -np.exp(log_abs + mu2 * (np.sin(w3 * log_abs) + np.sin(w4 * log_abs)))
    return np.where(y > 0, positive, np.where(y < 0, negative, 0.0))


def gnbg_rotation(theta: Any) -> np.ndarray:
    """
    A rotation matrix from an angle matrix, by the paper's Givens construction
    (arXiv:2312.07083, Algorithm 1).

    Starting from the identity, for every pair ``p < q`` with a non-zero angle, ``R`` is
    multiplied on the right by the Givens rotation ``G`` that equals the identity except
    ``G[p, p] = G[q, q] = cos(theta[p, q])``, ``G[p, q] = -sin(theta[p, q])`` and
    ``G[q, p] = sin(theta[p, q])``. Pairs are taken in row-major order (``p`` outer).

    Parameters
    ----------
    theta : array-like, shape (d, d)
        Angles. Only the strict upper triangle is read; a zero angle leaves variables ``p``
        and ``q`` without direct interaction.

    Returns
    -------
    numpy.ndarray, shape (d, d)
        An orthogonal matrix with determinant +1.

    Examples
    --------
    >>> import numpy as np
    >>> gnbg_rotation([[0, np.pi / 2], [0, 0]]).round(12).tolist()
    [[0.0, -1.0], [1.0, 0.0]]
    """
    theta = np.asarray(theta, dtype=float)
    if theta.ndim != 2 or theta.shape[0] != theta.shape[1]:
        raise ValueError(f"theta must be a square matrix, got shape {theta.shape}.")
    if not np.all(np.isfinite(theta)):
        raise ValueError("theta must be finite.")
    d = theta.shape[0]
    rotation = np.eye(d)
    for p in range(d - 1):
        for q in range(p + 1, d):
            angle = theta[p, q]
            if angle == 0.0:
                continue
            c, s = np.cos(angle), np.sin(angle)
            # R @ G only changes columns p and q of R.
            col_p, col_q = rotation[:, p].copy(), rotation[:, q].copy()
            rotation[:, p] = c * col_p + s * col_q
            rotation[:, q] = -s * col_p + c * col_q
    return rotation


def _broadcast(value: Any, shape: tuple[int, ...], label: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    try:
        array = np.broadcast_to(array, shape)
    except ValueError:
        raise ValueError(
            f"{label} has shape {np.shape(value)}, which doesn't broadcast to {shape}."
        ) from None
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{label} must be finite.")
    result = np.array(array)
    result.setflags(write=False)
    return result


# ---------------------------------------------------------------------------
# The problem
# ---------------------------------------------------------------------------


class GNBG(ScalarProblem):
    """
    A GNBG problem from explicit parameters.

    Parameters
    ----------
    min_positions : array-like, shape (o, d)
        Component minimum positions ``m_k``. A 1-D array is one component.
    sigmas : array-like, shape (o,)
        Component minimum values ``sigma_k``.
    h : array-like, shape (o, d)
        Diagonals of the ``H_k``; every entry must be positive. A scalar or a ``(d,)`` vector
        broadcasts to all components.
    mu : array-like, shape (o, 2), default=0
        Amplitudes of ``T``'s oscillation (0 switches it off).
    omega : array-like, shape (o, 4), default=0
        Frequencies of ``T``'s oscillation.
    lambdas : array-like, shape (o,), default=1
        Linearity exponents, all positive.
    rotations : array-like, shape (o, d, d), optional
        Orthogonal matrices ``R_k``. Identity when omitted. Use :func:`gnbg_rotation` to
        build them from angles.
    bounds : bounds, default=(-100, 100)
        The search box, in any form :class:`~bananabench.problems.Problem` accepts. Every
        globally optimal component's ``m_k`` must lie inside it.
    name : str, default="gnbg"
    max_evals, acceptance_threshold : optional
        A budget and target error that come with the problem, as the official instance
        files carry them. Stored, not enforced.
    provenance : Provenance, optional
        Defaults to the GNBG source with status ``by-construction``.
    description : str, optional

    Raises
    ------
    ValueError
        On inconsistent shapes, non-finite values, non-positive ``h`` or ``lambdas``,
        non-orthogonal rotations, or a global optimum outside the bounds.

    Examples
    --------
    >>> import numpy as np
    >>> p = GNBG(min_positions=[[1.0, 2.0]], sigmas=[-5.0], h=1.0, bounds=[(-10, 10)] * 2)
    >>> p.known_minimum, p(np.array([1.0, 2.0])), p(np.array([2.0, 2.0]))
    (-5.0, -5.0, -4.0)
    """

    def __init__(
        self,
        min_positions: Any,
        sigmas: Any,
        h: Any = 1.0,
        mu: Any = 0.0,
        omega: Any = 0.0,
        lambdas: Any = 1.0,
        rotations: Any = None,
        bounds: Any = (-100.0, 100.0),
        *,
        name: str = "gnbg",
        max_evals: int | None = None,
        acceptance_threshold: float | None = None,
        provenance: Provenance | None = None,
        description: str | None = None,
    ) -> None:
        positions = np.asarray(min_positions, dtype=float)
        if positions.ndim == 1:
            positions = positions[None, :]
        if positions.ndim != 2 or positions.shape[0] < 1 or positions.shape[1] < 1:
            raise ValueError(
                f"min_positions must have shape (o, d), got {np.shape(min_positions)}."
            )
        o, d = positions.shape
        self.n_components = int(o)
        self.min_positions = _broadcast(positions, (o, d), "min_positions")
        self.sigmas = _broadcast(np.asarray(sigmas, dtype=float).reshape(-1), (o,), "sigmas")
        self.h = _broadcast(h, (o, d), "h")
        if np.any(self.h <= 0):
            raise ValueError("Every entry of h must be positive.")
        self.mu = _broadcast(mu, (o, 2), "mu")
        self.omega = _broadcast(omega, (o, 4), "omega")
        self.lambdas = _broadcast(np.asarray(lambdas, dtype=float).reshape(-1), (o,), "lambdas")
        if np.any(self.lambdas <= 0):
            raise ValueError("Every lambda must be positive.")
        if rotations is None:
            rotation_array = np.broadcast_to(np.eye(d), (o, d, d))
        else:
            rotation_array = np.asarray(rotations, dtype=float)
            if rotation_array.ndim == 2:
                rotation_array = rotation_array[None, :, :]
        self.rotations = _broadcast(rotation_array, (o, d, d), "rotations")
        identity = np.eye(d)
        for k, r in enumerate(self.rotations):
            if not np.allclose(r @ r.T, identity, atol=_ORTHOGONALITY_TOL, rtol=0.0):
                raise ValueError(f"rotations[{k}] is not orthogonal.")
        self.max_evals = None if max_evals is None else int(max_evals)
        self.acceptance_threshold = (
            None if acceptance_threshold is None else float(acceptance_threshold)
        )

        best = float(np.min(self.sigmas))
        optimal = np.unique(self.min_positions[self.sigmas == best], axis=0)
        if provenance is None:
            provenance = Provenance(
                sources=(GNBG_SOURCE,),
                cross_checks=(_GNBG_SUITE_SOURCE,),
                minimum_status="by-construction",
                notes=_GNBG_PROOF,
            )
        super().__init__(
            name,
            self._evaluate_point,
            bounds,
            dim=d,
            known_minimum=best,
            optimal_points=optimal,
            properties=self._properties(),
            provenance=provenance,
            description=description
            if description is not None
            else f"GNBG problem with {o} component(s) in {d} dimension(s).",
        )
        for point in self.optimal_points:
            if not self.contains(point):
                raise ValueError(
                    "A globally optimal component's minimum position lies outside the bounds; "
                    "the box's minimum would then be unknown."
                )

    def _properties(self) -> tuple[str, ...]:
        tags = ["continuous"]
        identity = np.eye(self.min_positions.shape[1])
        single_axis_aligned = self.n_components == 1 and np.array_equal(self.rotations[0], identity)
        # Additively separable only as one axis-aligned component with lambda = 1.
        if single_axis_aligned and self.lambdas[0] == 1.0:
            tags.append("separable")
        else:
            tags.append("non-separable")
        if self.n_components == 1 and not np.any(self.mu):
            tags.append("unimodal")
        return tuple(tags)

    def _terms(self, x: np.ndarray) -> np.ndarray:
        """Component values for points ``x`` of shape (n, d): an array of shape (n, o)."""
        diff = x[:, None, :] - self.min_positions[None, :, :]
        rotated = np.einsum("kij,nkj->nki", self.rotations, diff)
        transformed = gnbg_transform(rotated, self.mu[None], self.omega[None])
        quadratic = np.sum(self.h[None] * transformed**2, axis=-1)
        return self.sigmas[None] + quadratic ** self.lambdas[None]

    def _evaluate_point(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=float).reshape(1, -1)
        return float(np.min(self._terms(x)))

    def evaluate_batch(self, points: Any) -> np.ndarray:
        """
        Evaluate many points at once.

        Parameters
        ----------
        points : array-like, shape (n, d)

        Returns
        -------
        numpy.ndarray, shape (n,)
        """
        x = np.asarray(points, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.dim:
            raise ValueError(f"points must have shape (n, {self.dim}), got {x.shape}.")
        return np.min(self._terms(x), axis=1)

    def component_values(self, x: Any) -> np.ndarray:
        """Every component's value at ``x``, shape ``(o,)``; ``f(x)`` is their minimum."""
        return self._terms(self._check_x(x).reshape(1, -1))[0]

    def parameters(self) -> dict[str, Any]:
        """The defining parameters as plain lists, enough to rebuild the problem."""
        return {
            "min_positions": self.min_positions.tolist(),
            "sigmas": self.sigmas.tolist(),
            "h": self.h.tolist(),
            "mu": self.mu.tolist(),
            "omega": self.omega.tolist(),
            "lambdas": self.lambdas.tolist(),
            "rotations": self.rotations.tolist(),
            "bounds": self.bounds.tolist(),
        }

    def to_dict(self) -> dict[str, Any]:
        record = super().to_dict()
        record["n_components"] = self.n_components
        record["max_evals"] = self.max_evals
        record["acceptance_threshold"] = self.acceptance_threshold
        return record


# ---------------------------------------------------------------------------
# Random problems
# ---------------------------------------------------------------------------


def _uniform(rng: np.random.Generator, bounds: Sequence[float], size: Any, label: str) -> Any:
    low, high = (float(b) for b in bounds)
    if not (np.isfinite(low) and np.isfinite(high)) or low > high:
        raise ValueError(f"{label} must be a finite (low, high) pair with low <= high.")
    return rng.uniform(low, high, size)


def random_gnbg(
    dim: int,
    n_components: int = 1,
    seed: int = 0,
    split: str = "train",
    *,
    bounds: tuple[float, float] = (-100.0, 100.0),
    position_range: tuple[float, float] = (-80.0, 80.0),
    sigma_optimum: float = 0.0,
    sigma_gap: tuple[float, float] = (1.0, 2.0),
    h_range: tuple[float, float] = (1.0, 10.0),
    mu_range: tuple[float, float] = (0.2, 0.5),
    omega_range: tuple[float, float] = (5.0, 50.0),
    lambda_: float = 1.0,
    connection_probability: float = 0.5,
    name: str | None = None,
) -> GNBG:
    """
    A reproducible random GNBG problem.

    The parameters are drawn as the GNBG test suite draws them for its multi-component
    instances (arXiv:2312.07034, f18 to f24): positions ``m_k ~ U(position_range)^d``,
    diagonals ``h ~ U(h_range)``, ``mu ~ U(mu_range)``, ``omega ~ U(omega_range)``, angles
    ``~ U(-pi, pi)`` on a random subset of variable pairs. Component 0 is the global one with
    ``sigma = sigma_optimum``; every other component sits ``U(sigma_gap)`` above it, the
    1 to 2 unit gap of f20 and f24, so local optima are near-misses rather than obvious.

    Problems are deterministic in ``(dim, n_components, seed, split)``, on every platform, and
    the ``train`` and ``test`` splits draw from separate streams: tune on train problems,
    then report on test problems the method has never seen.

    Parameters
    ----------
    dim : int
        Number of variables.
    n_components : int, default=1
    seed : int, default=0
        Problem id within the split (non-negative).
    split : {"train", "test"}, default="train"
    bounds : (float, float), default=(-100, 100)
        The search box, the same on every variable.
    position_range : (float, float), default=(-80, 80)
        Range for the component positions; must lie inside ``bounds``.
    sigma_optimum : float, default=0.0
        The global minimum value.
    sigma_gap : (float, float), default=(1, 2)
        How far the other components' minima lie above ``sigma_optimum``. Must be positive,
        so the global optimum is unique.
    h_range, mu_range, omega_range : (float, float)
        Ranges for the ``H`` diagonals, oscillation amplitudes and frequencies. Set
        ``mu_range=(0, 0)`` for smooth basins.
    lambda_ : float, default=1.0
        Linearity exponent, shared by all components.
    connection_probability : float, default=0.5
        Chance that a pair of variables gets a rotation angle; 0 gives no rotation and 1 a
        fully connected one. (The suite's text calls this ``p``; its wording of the rule can
        be read either way, so here it is stated as the chance of an angle.)
    name : str, optional
        Defaults to ``"gnbg_d{dim}_o{n_components}@{seed}"``, with ``@test{seed}`` for the
        test split.

    Returns
    -------
    GNBG
        With ``known_minimum == sigma_optimum`` and the optimum at component 0's position.

    Examples
    --------
    >>> p = random_gnbg(5, n_components=3, seed=1)
    >>> p.known_minimum, p.n_components
    (0.0, 3)
    >>> random_gnbg(5, 3, seed=1).evaluate([0.0] * 5) == p.evaluate([0.0] * 5)
    True
    """
    if dim < 1:
        raise ValueError("dim must be at least 1.")
    if n_components < 1:
        raise ValueError("n_components must be at least 1.")
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}.")
    if not 0.0 <= connection_probability <= 1.0:
        raise ValueError("connection_probability must be in [0, 1].")
    if not (np.isfinite(lambda_) and lambda_ > 0):
        raise ValueError("lambda_ must be positive.")
    if sigma_gap[0] <= 0:
        raise ValueError("sigma_gap must be positive, so the global optimum is unique.")
    if h_range[0] <= 0:
        raise ValueError("h_range must be positive.")
    low, high = float(bounds[0]), float(bounds[1])
    if not (position_range[0] >= low and position_range[1] <= high):
        raise ValueError("position_range must lie inside bounds.")

    rng = instance_rng(f"gnbg/o{n_components}", dim, seed, split)
    positions = _uniform(rng, position_range, (n_components, dim), "position_range")
    gaps = _uniform(rng, sigma_gap, n_components, "sigma_gap")
    sigmas = sigma_optimum + gaps
    sigmas[0] = sigma_optimum
    h = _uniform(rng, h_range, (n_components, dim), "h_range")
    mu = _uniform(rng, mu_range, (n_components, 2), "mu_range")
    omega = _uniform(rng, omega_range, (n_components, 4), "omega_range")
    rotations = np.empty((n_components, dim, dim))
    for k in range(n_components):
        angles = rng.uniform(-np.pi, np.pi, (dim, dim))
        connected = rng.random((dim, dim)) < connection_probability
        rotations[k] = gnbg_rotation(np.triu(np.where(connected, angles, 0.0), k=1))

    if name is None:
        tag = f"@{seed}" if split == "train" else f"@test{seed}"
        name = f"gnbg_d{dim}_o{n_components}{tag}"
    provenance = Provenance(
        sources=(GNBG_SOURCE,),
        cross_checks=(_GNBG_SUITE_SOURCE,),
        minimum_status="by-construction",
        notes=_GNBG_PROOF,
        extra={
            "generator": {
                "dim": dim,
                "n_components": n_components,
                "seed": seed,
                "split": split,
            }
        },
    )
    problem = GNBG(
        positions,
        sigmas,
        h=h,
        mu=mu,
        omega=omega,
        lambdas=lambda_,
        rotations=rotations,
        bounds=[(low, high)] * dim,
        name=name,
        provenance=provenance,
    )
    problem.split = split  # type: ignore[attr-defined]
    return problem


# ---------------------------------------------------------------------------
# Official instance files
# ---------------------------------------------------------------------------


def _field(struct: Any, key: str, path: Path) -> np.ndarray:
    try:
        value = struct[key]
    except (KeyError, ValueError, IndexError):
        raise ValueError(f"{path.name} has no {key!r} field; is it a GNBG instance file?") from None
    # Fields of a loaded MATLAB struct come wrapped in object arrays; unwrap them. The files
    # store many fields as small integer types (uint8, int16), so convert to float before any
    # arithmetic, or it would wrap around.
    while isinstance(value, np.ndarray) and value.dtype == object and value.size == 1:
        value = value.item()
    return np.asarray(value, dtype=float)


def load_gnbg_mat(path: str | Path, name: str | None = None, *, check: bool = True) -> GNBG:
    """
    Read a GNBG instance from a MATLAB ``.mat`` file, as the GNBG test suite's organizers
    distribute its 24 instances (``f1.mat`` to ``f24.mat``).

    Parameters
    ----------
    path : str or Path
        The file. It must hold a ``GNBG`` struct with the suite's fields
        (``Component_MinimumPosition``, ``ComponentSigma``, ``Component_H``, ``Mu``,
        ``Omega``, ``lambda``, ``RotationMatrix``, ``MinCoordinate``, ``MaxCoordinate``, ...).
    name : str, optional
        Problem name; defaults to ``"gnbg_" + file stem``, e.g. ``gnbg_f24``.
    check : bool, default=True
        Check the file against itself: the stored ``OptimumValue`` must equal
        ``min(ComponentSigma)`` and the value at ``OptimumPosition``, both to 1e-9 relative.

    Returns
    -------
    GNBG
        With ``max_evals`` and ``acceptance_threshold`` from the file.

    Raises
    ------
    ImportError
        If SciPy is not installed.
    ValueError
        If the file is not a GNBG instance, or fails the check.
    """
    _check_scipy()
    from scipy.io import loadmat

    path = Path(path)
    data = loadmat(str(path))
    if "GNBG" not in data:
        raise ValueError(f"{path.name} has no GNBG struct; is it a GNBG instance file?")
    struct = data["GNBG"]
    while isinstance(struct, np.ndarray) and struct.size == 1 and struct.dtype.names is None:
        struct = struct.item()
    if isinstance(struct, np.ndarray) and struct.size == 1:
        struct = struct.reshape(-1)[0]

    dim = int(_field(struct, "Dimension", path).item())
    n_components = int(_field(struct, "o", path).item())
    positions = _field(struct, "Component_MinimumPosition", path).reshape(n_components, dim)
    rotations = _field(struct, "RotationMatrix", path)
    # MATLAB stores the rotations as d x d x o; a single one loads as d x d.
    rotations = rotations.reshape(dim, dim, n_components).transpose(2, 0, 1)
    low = float(_field(struct, "MinCoordinate", path).item())
    high = float(_field(struct, "MaxCoordinate", path).item())
    problem = GNBG(
        positions,
        _field(struct, "ComponentSigma", path).reshape(n_components),
        h=_field(struct, "Component_H", path).reshape(n_components, dim),
        mu=_field(struct, "Mu", path).reshape(n_components, 2),
        omega=_field(struct, "Omega", path).reshape(n_components, 4),
        lambdas=_field(struct, "lambda", path).reshape(n_components),
        rotations=rotations,
        bounds=[(low, high)] * dim,
        name=name if name is not None else f"gnbg_{path.stem}",
        max_evals=int(_field(struct, "MaxEvals", path).item()),
        acceptance_threshold=float(_field(struct, "AcceptanceThreshold", path).item()),
        provenance=Provenance(
            sources=(_GNBG_SUITE_SOURCE,),
            cross_checks=(GNBG_SOURCE,),
            minimum_status="by-construction",
            notes=_GNBG_PROOF,
            extra={"file": path.name},
        ),
    )
    if check:
        stored = float(_field(struct, "OptimumValue", path).item())
        position = _field(struct, "OptimumPosition", path).reshape(dim)
        tolerance = 1e-9 * max(1.0, abs(stored))
        assert problem.known_minimum is not None
        if abs(problem.known_minimum - stored) > tolerance:
            raise ValueError(
                f"{path.name}: OptimumValue {stored!r} differs from min(ComponentSigma) "
                f"{problem.known_minimum!r}."
            )
        at_optimum = problem.evaluate(position)
        if abs(at_optimum - stored) > tolerance:
            raise ValueError(
                f"{path.name}: f(OptimumPosition) = {at_optimum!r}, but OptimumValue is {stored!r}."
            )
    return problem
