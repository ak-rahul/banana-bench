"""
Provenance records: where a problem comes from and how far its documented optimum can be trusted.

Every problem banana-bench ships carries a :class:`Provenance`. It names the source the
definition was ported from, the independent sources it was cross-checked against, and the
status of its documented minimum. This makes the project's correctness claim inspectable
instead of asserted: a user can see, per problem, whether a minimum is certified by interval
arithmetic, proven analytically, known by construction, or merely the best value the
literature reports.

License: MIT
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = ["MINIMUM_STATUSES", "Provenance"]

#: Allowed values of :attr:`Provenance.minimum_status`, strongest first.
#:
#: - ``certified``: certified by a rigorous method, such as interval branch and bound
#:   (Vanaret et al., arXiv:2003.09867).
#: - ``proven``: proven analytically (in a cited paper, or as noted in ``notes``).
#: - ``by-construction``: the generator places the optimum, so it is known exactly.
#: - ``analytic``: a Pareto front derived from the problem's own formula.
#: - ``documented``: the minimizer documented in the literature; the value is the
#:   function's own value there, pinned to 1e-9.
#: - ``best-known``: the best value reported in the literature, not proven optimal.
#: - ``unknown``: no documented minimum.
MINIMUM_STATUSES = (
    "certified",
    "proven",
    "by-construction",
    "analytic",
    "documented",
    "best-known",
    "unknown",
)


@dataclass(frozen=True)
class Provenance:
    """
    Where a problem's definition comes from and how its optimum is known.

    Parameters
    ----------
    sources : tuple of str
        The primary source(s) the definition was ported from (paper, report).
    cross_checks : tuple of str
        Independent sources the formula, bounds or minimum were checked against.
    minimum_status : str, default="unknown"
        One of :data:`MINIMUM_STATUSES`.
    notes : str
        Caveats, such as a minimum that is only indicative.

    Examples
    --------
    >>> p = Provenance(sources=("Rastrigin (1974)",), minimum_status="proven")
    >>> p.to_dict()["minimum_status"]
    'proven'
    """

    sources: tuple[str, ...] = ()
    cross_checks: tuple[str, ...] = ()
    minimum_status: str = "unknown"
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        # Accept lists or a bare string for convenience; store tuples so the record
        # stays hashable-ish and immutable.
        for name in ("sources", "cross_checks"):
            value = getattr(self, name)
            if isinstance(value, str):
                value = (value,)
            object.__setattr__(self, name, tuple(str(v) for v in value))
        if self.minimum_status not in MINIMUM_STATUSES:
            raise ValueError(
                f"minimum_status must be one of {MINIMUM_STATUSES}, got {self.minimum_status!r}."
            )

    def replace(self, **changes: Any) -> Provenance:
        """Return a copy with some fields changed (``dataclasses.replace``)."""
        from dataclasses import replace

        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dictionary."""
        record: dict[str, Any] = {
            "sources": list(self.sources),
            "cross_checks": list(self.cross_checks),
            "minimum_status": self.minimum_status,
            "notes": self.notes,
        }
        if self.extra:
            record["extra"] = dict(self.extra)
        return record
