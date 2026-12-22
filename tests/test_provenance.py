"""
Tests for bananabench.provenance: the Provenance record and its status vocabulary.
"""

import dataclasses
import json

import pytest

from bananabench.provenance import MINIMUM_STATUSES, Provenance


class TestProvenance:
    def test_defaults_and_dict(self):
        p = Provenance()
        assert p.minimum_status == "unknown"
        assert p.to_dict() == {
            "sources": [],
            "cross_checks": [],
            "minimum_status": "unknown",
            "notes": "",
        }

    def test_string_sources_become_tuples(self):
        p = Provenance(sources="A paper", cross_checks=["B", "C"])
        assert p.sources == ("A paper",) and p.cross_checks == ("B", "C")

    @pytest.mark.parametrize("status", MINIMUM_STATUSES)
    def test_accepts_every_documented_status(self, status):
        assert Provenance(minimum_status=status).minimum_status == status

    def test_rejects_unknown_status(self):
        with pytest.raises(ValueError, match="minimum_status"):
            Provenance(minimum_status="pretty-sure")

    def test_replace_keeps_the_rest(self):
        p = Provenance(sources=("A",), minimum_status="proven")
        q = p.replace(notes="caveat")
        assert q.sources == ("A",) and q.minimum_status == "proven" and q.notes == "caveat"
        assert p.notes == ""  # the original is untouched

    def test_replace_validates_the_status(self):
        with pytest.raises(ValueError, match="minimum_status"):
            Provenance().replace(minimum_status="pretty-sure")

    def test_is_frozen(self):
        p = Provenance()
        with pytest.raises(dataclasses.FrozenInstanceError):
            p.notes = "changed"  # type: ignore[misc]

    def test_extra_appears_only_when_set_and_is_ignored_by_equality(self):
        plain = Provenance(sources=("A",))
        tagged = Provenance(sources=("A",), extra={"seed": 7})
        assert "extra" not in plain.to_dict()
        assert tagged.to_dict()["extra"] == {"seed": 7}
        assert plain == tagged

    def test_to_dict_is_json_ready_and_copies(self):
        p = Provenance(sources=("A",), cross_checks=("B",), extra={"k": 1})
        record = p.to_dict()
        assert json.loads(json.dumps(record)) == record
        record["sources"].append("C")
        record["extra"]["k"] = 2
        assert p.sources == ("A",) and p.extra == {"k": 1}
