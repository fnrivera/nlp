"""Unit tests for src/bc5cdr_io.py using a tiny inline PubTator sample."""

from pathlib import Path

import pytest

from src.bc5cdr_io import (
    NO_MESH_ID,
    document_to_dict,
    iter_pubtator,
    load_jsonl,
    load_pubtator,
    save_jsonl,
)

# Two small documents in PubTator format (tabs are written explicitly as \t).
SAMPLE = (
    "111|t|Lidocaine-induced cardiac asystole.\n"
    "111|a|A bolus of lidocaine caused asystole.\n"
    "111\t0\t9\tLidocaine\tChemical\tD008012\n"
    "111\t18\t34\tcardiac asystole\tDisease\tD006323\n"
    "111\t47\t56\tlidocaine\tChemical\tD008012\n"
    "111\t64\t72\tasystole\tDisease\tD006323\n"
    "111\tCID\tD008012\tD006323\n"
    "\n"
    "222|t|Hemorrhagic cystitis after nalozone.\n"
    "222|a|No relation here.\n"
    "222\t0\t20\tHemorrhagic cystitis\tDisease\tD006470|D003556\tHemorrhagic|cystitis\n"
    "222\t27\t35\tnalozone\tChemical\t-1\n"
)


@pytest.fixture
def docs():
    """Parsed documents from the inline sample."""
    return list(iter_pubtator(SAMPLE.splitlines()))


def test_document_count_and_ids(docs):
    assert [d.pmid for d in docs] == ["111", "222"]


def test_title_and_abstract(docs):
    assert docs[0].title == "Lidocaine-induced cardiac asystole."
    assert docs[0].abstract == "A bolus of lidocaine caused asystole."


def test_offsets_match_text(docs):
    # Every entity span must reproduce its mention string from title + " " + abstract.
    for doc in docs:
        for ent in doc.entities:
            assert doc.text[ent.start : ent.end] == ent.text


def test_entity_fields(docs):
    ent = docs[0].entities[0]
    assert (ent.start, ent.end, ent.text, ent.type) == (0, 9, "Lidocaine", "Chemical")
    assert ent.mesh_ids == ("D008012",)
    assert not ent.is_composite


def test_composite_and_missing_ids(docs):
    composite, unknown = docs[1].entities
    assert composite.mesh_ids == ("D006470", "D003556")
    assert composite.is_composite
    assert unknown.mesh_ids == (NO_MESH_ID,)
    assert not unknown.has_mesh_id


def test_relations(docs):
    rel = docs[0].relations[0]
    assert (rel.chemical_id, rel.disease_id, rel.type) == ("D008012", "D006323", "CID")
    assert docs[1].relations == []


def test_load_pubtator_from_file(tmp_path: Path):
    # The file deliberately has no trailing blank line.
    path = tmp_path / "sample.PubTator.txt"
    path.write_text(SAMPLE.rstrip("\n"), encoding="utf-8")
    assert len(load_pubtator(path)) == 2


def test_bad_line_raises():
    with pytest.raises(ValueError):
        list(iter_pubtator(["1|t|Title", "1\tnot\ta valid line"]))


def test_jsonl_round_trip(docs, tmp_path: Path):
    # Saving and loading again must give back exactly the same documents.
    path = tmp_path / "train.jsonl"
    save_jsonl(docs, "train", path)
    assert load_jsonl(path) == docs


def test_json_schema_fields(docs):
    record = document_to_dict(docs[1], "dev")
    assert record["split"] == "dev"
    assert record["text"] == docs[1].text
    assert record["entities"][0]["mesh_ids"] == ["D006470", "D003556"]
    assert record["entities"][1]["mesh_ids"] == []  # "-1" is stored as an empty list
    assert record["relations"] == []
