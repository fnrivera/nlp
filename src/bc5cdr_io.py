"""Read BioCreative V CDR (BC5CDR) files in PubTator format.

The PubTator format stores one document per block, separated by a blank line::

    <pmid>|t|<title>
    <pmid>|a|<abstract>
    <pmid>\t<start>\t<end>\t<mention>\t<type>\t<mesh_id>[\t<sub-mentions>]
    <pmid>\tCID\t<chemical_mesh_id>\t<disease_mesh_id>

Character offsets are 0-based, end-exclusive and refer to the string
``title + " " + abstract`` (title and abstract joined by one space).

Example:
    >>> from pathlib import Path
    >>> docs = load_pubtator(Path("data/raw/.../CDR_TrainingSet.PubTator.txt"))
    >>> docs[0].entities[0].text
    'Naloxone'
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

# MeSH id used by the annotators when a mention could not be normalised.
NO_MESH_ID = "-1"

# Composite mentions ("ovarian and breast cancer") list several MeSH ids,
# separated by "|" (most cases) or occasionally ",".
_ID_SEPARATORS = re.compile(r"[|,]")


@dataclass(frozen=True)
class Entity:
    """One annotated mention (a span of characters in the document text)."""

    start: int  # 0-based character offset (inclusive)
    end: int  # 0-based character offset (exclusive)
    text: str  # surface string as written in the document
    type: str  # "Chemical" or "Disease"
    mesh_ids: tuple[str, ...]  # one or more MeSH ids; ("-1",) when unknown

    @property
    def is_composite(self) -> bool:
        """True when the mention maps to more than one concept."""
        return len(self.mesh_ids) > 1

    @property
    def has_mesh_id(self) -> bool:
        """True when at least one real (non ``-1``) MeSH id is present."""
        return any(mid != NO_MESH_ID for mid in self.mesh_ids)


@dataclass(frozen=True)
class Relation:
    """A document-level Chemical-Induced-Disease (CID) relation between concepts."""

    chemical_id: str
    disease_id: str
    type: str = "CID"


@dataclass
class Document:
    """A PubMed abstract with its entity and relation annotations."""

    pmid: str
    title: str
    abstract: str
    entities: list[Entity] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)

    @property
    def text(self) -> str:
        """Full text that the character offsets refer to."""
        return f"{self.title} {self.abstract}"


def _split_mesh_ids(raw: str) -> tuple[str, ...]:
    """Split a raw MeSH id field into its individual ids."""
    ids = tuple(part.strip() for part in _ID_SEPARATORS.split(raw) if part.strip())
    return ids or (NO_MESH_ID,)


def _parse_block(lines: list[str]) -> Document:
    """Convert the lines of one PubTator block into a :class:`Document`."""
    pmid, title, abstract = "", "", ""
    entities: list[Entity] = []
    relations: list[Relation] = []

    for line in lines:
        # Title / abstract lines use "|" as separator, annotation lines use tabs.
        if "|t|" in line[:20]:
            pmid, title = line.split("|t|", maxsplit=1)
            continue
        if "|a|" in line[:20]:
            pmid, abstract = line.split("|a|", maxsplit=1)
            continue

        cols = line.split("\t")
        if len(cols) == 4 and cols[1] == "CID":
            relations.append(Relation(chemical_id=cols[2], disease_id=cols[3]))
        elif len(cols) >= 6:
            # Columns 7+ (individual sub-mention strings of composites) are dropped.
            entities.append(
                Entity(
                    start=int(cols[1]),
                    end=int(cols[2]),
                    text=cols[3],
                    type=cols[4],
                    mesh_ids=_split_mesh_ids(cols[5]),
                )
            )
        else:
            raise ValueError(f"Unrecognised PubTator line: {line!r}")

    if not pmid:
        raise ValueError(f"Block without a title line: {lines[:1]!r}")
    return Document(pmid, title, abstract, entities, relations)


def iter_pubtator(lines: Iterator[str] | list[str]) -> Iterator[Document]:
    """Yield documents from an iterable of PubTator lines (newlines optional)."""
    block: list[str] = []
    for raw in lines:
        line = raw.rstrip("\r\n")
        if line.strip():
            block.append(line)
        elif block:  # blank line closes the current document
            yield _parse_block(block)
            block = []
    if block:  # file may not end with a blank line
        yield _parse_block(block)


def load_pubtator(path: str | Path) -> list[Document]:
    """Parse a whole PubTator file into a list of documents."""
    with Path(path).open(encoding="utf-8") as handle:
        return list(iter_pubtator(handle))


# ---------------------------------------------------------------------------
# Shared JSON Lines format (see docs/data_schema.md)
# ---------------------------------------------------------------------------
SCHEMA_VERSION = "1.0"


def document_to_dict(doc: Document, split: str) -> dict:
    """Convert a Document into the shared JSON schema (one JSON object per abstract)."""
    return {
        "schema_version": SCHEMA_VERSION,
        "pmid": doc.pmid,
        "split": split,
        "title": doc.title,
        "abstract": doc.abstract,
        "text": doc.text,  # the string that all offsets refer to
        "entities": [
            {
                "id": f"T{i}",  # stable id inside the document: T0, T1, ...
                "start": e.start,
                "end": e.end,
                "text": e.text,
                "type": e.type,
                # "-1" (no MeSH id) becomes an empty list: no magic values in JSON.
                "mesh_ids": [m for m in e.mesh_ids if m != NO_MESH_ID],
            }
            for i, e in enumerate(doc.entities)
        ],
        "relations": [
            {"type": r.type, "chemical_id": r.chemical_id, "disease_id": r.disease_id}
            for r in doc.relations
        ],
    }


def document_from_dict(record: dict) -> Document:
    """Inverse of :func:`document_to_dict` (handy for reading predictions back)."""
    return Document(
        pmid=record["pmid"],
        title=record["title"],
        abstract=record["abstract"],
        entities=[
            Entity(
                start=e["start"],
                end=e["end"],
                text=e["text"],
                type=e["type"],
                mesh_ids=tuple(e["mesh_ids"]) or (NO_MESH_ID,),
            )
            for e in record["entities"]
        ],
        relations=[
            Relation(r["chemical_id"], r["disease_id"], r.get("type", "CID"))
            for r in record["relations"]
        ],
    )


def save_jsonl(docs: list[Document], split: str, path: str | Path) -> None:
    """Write documents to a JSON Lines file (one abstract per line, UTF-8)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for doc in docs:
            record = document_to_dict(doc, split)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_jsonl(path: str | Path) -> list[Document]:
    """Read a JSON Lines file written by :func:`save_jsonl`."""
    with Path(path).open(encoding="utf-8") as handle:
        return [document_from_dict(json.loads(line)) for line in handle if line.strip()]
