"""Evaluate predicted mentions against the gold annotations.

All functions compare *documents* (``src.bc5cdr_io.Document``), so they work
for any NER system: the dictionary baseline, BiomedBERT, or a future model.

* :func:`span_scores` gives precision / recall / F1. "Strict" means the
  predicted span must have exactly the gold start, end and type; "lenient"
  only needs an overlap with the right type.
* :func:`classify_errors` labels every gold and predicted mention as correct,
  missed, spurious, boundary error, type error, or boundary + type error.
* :func:`concept_scores` is the BioCreative V document-level normalisation
  score: the set of (document, type, MeSH id) found vs. the gold set.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence

from src.bc5cdr_io import NO_MESH_ID, Document, Entity
from src.ner_data import ENTITY_TYPES

# Error categories, from best to worst, in the order they are reported.
CATEGORIES = ("correct", "boundary", "type", "boundary+type", "missed", "spurious")


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    """Precision, recall and F1 from true positive, false positive and false negative counts."""
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _overlaps(a: Entity, b: Entity) -> bool:
    return a.start < b.end and b.start < a.end


def _lenient_matches(gold: Sequence[Entity], pred: Sequence[Entity]) -> int:
    """Number of one-to-one pairs that overlap and share the type."""
    used: set[int] = set()
    matches = 0
    for g in gold:
        for j, p in enumerate(pred):
            if j not in used and p.type == g.type and _overlaps(g, p):
                used.add(j)
                matches += 1
                break
    return matches


def span_scores(
    gold_docs: Sequence[Document], pred_docs: Sequence[Document], mode: str = "strict"
) -> dict[str, dict[str, float]]:
    """Micro-averaged P/R/F1, per entity type and overall ("all").

    ``gold_docs`` and ``pred_docs`` are matched by PMID.
    """
    if mode not in {"strict", "lenient"}:
        raise ValueError("mode must be 'strict' or 'lenient'")
    pred_by_pmid = {d.pmid: d for d in pred_docs}
    counts = {t: Counter() for t in ENTITY_TYPES}

    for gdoc in gold_docs:
        pdoc = pred_by_pmid.get(gdoc.pmid)
        pred_entities = pdoc.entities if pdoc else []
        for etype in ENTITY_TYPES:
            gold = [e for e in gdoc.entities if e.type == etype]
            pred = [e for e in pred_entities if e.type == etype]
            if mode == "strict":
                tp = len(
                    {(e.start, e.end) for e in gold} & {(e.start, e.end) for e in pred}
                )
            else:
                tp = _lenient_matches(gold, pred)
            counts[etype].update(tp=tp, fp=len(pred) - tp, fn=len(gold) - tp)

    scores = {t: prf(c["tp"], c["fp"], c["fn"]) for t, c in counts.items()}
    total = sum(counts.values(), Counter())
    scores["all"] = prf(total["tp"], total["fp"], total["fn"])
    return scores


def classify_errors(gold: Sequence[Entity], pred: Sequence[Entity]) -> list[dict]:
    """Pair gold and predicted mentions of one document and name each outcome.

    Returns one row per outcome with keys ``category``, ``gold`` and ``pred``
    (an :class:`Entity` or ``None``). Matching happens in three passes:

    1. exact span and type      -> ``correct``
    2. exact span, other type   -> ``type``
    3. overlapping span         -> ``boundary`` (same type) or ``boundary+type``

    Gold mentions left over are ``missed`` (false negatives); predictions left
    over are ``spurious`` (false positives).
    """
    rows: list[dict] = []
    free_gold = list(range(len(gold)))
    free_pred = list(range(len(pred)))

    def take(match_fn, category_fn) -> None:
        for gi in list(free_gold):
            for pj in free_pred:
                if match_fn(gold[gi], pred[pj]):
                    rows.append(
                        {
                            "category": category_fn(gold[gi], pred[pj]),
                            "gold": gold[gi],
                            "pred": pred[pj],
                        }
                    )
                    free_gold.remove(gi)
                    free_pred.remove(pj)
                    break

    def same_span(g: Entity, p: Entity) -> bool:
        return (g.start, g.end) == (p.start, p.end)

    take(lambda g, p: same_span(g, p) and g.type == p.type, lambda g, p: "correct")
    take(same_span, lambda g, p: "type")
    take(_overlaps, lambda g, p: "boundary" if g.type == p.type else "boundary+type")

    rows += [{"category": "missed", "gold": gold[i], "pred": None} for i in free_gold]
    rows += [{"category": "spurious", "gold": None, "pred": pred[j]} for j in free_pred]
    return rows


def concept_set(docs: Iterable[Document]) -> set[tuple[str, str, str]]:
    """All (pmid, type, MeSH id) triples of a corpus, without the "no id" marker."""
    return {
        (doc.pmid, ent.type, mesh_id)
        for doc in docs
        for ent in doc.entities
        for mesh_id in ent.mesh_ids
        if mesh_id != NO_MESH_ID
    }


def concept_scores(
    gold_docs: Sequence[Document], pred_docs: Sequence[Document]
) -> dict[str, dict[str, float]]:
    """Document-level normalisation P/R/F1 (the official BC5CDR "DNER" measure)."""
    gold, pred = concept_set(gold_docs), concept_set(pred_docs)
    scores = {}
    for etype in ENTITY_TYPES:
        g = {c for c in gold if c[1] == etype}
        p = {c for c in pred if c[1] == etype}
        scores[etype] = prf(len(g & p), len(p - g), len(g - p))
    scores["all"] = prf(len(gold & pred), len(pred - gold), len(gold - pred))
    return scores
