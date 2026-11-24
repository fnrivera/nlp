"""Dictionary (gazetteer) NER baseline.

The baseline remembers every mention string of the training data and tags
the same strings in new text. It is a simple reference point: any learned
model should beat it, and the gap shows how much the model gains from
context and from recognising names it has never seen.

To limit false positives, a string is kept only when the training data
annotates it in at least ``min_precision`` of the places where it occurs
(so a word that is usually *not* an entity, e.g. "lead", is dropped).

Example:
    >>> tagger = DictionaryTagger().fit(train_docs)
    >>> pred_docs = [tagger.predict_document(doc) for doc in test_docs]
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable

from src.bc5cdr_io import NO_MESH_ID, Document, Entity
from src.ner_data import WORD_RE


def _words(text: str) -> list[tuple[int, int, str]]:
    """(start, end, lower-cased word) for every word of ``text``."""
    return [(m.start(), m.end(), m.group().lower()) for m in WORD_RE.finditer(text)]


class DictionaryTagger:
    """Greedy longest-match tagger over a dictionary of training mentions."""

    def __init__(self, max_words: int = 8, min_precision: float = 0.5) -> None:
        self.max_words = max_words
        self.min_precision = min_precision

    def fit(self, docs: Iterable[Document]) -> DictionaryTagger:
        docs = list(docs)
        type_counts: dict[tuple[str, ...], Counter] = defaultdict(Counter)
        for doc in docs:
            for ent in doc.entities:
                key = tuple(w for _, _, w in _words(ent.text))
                if 0 < len(key) <= self.max_words:
                    type_counts[key][ent.type] += 1

        # How often does each dictionary string occur in the text at all?
        occurrences: Counter = Counter()
        for doc in docs:
            words = [w for _, _, w in _words(doc.text)]
            for n in range(1, self.max_words + 1):
                for i in range(len(words) - n + 1):
                    key = tuple(words[i : i + n])
                    if key in type_counts:
                        occurrences[key] += 1

        self.entries_ = {}
        for key, counts in type_counts.items():
            precision = sum(counts.values()) / max(occurrences[key], 1)
            if precision >= self.min_precision:
                self.entries_[key] = counts.most_common(1)[0][0]
        return self

    def predict_document(self, doc: Document) -> Document:
        """Copy of ``doc`` whose entities are the dictionary matches."""
        words = _words(doc.text)
        entities, i = [], 0
        while i < len(words):
            for n in range(min(self.max_words, len(words) - i), 0, -1):  # longest first
                key = tuple(w for _, _, w in words[i : i + n])
                if key in self.entries_:
                    start, end = words[i][0], words[i + n - 1][1]
                    entities.append(
                        Entity(
                            start,
                            end,
                            doc.text[start:end],
                            self.entries_[key],
                            (NO_MESH_ID,),
                        )
                    )
                    i += n
                    break
            else:
                i += 1
        return Document(doc.pmid, doc.title, doc.abstract, entities, [])
