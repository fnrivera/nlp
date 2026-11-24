"""Map mentions to MeSH ids with a dictionary learned from annotated data.

Normalisation (also "entity linking") answers: *which concept is this
mention?* "Lidocaine", "lignocaine" and "lidocaine hydrochloride" should all
get the same MeSH id, ``D008012``.

:class:`MeshNormalizer` tries these steps in order and stops at the first hit:

1. **Abbreviation**: if the abstract defines the mention as a short form,
   e.g. "acute liver failure (ALF)", look up the long form instead. This
   resolves ambiguous abbreviations from their own document.
2. **Exact**: the lower-cased mention was seen in the training annotations.
3. **Loose**: same as exact after removing punctuation, spaces and a plural "s"
   ("Beta-blockers" and "beta blocker" share the key ``betablocker``).
4. **Fuzzy**: the most similar known mention by character n-grams, if it is
   similar enough (catches spelling variants such as "nalozone").

When a string was annotated with several ids, the most frequent one wins.

Example:
    >>> norm = MeshNormalizer().fit(train_docs)
    >>> norm.predict("Lidocaine", "Chemical")
    (('D008012',), 'exact')
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import replace

from src.bc5cdr_io import NO_MESH_ID, Document

MeshIds = tuple[str, ...]

_DASHES = re.compile(r"[‐-―−]")  # unicode hyphens / minus -> "-"
_SPACES = re.compile(r"\s+")
_NON_ALNUM = re.compile(r"[^a-z0-9]")
_PARENTHESES = re.compile(r"\(([^()]{1,12})\)")


def normalize_key(text: str) -> str:
    """Lower-case key with unified dashes and single spaces."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = _DASHES.sub("-", text)
    return _SPACES.sub(" ", text).strip()


def loose_key(text: str) -> str:
    """Key without punctuation or spaces, and without a plural ``s``."""
    key = _NON_ALNUM.sub("", normalize_key(text))
    if len(key) > 4 and key.endswith("s") and not key.endswith("ss"):
        key = key[:-1]
    return key


# ---------------------------------------------------------------------------
# Abbreviations (Schwartz & Hearst, 2003: "long form (SHORT)" patterns)
# ---------------------------------------------------------------------------
def _match_long_form(short: str, candidate: str) -> str | None:
    """Shortest end of ``candidate`` whose characters spell out ``short``.

    Every letter/digit of the short form must appear, in order, in the long
    form, and the first one must start a word ("acute liver failure" -> ALF).
    """
    s_idx, l_idx = len(short) - 1, len(candidate) - 1
    while s_idx >= 0:
        char = short[s_idx].lower()
        if not char.isalnum():
            s_idx -= 1
            continue
        while l_idx >= 0 and (
            candidate[l_idx].lower() != char
            or (s_idx == 0 and l_idx > 0 and candidate[l_idx - 1].isalnum())
        ):
            l_idx -= 1
        if l_idx < 0:
            return None
        l_idx -= 1
        s_idx -= 1
    start = candidate.rfind(" ", 0, l_idx + 1) + 1
    return candidate[start:]


def find_abbreviations(text: str) -> dict[str, str]:
    """Short form -> long form for every "long form (SF)" definition in ``text``."""
    found: dict[str, str] = {}
    for match in _PARENTHESES.finditer(text):
        short = match.group(1).strip()
        if not (
            2 <= len(short) <= 10
            and len(short.split()) <= 2
            and short[0].isalnum()
            and any(c.isalpha() for c in short)
        ):
            continue
        words = text[: match.start()].split()
        max_words = min(len(short) + 5, 2 * len(short))
        candidate = " ".join(words[-max_words:])
        long_form = _match_long_form(short, candidate)
        if long_form and len(long_form) > len(short):
            found.setdefault(short, long_form.strip(" ,;:"))
    return found


# ---------------------------------------------------------------------------
# Dictionary normaliser
# ---------------------------------------------------------------------------
class MeshNormalizer:
    """Mention -> MeSH ids, learned from annotated documents."""

    def __init__(
        self,
        use_abbreviations: bool = True,
        use_fuzzy: bool = True,
        fuzzy_threshold: float = 0.8,
    ) -> None:
        self.use_abbreviations = use_abbreviations
        self.use_fuzzy = use_fuzzy
        self.fuzzy_threshold = fuzzy_threshold

    # -- training -----------------------------------------------------------
    def fit(self, docs: Iterable[Document]) -> MeshNormalizer:
        """Count which ids every (type, string) was annotated with."""
        exact: dict[tuple[str, str], Counter] = defaultdict(Counter)
        loose: dict[tuple[str, str], Counter] = defaultdict(Counter)
        for doc in docs:
            for ent in doc.entities:
                if not ent.has_mesh_id:
                    continue  # nothing to learn from "-1"
                exact[(ent.type, normalize_key(ent.text))][ent.mesh_ids] += 1
                loose[(ent.type, loose_key(ent.text))][ent.mesh_ids] += 1

        # Keep only the most frequent id set per key (ties: first seen).
        self.exact_ = {k: c.most_common(1)[0][0] for k, c in exact.items()}
        self.loose_ = {k: c.most_common(1)[0][0] for k, c in loose.items()}
        if self.use_fuzzy:
            self._fit_fuzzy()
        return self

    def _fit_fuzzy(self) -> None:
        """Character 3-4-gram TF-IDF index of all known strings, one per type."""
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.fuzzy_ = {}
        for etype in {t for t, _ in self.exact_}:
            keys = sorted(k for t, k in self.exact_ if t == etype)
            vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4))
            matrix = vectorizer.fit_transform(keys)
            self.fuzzy_[etype] = (vectorizer, matrix, keys)

    # -- prediction ---------------------------------------------------------
    def _lookup(self, text: str, etype: str) -> tuple[MeshIds, str] | None:
        key = (etype, normalize_key(text))
        if key in self.exact_:
            return self.exact_[key], "exact"
        key = (etype, loose_key(text))
        if key in self.loose_:
            return self.loose_[key], "loose"
        return None

    def _fuzzy(self, text: str, etype: str) -> tuple[MeshIds, str] | None:
        if not self.use_fuzzy or etype not in self.fuzzy_:
            return None
        vectorizer, matrix, keys = self.fuzzy_[etype]
        query = vectorizer.transform([normalize_key(text)])
        sims = (matrix @ query.T).toarray().ravel()  # cosine: rows are L2-normalised
        best = int(sims.argmax())
        if sims[best] >= self.fuzzy_threshold:
            return self.exact_[(etype, keys[best])], "fuzzy"
        return None

    def predict(
        self, text: str, etype: str, abbreviations: dict[str, str] | None = None
    ) -> tuple[MeshIds, str]:
        """Return ``(mesh_ids, source)``; ``source`` says which step found the ids."""
        if self.use_abbreviations and abbreviations and text in abbreviations:
            hit = self._lookup(abbreviations[text], etype)
            if hit:
                return hit[0], "abbreviation"
        hit = self._lookup(text, etype) or self._fuzzy(text, etype)
        return hit if hit else ((NO_MESH_ID,), "none")

    def normalize_document(self, doc: Document) -> tuple[Document, list[str]]:
        """Copy of ``doc`` with MeSH ids predicted for every entity, plus the sources."""
        abbreviations = find_abbreviations(doc.text) if self.use_abbreviations else None
        entities, sources = [], []
        for ent in doc.entities:
            mesh_ids, source = self.predict(ent.text, ent.type, abbreviations)
            entities.append(replace(ent, mesh_ids=mesh_ids))
            sources.append(source)
        return replace(doc, entities=entities, relations=list(doc.relations)), sources
