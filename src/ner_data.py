"""Convert BC5CDR documents to token-classification examples and back.

The gold annotations (and our predictions) are *character spans* over
``doc.text``, while a BERT model works on *subword tokens*. This module
converts between the two representations:

1. :func:`tokenize_document` splits the whole abstract into subwords and gives
   every subword a BIO label (``B-Chemical``, ``I-Disease``, ``O``, ...).
2. :func:`make_windows` cuts long abstracts into overlapping windows that fit
   the model's 512-token limit and adds the special ``[CLS]``/``[SEP]`` tokens.
3. :func:`merge_window_logits` puts the model's per-window outputs back
   together into one prediction per subword of the abstract.
4. :func:`decode_spans` turns predicted BIO labels back into character spans.

Example:
    >>> enc = tokenize_document(doc.text, doc.entities, tokenizer)
    >>> windows = make_windows(enc, tokenizer, max_length=512, stride=128)
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from src.bc5cdr_io import NO_MESH_ID, Entity

ENTITY_TYPES = ("Chemical", "Disease")

# Label set of the model: O plus B-/I- for every entity type (5 labels in total).
LABELS = ["O"] + [
    f"{prefix}-{etype}" for etype in ENTITY_TYPES for prefix in ("B", "I")
]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = dict(enumerate(LABELS))

# Label value that PyTorch's cross-entropy loss skips ([CLS], [SEP], padding).
IGNORE_INDEX = -100

# Words as defined in the EDA notebook: runs of letters/digits, or one symbol.
WORD_RE = re.compile(r"\w+|[^\w\s]")

# A span is identified by its character offsets and its type.
Span = tuple[int, int, str]


@dataclass
class EncodedDocument:
    """All subwords of one abstract (no special tokens, no truncation)."""

    input_ids: list[int]
    offsets: list[tuple[int, int]]  # character span of every subword in the text
    labels: list[int]  # BIO label id of every subword


@dataclass
class Window:
    """One model input: a slice of an :class:`EncodedDocument` plus special tokens."""

    input_ids: list[int]
    labels: list[int]
    token_start: int  # index of the window's first subword in the document
    n_tokens: int  # number of document subwords in the window (without specials)


def _entity_index_per_char(text_length: int, entities: Sequence[Entity]) -> np.ndarray:
    """Array with, for every character, the index of the entity covering it (-1 if none)."""
    owner = np.full(text_length, -1, dtype=np.int64)
    for i, ent in enumerate(entities):
        owner[ent.start : ent.end] = i
    return owner


def tokenize_document(
    text: str, entities: Sequence[Entity], tokenizer
) -> EncodedDocument:
    """Split ``text`` into subwords and label each one with a BIO tag.

    A subword belongs to an entity when one of its characters is inside the
    entity span. The first subword of each entity gets ``B-``, the following
    ones ``I-``. All subwords are labelled (not only the first of each word),
    so the model learns to tag word pieces consistently.
    """
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    owner = _entity_index_per_char(len(text), entities)

    labels: list[int] = []
    previous_owner = -1
    for start, end in enc["offset_mapping"]:
        covering = owner[start:end]
        covering = covering[covering >= 0]
        ent_idx = int(covering[0]) if covering.size else -1
        if ent_idx < 0:
            labels.append(LABEL2ID["O"])
        else:
            prefix = "I" if ent_idx == previous_owner else "B"
            labels.append(LABEL2ID[f"{prefix}-{entities[ent_idx].type}"])
        previous_owner = ent_idx

    return EncodedDocument(
        input_ids=list(enc["input_ids"]),
        offsets=[tuple(o) for o in enc["offset_mapping"]],
        labels=labels,
    )


def window_starts(n_tokens: int, window_size: int, stride: int) -> list[int]:
    """First subword index of every window.

    Consecutive windows overlap by ``stride`` subwords, so every entity near a
    cut is fully visible in at least one window. The last window is aligned to
    the end of the document.
    """
    if n_tokens <= window_size:
        return [0]
    step = window_size - stride
    if step <= 0:
        raise ValueError("stride must be smaller than the window size")
    starts = list(range(0, n_tokens - window_size, step))
    starts.append(n_tokens - window_size)
    return starts


def make_windows(
    enc: EncodedDocument, tokenizer, max_length: int = 512, stride: int = 128
) -> list[Window]:
    """Cut an encoded document into model inputs of at most ``max_length`` tokens.

    Every window has the BERT layout ``[CLS] subwords [SEP]``; the two special
    tokens get the label ``IGNORE_INDEX`` so the loss skips them.
    """
    cls_id, sep_id = tokenizer.cls_token_id, tokenizer.sep_token_id
    if cls_id is None or sep_id is None:
        raise ValueError("The tokenizer needs BERT-style [CLS] and [SEP] tokens")
    window_size = max_length - 2  # room for [CLS] and [SEP]
    windows = []
    for start in window_starts(len(enc.input_ids), window_size, stride):
        piece_ids = enc.input_ids[start : start + window_size]
        input_ids = [cls_id] + piece_ids + [sep_id]
        labels = (
            [IGNORE_INDEX] + enc.labels[start : start + window_size] + [IGNORE_INDEX]
        )
        windows.append(Window(input_ids, labels, start, len(piece_ids)))
    return windows


def merge_window_logits(
    n_tokens: int, windows: Sequence[Window], window_logits: Sequence[np.ndarray]
) -> np.ndarray:
    """Combine per-window model outputs into one row of scores per document subword.

    A subword that appears in two overlapping windows takes its scores from the
    window in which it is most central (furthest from a cut), because there the
    model sees the most context on both sides.

    ``window_logits[k]`` has shape ``(len(windows[k].input_ids), n_labels)``,
    i.e. it still contains the rows of the special tokens.
    """
    n_labels = window_logits[0].shape[-1]
    merged = np.zeros((n_tokens, n_labels), dtype=np.float32)
    best_margin = np.full(n_tokens, -1)
    for win, logits in zip(windows, window_logits):
        for j in range(win.n_tokens):
            margin = min(j, win.n_tokens - 1 - j)  # distance to the nearest cut
            pos = win.token_start + j
            if margin > best_margin[pos]:
                best_margin[pos] = margin
                merged[pos] = logits[j + 1]  # +1 skips the [CLS] row
    return merged


def _is_word_continuation(text: str, prev_end: int, start: int) -> bool:
    """True when a subword continues the previous one inside the same word ("##caine")."""
    return (
        start == prev_end
        and start > 0
        and text[start - 1].isalnum()
        and text[start].isalnum()
    )


def decode_spans(
    text: str, offsets: Sequence[tuple[int, int]], label_ids: Sequence[int]
) -> list[Span]:
    """Turn one BIO label per subword back into character spans.

    Rules:
    * Word pieces follow the first piece of their word, so a word is never
      split into two entities ("lido" + "##caine" stays one mention).
    * ``B-X`` starts a new span; ``I-X`` continues a span of the same type and
      otherwise starts a new one (a lenient but common BIO repair).
    """
    spans: list[Span] = []
    current: list | None = None  # [start, end, type] of the span being built
    prev_end = -1
    word_label = "O"  # label decided by the first piece of the current word

    for (start, end), label_id in zip(offsets, label_ids):
        if _is_word_continuation(text, prev_end, start):
            label = "I-" + word_label[2:] if word_label != "O" else "O"
        else:
            label = ID2LABEL[int(label_id)]
            word_label = label
        prev_end = end

        if label == "O":
            if current:
                spans.append(tuple(current))
                current = None
            continue
        prefix, etype = label.split("-", 1)
        if current and prefix == "I" and current[2] == etype:
            current[1] = end  # extend the open span
        else:
            if current:
                spans.append(tuple(current))
            current = [start, end, etype]

    if current:
        spans.append(tuple(current))
    return spans


def spans_to_entities(text: str, spans: Sequence[Span]) -> list[Entity]:
    """Wrap decoded spans as :class:`Entity` objects (MeSH ids filled in later)."""
    return [
        Entity(start=s, end=e, text=text[s:e], type=t, mesh_ids=(NO_MESH_ID,))
        for s, e, t in spans
    ]


def spans_to_word_bio(text: str, spans: Sequence[Span]) -> list[str]:
    """Word-level BIO tags for ``text`` (used for the seqeval cross-check)."""
    tags = []
    owner: dict[int, int] = {}
    for i, (s, e, _) in enumerate(spans):
        for c in range(s, e):
            owner[c] = i
    previous = None
    for match in WORD_RE.finditer(text):
        idx = owner.get(match.start(), owner.get(match.end() - 1))
        if idx is None:
            tags.append("O")
        else:
            prefix = "I" if idx == previous else "B"
            tags.append(f"{prefix}-{spans[idx][2]}")
        previous = idx
    return tags
