"""Unit tests for the NER helpers, evaluation, baseline and normaliser.

The tests use a tiny fake tokenizer, so they run without downloading a model.
"""

import itertools
import re

import numpy as np
import pytest

from src.bc5cdr_io import NO_MESH_ID, Document, Entity
from src.ner_baseline import DictionaryTagger
from src.ner_data import (
    LABEL2ID,
    decode_spans,
    make_windows,
    merge_window_logits,
    spans_to_word_bio,
    tokenize_document,
    window_starts,
)
from src.ner_eval import classify_errors, concept_scores, span_scores
from src.normalize import MeshNormalizer, find_abbreviations, loose_key


class FakeTokenizer:
    """Splits words into pieces of at most 4 characters, like a tiny WordPiece."""

    cls_token_id, sep_token_id = 101, 102

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        offsets = []
        for m in re.finditer(r"\w+|[^\w\s]", text):
            for s in range(m.start(), m.end(), 4):
                offsets.append((s, min(s + 4, m.end())))
        return {"input_ids": list(range(len(offsets))), "offset_mapping": offsets}


TEXT = "Lidocaine caused cardiac asystole."
ENTS = [
    Entity(0, 9, "Lidocaine", "Chemical", ("D008012",)),
    Entity(17, 33, "cardiac asystole", "Disease", ("D006323",)),
]


def ent(start, end, etype, text="x", ids=(NO_MESH_ID,)):
    return Entity(start, end, text, etype, ids)


def test_bio_labels_and_round_trip():
    enc = tokenize_document(TEXT, ENTS, FakeTokenizer())
    # "Lidocaine" -> "Lido" "cain" "e": B, I, I
    assert enc.labels[:3] == [
        LABEL2ID["B-Chemical"],
        LABEL2ID["I-Chemical"],
        LABEL2ID["I-Chemical"],
    ]
    assert enc.labels[3] == LABEL2ID["O"]  # "caus"
    spans = decode_spans(TEXT, enc.offsets, enc.labels)
    assert spans == [(0, 9, "Chemical"), (17, 33, "Disease")]


def test_word_pieces_follow_first_piece():
    enc = tokenize_document(TEXT, ENTS, FakeTokenizer())
    labels = list(enc.labels)
    labels[1] = LABEL2ID["O"]  # model "forgets" the middle piece of Lidocaine
    labels[2] = LABEL2ID["B-Disease"]  # ... and mislabels the last one
    assert decode_spans(TEXT, enc.offsets, labels)[0] == (0, 9, "Chemical")


def test_window_starts_cover_document_with_overlap():
    assert window_starts(10, 20, 5) == [0]
    starts = window_starts(100, 40, 10)
    assert starts[0] == 0 and starts[-1] == 60
    assert all(b - a <= 30 for a, b in itertools.pairwise(starts))


def test_windows_and_merge_restore_labels():
    enc = tokenize_document(TEXT * 3, [], FakeTokenizer())
    windows = make_windows(enc, FakeTokenizer(), max_length=8, stride=2)
    assert all(len(w.input_ids) <= 8 for w in windows)
    assert windows[0].input_ids[0] == 101 and windows[0].input_ids[-1] == 102
    fake = [
        np.eye(5)[
            [0]
            + [j % 5 for j in range(w.token_start, w.token_start + w.n_tokens)]
            + [0]
        ]
        for w in windows
    ]
    merged = merge_window_logits(len(enc.input_ids), windows, fake)
    assert list(merged.argmax(1)) == [j % 5 for j in range(len(enc.input_ids))]


def test_word_bio():
    assert spans_to_word_bio(TEXT, [(0, 9, "Chemical"), (17, 33, "Disease")]) == [
        "B-Chemical",
        "O",
        "B-Disease",
        "I-Disease",
        "O",
    ]


def test_span_scores_strict_and_lenient():
    gold = [Document("1", "t", "a", [ent(0, 5, "Chemical"), ent(10, 20, "Disease")])]
    pred = [Document("1", "t", "a", [ent(0, 5, "Chemical"), ent(10, 15, "Disease")])]
    strict = span_scores(gold, pred)
    assert (
        strict["all"]["tp"] == 1
        and strict["all"]["fp"] == 1
        and strict["all"]["fn"] == 1
    )
    assert span_scores(gold, pred, mode="lenient")["all"]["f1"] == 1.0


def test_classify_errors_categories():
    gold = [
        ent(0, 5, "Chemical"),
        ent(10, 20, "Disease"),
        ent(30, 35, "Chemical"),
        ent(40, 45, "Disease"),
        ent(50, 55, "Chemical"),
    ]
    pred = [
        ent(0, 5, "Chemical"),
        ent(10, 15, "Disease"),
        ent(30, 35, "Disease"),
        ent(41, 46, "Chemical"),
        ent(60, 65, "Disease"),
    ]
    categories = sorted(r["category"] for r in classify_errors(gold, pred))
    assert categories == sorted(
        ["correct", "boundary", "type", "boundary+type", "missed", "spurious"]
    )


def test_concept_scores_ignore_missing_ids():
    gold = [
        Document(
            "1",
            "t",
            "a",
            [
                ent(0, 1, "Chemical", ids=("D1",)),
                ent(2, 3, "Disease", ids=("D2", "D3")),
            ],
        )
    ]
    pred = [
        Document(
            "1",
            "t",
            "a",
            [
                ent(0, 1, "Chemical", ids=("D1",)),
                ent(2, 3, "Disease", ids=(NO_MESH_ID,)),
            ],
        )
    ]
    scores = concept_scores(gold, pred)
    assert scores["Chemical"]["f1"] == 1.0
    assert scores["Disease"]["recall"] == 0.0 and scores["all"]["fp"] == 0


def test_abbreviations():
    text = "Patients with acute liver failure (ALF) were treated. ALF is rare."
    assert find_abbreviations(text) == {"ALF": "acute liver failure"}
    assert find_abbreviations("A dose (10 mg) was given.") == {}


def test_normalizer_steps():
    train = [
        Document(
            "1",
            "t",
            "a",
            [
                Entity(0, 9, "Lidocaine", "Chemical", ("D008012",)),
                Entity(0, 19, "acute liver failure", "Disease", ("D017114",)),
                # A wrong id for "ALF": the in-text definition must win over it.
                Entity(0, 3, "ALF", "Disease", ("D000999",)),
                Entity(0, 13, "Beta-blockers", "Chemical", ("D000319",)),
            ],
        )
    ]
    norm = MeshNormalizer(fuzzy_threshold=0.5).fit(train)
    assert norm.predict("LIDOCAINE", "Chemical") == (("D008012",), "exact")
    assert norm.predict("beta blocker", "Chemical") == (("D000319",), "loose")
    assert norm.predict("lidocaine.", "Chemical")[1] in {"loose", "fuzzy"}
    abbreviations = {"ALF": "acute liver failure"}
    assert norm.predict("ALF", "Disease", abbreviations) == (
        ("D017114",),
        "abbreviation",
    )
    assert norm.predict("aspirin", "Chemical") == ((NO_MESH_ID,), "none")
    assert loose_key("Beta-Blockers") == "betablocker"


@pytest.mark.parametrize("min_precision, expected", [(0.5, 1), (0.0, 2)])
def test_dictionary_tagger(min_precision, expected):
    train = [
        Document(
            "1",
            "Lead poisoning.",
            "Lead the way.",
            [Entity(0, 4, "Lead", "Chemical", ("D1",))],
        ),
        Document("2", "Lead the team.", "No lead here.", []),
    ]
    # "lead" is annotated 1 of 4 times, so a precision filter of 0.5 drops it.
    test = Document("3", "Lidocaine and lead.", "", [])
    train_lido = Document(
        "4", "Lidocaine.", "", [Entity(0, 9, "Lidocaine", "Chemical", ("D2",))]
    )
    tagger = DictionaryTagger(min_precision=min_precision).fit(train + [train_lido])
    assert len(tagger.predict_document(test).entities) == expected
