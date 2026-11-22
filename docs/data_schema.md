# Shared data schema (BC5CDR, JSON Lines, v1.0)

Both partners read the **same processed files**, so NER and RE always see identical data.

* Files: `data/processed/bc5cdr_{train,dev,test}.jsonl` (gitignored; regenerate with `python -m scripts.prepare_data`).
* Format: **JSON Lines**, UTF-8, one abstract per line.
* Python: `from src.bc5cdr_io import load_jsonl, save_jsonl` (round-trip tested in `tests/`).
* Pandas: `pd.read_json(path, lines=True)`.

## One record

```json
{
  "schema_version": "1.0",
  "pmid": "227508",
  "split": "train",
  "title": "Naloxone reverses the antihypertensive effect of clonidine.",
  "abstract": "In unanesthetized, spontaneously hypertensive rats ...",
  "text": "<title> <abstract>",
  "entities": [
    {"id": "T0", "start": 0, "end": 8, "text": "Naloxone", "type": "Chemical", "mesh_ids": ["D009270"]},
    {"id": "T4", "start": 244, "end": 252, "text": "nalozone", "type": "Chemical", "mesh_ids": []}
  ],
  "relations": [
    {"type": "CID", "chemical_id": "D008750", "disease_id": "D007022"}
  ]
}
```

## Field rules

| Field | Meaning |
|---|---|
| `text` | `title + " " + abstract`. **All offsets index into this string.** |
| `entities[].start/end` | 0-based character offsets, `end` exclusive: `text[start:end] == entities[].text`. |
| `entities[].type` | `"Chemical"` or `"Disease"`. |
| `entities[].mesh_ids` | List of MeSH ids. Several ids = composite mention (e.g. "hemorrhagic cystitis"). **Empty list = not normalised** (the raw files use `-1`). |
| `entities[].id` | `T0, T1, ...`, stable within a document, handy for referring to mentions. |
| `relations[]` | Abstract-level CID between **MeSH ids** (not between mention spans). Gold labels only. |

## Why this design

* **JSON Lines** is streamable, diff-friendly, loads with `pandas`/`datasets`, and avoids one huge JSON file.
* **Character offsets** (not token ids) keep the data independent of any tokenizer; each model aligns them with its own tokenizer's `offset_mapping`.
* **Empty list instead of `-1`** avoids a magic value that could be mistaken for a real id.
* **Predictions use the same schema.** NER writes `data/predictions/ner_<split>.jsonl` with the same `entities` fields (and an optional `score`), leaving `relations` empty. RE reads gold entities for the gold-entity evaluation and these files for the end-to-end run.
* `schema_version` lets us change the format later without silent breakage.
