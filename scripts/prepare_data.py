"""Convert the BC5CDR PubTator files into the shared JSON Lines format.

Run from the project root:
    python -m scripts.prepare_data

Reads:  data/raw/cdr_extracted/CDR_Data/CDR.Corpus.v010516/CDR_*Set.PubTator.txt
Writes: data/processed/bc5cdr_{train,dev,test}.jsonl  (schema: docs/data_schema.md)
"""

from pathlib import Path

from src.bc5cdr_io import load_pubtator, save_jsonl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = (
    PROJECT_ROOT / "data" / "raw" / "cdr_extracted" / "CDR_Data" / "CDR.Corpus.v010516"
)
OUT_DIR = PROJECT_ROOT / "data" / "processed"

SPLIT_FILES = {
    "train": "CDR_TrainingSet.PubTator.txt",
    "dev": "CDR_DevelopmentSet.PubTator.txt",
    "test": "CDR_TestSet.PubTator.txt",
}


def main() -> None:
    for split, filename in SPLIT_FILES.items():
        docs = load_pubtator(CORPUS_DIR / filename)
        out_path = OUT_DIR / f"bc5cdr_{split}.jsonl"
        save_jsonl(docs, split, out_path)
        n_ents = sum(len(d.entities) for d in docs)
        n_rels = sum(len(d.relations) for d in docs)
        print(
            f"{split:<5} {len(docs)} docs, {n_ents} entities, {n_rels} relations -> {out_path.relative_to(PROJECT_ROOT)}"
        )


if __name__ == "__main__":
    main()
