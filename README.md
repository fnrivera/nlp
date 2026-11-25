# BC5CDR NER + Relation Extraction (DS250)

Two-part project on the BioCreative V CDR corpus (PubMed abstracts with chemicals, diseases, and
chemical-induced-disease (CID) relations).

| Part | Owner | Notebook |
|---|---|---|
| Data, EDA, NER (BiomedBERT), MeSH normalisation, NER error analysis | Partner 1 (Jay) | `notebooks/00_eda_bc5cdr.ipynb`, `notebooks/01_ner.ipynb` |
| Relation extraction (CID) | Partner 2 | `notebooks/02_re.ipynb` (started as a TODO list) |

This README is written for **Partner 2**: it gets you from a fresh clone to running your own work.

---

## 1. Set up

You need Python 3.10 or newer and git. Commands below are for PowerShell on Windows. On macOS or Linux
use `source .venv/bin/activate` instead of the activate line.

```powershell
git clone https://github.com/jaymart-latigay/bc5cdr-ner-re.git
cd bc5cdr-ner-re

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

`requirements.txt` includes PyTorch, so the install is large (a few GB). A GPU is not needed to run the
data, EDA and test steps. It only helps for training a neural RE model (see section 6).

If PowerShell blocks the activate script, run
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` once in that window and try again.

## 2. Get the data

The `data/` folder is **not in git** (it is gitignored), so you rebuild it in three steps.

```powershell
# 2a. Download the corpus from Hugging Face (needs internet, about a minute)
python scripts/download_data.py

# 2b. Unzip it (cross-platform, no extra tools needed)
python -m zipfile -e data/raw/bc5cdr/CDR_Data.zip data/raw/cdr_extracted

# 2c. Convert the PubTator files to the shared JSON Lines format
python -m scripts.prepare_data
```

Step 2c should print something like `train 500 docs ... -> data/processed/bc5cdr_train.jsonl`, and the same
for `dev` and `test`. Across the three splits there are 28,785 entity mentions. After that you have:

```
data/processed/bc5cdr_train.jsonl   500 abstracts
data/processed/bc5cdr_dev.jsonl     500 abstracts
data/processed/bc5cdr_test.jsonl    500 abstracts
```

Check that everything works:

```powershell
python -m pytest -q
```

Use `python -m pytest`, not plain `pytest`, so that `from src... import ...` finds the project root.

## 3. Load the data in your notebook

All code reads the same processed files, so NER and RE always see identical abstracts.

```python
from src.bc5cdr_io import load_jsonl

train = load_jsonl("data/processed/bc5cdr_train.jsonl")   # list of Document objects
doc = train[0]
doc.pmid, doc.text                                         # text = title + " " + abstract
doc.entities    # list of Entity(start, end, text, type, mesh_ids)
doc.relations   # list of Relation(type="CID", chemical_id, disease_id)  (gold labels)
```

The full format is in [`docs/data_schema.md`](docs/data_schema.md). The points that matter for RE:

- **Relations are between MeSH ids, at abstract level**, not between mention spans. One pair of ids is
  positive if the abstract states that the chemical induces the disease, anywhere in it.
- `Entity.start` / `Entity.end` are character offsets into `doc.text` (`end` is exclusive).
- `Entity.mesh_ids` is a tuple of ids. A composite mention can have several. A mention with no known id
  has `-1` in the Python objects (`NO_MESH_ID` in `src/bc5cdr_io.py`) and an empty list in the JSON files.
- Counts and ratios you will need are in the EDA notebook, Section 8: about 3,116 CID relations in
  total (roughly 2 per abstract), 24 to 30% of them across sentence boundaries, and about 4 negative
  candidate pairs per positive when all chemical x disease pairs are used.

## 4. Your tasks (from the project plan)

In `notebooks/02_re.ipynb`:

1. **Candidate pair generation.** Every chemical x disease MeSH-id pair in an abstract.
2. **Baseline.** Co-occurrence (same sentence / same abstract).
3. **RE classifier.** For example BERT with entity markers over the abstract.
4. **Evaluation with gold entities.** Precision, recall and F1 on the positive class.
5. **End-to-end run** using Partner 1's *predicted* entities (section 5 below).
6. **Error analysis**, including cascade errors from NER and within- versus cross-sentence pairs.
7. **Write-up.** Related work (RE side), 4.3, 5.2.

Useful starting points: `src/bc5cdr_io.py` (loading and the data classes) and `src/ner_eval.py` (how
the NER side computes precision, recall and F1, if you want the same style of scoring).

## 5. NER predictions for the end-to-end run

For step 5 you need the entities that Partner 1's model **predicted**, with MeSH ids. They are produced
by `notebooks/01_ner.ipynb` and saved as:

```
data/predictions/ner_dev.jsonl
data/predictions/ner_test.jsonl
```

They use the same schema as the processed data (`entities` filled in, `relations` empty), so you can load
them the same way:

```python
pred_test = load_jsonl("data/predictions/ner_test.jsonl")
```

**These files are not in git** (all of `data/` is ignored), so there are two ways to get them:

- **Easiest: ask Jay to send you the two files** and put them in `data/predictions/`.
- Or regenerate them yourself by running `notebooks/01_ner.ipynb`. This fine-tunes BiomedBERT, so use a
  machine with a GPU (about 5 to 10 minutes). On a CPU it takes two to three hours.

For reference, the NER part scores 0.886 strict F1 on the test set, and 0.815 concept F1 after MeSH
normalisation, so predicted entities contain some errors and some mentions without an id. Your
end-to-end numbers are expected to be lower than your gold-entity numbers, and the gap is a finding
for the cascade analysis.

## 6. Tips

- **GPU for training.** Any CUDA-capable GPU is enough for BERT-base. Install a CUDA build of PyTorch
  from pytorch.org if the default install runs on the CPU only.
- **Models are large and ignored by git** (`models/`). Do not commit them.
- **First run downloads the model** `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract` from Hugging
  Face. It needs internet and about 400 MB. Warnings about unauthenticated requests or symlinks on
  Windows can be ignored.
- **Keep the data in sync.** Never edit `data/processed/`. If you need extra columns, derive them in your
  notebook. Both partners rely on identical files.
- **Style.** The repo uses `ruff`: run `ruff check src tests notebooks` and
  `ruff format --check src tests notebooks` if you change code in `src/`.
- **Git workflow.** Work on your own branch (`git checkout -b partner2-re`), commit small, and open a pull
  request or tell Jay before merging into `main`. Do not commit `data/`, `models/` or `.venv/`.

## 7. Project layout

```
bc5cdr-ner-re/
├── docs/data_schema.md        shared JSON format (read this first)
├── notebooks/
│   ├── 00_eda_bc5cdr.ipynb    dataset overview and EDA
│   ├── 01_ner.ipynb           NER: baseline, BiomedBERT, evaluation, normalisation, error analysis
│   └── 02_re.ipynb            relation extraction (Partner 2)
├── scripts/
│   ├── download_data.py       download the corpus
│   └── prepare_data.py        PubTator -> JSON Lines
├── src/
│   ├── bc5cdr_io.py           parser, Document / Entity / Relation classes, load_jsonl / save_jsonl
│   ├── ner_data.py            spans <-> subword labels, windows
│   ├── ner_baseline.py        dictionary tagger
│   ├── ner_eval.py            NER scoring and error categories
│   └── normalize.py           mention -> MeSH id lookup
├── tests/                     pytest suite (22 tests, no model download needed)
├── data/                      generated, gitignored (raw, processed, predictions)
└── models/                    generated, gitignored
```

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Run commands from the project root, and use `python -m pytest` / `python -m scripts.prepare_data`. In a notebook, open it from the project folder. |
| `ModuleNotFoundError: torch` | The notebook is using a different Python than the venv. Select the `.venv` kernel, or run `python -m pip install -r requirements.txt` again. |
| `FileNotFoundError` for `bc5cdr_train.jsonl` | Do section 2 (download, unzip, prepare). |
| `FileNotFoundError` for `CDR.Corpus.v010516` | The unzip step (2b) was skipped, or the folder is nested one level too deep. The corpus files should be at `data/raw/cdr_extracted/CDR_Data/CDR.Corpus.v010516/`. |
| No `ner_test.jsonl` | See section 5: ask Jay for the file or run `01_ner.ipynb`. |
| `TqdmWarning: IProgress not found` | Harmless. `python -m pip install ipywidgets` hides it. |
