# Concept Code Predictor (SapBERT + Auto-Learned Matching) — v2.7

A single-file Python tool that predicts the correct *concept_code* (e.g. a SNOMED, ICD-10-CM, RxNorm, LOINC, CPT-4, or NDC code) for a given medical/clinical *concept name* — even when that name is an alias, synonym, abbreviation, or short form that doesn't exactly match anything in your reference vocabulary.

It's designed for OMOP-style vocabulary datasets (concept_name, concept_class_id, concept_code, domain_id, vocabulary_id, standard_concept columns), and runs entirely offline/locally after the initial model download, using a mix of exact matching, learned abbreviation/prefix rules, TF-IDF fuzzy matching, and SapBERT biomedical semantic embeddings.

## What it does

Given:
- concept_name — any alias, synonym, abbreviation, or short name for a clinical concept
- concept_class_id — the concept's class

It returns the *Top 3 predicted concept_codes*, each with a confidence score, plus a real measured accuracy percentage for the underlying model (computed on a held-out test split).

## How it works — the matching pipeline

Every query passes through up to 7 layers, from cheapest/most-exact to most semantic:

1. *Layer 1 — Exact match*
2. *Layer 2 — Word-order invariant match*
3. *Layer 1.5 — Short-name match* (3 auto-learned sub-layers — aliases, acronyms, prefixes)
4. *Layers 3–4 — TF-IDF fuzzy match*
5. *Layers 5–6 — SapBERT semantic match* (biomedical transformer embeddings + FAISS nearest-neighbor search)

### Zero manual mappings — everything is auto-learned from your dataset

Rather than hand-coding abbreviation dictionaries, the tool mines them directly out of your own data every time it builds its index, using 5 algorithms:

| # | Algorithm | What it learns |
|---|-----------|-----------------|
| 1 | Parenthetical Extraction | Aliases from patterns like Full Name (SHORT) |
| 2 | Acronym Mining | Acronyms whose letters match the initials of a longer name sharing the same code |
| 3 | Token Prefix Learning | Short names that are token-wise prefixes of longer names under the same code |
| 4 | Cross-Name Prefix Mining | Universal token-level prefix relationships (e.g. "cardio" → "cardiovascular") across the whole dataset |
| 5 | Semantic Token Clustering (v2.4+) | Statistical token co-occurrence clusters using Jaccard similarity over shared concept codes |

## Key features

- *Smart incremental training* — data.xlsx is trained once and cached (concept_index_v2.pkl, sapbert_embeddings.pkl); it's never retrained. Any new_data.xlsx dropped in the working folder is auto-detected on startup, and only the genuinely new rows are encoded and merged into the cache. Processed files are archived with a timestamp.
- *Interactive mode* — type a concept name + class and get ranked predictions in the terminal, with an optional feedback loop to record and apply corrections.
- *Batch CSV testing* — score the model against a full labeled test set from the command line and get CSV/JSON/TXT reports.
- *User feedback / correction store* — corrections you give in interactive mode are saved (user_feedback_corrections.json) and can be re-injected into the index on later runs or batch tests.
- *Version logging* — every build/rebuild is logged to model_versions.json.
- *Crash recovery* — a segfault/abort signal handler with guided fix instructions for common faiss/numpy ABI issues.

## Installation

bash
pip install "numpy<2" --force-reinstall
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers faiss-cpu==1.7.4
pip install pandas openpyxl scikit-learn joblib


## Usage

Place your reference vocabulary in data.xlsx (columns: concept_name, concept_class_id, concept_code, optionally domain_id, vocabulary_id, standard_concept) in the same folder as the script.

### Interactive mode

bash
python3 model_sapbert.py


On first run, it trains and caches the index (may take a few minutes). Subsequent runs load the cache instantly (< 5 seconds). You'll be prompted to enter a concept name and class, and it will print the top 3 predicted codes with confidence scores.

### Batch CSV testing

Evaluate the model against a labeled CSV (must include concept_name, concept_class_id, concept_code columns — case-insensitive, underscore-tolerant, any order):

bash
python3 model_sapbert.py --test-csv my_test_file.csv
python3 model_sapbert.py --test-csv my_test_file.csv --output-dir ./results
python3 model_sapbert.py --test-csv my_test_file.csv --batch-size 500 --no-sapbert


*Options:*

| Flag | Description |
|------|-------------|
| --test-csv PATH | Path to the CSV file to test against (required for batch mode) |
| --output-dir DIR | Where to write result files (default: current directory) |
| --batch-size N | Rows to process between progress prints (default: 200) |
| --no-sapbert | Disable SapBERT for faster CPU-only testing |
| --top-n N | How many top predictions to evaluate (default: 3) |
| --rebuild | Force a full index rebuild before testing |

*Output files (written to --output-dir):*
- test_results_<timestamp>.csv — per-row predictions with pass/fail flags
- test_report_<timestamp>.json — accuracy breakdown by class, vocabulary, and match type
- test_summary_<timestamp>.txt — human-readable summary

### Adding new training data

Drop new labeled rows into new_data.xlsx (same columns as data.xlsx) in the working directory. On the next run, the tool automatically detects it, encodes and merges only the new rows into the existing cache, and renames the file to processed_<timestamp>.xlsx.

## Configuration

All tunable settings live at the top of the script under CONFIGURATION, including file paths, confidence thresholds, SapBERT model/batch settings, layer weights (SAPBERT_WEIGHT / TFIDF_WEIGHT), and the short-name/prefix/acronym matching thresholds.

## Requirements

- Python 3
- numpy<2, torch (CPU build), transformers, faiss-cpu==1.7.4, pandas, openpyxl, scikit-learn, joblib
- Uses the [cambridgeltl/SapBERT-from-PubMedBERT-fulltext](https://huggingface.co/cambridgeltl/SapBERT-from-PubMedBERT-fulltext) model for biomedical semantic embeddings (downloaded automatically via transformers on first use, unless --no-sapbert is set).
