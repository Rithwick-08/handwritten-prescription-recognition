# Intelligent Handwritten Prescription Recognition, Information Extraction and Verification System

An end-to-end AI system built with Python, OpenCV, TrOCR, NLP, RapidFuzz, SQLite, and Flask to digitize handwritten medical prescriptions, extract structured medicine details, verify drug names against a custom medicine database, flag uncertain predictions, check completeness, and support interactive manual verification.

## Features Implemented
- **Image Preprocessing (`src/preprocess.py`):** EXIF normalization, grayscale, lighting/shadow flattening, denoising, CLAHE contrast enhancement, adaptive thresholding, and deskewing (`none`, `enhance`, `full`, `threshold`).
- **Improved Text-Line Segmentation (`v2` & `v1`):** Relative-scale connected-component filtering, ruled-line/border removal, height-proportional padding, fragment merging, and nested-box suppression. Reduces validation over-segmentation by **53.5%** (`398 → 185` boxes vs `145` reference lines) and cuts strict whole-page CER from **`2.086 → 0.931`**.
- **Handwritten Text Recognition (`src/ocr_engine.py`, `src/baseline_trocr.py`):** Integrated `microsoft/trocr-base-handwritten` with per-line token probability confidence scoring and automatic discovery of fine-tuned checkpoints (`models/trocr_finetuned/`).
- **TrOCR Fine-Tuning Pipeline (`src/finetune_trocr.py`):** Ready-to-run script using the `457` aligned line crops (`381` train / `76` val) in `data/annotations/line_pairs.csv`, with encoder freezing, layer-wise decoder unfreezing, native `decoder_start_token_id=2` handling, and validation-CER checkpointing.
- **NLP Information Extraction (`src/nlp_extractor.py`):** Extracts medicine names, dosage/strength, frequency (with human-readable expansion such as `1-0-1 → Morning: 1, Afternoon: 0, Night: 1`), and duration. Supports multi-line continuation entries, OCR-typo normalization (`50ong → 500mg`), and Indic numerals (`১ + ০ + ১`).
- **Custom Medicine Database (`src/medicine_db.py`, `data/medicine_db/`):** SQLite database pre-seeded with **146 curated medicines** (plus a MySQL-compatible schema in `data/medicine_db/schema_mysql.sql`), prescription history, and manual correction audit logging.
- **Medicine-Name Matching & Verification (`src/medicine_matcher.py`):** Multi-scorer RapidFuzz + OCR-confusion canonical matching with dosage-form consistency checks and 3-tier status (`VERIFIED`, `NEEDS_REVIEW`, `UNVERIFIED`) plus top-k suggestions.
- **Confidence-Based Error Detection & Completeness Checking (`src/verification.py`):** Combines OCR confidence, DB match score, OCR gibberish detection, and field presence into risk tiers (`LOW`, `MEDIUM`, `HIGH`), human-readable flags, and a 0–100% prescription completeness score.
- **Flask Web Application (`app.py`, `templates/`, `static/`):**
  - Upload prescriptions or try built-in sample prescriptions
  - Side-by-side confidence-color-coded line-detection overlay viewer
  - Inline-editable medicine table with live DB re-verification & autocomplete suggestions
  - Editable raw OCR text with one-click re-extraction
  - Manual correction persistence with audit log, printable view, and JSON/CSV exports
  - Medicine Database manager (search, filter, add, delete)
  - Prescription History & live Evaluation Dashboard
- **Unified Pipeline (`src/pipeline.py`):** Single CLI & Python API tying every module together.

## Quick Start

```powershell
# Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# 1. Initialize / inspect the medicine database
python src/medicine_db.py

# 2. Run the end-to-end CLI pipeline on a prescription image
python src/pipeline.py --image data/images/rx_023.jpg --preprocess none --seg v2

# 3. Launch the Flask web application
python app.py
# Open http://127.0.0.1:5000
```

## Testing & Evaluation

```powershell
# Run automated unit and Flask integration tests
python -m unittest discover -s tests -v

# Re-run full system evaluation (segmentation, OCR, NLP, DB coverage, confidence)
python src/evaluate_system.py

# Optional GPU fine-tuning of TrOCR (recommended on CUDA/Colab T4)
python src/finetune_trocr.py --epochs 8 --batch-size 8 --lr 3e-5
```

## Key Evaluation Results

| Component | Metric | Result |
|---|---|---:|
| Segmentation v2 vs v1 (val, n=15) | Box count / ref ratio | `1.28×` (down from `2.74×`) |
| Segmentation v2 vs v1 (val, n=15) | Strict whole-page CER | `0.931` (down from `2.086`) |
| Segmentation v2 vs v1 (val, n=15) | Strict whole-page WER | `1.109` (down from `2.259`) |
| Segmentation v2 vs v1 (val, n=15) | Line-matched CER | `0.783` (v1: `0.664`) |
| NLP Extraction (clean text, n=95) | Medicine P / R / F1 | `0.831 / 0.902 / 0.865` |
| NLP Extraction (clean val+test, n=29) | Dosage / Freq / Duration Acc | `71.1% / 76.9% / 85.0%` |
| End-to-End OCR v2 (val, n=15) | Medicine Precision / Recall | `0.833 / 0.172` |
| Medicine DB (146 medicines) | Ground-truth Verified / V+Review | `93.6% / 98.3%` |
| Confidence Flagging (val v2) | Conf ↔ LM-CER Pearson r | `-0.533` |

## Project Structure

```text
prescription-project/
├── app.py                          # Flask web application & REST APIs
├── PROJECT_REPORT.md               # Detailed technical & evaluation report
├── requirements.txt                # Python dependencies
├── data/
│   ├── images/                     # 95 usable prescription images
│   ├── annotations/                # transcriptions.csv, fields.csv, line_pairs.csv
│   ├── splits/                     # train (66), val (15), test (14)
│   └── medicine_db/                # medicines_seed.csv, schema_mysql.sql, medicines.db
├── src/
│   ├── preprocess.py               # Preprocessing + segmentation v1 & v2
│   ├── ocr_engine.py               # Unified TrOCR engine wrapper
│   ├── baseline_trocr.py           # Baseline OCR evaluation script
│   ├── finetune_trocr.py           # TrOCR fine-tuning script (with GPU/CPU options)
│   ├── nlp_extractor.py            # Medicine, dosage, frequency & duration extraction
│   ├── medicine_db.py              # SQLite DB, history & audit log store
│   ├── medicine_matcher.py         # RapidFuzz + OCR-confusion verifier
│   ├── verification.py             # Error flagging & completeness checking
│   ├── pipeline.py                 # Unified end-to-end pipeline & CLI
│   └── evaluate_system.py          # Comprehensive evaluation suite
├── templates/                      # Flask HTML templates
├── static/                         # Clinical CSS stylesheet
├── tests/                          # Unit & integration tests
└── results/                        # Baseline, v2 OCR, fine-tune log & final reports
```
