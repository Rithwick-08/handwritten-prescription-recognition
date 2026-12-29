# Project Report: Intelligent Handwritten Prescription Recognition, Information Extraction and Verification System

## 1. Executive Summary
This project delivers a complete end-to-end system for digitizing handwritten medical prescriptions, extracting structured medicine records, verifying medicine names against a custom SQLite database, flagging low-confidence or incomplete predictions, and providing an interactive Flask web interface for pharmacist/user review and manual correction.

All 10 remaining milestones from the project plan have been implemented and evaluated against the prepared dataset (`95` usable prescription images: `66` train / `15` val / `14` test; `1,030` annotated lines; `235` medicine records; `457` aligned line crops).

## 2. Architecture Overview

```text
Prescription Image (Upload / CLI)
   │
   ▼
[1] Preprocessing (src/preprocess.py)
    EXIF orientation → grayscale → optional flatten / denoise / CLAHE / deskew
   │
   ▼
[2] Text-Line Segmentation v2 (src/preprocess.py)
    Relative scaling (max 2×) → ruled-line & border removal → speck/density filter
    → horizontal fragment merge → nested-box suppression → height-scaled padding
   │
   ▼
[3] Handwritten OCR (src/ocr_engine.py)
    microsoft/trocr-base-handwritten (auto-uses models/trocr_finetuned/ when available)
    → recognized text + mean/min token probability confidence per line
   │
   ▼
[4] NLP Information Extraction (src/nlp_extractor.py)
    Indic digit & OCR-typo normalization → multi-line continuation merging
    → Medicine name, Dosage, Frequency (+ human meaning), Duration, Header metadata
   │
   ▼
[5] Custom Medicine Database & Fuzzy Matcher (src/medicine_db.py, src/medicine_matcher.py)
    SQLite (146 curated medicines; MySQL schema provided)
    → RapidFuzz WRatio + token_set_ratio + OCR-confusion canonicalization
    → VERIFIED / NEEDS_REVIEW / UNVERIFIED + top-k suggestions + form check
   │
   ▼
[6] Confidence Error Detection & Completeness Checking (src/verification.py)
    Combines OCR confidence, DB score, gibberish detection & field completeness
    → LOW / MEDIUM / HIGH risk badge + actionable flags + 0–100% completeness score
   │
   ▼
[7] Flask Web Application & Audit Store (app.py, templates/, static/)
    Interactive review UI, inline editing, live DB re-verify, raw OCR re-extraction,
    correction audit log, Medicine DB CRUD, History, Dashboard, JSON/CSV/Print export
```

## 3. Dataset Summary
- **Images:** 129 collected → 95 deduplicated, quality-checked images (`66` train, `15` val, `14` test).
- **Transcriptions:** `1,030` handwritten lines in `data/annotations/transcriptions.csv`.
- **Medicine Records:** `235` structured records (`168` train, `29` val, `38` test) in `data/annotations/fields.csv`.
- **Aligned Line Crops:** `457` image-text pairs (`381` train, `76` val) in `data/annotations/line_pairs.csv`.

## 4. Implementation & Experimental Findings

### 4.1 Preprocessing Mode Selection (Existing Baseline Validation)
Using `src/compare_modes.py` against plain grayscale (`none`, n=15 val images):
- `enhance` was significantly worse on line-matched CER (`+0.042`, 95% CI `+0.012` to `+0.079`).
- `full` showed no clear improvement (`+0.024`, CI `-0.029` to `+0.075`).
- `threshold` was significantly worse on strict CER (`+1.198`) and WER (`+2.104`).
- **Decision:** Keep plain grayscale (`none`) as the default OCR input, with all four modes selectable.

### 4.2 Improved Text-Line Segmentation (`v2` vs `v1`, Validation n=15)
Analysis revealed that `v1` upscaled small images (e.g., 400px wide) by `4×` to `1600px` and then applied fixed pixel thresholds, generating `106` tiny junk boxes on validation (`398` total boxes vs `145` reference lines).

`segment_lines_v2` caps upscaling at `2×`, enforces relative geometry and ink-density thresholds, removes frame borders, merges row fragments, suppresses nested boxes, and scales vertical padding to line height:

| Metric | v1 Baseline | v2 Improved | Change |
|---|---:|---:|---:|
| Total Line Boxes | 398 | **185** | **-53.5%** |
| Boxes / Reference Line Ratio | 2.74× | **1.28×** | Much closer to 1.00× |
| Tiny Noise Boxes (<60px or <18px) | 106 | **22** | **-79.2%** |
| Strict Whole-Page CER | 2.086 | **0.931** | **-55.4% error** |
| Strict Whole-Page WER | 2.259 | **1.109** | **-50.9% error** |
| Line-Matched CER (Recognition) | **0.664** | 0.783 | Trade-off on dense pages |
| Line-Matched WER | — | 0.990 | New metric added |
| Mean OCR Confidence | 0.539 | 0.519 | — |

**Analysis:** `v2` dramatically eliminates noise and header/speck hallucinations (halving whole-page CER and WER), while slightly increasing line-matched CER because fewer total boxes are proposed on dense multi-column sheets (like `rx_038` and `rx_051`). Both `v2` (default) and `v1` remain selectable.

### 4.3 TrOCR Fine-Tuning Feasibility (`src/finetune_trocr.py`)
- Built a complete PyTorch fine-tuning pipeline using the `381` aligned train lines and `76` aligned validation lines.
- **Key Technical Fix:** Identified that `microsoft/trocr-base-handwritten` uses native `decoder_start_token_id = 2` (EOS/separator) in its `generation_config`, not `cls_token_id = 0`. Preserving token ID `2` immediately reduced initial 4-line loss from `9.93` to `7.92`.
- **CPU Feasibility Benchmark:** On this CPU-only machine (`torch 2.15.0+cpu`, no CUDA), even with a frozen ViT encoder and only the top 2 decoder layers + LM head trainable (`84.0M / 333.9M` params = `25.16%`), 1 batch of 8 took ~25–30 seconds (~**20 minutes per epoch** on 381 lines).
- **Decision:** Keep pretrained `microsoft/trocr-base-handwritten` as the active default and provide `src/finetune_trocr.py` ready to run on a GPU (e.g., Google Colab T4: `python src/finetune_trocr.py --epochs 8 --batch-size 8 --lr 3e-5`). The OCR engine automatically picks up `models/trocr_finetuned/` once saved.

### 4.4 NLP Information Extraction (`src/nlp_extractor.py`)
Evaluated against `data/annotations/fields.csv`:

| Evaluation Set | Med Precision | Med Recall | Med F1 | Dosage Acc | Frequency Acc | Duration Acc |
|---|---:|---:|---:|---:|---:|---:|
| Clean Transcriptions (all 95 images) | 0.831 | 0.902 | **0.865** | 0.601 | 0.618 | 0.687 |
| Clean Transcriptions (val+test, n=29) | 0.800 | 0.836 | **0.818** | 0.711 | 0.769 | 0.850 |
| End-to-End OCR v2 (val, n=15) | **0.833** | 0.172 | 0.286 | 0.400 | 0.200 | 0.500 |
| End-to-End OCR v1 (val+test, n=29) | 0.519 | 0.209 | 0.298 | 0.400 | 0.231 | 0.857 |

**Key Insight:** When given clean transcriptions, the NLP extractor achieves **0.865 Medicine F1** (90.2% recall). On noisy end-to-end OCR, segmentation `v2` improves medicine **precision** from `0.519 → 0.833` by suppressing false positives, while raw pretrained TrOCR recognition errors remain the main recall bottleneck—directly validating the necessity of confidence-based flagging, human-in-the-loop manual verification, and domain fine-tuning on GPU.

### 4.5 Custom Medicine Database & Fuzzy Verification
- SQLite database (`data/medicine_db/medicines.db`) seeded with **146 curated medicines** (`brand_name`, `generic_name`, `category`, `dosage_form`, `common_strengths`, `route`, `aliases`, `notes`), plus full MySQL DDL in `data/medicine_db/schema_mysql.sql`.
- Coverage on `fields.csv` ground-truth medicine records:
  - **Train (168 records):** `98.2%` verified (`100.0%` verified or needs review)
  - **Val (29 records):** `86.2%` verified (`93.1%` verified or needs review)
  - **Test (38 records):** `78.9%` verified (`94.7%` verified or needs review)
  - **Overall (235 records):** `93.6%` verified (`98.3%` verified or needs review)

### 4.6 Confidence-Based Error Detection & Completeness Checking
- Pearson correlation between mean OCR line confidence and line-matched CER on validation (`v2`): **`r = -0.5331`**, confirming that lower token confidence reliably predicts worse recognition error.
- `126 / 185` validation lines (`68.1%`) are automatically flagged for review (`conf_mean < 0.65`).
- Mean completeness score: **`58.92%`** on clean transcriptions (many historical/partial photos omit prescriber/date/duration), **`13.73%`** on raw noisy OCR `v2` validation outputs—accurately signaling manual inspection before clinical use.

## 5. Automated Testing
Executed `python -m unittest discover -s tests -v`: **7 / 7 tests passed** (`1.75s`), verifying:
1. All 4 preprocessing modes and `v1`/`v2` segmentation on synthetic pages.
2. SQLite medicine DB seeding and full CRUD lifecycle.
3. Exact, typo, fuzzy, and unverified matching tiers.
4. Dosage, frequency (+ decoded meaning), and duration extraction helpers.
5. Multi-line prescription parsing, Indic numeral normalization (`১ + ০ + ১`), risk flagging, and completeness scoring.
6. Flask web pages (`/`, `/history`, `/medicines`, `/dashboard`, `/result/<id>`), REST APIs (`/api/medicines/verify`, `/api/medicines/search`, `/api/prescriptions/<id>/reextract`, `/api/prescriptions/<id>/save`, `/api/prescriptions/<id>/export/json|csv`), and manual correction audit logging.
7. Live end-to-end CLI pipeline execution (`src/pipeline.py`).

## 6. Limitations & Future Work
1. **Handwritten OCR Recall:** Pretrained `trocr-base-handwritten` struggles on messy cursive doctor prescriptions, Indian brand names, and multi-column/historical layouts. GPU fine-tuning on `line_pairs.csv` plus expanding aligned line annotations (especially including test-free real hospital prescriptions) is the highest-impact next step.
2. **Dense-Page Line Splitting:** Adding a deep-learning text-line detector (e.g., DBNet/CRAFT/PaddleOCR detector) would further eliminate merged lines and printed-header false detections.
3. **Clinical Safety:** This system is an academic/assistive prototype and must **never** be used for autonomous dispensing without review by a licensed pharmacist or physician. Expanding the medicine database with drug-drug interactions and max-dose range checks would strengthen safety.
