"""Comprehensive System Evaluation Script (Modules 1, 2, 3, 5, 6, 7 & 10).

Evaluates:
  1. Segmentation v1 vs v2 on validation (box count, ratio, tiny noise boxes)
  2. Real TrOCR OCR comparison (v2 vs v1 baseline) on validation (CER, WER, LM-CER, LM-WER, conf)
  3. NLP extraction Precision / Recall / F1 (on clean transcriptions AND on OCR output)
  4. Medicine DB verification coverage by split (train / val / test)
  5. Confidence-based error detection correlation and flagging stats
  6. Prescription completeness score stats

Writes:
  results/final_evaluation/summary.json
  results/final_evaluation/report.md
  results/ocr_eval/v2_val/predictions.csv
  results/ocr_eval/v2_val/scores_per_image.csv
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from medicine_db import MedicineDatabase
from medicine_matcher import MedicineMatcher, normalize_med_text
from nlp_extractor import PrescriptionNLPExtractor
from ocr_engine import TrOCREngine
from preprocess import crop_lines, detect_lines, load_gray, run_mode
from verification import verify_extraction

SPLIT_CSV = ROOT / "data" / "splits" / "split.csv"
TR_CSV = ROOT / "data" / "annotations" / "transcriptions.csv"
FIELDS_CSV = ROOT / "data" / "annotations" / "fields.csv"
IMG_DIR = ROOT / "data" / "images"
BASE_NONE_SCORES = ROOT / "results" / "baseline" / "none" / "scores_per_image.csv"
BASE_NONE_PREDS = ROOT / "results" / "baseline" / "none" / "predictions.csv"

OUT_DIR = ROOT / "results" / "final_evaluation"
OCR_V2_DIR = ROOT / "results" / "ocr_eval" / "v2_val"


def clean_ref(text: str) -> List[str]:
    text = str(text or "").replace("[PII]", " ").replace("[?]", " ")
    return [re.sub(r"\s+", " ", l).strip() for l in text.split("\n") if l.strip()]


def norm_str(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()


def cer(ref: str, hyp: str) -> float:
    return Levenshtein.distance(ref, hyp) / max(1, len(ref))


def wer(ref: str, hyp: str) -> float:
    r, h = ref.split(), hyp.split()
    return Levenshtein.distance(r, h) / max(1, len(r))


def line_matched_scores(ref_lines: List[str], pred_lines: List[str]) -> Tuple[int, int, int, int]:
    used = set()
    c_edits = c_total = w_edits = w_total = 0
    for r in ref_lines:
        best, best_d = None, None
        for j, p in enumerate(pred_lines):
            if j in used:
                continue
            d = Levenshtein.distance(r.lower(), p.lower())
            if best_d is None or d < best_d:
                best, best_d = j, d
        if best is None:
            c_edits += len(r)
            w_edits += len(r.split())
        else:
            used.add(best)
            c_edits += best_d
            w_edits += Levenshtein.distance(r.lower().split(), pred_lines[best].lower().split())
        c_total += len(r)
        w_total += len(r.split())
    return c_edits, c_total, w_edits, w_total


def _field_match(gt: str, pred: str) -> bool:
    g = re.sub(r"[\s\-+]", "", str(gt or "").lower())
    p = re.sub(r"[\s\-+]", "", str(pred or "").lower())
    if not g:
        return True
    if not p:
        return False
    return (g in p) or (p in g) or (fuzz.ratio(g, p) >= 65.0)


def eval_nlp_predictions(
    docs: Dict[str, List[Dict]],
    fields_df: pd.DataFrame,
    image_ids: List[str],
    extractor: PrescriptionNLPExtractor,
    fuzzy_med_threshold: float = 68.0,
) -> Dict[str, float]:
    tp = fp = fn = 0
    dose_hit = dose_tot = freq_hit = freq_tot = dur_hit = dur_tot = 0
    comp_scores = []

    for iid in image_ids:
        gt_rows = fields_df[fields_df["image_id"] == iid]
        ext = extractor.extract_from_lines(docs.get(iid, []))
        ver = verify_extraction(ext)
        preds = ver["medicines"]
        comp_scores.append(ver["completeness"]["score"])

        used_p = set()
        for _, gr in gt_rows.iterrows():
            gt_med = normalize_med_text(str(gr["medicine"] or ""))
            gt_dose = str(gr["dosage"] or "").strip() if pd.notna(gr["dosage"]) else ""
            gt_freq = str(gr["frequency"] or "").strip() if pd.notna(gr["frequency"]) else ""
            gt_dur = str(gr["duration"] or "").strip() if pd.notna(gr["duration"]) else ""

            best_j, best_sc = None, 0.0
            for j, pm in enumerate(preds):
                if j in used_p:
                    continue
                pn = normalize_med_text(pm.get("medicine", ""))
                mn = normalize_med_text(pm.get("matched_name", ""))
                sc = max(
                    fuzz.token_set_ratio(gt_med, pn) if pn else 0.0,
                    fuzz.token_set_ratio(gt_med, mn) if mn else 0.0,
                )
                if sc > best_sc:
                    best_sc, best_j = sc, j

            if best_j is not None and best_sc >= fuzzy_med_threshold:
                tp += 1
                used_p.add(best_j)
                pm = preds[best_j]
                if gt_dose:
                    dose_tot += 1
                    if _field_match(gt_dose, pm.get("dosage", "")):
                        dose_hit += 1
                if gt_freq:
                    freq_tot += 1
                    if _field_match(gt_freq, pm.get("frequency", "")):
                        freq_hit += 1
                if gt_dur:
                    dur_tot += 1
                    if _field_match(gt_dur, pm.get("duration", "")):
                        dur_hit += 1
            else:
                fn += 1
        fp += max(0, len(preds) - len(used_p))

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {
        "n_images": len(image_ids),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "medicine_precision": round(prec, 4),
        "medicine_recall": round(rec, 4),
        "medicine_f1": round(f1, 4),
        "dosage_accuracy": round(dose_hit / max(1, dose_tot), 4),
        "frequency_accuracy": round(freq_hit / max(1, freq_tot), 4),
        "duration_accuracy": round(dur_hit / max(1, dur_tot), 4),
        "mean_completeness": round(float(np.mean(comp_scores)) if comp_scores else 0.0, 2),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OCR_V2_DIR.mkdir(parents=True, exist_ok=True)

    sp = pd.read_csv(SPLIT_CSV)
    tr = pd.read_csv(TR_CSV).set_index("image_id")
    fl = pd.read_csv(FIELDS_CSV)

    val_ids = sp[sp["split"] == "val"]["image_id"].tolist()
    test_ids = sp[sp["split"] == "test"]["image_id"].tolist()
    all_ids = sp["image_id"].tolist()

    # 1. Segmentation v1 vs v2 stats on validation
    print("1/5 Evaluating segmentation v1 vs v2 on validation set ...")
    v1_tot = v2_tot = ref_tot = v1_tiny = v2_tiny = 0
    for iid in val_ids:
        g, _ = load_gray(IMG_DIR / f"{iid}.jpg")
        pre = run_mode(g, "none")
        b1 = detect_lines(pre.seg, "v1")
        b2 = detect_lines(pre.seg, "v2")
        nref = len(clean_ref(tr.loc[iid, "text"])) if iid in tr.index else 0
        v1_tot += len(b1)
        v2_tot += len(b2)
        ref_tot += nref
        v1_tiny += sum(1 for (_, _, w, h) in b1 if w < 60 or h < 18)
        v2_tiny += sum(1 for (_, _, w, h) in b2 if w < 60 or h < 18)

    seg_summary = {
        "n_val": len(val_ids),
        "ref_total_lines": ref_tot,
        "v1_total_boxes": v1_tot,
        "v2_total_boxes": v2_tot,
        "v1_ratio": round(v1_tot / max(1, ref_tot), 2),
        "v2_ratio": round(v2_tot / max(1, ref_tot), 2),
        "v1_tiny_boxes": v1_tiny,
        "v2_tiny_boxes": v2_tiny,
        "v2_to_v1_reduction_pct": round(100.0 * (v1_tot - v2_tot) / max(1, v1_tot), 1),
    }
    print("   Seg summary:", seg_summary)

    # 2. Real TrOCR OCR evaluation for v2 on validation set
    print("2/5 Running TrOCR with segmentation v2 on validation set (15 images) ...")
    engine = TrOCREngine(model_choice="pretrained")
    v2_pred_rows = []
    v2_score_rows = []
    v2_docs: Dict[str, List[Dict]] = {}
    for idx, iid in enumerate(val_ids, 1):
        g, _ = load_gray(IMG_DIR / f"{iid}.jpg")
        pre = run_mode(g, "none")
        boxes = detect_lines(pre.seg, "v2")
        crops = [Image.fromarray(c).convert("RGB") for c in crop_lines(pre.rec, boxes)]
        reads = engine.read_lines(crops) if crops else []
        lines_for_doc = []
        for k, ((x, y, w, h), (txt, cm, cmin)) in enumerate(zip(boxes, reads), 1):
            row = {
                "image_id": iid, "split": "val", "line": k, "x": x, "y": y, "w": w, "h": h,
                "text": txt, "conf_mean": round(cm, 4), "conf_min": round(cmin, 4),
            }
            v2_pred_rows.append(row)
            lines_for_doc.append(row)
        v2_docs[iid] = lines_for_doc
        ref_lines = clean_ref(tr.loc[iid, "text"])
        pred_lines = [t for t, _, _ in reads if t]
        ref_s, hyp_s = norm_str(" ".join(ref_lines)), norm_str(" ".join(pred_lines))
        ce, ct, we, wt = line_matched_scores(ref_lines, pred_lines)
        v2_score_rows.append({
            "image_id": iid, "split": "val",
            "ref_chars": len(ref_s), "ref_words": len(ref_s.split()),
            "n_ref_lines": len(ref_lines), "n_pred_lines": len(pred_lines),
            "cer": round(cer(ref_s, hyp_s), 4), "wer": round(wer(ref_s, hyp_s), 4),
            "lm_edits": ce, "lm_chars": ct, "lm_w_edits": we, "lm_words": wt,
            "line_matched_cer": round(ce / max(1, ct), 4),
            "line_matched_wer": round(we / max(1, wt), 4),
            "mean_conf": round(float(np.mean([c for _, c, _ in reads])) if reads else 0.0, 4),
        })
        print(f"   [{idx}/{len(val_ids)}] {iid}: {len(boxes)} lines | CER={v2_score_rows[-1]['cer']:.3f} | LM-CER={v2_score_rows[-1]['line_matched_cer']:.3f}")

    pd.DataFrame(v2_pred_rows).to_csv(OCR_V2_DIR / "predictions.csv", index=False)
    v2_sc_df = pd.DataFrame(v2_score_rows)
    v2_sc_df.to_csv(OCR_V2_DIR / "scores_per_image.csv", index=False)

    v1_sc_df = pd.read_csv(BASE_NONE_SCORES)
    v1_val = v1_sc_df[v1_sc_df["split"] == "val"]
    ocr_cmp = {
        "n_val": len(val_ids),
        "v1_strict_cer": round(float((v1_val["cer"] * v1_val["ref_chars"]).sum() / v1_val["ref_chars"].sum()), 4),
        "v2_strict_cer": round(float((v2_sc_df["cer"] * v2_sc_df["ref_chars"]).sum() / v2_sc_df["ref_chars"].sum()), 4),
        "v1_strict_wer": round(float((v1_val["wer"] * v1_val["ref_words"]).sum() / v1_val["ref_words"].sum()), 4),
        "v2_strict_wer": round(float((v2_sc_df["wer"] * v2_sc_df["ref_words"]).sum() / v2_sc_df["ref_words"].sum()), 4),
        "v1_lm_cer": round(float(v1_val["lm_edits"].sum() / max(1, v1_val["lm_chars"].sum())), 4),
        "v2_lm_cer": round(float(v2_sc_df["lm_edits"].sum() / max(1, v2_sc_df["lm_chars"].sum())), 4),
        "v2_lm_wer": round(float(v2_sc_df["lm_w_edits"].sum() / max(1, v2_sc_df["lm_words"].sum())), 4),
        "v1_mean_conf": round(float(v1_val["mean_conf"].mean()), 4),
        "v2_mean_conf": round(float(v2_sc_df["mean_conf"].mean()), 4),
        "v2_char_accuracy_lm": round(float(1.0 - v2_sc_df["lm_edits"].sum() / max(1, v2_sc_df["lm_chars"].sum())), 4),
    }
    print("   OCR v1 vs v2 (val):", ocr_cmp)

    # 3. NLP extraction metrics
    print("3/5 Evaluating NLP extraction (clean transcriptions + OCR v2) ...")
    db = MedicineDatabase()
    matcher = MedicineMatcher(db)
    extractor = PrescriptionNLPExtractor(matcher)

    clean_docs = {
        iid: [{"line": k, "text": l, "conf_mean": 1.0, "conf_min": 1.0}
              for k, l in enumerate(clean_ref(tr.loc[iid, "text"]), 1)]
        for iid in all_ids if iid in tr.index
    }
    nlp_clean_all = eval_nlp_predictions(clean_docs, fl, all_ids, extractor)
    nlp_clean_val_test = eval_nlp_predictions(clean_docs, fl, val_ids + test_ids, extractor)
    nlp_ocr_v2_val = eval_nlp_predictions(v2_docs, fl, val_ids, extractor)

    # Also evaluate OCR v1 on val+test for reference
    v1_preds_df = pd.read_csv(BASE_NONE_PREDS)
    v1_docs = {}
    for iid, grp in v1_preds_df.groupby("image_id"):
        v1_docs[iid] = grp.to_dict("records")
    nlp_ocr_v1_vt = eval_nlp_predictions(v1_docs, fl, val_ids + test_ids, extractor)

    print("   NLP clean (all 95):", nlp_clean_all)
    print("   NLP clean (val+test 29):", nlp_clean_val_test)
    print("   NLP OCR v2 (val 15):", nlp_ocr_v2_val)

    # 4. Medicine DB verification coverage by split
    print("4/5 Evaluating Medicine DB match coverage by split ...")
    fl_sp = fl.merge(sp[["image_id", "split"]], on="image_id", how="left")
    db_by_split = {}
    total_ver = total_rev = total_unv = 0
    for sname in ["train", "val", "test"]:
        sub = fl_sp[fl_sp["split"] == sname]
        st_counts = {"VERIFIED": 0, "NEEDS_REVIEW": 0, "UNVERIFIED": 0}
        for mname in sub["medicine"].dropna():
            r = matcher.match(str(mname))
            st_counts[r["status"]] += 1
        n = max(1, sum(st_counts.values()))
        db_by_split[sname] = {
            "total": sum(st_counts.values()),
            **st_counts,
            "verified_pct": round(100.0 * st_counts["VERIFIED"] / n, 1),
            "verified_or_review_pct": round(100.0 * (st_counts["VERIFIED"] + st_counts["NEEDS_REVIEW"]) / n, 1),
        }
        total_ver += st_counts["VERIFIED"]
        total_rev += st_counts["NEEDS_REVIEW"]
        total_unv += st_counts["UNVERIFIED"]
    tot_n = max(1, total_ver + total_rev + total_unv)
    db_ver_summary = {
        "db_medicine_count": db.count_medicines(),
        "total_records": total_ver + total_rev + total_unv,
        "verified": total_ver,
        "needs_review": total_rev,
        "unverified": total_unv,
        "verified_pct": round(100.0 * total_ver / tot_n, 1),
        "verified_or_review_pct": round(100.0 * (total_ver + total_rev) / tot_n, 1),
        "by_split": db_by_split,
    }
    print("   DB coverage:", db_ver_summary["verified_pct"], "% verified |", db_ver_summary["verified_or_review_pct"], "% verified/review")

    # 5. Confidence-based error detection stats (from OCR v2 + baseline v1)
    print("5/5 Computing confidence calibration & completeness stats ...")
    v2_p_df = pd.DataFrame(v2_pred_rows)
    flagged_low = int((v2_p_df["conf_mean"] < 0.65).sum())
    corr = float(np.corrcoef(v2_sc_df["mean_conf"], v2_sc_df["line_matched_cer"])[0, 1]) if len(v2_sc_df) > 2 else 0.0
    conf_summary = {
        "total_lines": int(len(v2_p_df)),
        "flagged_low_conf_lines": flagged_low,
        "flagged_pct": round(100.0 * flagged_low / max(1, len(v2_p_df)), 1),
        "conf_cer_correlation": round(corr, 4) if not np.isnan(corr) else 0.0,
    }
    comp_summary = {
        "mean_score_clean": nlp_clean_all["mean_completeness"],
        "mean_score_ocr_v2_val": nlp_ocr_v2_val["mean_completeness"],
    }

    summary = {
        "segmentation": seg_summary,
        "ocr_v2_vs_v1": ocr_cmp,
        "nlp_clean": nlp_clean_all,
        "nlp_clean_val_test": nlp_clean_val_test,
        "nlp_ocr_v2": nlp_ocr_v2_val,
        "nlp_ocr_v1_val_test": nlp_ocr_v1_vt,
        "db_verification": db_ver_summary,
        "confidence_flagging": conf_summary,
        "completeness": comp_summary,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Final System Evaluation Report",
        "",
        "## 1. Text-Line Segmentation Comparison (Validation, n=15)",
        "| Metric | v1 Baseline | v2 Improved | Target |",
        "|---|---:|---:|---:|",
        f"| Total Detected Boxes | {seg_summary['v1_total_boxes']} | **{seg_summary['v2_total_boxes']}** | {seg_summary['ref_total_lines']} ref lines |",
        f"| Boxes / Ref Line Ratio | {seg_summary['v1_ratio']}× | **{seg_summary['v2_ratio']}×** | 1.00× |",
        f"| Tiny Noise Boxes (<60px or <18px) | {seg_summary['v1_tiny_boxes']} | **{seg_summary['v2_tiny_boxes']}** | 0 |",
        f"| Over-segmentation Reduction | — | **{seg_summary['v2_to_v1_reduction_pct']}%** | Higher better |",
        "",
        "## 2. TrOCR Recognition Metrics: v1 vs v2 Segmentation (Validation, n=15)",
        "| Metric | v1 Baseline | v2 Improved |",
        "|---|---:|---:|",
        f"| Strict CER (Whole Page) | {ocr_cmp['v1_strict_cer']} | **{ocr_cmp['v2_strict_cer']}** |",
        f"| Strict WER (Whole Page) | {ocr_cmp['v1_strict_wer']} | **{ocr_cmp['v2_strict_wer']}** |",
        f"| Line-Matched CER | {ocr_cmp['v1_lm_cer']} | **{ocr_cmp['v2_lm_cer']}** |",
        f"| Line-Matched WER | — | **{ocr_cmp['v2_lm_wer']}** |",
        f"| Mean OCR Confidence | {ocr_cmp['v1_mean_conf']} | **{ocr_cmp['v2_mean_conf']}** |",
        "",
        "## 3. NLP Information Extraction Performance",
        "| Source | Med P | Med R | Med F1 | Dosage Acc | Freq Acc | Duration Acc |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Clean Transcriptions (all 95) | {nlp_clean_all['medicine_precision']} | {nlp_clean_all['medicine_recall']} | **{nlp_clean_all['medicine_f1']}** | {nlp_clean_all['dosage_accuracy']} | {nlp_clean_all['frequency_accuracy']} | {nlp_clean_all['duration_accuracy']} |",
        f"| Clean Transcriptions (val+test 29) | {nlp_clean_val_test['medicine_precision']} | {nlp_clean_val_test['medicine_recall']} | **{nlp_clean_val_test['medicine_f1']}** | {nlp_clean_val_test['dosage_accuracy']} | {nlp_clean_val_test['frequency_accuracy']} | {nlp_clean_val_test['duration_accuracy']} |",
        f"| End-to-End OCR v2 (val 15) | {nlp_ocr_v2_val['medicine_precision']} | {nlp_ocr_v2_val['medicine_recall']} | **{nlp_ocr_v2_val['medicine_f1']}** | {nlp_ocr_v2_val['dosage_accuracy']} | {nlp_ocr_v2_val['frequency_accuracy']} | {nlp_ocr_v2_val['duration_accuracy']} |",
        f"| End-to-End OCR v1 (val+test 29) | {nlp_ocr_v1_vt['medicine_precision']} | {nlp_ocr_v1_vt['medicine_recall']} | **{nlp_ocr_v1_vt['medicine_f1']}** | {nlp_ocr_v1_vt['dosage_accuracy']} | {nlp_ocr_v1_vt['frequency_accuracy']} | {nlp_ocr_v1_vt['duration_accuracy']} |",
        "",
        "## 4. Custom Medicine Database Coverage",
        f"Database entries: **{db_ver_summary['db_medicine_count']}** medicines.",
        "| Split | Total | Verified | Needs Review | Unverified | Verified % | Verified+Review % |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for sname in ["train", "val", "test"]:
        d = db_by_split[sname]
        md.append(f"| {sname} | {d['total']} | {d['VERIFIED']} | {d['NEEDS_REVIEW']} | {d['UNVERIFIED']} | {d['verified_pct']}% | {d['verified_or_review_pct']}% |")
    md += [
        "",
        "## 5. Confidence-Based Error Detection & Completeness",
        f"- Pearson correlation (mean OCR confidence vs line-matched CER): **{conf_summary['conf_cer_correlation']}**",
        f"- Lines flagged for low confidence (< 0.65): **{conf_summary['flagged_low_conf_lines']} / {conf_summary['total_lines']} ({conf_summary['flagged_pct']}%)**",
        f"- Mean completeness score (clean transcriptions): **{comp_summary['mean_score_clean']}%**",
        f"- Mean completeness score (OCR v2 val): **{comp_summary['mean_score_ocr_v2_val']}%**",
    ]
    (OUT_DIR / "report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nSaved evaluation report to {OUT_DIR / 'report.md'}")


if __name__ == "__main__":
    main()
