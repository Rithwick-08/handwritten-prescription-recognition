"""Confidence-Based Error Detection & Prescription Completeness Checking (Modules 6 & 7).

Evaluates each extracted medicine item and the entire prescription to flag
uncertain OCR predictions, fuzzy/unverified drug names, missing fields, and
overall completeness scores.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional


OCR_CONF_HIGH = 0.72
OCR_CONF_MED = 0.50
MATCH_VERIFIED = 85.0
MATCH_REVIEW = 62.0

GIBBERISH_RE = re.compile(r"(.)\1{3,}|[^A-Za-z0-9\s\-\.\+\(\)/%,:'\"]{2,}")


def _check_item_flags(item: Dict[str, Any]) -> Dict[str, Any]:
    """Compute overall confidence, risk level (LOW / MEDIUM / HIGH), and human-readable flags."""
    flags: List[str] = []
    ocr_conf = float(item.get("ocr_confidence", 0.0))
    match_score = float(item.get("match_score", 0.0))
    match_status = item.get("match_status", "UNVERIFIED")
    med_name = (item.get("medicine") or item.get("medicine_name") or "").strip()
    dosage = (item.get("dosage") or "").strip()
    freq = (item.get("frequency") or "").strip()
    dur = (item.get("duration") or "").strip()
    src = (item.get("source_line") or "").strip()
    manually_corrected = bool(item.get("manually_corrected", False))

    # 1. OCR confidence checks
    if not manually_corrected:
        if ocr_conf < OCR_CONF_MED:
            flags.append(f"Very low OCR confidence ({ocr_conf:.2f}) — please verify against image")
        elif ocr_conf < OCR_CONF_HIGH:
            flags.append(f"Moderate OCR confidence ({ocr_conf:.2f}) — double-check spelling")

    # 2. Medicine database match checks
    if match_status == "UNVERIFIED":
        flags.append(f"Medicine '{med_name}' not found in database (best score {match_score:.0f}%)")
    elif match_status == "NEEDS_REVIEW":
        cand_name = item.get("matched_name") or (
            item["candidates"][0]["brand_name"] if item.get("candidates") else ""
        )
        if cand_name:
            flags.append(f"Fuzzy match to '{cand_name}' ({match_score:.0f}%) — confirm medicine name")
        else:
            flags.append(f"Uncertain medicine match ({match_score:.0f}%) — confirm medicine name")

    # 3. Dosage form consistency check
    if item.get("form_mismatch"):
        flags.append(f"Dosage form mismatch between prescription text and DB entry ({item.get('matched_form', '')})")

    # 4. Gibberish / hallucination token check
    if not manually_corrected and src and GIBBERISH_RE.search(src):
        flags.append("Unusual repeated characters or OCR artifacts detected in source line")

    # 5. Field completeness checks
    if not dosage:
        flags.append("Dosage / strength missing")
    if not freq:
        flags.append("Frequency / schedule missing")
    if not dur:
        flags.append("Duration missing (may be PRN/ongoing)")

    # Composite overall confidence (0.0 to 1.0)
    db_norm = min(1.0, max(0.0, match_score / 100.0))
    field_score = (
        (0.35 if med_name else 0.0)
        + (0.25 if dosage else 0.0)
        + (0.25 if freq else 0.0)
        + (0.15 if dur else 0.0)
    )
    if manually_corrected:
        overall = min(1.0, 0.55 + 0.30 * db_norm + 0.15 * field_score)
    else:
        overall = min(1.0, 0.42 * ocr_conf + 0.40 * db_norm + 0.18 * field_score)

    # Risk level assignment
    if match_status == "UNVERIFIED" or (not manually_corrected and ocr_conf < OCR_CONF_MED) or overall < 0.52:
        risk_level = "HIGH"
    elif match_status == "NEEDS_REVIEW" or (not manually_corrected and ocr_conf < OCR_CONF_HIGH) or not dosage or not freq or overall < 0.78:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    enriched = dict(item)
    enriched["overall_confidence"] = round(overall, 4)
    enriched["risk_level"] = risk_level
    enriched["flags"] = flags
    return enriched


def evaluate_completeness(
    medicines: List[Dict[str, Any]],
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute document-level + medicine-level prescription completeness score."""
    metadata = metadata or {}
    checks: List[Dict[str, Any]] = []
    warnings: List[str] = []

    has_meds = len(medicines) > 0
    has_date = bool(metadata.get("has_date"))
    has_rx = bool(metadata.get("has_rx_symbol"))
    has_patient = bool(metadata.get("has_patient"))
    has_doctor = bool(metadata.get("has_doctor"))

    # Document checks (40 points)
    doc_points = 0.0
    for key, label, ok, weight in [
        ("medicines_detected", "At least one medicine detected", has_meds, 15.0),
        ("date", "Prescription date detected", has_date, 10.0),
        ("rx_symbol", "Rx / prescription marker present", has_rx, 5.0),
        ("patient", "Patient name / identifier hint", has_patient, 5.0),
        ("doctor", "Doctor / prescriber hint", has_doctor, 5.0),
    ]:
        checks.append({"key": key, "label": label, "passed": ok, "category": "document"})
        if ok:
            doc_points += weight
        else:
            warnings.append(f"Missing document element: {label}")

    # Medicine field completeness (60 points)
    if has_meds:
        n = len(medicines)
        n_verified = sum(1 for m in medicines if m.get("match_status") == "VERIFIED")
        n_dosage = sum(1 for m in medicines if (m.get("dosage") or "").strip())
        n_freq = sum(1 for m in medicines if (m.get("frequency") or "").strip())
        n_dur = sum(1 for m in medicines if (m.get("duration") or "").strip())
        med_points = (
            20.0 * (n_verified / n)
            + 16.0 * (n_dosage / n)
            + 16.0 * (n_freq / n)
            + 8.0 * (n_dur / n)
        )
        checks.extend([
            {"key": "verified_meds", "label": f"Verified medicine names ({n_verified}/{n})", "passed": n_verified == n, "category": "medicines"},
            {"key": "dosage_present", "label": f"Dosage specified ({n_dosage}/{n})", "passed": n_dosage == n, "category": "medicines"},
            {"key": "freq_present", "label": f"Frequency specified ({n_freq}/{n})", "passed": n_freq == n, "category": "medicines"},
            {"key": "dur_present", "label": f"Duration specified ({n_dur}/{n})", "passed": n_dur == n, "category": "medicines"},
        ])
        if n_verified < n:
            warnings.append(f"{n - n_verified} medicine(s) need name verification against the database.")
        if n_dosage < n:
            warnings.append(f"{n - n_dosage} medicine(s) are missing dosage/strength.")
        if n_freq < n:
            warnings.append(f"{n - n_freq} medicine(s) are missing frequency/schedule.")
        if n_dur < n:
            warnings.append(f"{n - n_dur} medicine(s) have no explicit duration (verify if ongoing or PRN).")
    else:
        med_points = 0.0
        warnings.append("No medicines were automatically extracted. Please inspect OCR lines or add manually.")

    score = round(min(100.0, max(0.0, doc_points + med_points)), 1)
    if score >= 80.0 and has_meds:
        status = "COMPLETE"
    elif score >= 45.0 and has_meds:
        status = "PARTIALLY COMPLETE"
    else:
        status = "INCOMPLETE"

    return {
        "score": score,
        "status": status,
        "checks": checks,
        "warnings": warnings,
        "summary": {
            "total_medicines": len(medicines),
            "verified": sum(1 for m in medicines if m.get("match_status") == "VERIFIED"),
            "needs_review": sum(1 for m in medicines if m.get("match_status") == "NEEDS_REVIEW"),
            "unverified": sum(1 for m in medicines if m.get("match_status") == "UNVERIFIED"),
            "high_risk": sum(1 for m in medicines if m.get("risk_level") == "HIGH"),
            "medium_risk": sum(1 for m in medicines if m.get("risk_level") == "MEDIUM"),
            "low_risk": sum(1 for m in medicines if m.get("risk_level") == "LOW"),
        },
        "metadata": metadata,
    }


def verify_extraction(extraction: Dict[str, Any]) -> Dict[str, Any]:
    """Attach confidence scores, risk levels, flags, and completeness checks to an extraction dict."""
    verified_meds = [_check_item_flags(m) for m in extraction.get("medicines", [])]
    completeness = evaluate_completeness(verified_meds, extraction.get("metadata", {}))
    return {
        "metadata": extraction.get("metadata", {}),
        "medicines": verified_meds,
        "completeness": completeness,
    }
