"""NLP Medicine Information Extraction Module (Module 3).

Extracts structured prescription records (medicine name, dosage, frequency,
decoded frequency meaning, duration, source line, bounding box, OCR confidence)
from either clean transcriptions or noisy OCR line outputs.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

try:
    from .medicine_matcher import MedicineMatcher, normalize_med_text
except ImportError:
    from medicine_matcher import MedicineMatcher, normalize_med_text

# ------------------------------------------------------------------ Bengali / Hindi digit map
INDIC_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯०१२३४५६७८९", "01234567890123456789")

# ------------------------------------------------------------------ dosage patterns
DOSAGE_PATTERN = re.compile(
    r"(?<!\w)("
    r"\d+(?:\.\d+)?\s*(?:mg|gm|g|mcg|ug|µg|ml|mL|L|l|cc|iu|IU|units?|vials?|tabs?|tablets?|caps?|capsules?|drops?|drp|tsp|tbsp|grains?|gr\.?|%)"
    r"(?:\s*/\s*\d+(?:\.\d+)?\s*(?:ml|mL|l|g|mg|day))?"
    r"|gr\.?\s*(?:[ivxlcdm]+|\d+)"
    r"|one\s+gram|half\s+gram"
    r")(?!\w)",
    re.IGNORECASE,
)

# ------------------------------------------------------------------ frequency patterns & meanings
FREQ_RULES: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\b([012])\s*[-+–—]+\s*([012])\s*[-+–—]+\s*([012])\b"), "Morning-Afternoon-Night schedule"),
    (re.compile(r"\b([012])\s*[-+–—]+\s*([012])\b(?=\s*(?:x|for|$|\())"), "Twice daily (Morning-Night)"),
    (re.compile(r"\b(\d+)\s*[-–]+\s*(\d+)\s*hr\s*[-–]+\s*(\d+)\b", re.IGNORECASE), "Every {m2} hours"),
    (re.compile(r"\b(once\s+(?:a\s+)?(?:day|daily|weekly|a\s+week))\b", re.IGNORECASE), "Once daily / weekly as written"),
    (re.compile(r"\b(twice\s+(?:a\s+)?(?:day|daily)|two\s+times\s+(?:a\s+)?day|2\s*times\s+(?:a\s+)?day)\b", re.IGNORECASE), "Twice daily"),
    (re.compile(r"\b(thrice\s+(?:a\s+)?(?:day|daily)|three\s+times\s+(?:a\s+)?day|3\s*times\s+(?:a\s+)?day)\b", re.IGNORECASE), "Three times daily"),
    (re.compile(r"\b(four\s+times\s+(?:a\s+)?day|4\s*times\s+(?:a\s+)?day|4\s*x\b)\b", re.IGNORECASE), "Four times daily"),
    (re.compile(r"\b(\d+\s*(?:x|×)\s*\d+)\b(?!\s*(?:days?|d|weeks?|wks?|wk|months?|mos?|mths?)\b)", re.IGNORECASE), "Daily dose frequency"),
    (re.compile(r"\b(every\s+\d+\s*(?:hours?|hrs?|h))\b", re.IGNORECASE), "Repeated hourly schedule"),
    (re.compile(r"\b(\d+\s*(?:hrly|hourly))\b", re.IGNORECASE), "Hourly schedule"),
    (re.compile(r"\b(q\.?\s*([2468]|12)\s*h(?:rs?|ours?)?)\b", re.IGNORECASE), "Every {m2} hours"),
    (re.compile(r"\b(q\.?i\.?d\.?)\b", re.IGNORECASE), "Four times daily (QID)"),
    (re.compile(r"\b(t\.?i\.?d\.?|t\.?d\.?s\.?)\b", re.IGNORECASE), "Three times daily (TDS/TID)"),
    (re.compile(r"\b(b\.?i\.?d\.?|b\.?d\.?)\b", re.IGNORECASE), "Twice daily (BD/BID)"),
    (re.compile(r"\b(o\.?d\.?|q\.?\s*day|q\.?d\.?)\b", re.IGNORECASE), "Once daily (OD)"),
    (re.compile(r"\b(q\.?a\.?m\.?)\b", re.IGNORECASE), "Every morning (QAM)"),
    (re.compile(r"\b(q\.?h\.?s\.?|h\.?s\.?|at\s+bedtime)\b", re.IGNORECASE), "At bedtime (HS)"),
    (re.compile(r"\b(s\.?o\.?s\.?|p\.?r\.?n\.?|when\s+necessary|as\s+needed)\b", re.IGNORECASE), "As needed (SOS / PRN)"),
    (re.compile(r"\b(iv\s+stat|stat)\b", re.IGNORECASE), "Immediately / single urgent dose (STAT)"),
    (re.compile(r"\b(s/?c|sq)\b", re.IGNORECASE), "Subcutaneous (SC/SQ)"),
    (re.compile(r"\b(i\.?v\.?)\b", re.IGNORECASE), "Intravenous (IV)"),
    (re.compile(r"\b(i\.?m\.?)\b", re.IGNORECASE), "Intramuscular (IM)"),
    (re.compile(r"\b(p\.?o\.?)\b", re.IGNORECASE), "By mouth (PO)"),
    (re.compile(r"\b(1\s+dd\s+1\s+tablet)\b", re.IGNORECASE), "Once daily, 1 tablet"),
    (re.compile(r"\b(a\.?c\.?|before\s+meals?|before\s+food)\b", re.IGNORECASE), "Before meals"),
    (re.compile(r"\b(p\.?c\.?|after\s+meals?|after\s+food)\b", re.IGNORECASE), "After meals"),
    (re.compile(r"\b(twice|thrice)\b", re.IGNORECASE), "Twice / thrice daily"),
    (re.compile(r"\b(\d+\s*vials?\s*/\s*day)\b", re.IGNORECASE), "Vials per day"),
]

# ------------------------------------------------------------------ duration patterns
DURATION_PATTERN = re.compile(
    r"(?:"
    r"(?:x|for|×)\s*(\d+\s*(?:days?|d|weeks?|wks?|wk|months?|mos?|mths?))"
    r"|(\b\d+\s*(?:days?|weeks?|wks?|months?|mths?)\b)"
    r"|(\bD\d+\s*[-–]\s*D\d+\b)"
    r"|(until\s+all\s+medication\s+is\s+taken|finish\s+(?:the\s+)?course)"
    r")",
    re.IGNORECASE,
)

# ------------------------------------------------------------------ form prefix cue
FORM_START_RE = re.compile(
    r"^\s*(?:[-*•#>]+\s*)?(?:\d+[\.\)]\s*)?"
    r"(tab(?:let)?s?|cap(?:sule)?s?|syp|syrup|syr|inj(?:ection)?|neb(?:ul(?:izer)?)?|"
    r"drp|drops?|ung|oint(?:ment)?|cream|gel|t\.|c\.|t\b(?=\s+[a-z])|c\b(?=\s+[a-z])|"
    r"pulv\.?|ext\.?|tr\.?|liq\.?|spt\.?|elix\.?|adv\s*:)",
    re.IGNORECASE,
)

NON_MED_NOISE_RE = re.compile(
    r"\b(?:hospital|clinic|medical\s+center|medical\s+centre|copyright|all\s+rights\s+reserved|"
    r"patient\s*name|doctor\s*name|date\s*:|address|email|phone|signature|dispense\s+as\s+written|"
    r"follow\s*up|next\s+visit|department\s+of|government\s+of|united\s+states|wikipedia|"
    r"house\s+of\s+representatives|senate|dentistry|teeth\s+whitening|smile\s+designing|"
    r"to\s+whom\s+it\s+may\s+concern|guideline|social\s+distancing|hand\s+hygiene|wearing\s+mask|"
    r"temp\s+chart|cbc|mri|pet\s+ct|xray|echo|biopsy|ultrasound|usg|fnac|fbs|plbs|"
    r"bp\b|pulse|height|weight|age\s*:|lic\.?\s*#|ptr\s*:|dea\b)\b",
    re.IGNORECASE,
)

RX_MARKER_RE = re.compile(r"(?:^|\s)(?:rx|px|℞)\b[:\.\s]*", re.IGNORECASE)
DATE_RE = re.compile(
    r"\b(?:\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4}|\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+\d{2,4}|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{2,4})\b",
    re.IGNORECASE,
)
PATIENT_RE = re.compile(r"\b(?:mr\.?|mrs\.?|ms\.?|miss\.?|baby|patient(?:\s*name)?\s*:?)\s+[A-Za-z][A-Za-z\.\s]{1,30}", re.IGNORECASE)
DOCTOR_RE = re.compile(r"\b(?:dr\.?|m\.?d\.?|mbbs|ms\.?\s+facs|doctor(?:\s*name)?\s*:?)\s+[A-Za-z][A-Za-z\.\s]{1,30}", re.IGNORECASE)


def normalize_ocr_line(text: str) -> str:
    """Clean minor OCR noise without mangling real medical terms."""
    s = (text or "").translate(INDIC_DIGITS)
    s = s.replace("\u00a0", " ").replace("“", '"').replace("”", '"').replace("’", "'")
    # Fix common dosage OCR confusions: "50ong" -> "500mg", "650mq" -> "650mg", "40rng" -> "40mg"
    s = re.sub(r"(\d+)\s*[oO]{1,2}\s*(?:ng|mg|mq|rng)\b", lambda m: f"{m.group(1)}00mg" if m.group(0).lower().count('o') >= 2 else f"{m.group(1)}0mg", s)
    s = re.sub(r"(\d+)\s*(?:mq|rng|rnj)\b", r"\1mg", s, flags=re.IGNORECASE)
    s = re.sub(r"\b1\s*-\s*[oO]\s*-\s*1\b", "1-0-1", s)
    s = re.sub(r"\b[oO]\s*-\s*[oO]\s*-\s*1\b", "0-0-1", s)
    s = re.sub(r"\b[oO]\s*-\s*1\s*-\s*[oO]\b", "0-1-0", s)
    s = re.sub(r"\b1\s*-\s*[oO]\s*-\s*[oO]\b", "1-0-0", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_dosage(text: str) -> str:
    m = DOSAGE_PATTERN.search(text)
    if not m:
        return ""
    val = m.group(1).strip()
    val = re.sub(r"\s+", " ", val)
    return val


def extract_frequency(text: str) -> Tuple[str, str]:
    found_parts: List[str] = []
    meanings: List[str] = []
    for pat, label in FREQ_RULES:
        m = pat.search(text)
        if not m:
            continue
        raw = m.group(0).strip()
        meaning = label
        if "{m2}" in label and m.lastindex and m.lastindex >= 2:
            meaning = label.format(m2=m.group(2))
        if re.fullmatch(r"[012]\s*[-+–—]+\s*[012]\s*[-+–—]+\s*[012]", raw):
            nums = re.findall(r"[012]", raw)
            raw = f"{nums[0]}-{nums[1]}-{nums[2]}"
            meaning = f"Morning: {nums[0]}, Afternoon: {nums[1]}, Night: {nums[2]}"
        elif re.fullmatch(r"[012]\s*[-+–—]+\s*[012]", raw):
            nums = re.findall(r"[012]", raw)
            raw = f"{nums[0]}-{nums[1]}"
            meaning = f"Morning: {nums[0]}, Night: {nums[1]}"
        # Avoid duplicates or substring overlap (e.g. skip "1-0" if "1-0-1" already found)
        if any(raw.lower() in existing.lower() for existing in found_parts):
            continue
        found_parts.append(raw)
        if meaning not in meanings:
            meanings.append(meaning)
        if len(found_parts) >= 2:
            break
    return " ".join(found_parts), "; ".join(meanings)


def extract_duration(text: str) -> str:
    m = DURATION_PATTERN.search(text)
    if not m:
        return ""
    val = next((g for g in m.groups() if g), "")
    val = re.sub(r"\s+", " ", val).strip()
    # Normalize "5days" -> "5 days", "1week" -> "1 week"
    val = re.sub(r"(\d+)(days?|weeks?|wks?|months?|mths?)", r"\1 \2", val, flags=re.IGNORECASE)
    return val


def _extract_medicine_candidate(line: str, dosage: str, freq: str, dur: str) -> str:
    """Isolate the likely medicine name phrase from a prescription line."""
    s = line
    # Remove trailing count annotations like "#90" or "-(6)" or "x 5 days"
    s = re.sub(r"#\s*\d+.*$", "", s)
    s = re.sub(r"\(\s*\d+\s*\)\s*$", "", s)
    # Remove leading bullet/index
    s = re.sub(r"^\s*(?:[-*•>+]+\s*)?(?:\d+[\.\)]\s*)?", "", s)
    s = re.sub(r"^\s*(?:rx|px)\b[:\.\s]*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^\s*adv\s*:\s*", "", s, flags=re.IGNORECASE)

    # Cut at first occurrence of dosage/frequency/duration/arrow marker
    cut_positions = []
    for token in (dosage, dur):
        if token:
            pos = s.lower().find(token.lower())
            if pos >= 3:
                cut_positions.append(pos)
    if freq:
        first_freq = freq.split()[0]
        if re.fullmatch(r"[012]-[012]-[012]", first_freq):
            a, b, c = first_freq.split("-")
            pos = re.search(rf"\b{a}\s*[-+–—]+\s*{b}\s*[-+–—]+\s*{c}\b", s)
            if pos and pos.start() >= 3:
                cut_positions.append(pos.start())
        elif len(first_freq) >= 2:
            pos = re.search(rf"\b{re.escape(first_freq)}\b", s, flags=re.IGNORECASE)
            if pos and pos.start() >= 3:
                cut_positions.append(pos.start())
    arrow = re.search(r"(?:->|-->|—>|x\s*\d|\bsig\.?\s*:|\bfor\s+\d)", s, flags=re.IGNORECASE)
    if arrow and arrow.start() >= 3:
        cut_positions.append(arrow.start())

    if cut_positions:
        s = s[: min(cut_positions)]

    s = re.sub(r"[\"'`]+", "", s)
    s = re.sub(r"\s*[-:,;]+\s*$", "", s)
    s = re.sub(r"\s+", " ", s).strip(" .,-:;")
    return s


def extract_document_metadata(lines: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Detect high-level prescription header metadata (date, patient, doctor, Rx symbol)."""
    full_text = "\n".join((l.get("text") or "") for l in lines)
    date_match = DATE_RE.search(full_text)
    rx_present = bool(RX_MARKER_RE.search(full_text))
    patient_match = PATIENT_RE.search(full_text)
    doctor_match = DOCTOR_RE.search(full_text)
    return {
        "has_date": bool(date_match),
        "date_text": date_match.group(0).strip() if date_match else "",
        "has_rx_symbol": rx_present,
        "has_patient": bool(patient_match),
        "patient_hint": patient_match.group(0).strip()[:60] if patient_match else "",
        "has_doctor": bool(doctor_match),
        "doctor_hint": doctor_match.group(0).strip()[:60] if doctor_match else "",
    }


def _is_likely_med_line(
    raw_line: str,
    candidate_name: str,
    has_form_prefix: bool,
    has_dosage: bool,
    has_freq: bool,
    has_dur: bool,
    db_match: Optional[Dict[str, Any]],
    in_rx_section: bool,
) -> bool:
    if len(raw_line.strip()) < 3:
        return False
    if NON_MED_NOISE_RE.search(raw_line) and not (db_match and db_match["score"] >= 82):
        return False
    # Reject lines that are pure numbers / punctuation
    alpha_chars = sum(ch.isalpha() for ch in candidate_name)
    if alpha_chars < 3:
        return False

    score = db_match["score"] if db_match else 0.0
    if score >= 82.0:
        return True
    if has_form_prefix and (score >= 55.0 or has_dosage or has_freq or has_dur or len(normalize_med_text(candidate_name)) >= 4):
        return True
    if score >= 68.0 and (has_dosage or has_freq or has_dur or in_rx_section):
        return True
    if has_dosage and (has_freq or has_dur) and len(candidate_name.split()) <= 6:
        return True
    if in_rx_section and (has_dosage or has_freq) and score >= 58.0:
        return True
    return False


class PrescriptionNLPExtractor:
    def __init__(self, matcher: Optional[MedicineMatcher] = None):
        self.matcher = matcher or MedicineMatcher()

    def extract_from_lines(self, ocr_lines: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Extract structured medicine entries + document metadata from OCR lines.

        Each element of `ocr_lines` should be a dict with keys:
          - text (str)
          - line (int, optional)
          - conf_mean (float, optional)
          - conf_min (float, optional)
          - bbox / x,y,w,h (optional)
        """
        meta = extract_document_metadata(ocr_lines)
        medicines: List[Dict[str, Any]] = []
        in_rx = False
        pending_idx: Optional[int] = None
        seen_keys = set()

        for idx, entry in enumerate(ocr_lines, 1):
            raw_text = str(entry.get("text") or "").strip()
            if not raw_text:
                continue
            line_num = int(entry.get("line", idx))
            conf_mean = float(entry.get("conf_mean", 1.0))
            conf_min = float(entry.get("conf_min", conf_mean))
            text = normalize_ocr_line(raw_text)

            if RX_MARKER_RE.search(text):
                in_rx = True

            # Skip obvious noise lines (like boilerplate printed hospital headers)
            has_form = bool(FORM_START_RE.search(text))
            dosage = extract_dosage(text)
            freq, freq_meaning = extract_frequency(text)
            dur = extract_duration(text)

            # Check if this line is a continuation schedule line for the previous medicine
            # e.g., line 1: "Tab. Augmentin 625mg", line 2: "1 - 0 - 1 x 5 days"
            if (
                pending_idx is not None
                and not has_form
                and (freq or dur)
                and len(re.findall(r"[A-Za-z]{4,}", text)) <= 3
                and not NON_MED_NOISE_RE.search(text)
            ):
                prev = medicines[pending_idx]
                med_check = self.matcher.match(text)
                if med_check["score"] < 75.0:
                    if not prev["dosage"] and dosage:
                        prev["dosage"] = dosage
                    if not prev["frequency"] and freq:
                        prev["frequency"] = freq
                        prev["frequency_meaning"] = freq_meaning
                    if not prev["duration"] and dur:
                        prev["duration"] = dur
                    prev["source_line"] = f"{prev['source_line']} | {raw_text}"
                    prev["ocr_confidence"] = round(min(prev["ocr_confidence"], conf_mean), 4)
                    continue

            candidate = _extract_medicine_candidate(text, dosage, freq, dur)
            # Match both candidate and full cleaned line (to rescue noisy prefixes)
            match_res = self.matcher.match(candidate) if len(candidate) >= 3 else {"score": 0.0, "status": "UNVERIFIED", "candidates": []}
            if match_res["score"] < 72.0 and len(text) <= 80:
                alt_match = self.matcher.match(text)
                if alt_match["score"] > match_res["score"] + 4.0:
                    match_res = alt_match

            if not _is_likely_med_line(raw_text, candidate, has_form, bool(dosage), bool(freq), bool(dur), match_res, in_rx):
                # Standalone duration line (e.g., "3 days" at bottom of prescription applies to recent items if missing)
                if dur and not dosage and not freq and len(text.split()) <= 3 and medicines:
                    for recent in reversed(medicines[-4:]):
                        if not recent["duration"]:
                            recent["duration"] = dur
                continue

            # Deduplicate exact repeated line noise
            dedup_key = (normalize_med_text(candidate), dosage.lower(), line_num)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            item = {
                "line_number": line_num,
                "original_medicine": candidate,
                "medicine": candidate,
                "dosage": dosage,
                "frequency": freq,
                "frequency_meaning": freq_meaning,
                "duration": dur,
                "source_line": raw_text,
                "ocr_confidence": round(conf_mean, 4),
                "ocr_confidence_min": round(conf_min, 4),
                "matched_medicine_id": match_res.get("matched_medicine_id"),
                "matched_name": match_res.get("matched_name", ""),
                "matched_generic": match_res.get("matched_generic", ""),
                "matched_form": match_res.get("matched_form", ""),
                "matched_strengths": match_res.get("matched_strengths", ""),
                "match_score": float(match_res.get("score", 0.0)),
                "match_status": match_res.get("status", "UNVERIFIED"),
                "form_mismatch": bool(match_res.get("form_mismatch", False)),
                "candidates": match_res.get("candidates", []),
            }
            medicines.append(item)
            pending_idx = len(medicines) - 1

        return {"metadata": meta, "medicines": medicines}

    def extract_from_text(self, text: str, default_conf: float = 1.0) -> Dict[str, Any]:
        """Convenience wrapper for plain newline-separated text (e.g. transcriptions or edited OCR)."""
        lines = [
            {"line": i, "text": l.strip(), "conf_mean": default_conf, "conf_min": default_conf}
            for i, l in enumerate((text or "").splitlines(), 1)
            if l.strip()
        ]
        return self.extract_from_lines(lines)


if __name__ == "__main__":
    sample = """12/10/22
Mr. Sachin Sansare 28/m
Rx
Tab. Augmentin 625mg
1 - 0 - 1 x 5 days
Tab. Enzoflam 1 - 0 - 1 x 5days
Tab. Pan-D 40mg 1 - 0 - 0 x 5days
"""
    ext = PrescriptionNLPExtractor()
    out = ext.extract_from_text(sample)
    print("Meta:", out["metadata"])
    for m in out["medicines"]:
        print(f"  {m['medicine']!r:20} | dose={m['dosage']!r:6} | freq={m['frequency']!r:8} | dur={m['duration']!r:7} | DB={m['matched_name']!r} ({m['match_score']})")
