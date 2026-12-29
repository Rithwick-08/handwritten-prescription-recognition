"""Medicine-Name Matching & Verification Module (Module 5).

Matches extracted (potentially noisy OCR) medicine strings against the custom
SQLite medicine database using RapidFuzz multi-scorer similarity, OCR-error
normalization, dosage-form prefixes, and candidate ranking.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from rapidfuzz import fuzz

try:
    from .medicine_db import MedicineDatabase
except ImportError:
    from medicine_db import MedicineDatabase

FORM_PREFIX_RE = re.compile(
    r"^\s*(?:\d+\s*[\.\)]\s*|[-*•]+\s*)?"
    r"(?:tab(?:let)?s?|cap(?:sule)?s?|syp|syrup|syr|inj(?:ection)?|drops?|drp|"
    r"cream|crm|gel|oint(?:ment)?|ung|lotion|lot|susp(?:ension)?|sol(?:ution)?|"
    r"neb(?:ul(?:izer|isation|ization)?)?|inh(?:aler)?|powder|pulv|liq(?:uid)?|"
    r"t\.|c\.|t\b|c\b|s\.|rx\.?)\s*[:\.-]?\s*",
    re.IGNORECASE,
)

FORM_KEYWORDS = {
    "tablet": ("tab", "tablet", "t."),
    "capsule": ("cap", "capsule", "c."),
    "syrup": ("syp", "syrup", "syr", "susp", "elixir", "elix"),
    "injection": ("inj", "injection", "iv", "im", "vial"),
    "drops": ("drop", "drops", "ear drop", "eye drop", "nasal drop"),
    "cream": ("cream", "oint", "ointment", "ung", "gel", "paste", "paint"),
    "mouthwash": ("mouthwash", "mouth wash", "gargle", "rinse"),
    "nebulization": ("neb", "nebul", "respule"),
    "inhaler": ("mdi", "inhaler", "inh"),
    "powder": ("pulv", "powder", "sachet"),
}

TRAILING_STRENGTH_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mg|g|gm|mcg|ug|ml|l|iu|units?|grains?|gr|%|cc)\b.*$",
    re.IGNORECASE,
)


def normalize_med_text(text: str, strip_strength: bool = True) -> str:
    """Normalize a medicine string for matching (strip prefixes, punctuation, extra spaces)."""
    s = (text or "").strip().lower()
    # Replace common OCR separators
    s = s.replace("_", " ").replace("–", "-").replace("—", "-")
    # Repeatedly strip leading bullet / form prefixes like "1. Tab. ..."
    for _ in range(2):
        s2 = FORM_PREFIX_RE.sub("", s)
        if s2 == s:
            break
        s = s2
    if strip_strength:
        s_no_str = TRAILING_STRENGTH_RE.sub("", s).strip()
        if len(s_no_str) >= 3:
            s = s_no_str
    s = re.sub(r"[^a-z0-9\s\-+]", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" -+")
    return s


def ocr_canonical(text: str) -> str:
    """Fold common handwritten/OCR visual confusions for secondary fuzzy matching."""
    s = normalize_med_text(text)
    replacements = [
        ("rn", "m"),
        ("cl", "d"),
        ("vv", "w"),
        ("0", "o"),
        ("1", "l"),
        ("5", "s"),
        ("ph", "f"),
        ("y", "i"),
    ]
    for src, dst in replacements:
        s = s.replace(src, dst)
    # Remove hyphens and double letters for resilient matching
    s = re.sub(r"[\s\-]+", " ", s).strip()
    s = re.sub(r"([a-z])\1+", r"\1", s)
    return s


def infer_dosage_form(text: str) -> Optional[str]:
    low = (text or "").lower()
    for form, kws in FORM_KEYWORDS.items():
        for kw in kws:
            if re.search(rf"(?:^|\b){re.escape(kw)}(?:\b|\.)", low):
                return form
    return None


class MedicineMatcher:
    def __init__(
        self,
        db: Optional[MedicineDatabase] = None,
        verified_threshold: float = 85.0,
        review_threshold: float = 62.0,
    ):
        self.db = db or MedicineDatabase()
        self.verified_threshold = verified_threshold
        self.review_threshold = review_threshold
        self._records: List[Dict[str, Any]] = []
        self._search_terms: List[Tuple[str, str, str, str, Dict[str, Any]]] = []
        self.reload()

    def reload(self) -> None:
        """Reload all medicines from SQLite and build normalized lookup index."""
        self._records = self.db.list_medicines()
        self._search_terms = []
        for rec in self._records:
            brand = rec.get("brand_name", "")
            generic = rec.get("generic_name", "")
            aliases_raw = rec.get("aliases", "") or ""
            aliases = [a.strip() for a in re.split(r"[;|,]", aliases_raw) if a.strip()]
            candidates = [("brand_name", brand), ("generic_name", generic)] + [("alias", a) for a in aliases]
            seen = set()
            for field_name, term in candidates:
                norm = normalize_med_text(term)
                if len(norm) < 2 or norm in seen:
                    continue
                seen.add(norm)
                self._search_terms.append((norm, ocr_canonical(term), field_name, term, rec))

    def _score_pair(self, q_norm: str, q_canon: str, t_norm: str, t_canon: str) -> float:
        if not q_norm or not t_norm:
            return 0.0
        if q_norm == t_norm:
            return 100.0
        # Multi-scorer blend handles typos, missing letters, and extra trailing tokens
        s_ratio = fuzz.ratio(q_norm, t_norm)
        s_wratio = fuzz.WRatio(q_norm, t_norm)
        s_tset = fuzz.token_set_ratio(q_norm, t_norm)
        s_canon = fuzz.ratio(q_canon, t_canon)
        # Prefer shorter exact-ish matches over huge substring accidents
        len_ratio = min(len(q_norm), len(t_norm)) / max(1, max(len(q_norm), len(t_norm)))
        base = max(0.55 * s_wratio + 0.45 * s_ratio, 0.72 * s_tset + 0.28 * s_ratio, 0.90 * s_canon)
        if len(q_norm) >= 4 and len(t_norm) >= 4 and (q_norm in t_norm or t_norm in q_norm):
            base = max(base, 78.0 + 18.0 * len_ratio)
        # Penalize severe length mismatch so "a" doesn't match "Amoxicillin"
        if len_ratio < 0.35 and q_norm not in t_norm:
            base *= 0.72
        return float(min(100.0, max(0.0, base)))

    def match(self, raw_name: str, top_k: int = 3) -> Dict[str, Any]:
        """Match a medicine name against the DB and return verification metadata + candidates."""
        raw_name = (raw_name or "").strip()
        q_norm = normalize_med_text(raw_name)
        q_canon = ocr_canonical(raw_name)
        q_form = infer_dosage_form(raw_name)

        if len(q_norm) < 2:
            return {
                "query": raw_name,
                "normalized_query": q_norm,
                "status": "UNVERIFIED",
                "matched_medicine_id": None,
                "matched_name": "",
                "matched_generic": "",
                "matched_form": "",
                "matched_strengths": "",
                "matched_field": "",
                "score": 0.0,
                "form_mismatch": False,
                "candidates": [],
            }

        best_by_med: Dict[int, Dict[str, Any]] = {}
        for t_norm, t_canon, field_name, term, rec in self._search_terms:
            sc = self._score_pair(q_norm, q_canon, t_norm, t_canon)
            # Gentle bonus if the inferred dosage form matches DB record
            db_form = (rec.get("dosage_form") or "").lower()
            if q_form and db_form and q_form in db_form:
                sc = min(100.0, sc + 2.5)
            # Prefer exact brand_name match > exact generic > alias when scores tie
            field_rank = 3 if field_name == "brand_name" else (2 if field_name == "generic_name" else 1)
            mid = int(rec["id"])
            prev = best_by_med.get(mid)
            if prev is None or (sc, field_rank) > (prev["score"], prev["_field_rank"]):
                best_by_med[mid] = {
                    "medicine_id": mid,
                    "brand_name": rec["brand_name"],
                    "generic_name": rec["generic_name"],
                    "category": rec.get("category", ""),
                    "dosage_form": rec.get("dosage_form", ""),
                    "common_strengths": rec.get("common_strengths", ""),
                    "route": rec.get("route", ""),
                    "matched_field": field_name,
                    "matched_term": term,
                    "score": round(sc, 2),
                    "_field_rank": field_rank,
                }

        ranked = sorted(
            best_by_med.values(),
            key=lambda x: (x["score"], x["_field_rank"], -len(x["brand_name"])),
            reverse=True,
        )[:top_k]
        for r in ranked:
            r.pop("_field_rank", None)
        if not ranked:
            return {
                "query": raw_name,
                "normalized_query": q_norm,
                "status": "UNVERIFIED",
                "matched_medicine_id": None,
                "matched_name": "",
                "matched_generic": "",
                "matched_form": "",
                "matched_strengths": "",
                "matched_field": "",
                "score": 0.0,
                "form_mismatch": False,
                "candidates": [],
            }

        top = ranked[0]
        score = top["score"]
        if score >= self.verified_threshold:
            status = "VERIFIED"
        elif score >= self.review_threshold:
            status = "NEEDS_REVIEW"
        else:
            status = "UNVERIFIED"

        db_form_norm = infer_dosage_form(top.get("dosage_form", "")) or (top.get("dosage_form") or "").lower()
        form_mismatch = bool(
            q_form and db_form_norm and status != "UNVERIFIED" and q_form not in db_form_norm and db_form_norm not in q_form
        )

        return {
            "query": raw_name,
            "normalized_query": q_norm,
            "status": status,
            "matched_medicine_id": top["medicine_id"] if status != "UNVERIFIED" else None,
            "matched_name": top["brand_name"] if status != "UNVERIFIED" else "",
            "matched_generic": top["generic_name"] if status != "UNVERIFIED" else "",
            "matched_form": top["dosage_form"] if status != "UNVERIFIED" else "",
            "matched_strengths": top["common_strengths"] if status != "UNVERIFIED" else "",
            "matched_field": top["matched_field"] if status != "UNVERIFIED" else "",
            "score": score,
            "form_mismatch": form_mismatch,
            "candidates": ranked,
        }


if __name__ == "__main__":
    m = MedicineMatcher()
    for test in ["Tab. Angmentini 625mg", "T. Ranwiddie 150mg", "Cap. Phenix 500mg", "Tab. Paracetamol 500mg", "xyzqwe"]:
        res = m.match(test)
        print(f"{test!r:28} -> {res['status']:12} score={res['score']:5.1f} match={res['matched_name']!r}")
