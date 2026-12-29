"""Integrated End-to-End Prescription Recognition & Verification Pipeline (Module 9).

Orchestrates:
  1. Image loading & preprocessing (preprocess.py)
  2. Text-line segmentation (v2 improved or v1 baseline)
  3. TrOCR handwritten text recognition with confidence scoring (ocr_engine.py)
  4. NLP extraction of medicine, dosage, frequency & duration (nlp_extractor.py)
  5. Custom SQLite medicine database matching & verification (medicine_db.py, medicine_matcher.py)
  6. Confidence-based error detection & prescription completeness checking (verification.py)
  7. Annotated overlay image generation + SQLite persistence

CLI usage:
  python src/pipeline.py --image data/images/rx_023.jpg
  python src/pipeline.py --image data/images/rx_023.jpg --preprocess none --seg v2
"""
from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

try:
    from .medicine_db import MedicineDatabase
    from .medicine_matcher import MedicineMatcher
    from .nlp_extractor import PrescriptionNLPExtractor
    from .ocr_engine import TrOCREngine
    from .preprocess import crop_lines, detect_lines, load_gray, run_mode
    from .verification import evaluate_completeness, verify_extraction
except ImportError:
    from medicine_db import MedicineDatabase
    from medicine_matcher import MedicineMatcher
    from nlp_extractor import PrescriptionNLPExtractor
    from ocr_engine import TrOCREngine
    from preprocess import crop_lines, detect_lines, load_gray, run_mode
    from verification import evaluate_completeness, verify_extraction

ROOT = Path(__file__).resolve().parent.parent
UPLOADS_DIR = ROOT / "data" / "web_uploads"
ANNOTATED_DIR = ROOT / "data" / "web_annotated"


def draw_annotated_image(seg_gray: np.ndarray, ocr_lines: List[Dict[str, Any]], out_path: Path) -> str:
    """Draw confidence-color-coded bounding boxes and line numbers onto the prescription page."""
    canvas = cv2.cvtColor(seg_gray, cv2.COLOR_GRAY2BGR)
    thickness = max(2, canvas.shape[1] // 450)
    font_scale = max(0.45, canvas.shape[1] / 1800.0)
    for ln in ocr_lines:
        x, y, w, h = int(ln["x"]), int(ln["y"]), int(ln["w"]), int(ln["h"])
        conf = float(ln.get("conf_mean", 0.0))
        # BGR colors: emerald >= 0.72, amber 0.50-0.72, coral-red < 0.50
        if conf >= 0.72:
            color = (110, 165, 30)
        elif conf >= 0.50:
            color = (20, 155, 225)
        else:
            color = (60, 60, 220)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, thickness)
        badge_txt = str(ln["line"])
        (tw, th), _ = cv2.getTextSize(badge_txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1))
        bx1, by1 = x, max(0, y - th - 8)
        cv2.rectangle(canvas, (bx1, by1), (bx1 + tw + 10, by1 + th + 8), color, -1)
        cv2.putText(
            canvas,
            badge_txt,
            (bx1 + 5, by1 + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return str(out_path)


class PrescriptionPipeline:
    def __init__(
        self,
        db: Optional[MedicineDatabase] = None,
        model_choice: str = "auto",
        lazy_ocr: bool = True,
    ):
        self.db = db or MedicineDatabase()
        self.matcher = MedicineMatcher(self.db)
        self.extractor = PrescriptionNLPExtractor(self.matcher)
        self.model_choice = model_choice
        self._ocr: Optional[TrOCREngine] = None
        if not lazy_ocr:
            _ = self.ocr

    @property
    def ocr(self) -> TrOCREngine:
        if self._ocr is None:
            self._ocr = TrOCREngine(model_choice=self.model_choice)
        return self._ocr

    def reload_matcher(self) -> None:
        self.matcher.reload()

    def process_image(
        self,
        image_path: str | Path,
        preprocess_mode: str = "none",
        seg_version: str = "v2",
        save_to_db: bool = True,
        annotated_dir: Path = ANNOTATED_DIR,
        original_filename: Optional[str] = None,
        ocr_model_choice: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run the full end-to-end pipeline on a prescription image."""
        img_path = Path(image_path)
        gray, _ = load_gray(img_path)
        pre = run_mode(gray, mode=preprocess_mode)
        boxes = detect_lines(pre.seg, seg_version=seg_version)
        crops = [Image.fromarray(c).convert("RGB") for c in crop_lines(pre.rec, boxes)]

        if ocr_model_choice and ocr_model_choice != self.model_choice:
            engine = TrOCREngine(model_choice=ocr_model_choice)
        else:
            engine = self.ocr

        reads = engine.read_lines(crops) if crops else []
        ocr_lines: List[Dict[str, Any]] = []
        for idx, ((x, y, w, h), (txt, cm, cmin)) in enumerate(zip(boxes, reads), 1):
            ocr_lines.append({
                "line": idx,
                "x": int(x),
                "y": int(y),
                "w": int(w),
                "h": int(h),
                "text": txt,
                "conf_mean": round(cm, 4),
                "conf_min": round(cmin, 4),
            })

        rx_uid = f"rx_{uuid.uuid4().hex[:10]}"
        annotated_path = ""
        if annotated_dir:
            ann_file = annotated_dir / f"{rx_uid}_annotated.jpg"
            annotated_path = draw_annotated_image(pre.seg, ocr_lines, ann_file)

        mean_conf = round(float(np.mean([ln["conf_mean"] for ln in ocr_lines])) if ocr_lines else 0.0, 4)
        raw_ocr_text = "\n".join(ln["text"] for ln in ocr_lines if ln["text"].strip())

        extraction = self.extractor.extract_from_lines(ocr_lines)
        verified = verify_extraction(extraction)

        result = {
            "rx_uid": rx_uid,
            "filename": original_filename or img_path.name,
            "image_path": str(img_path),
            "annotated_path": annotated_path,
            "preprocess_mode": preprocess_mode,
            "seg_version": seg_version,
            "skew_angle_deg": round(float(pre.angle), 2),
            "ocr_model": engine.model_name,
            "num_lines_detected": len(ocr_lines),
            "ocr_lines": ocr_lines,
            "raw_ocr_text": raw_ocr_text,
            "mean_ocr_confidence": mean_conf,
            "metadata": verified["metadata"],
            "medicines": verified["medicines"],
            "completeness": verified["completeness"],
            "review_status": "pending_review",
        }
        if save_to_db:
            self.db.save_prescription_result(result)
        return result

    def reextract_from_text(self, text: str, default_conf: float = 0.90) -> Dict[str, Any]:
        """Re-run NLP extraction, DB matching, flagging, and completeness on edited OCR text."""
        self.reload_matcher()
        extraction = self.extractor.extract_from_text(text, default_conf=default_conf)
        return verify_extraction(extraction)

    def reverify_items(
        self,
        items: List[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Re-verify a list of manually edited medicine items against the DB."""
        self.reload_matcher()
        verified_items = []
        for it in items:
            med_name = (it.get("medicine_name") or it.get("medicine") or "").strip()
            if not med_name:
                continue
            mres = self.matcher.match(med_name)
            enriched = {
                "id": it.get("id"),
                "line_number": int(it.get("line_number", 0)),
                "original_medicine": it.get("original_medicine") or med_name,
                "medicine": med_name,
                "medicine_name": med_name,
                "dosage": (it.get("dosage") or "").strip(),
                "frequency": (it.get("frequency") or "").strip(),
                "frequency_meaning": (it.get("frequency_meaning") or "").strip(),
                "duration": (it.get("duration") or "").strip(),
                "source_line": (it.get("source_line") or "").strip(),
                "ocr_confidence": float(it.get("ocr_confidence", 1.0)),
                "matched_medicine_id": mres.get("matched_medicine_id"),
                "matched_name": mres.get("matched_name", ""),
                "matched_generic": mres.get("matched_generic", ""),
                "matched_form": mres.get("matched_form", ""),
                "match_score": float(mres.get("score", 0.0)),
                "match_status": mres.get("status", "UNVERIFIED"),
                "form_mismatch": bool(mres.get("form_mismatch", False)),
                "candidates": mres.get("candidates", []),
                "manually_corrected": bool(it.get("manually_corrected", False)),
            }
            verified_items.append(enriched)
        out = verify_extraction({"metadata": metadata or {}, "medicines": verified_items})
        return out


def main():
    ap = argparse.ArgumentParser(description="End-to-end handwritten prescription recognition & verification.")
    ap.add_argument("--image", required=True, help="Path to prescription image")
    ap.add_argument("--preprocess", default="none", choices=["none", "enhance", "full", "threshold"])
    ap.add_argument("--seg", default="v2", choices=["v1", "v2"])
    ap.add_argument("--model", default="auto", choices=["auto", "pretrained", "finetuned", "small"])
    ap.add_argument("--out-json", default="", help="Optional path to save JSON output")
    ap.add_argument("--no-db", action="store_true", help="Do not persist result into SQLite history")
    args = ap.parse_args()

    pipe = PrescriptionPipeline(model_choice=args.model, lazy_ocr=False)
    res = pipe.process_image(
        args.image,
        preprocess_mode=args.preprocess,
        seg_version=args.seg,
        save_to_db=not args.no_db,
    )
    print(f"\n=== Prescription Result: {res['rx_uid']} ({res['filename']}) ===")
    print(f"Model: {res['ocr_model']} | Preprocess: {res['preprocess_mode']} | Seg: {res['seg_version']}")
    print(f"Lines detected: {res['num_lines_detected']} | Mean OCR confidence: {res['mean_ocr_confidence']:.3f}")
    comp = res["completeness"]
    print(f"Completeness: {comp['score']}% ({comp['status']})")
    print(f"\nExtracted & Verified Medicines ({len(res['medicines'])}):")
    for i, m in enumerate(res["medicines"], 1):
        print(
            f"  {i}. {m['medicine']} | dose={m['dosage'] or '-'} | freq={m['frequency'] or '-'} | "
            f"dur={m['duration'] or '-'} | DB={m['matched_name'] or 'NONE'} ({m['match_score']:.0f}%, {m['match_status']}) | "
            f"risk={m['risk_level']} | flags={len(m['flags'])}"
        )
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved JSON to {args.out_json}")


if __name__ == "__main__":
    main()
