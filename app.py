"""Flask Web Application for Handwritten Prescription Recognition & Verification (Module 8).

Run:
    python app.py
Then open http://127.0.0.1:5000 in your browser.
"""
from __future__ import annotations

import csv
import io
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List

from flask import (
    Flask,
    Response,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)
from werkzeug.utils import secure_filename

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from medicine_db import MedicineDatabase
from medicine_matcher import MedicineMatcher
from nlp_extractor import extract_document_metadata
from ocr_engine import available_models
from pipeline import ANNOTATED_DIR, UPLOADS_DIR, PrescriptionPipeline
from verification import evaluate_completeness

ALLOWED_EXT = {"png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff"}

app = Flask(__name__, template_folder=str(ROOT / "templates"), static_folder=str(ROOT / "static"))
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "rx-verify-local-dev-key-2026")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)

db = MedicineDatabase()
pipeline = PrescriptionPipeline(db=db, model_choice="auto", lazy_ocr=True)


def _allowed(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


def _sample_images() -> List[Dict[str, str]]:
    """Curated demo prescriptions from validation/train images (no ground-truth exposed)."""
    candidates = [
        ("rx_023.jpg", "rx_023 — Clean Doctor Prescription"),
        ("rx_017.jpg", "rx_017 — Dental Rx (4 medicines)"),
        ("rx_061.jpg", "rx_061 — Printed + Handwritten Rx"),
        ("rx_002.jpg", "rx_002 — Multi-medicine Rx"),
    ]
    out = []
    for fname, label in candidates:
        if (ROOT / "data" / "images" / fname).exists():
            out.append({"filename": fname, "label": label})
    return out


# ------------------------------------------------------------------ pages
@app.route("/")
def index():
    stats = {
        "medicines_count": db.count_medicines(),
        "prescriptions_count": len(db.list_prescriptions(limit=1000)),
        "models": available_models(),
    }
    return render_template("index.html", samples=_sample_images(), stats=stats)


@app.route("/upload", methods=["POST"])
def upload():
    preprocess_mode = request.form.get("preprocess_mode", "none")
    seg_version = request.form.get("seg_version", "v2")
    model_choice = request.form.get("model_choice", "auto")
    sample_name = (request.form.get("sample_image") or "").strip()

    if sample_name:
        safe_sample = secure_filename(sample_name)
        src_path = ROOT / "data" / "images" / safe_sample
        if not src_path.exists():
            flash("Selected sample image was not found.", "error")
            return redirect(url_for("index"))
        dest_name = f"sample_{uuid.uuid4().hex[:6]}_{safe_sample}"
        dest_path = UPLOADS_DIR / dest_name
        dest_path.write_bytes(src_path.read_bytes())
        orig_name = safe_sample
    else:
        file = request.files.get("file")
        if not file or file.filename == "":
            flash("Please choose a prescription image to upload.", "error")
            return redirect(url_for("index"))
        if not _allowed(file.filename):
            flash("Unsupported file type. Upload PNG, JPG, JPEG, BMP, WEBP, or TIFF.", "error")
            return redirect(url_for("index"))
        orig_name = secure_filename(file.filename)
        dest_name = f"{uuid.uuid4().hex[:8]}_{orig_name}"
        dest_path = UPLOADS_DIR / dest_name
        file.save(str(dest_path))

    try:
        res = pipeline.process_image(
            dest_path,
            preprocess_mode=preprocess_mode,
            seg_version=seg_version,
            save_to_db=True,
            original_filename=orig_name,
            ocr_model_choice=model_choice,
        )
    except Exception as exc:
        flash(f"Error processing prescription: {exc}", "error")
        return redirect(url_for("index"))

    return redirect(url_for("view_result", rx_uid=res["rx_uid"]))


@app.route("/result/<rx_uid>")
def view_result(rx_uid: str):
    rx = db.get_prescription(rx_uid)
    if not rx:
        flash("Prescription record not found.", "error")
        return redirect(url_for("history"))
    # Enrich candidates for UI dropdown suggestions
    matcher = MedicineMatcher(db)
    for it in rx["items"]:
        mres = matcher.match(it["medicine_name"], top_k=3)
        it["candidates"] = mres.get("candidates", [])
    return render_template("result.html", rx=rx)


@app.route("/media/original/<rx_uid>")
def media_original(rx_uid: str):
    rx = db.get_prescription(rx_uid)
    if not rx or not Path(rx["image_path"]).exists():
        return ("Not found", 404)
    return send_file(rx["image_path"])


@app.route("/media/annotated/<rx_uid>")
def media_annotated(rx_uid: str):
    rx = db.get_prescription(rx_uid)
    if not rx:
        return ("Not found", 404)
    ann = rx.get("annotated_path") or ""
    if ann and Path(ann).exists():
        return send_file(ann)
    return send_file(rx["image_path"])


@app.route("/history")
def history():
    items = db.list_prescriptions(limit=200)
    return render_template("history.html", prescriptions=items)


@app.route("/history/<rx_uid>/delete", methods=["POST"])
def delete_rx(rx_uid: str):
    db.delete_prescription(rx_uid)
    flash("Prescription record deleted.", "success")
    return redirect(url_for("history"))


@app.route("/medicines", methods=["GET", "POST"])
def medicines():
    if request.method == "POST":
        action = request.form.get("action", "add")
        if action == "add":
            try:
                db.add_medicine({
                    "brand_name": request.form.get("brand_name", ""),
                    "generic_name": request.form.get("generic_name", ""),
                    "category": request.form.get("category", ""),
                    "dosage_form": request.form.get("dosage_form", ""),
                    "common_strengths": request.form.get("common_strengths", ""),
                    "route": request.form.get("route", ""),
                    "aliases": request.form.get("aliases", ""),
                    "notes": request.form.get("notes", ""),
                })
                pipeline.reload_matcher()
                flash("Medicine added to database.", "success")
            except Exception as exc:
                flash(f"Could not add medicine: {exc}", "error")
        elif action == "delete":
            med_id = int(request.form.get("med_id", 0))
            if med_id and db.delete_medicine(med_id):
                pipeline.reload_matcher()
                flash("Medicine deleted.", "success")
        return redirect(url_for("medicines"))

    q = request.args.get("q", "").strip()
    form_filter = request.args.get("form", "").strip()
    meds = db.list_medicines(query=q, dosage_form=form_filter)
    return render_template(
        "medicines.html",
        medicines=meds,
        total_count=db.count_medicines(),
        forms=db.get_forms(),
        q=q,
        form_filter=form_filter,
    )


@app.route("/dashboard")
def dashboard():
    eval_path = ROOT / "results" / "final_evaluation" / "summary.json"
    eval_data = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}

    ft_path = ROOT / "results" / "finetune" / "training_log.json"
    ft_data = json.loads(ft_path.read_text(encoding="utf-8")) if ft_path.exists() else {}

    mode_cmp_path = ROOT / "results" / "baseline" / "mode_comparison.txt"
    mode_cmp = mode_cmp_path.read_text(encoding="utf-8") if mode_cmp_path.exists() else ""

    return render_template(
        "dashboard.html",
        eval_data=eval_data,
        ft_data=ft_data,
        mode_cmp=mode_cmp,
        db_count=db.count_medicines(),
        rx_count=len(db.list_prescriptions(limit=1000)),
        models=available_models(),
    )


# ------------------------------------------------------------------ JSON APIs
@app.route("/api/medicines/search")
def api_medicines_search():
    q = request.args.get("q", "").strip()
    rows = db.list_medicines(query=q)[:15]
    return jsonify(rows)


@app.route("/api/medicines/verify")
def api_medicines_verify():
    name = request.args.get("name", "").strip()
    matcher = MedicineMatcher(db)
    return jsonify(matcher.match(name, top_k=5))


@app.route("/api/prescriptions/<rx_uid>/save", methods=["POST"])
def api_save_prescription(rx_uid: str):
    rx = db.get_prescription(rx_uid)
    if not rx:
        return jsonify({"error": "Prescription not found"}), 404
    payload = request.get_json(silent=True) or {}
    items = payload.get("items", [])
    reviewer_notes = (payload.get("reviewer_notes") or "").strip()
    raw_ocr_text = payload.get("raw_ocr_text")
    meta = rx.get("completeness", {}).get("metadata") or {}
    if raw_ocr_text is not None:
        meta = extract_document_metadata(
            [{"text": l} for l in raw_ocr_text.splitlines() if l.strip()]
        )

    verified = pipeline.reverify_items(items, metadata=meta)
    ok = db.update_prescription_items(
        rx_uid=rx_uid,
        new_items=verified["medicines"],
        completeness=verified["completeness"],
        review_status="verified",
        reviewer_notes=reviewer_notes,
        raw_ocr_text=raw_ocr_text,
    )
    if not ok:
        return jsonify({"error": "Failed to save"}), 500
    updated = db.get_prescription(rx_uid)
    return jsonify({"ok": True, "prescription": updated})


@app.route("/api/prescriptions/<rx_uid>/reextract", methods=["POST"])
def api_reextract(rx_uid: str):
    rx = db.get_prescription(rx_uid)
    if not rx:
        return jsonify({"error": "Prescription not found"}), 404
    payload = request.get_json(silent=True) or {}
    text = payload.get("raw_ocr_text", rx.get("raw_ocr_text", ""))
    res = pipeline.reextract_from_text(text, default_conf=0.90)
    return jsonify({"ok": True, **res})


@app.route("/api/prescriptions/<rx_uid>/export/<fmt>")
def api_export(rx_uid: str, fmt: str):
    rx = db.get_prescription(rx_uid)
    if not rx:
        return ("Not found", 404)
    if fmt == "json":
        data = {
            "rx_uid": rx["rx_uid"],
            "filename": rx["filename"],
            "ocr_model": rx["ocr_model"],
            "preprocess_mode": rx["preprocess_mode"],
            "seg_version": rx["seg_version"],
            "mean_ocr_confidence": rx["mean_ocr_confidence"],
            "review_status": rx["review_status"],
            "completeness": rx["completeness"],
            "medicines": rx["items"],
            "raw_ocr_text": rx["raw_ocr_text"],
        }
        return Response(
            json.dumps(data, indent=2, ensure_ascii=False),
            mimetype="application/json",
            headers={"Content-Disposition": f'attachment; filename="{rx_uid}_verified.json"'},
        )
    if fmt == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "medicine_name", "dosage", "frequency", "frequency_meaning", "duration",
            "matched_name", "match_score", "match_status", "ocr_confidence",
            "overall_confidence", "risk_level", "manually_corrected", "flags",
        ])
        for it in rx["items"]:
            writer.writerow([
                it["medicine_name"], it["dosage"], it["frequency"], it["frequency_meaning"],
                it["duration"], it["matched_name"], it["match_score"], it["match_status"],
                it["ocr_confidence"], it["overall_confidence"], it["risk_level"],
                bool(it["manually_corrected"]), " | ".join(it.get("flags", [])),
            ])
        return Response(
            buf.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{rx_uid}_medicines.csv"'},
        )
    return ("Unsupported format", 400)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Starting Prescription Recognition & Verification App at http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
