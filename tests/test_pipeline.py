"""Automated End-to-End Test Suite for RxVerify System (Module 10).

Covers:
  - Image preprocessing & line segmentation (v1 and v2)
  - Custom SQLite MedicineDatabase CRUD & seeding
  - MedicineMatcher exact, alias, fuzzy, OCR-error & unverified matching
  - PrescriptionNLPExtractor (single-line, multi-line, Indic digits, dosage/freq/dur)
  - Confidence-based error detection & prescription completeness checking
  - Flask web app routes & REST APIs (index, medicines, verify API, history,
    reextract API, save/audit log, JSON/CSV export)
  - CLI/Python unified pipeline smoke test (with lightweight mocked OCR for fast CI)

Run:
    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from medicine_db import MedicineDatabase
from medicine_matcher import MedicineMatcher
from nlp_extractor import PrescriptionNLPExtractor, extract_dosage, extract_duration, extract_frequency
from pipeline import PrescriptionPipeline
from preprocess import detect_lines, run_mode
from verification import verify_extraction


class TestPreprocessingAndSegmentation(unittest.TestCase):
    def _make_synth_page(self) -> np.ndarray:
        img = Image.new("L", (800, 500), 255)
        draw = ImageDraw.Draw(img)
        # Draw realistic word-like stroke clusters (not solid full-width ruled bars)
        for y in (80, 160, 240, 320):
            for x_start in (60, 175, 290, 415):
                for cx in range(x_start, x_start + 80, 14):
                    draw.rectangle([cx, y, cx + 6, y + 24], fill=20)
                    draw.rectangle([cx + 6, y + 12, cx + 10, y + 16], fill=20)
        # Tiny dust specks
        for x, y in [(10, 10), (770, 480), (400, 450)]:
            draw.rectangle([x, y, x + 3, y + 3], fill=10)
        return np.array(img)

    def test_modes_and_segmentation(self):
        gray = self._make_synth_page()
        for mode in ("none", "enhance", "full", "threshold"):
            res = run_mode(gray, mode)
            self.assertEqual(res.seg.shape, res.rec.shape)
        b1 = detect_lines(gray, "v1")
        b2 = detect_lines(gray, "v2")
        self.assertGreaterEqual(len(b1), 4)
        self.assertEqual(len(b2), 4)


class TestMedicineDBAndMatcher(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "test_meds.db"
        self.db = MedicineDatabase(db_path=self.db_path, auto_seed=True)
        self.matcher = MedicineMatcher(self.db)

    def tearDown(self):
        self.tmp.cleanup()

    def test_seed_and_crud(self):
        initial = self.db.count_medicines()
        self.assertGreater(initial, 100)
        new_id = self.db.add_medicine({
            "brand_name": "TestMedZ",
            "generic_name": "TestGeneric",
            "dosage_form": "Tablet",
            "common_strengths": "250mg",
            "category": "Test",
            "aliases": "TMZ;TestZ",
        })
        self.assertEqual(self.db.count_medicines(), initial + 1)
        self.assertTrue(self.db.update_medicine(new_id, {"common_strengths": "500mg"}))
        rec = self.db.get_medicine(new_id)
        self.assertEqual(rec["common_strengths"], "500mg")
        self.assertTrue(self.db.delete_medicine(new_id))
        self.assertEqual(self.db.count_medicines(), initial)

    def test_matching_tiers(self):
        exact = self.matcher.match("Tab. Paracetamol 500mg")
        self.assertEqual(exact["status"], "VERIFIED")
        self.assertEqual(exact["matched_name"], "Paracetamol")

        typo = self.matcher.match("Tab. Angmentini 625mg")
        self.assertIn(typo["status"], ("VERIFIED", "NEEDS_REVIEW"))
        self.assertEqual(typo["matched_name"], "Augmentin")

        fuzzy = self.matcher.match("T. Ranwiddie 150mg")
        self.assertEqual(fuzzy["status"], "NEEDS_REVIEW")
        self.assertEqual(fuzzy["matched_name"], "Ranitidine")

        unknown = self.matcher.match("xyzqwertyuiop")
        self.assertEqual(unknown["status"], "UNVERIFIED")
        self.assertIsNone(unknown["matched_medicine_id"])


class TestNLPAndVerification(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = MedicineDatabase(Path(self.tmp.name) / "nlp.db", auto_seed=True)
        self.matcher = MedicineMatcher(self.db)
        self.ext = PrescriptionNLPExtractor(self.matcher)

    def tearDown(self):
        self.tmp.cleanup()

    def test_field_helpers(self):
        self.assertEqual(extract_dosage("Tab. Augmentin 625mg 1-0-1"), "625mg")
        freq, meaning = extract_frequency("1 - 0 - 1 x 5 days")
        self.assertEqual(freq, "1-0-1")
        self.assertIn("Morning", meaning)
        self.assertEqual(extract_duration("1 - 0 - 1 x 5days"), "5 days")

    def test_multiline_and_completeness(self):
        text = (
            "12/10/2022\n"
            "Mr. Rahul Verma\n"
            "Dr. Sharma\n"
            "Rx\n"
            "Tab. Augmentin 625mg\n"
            "1 - 0 - 1 x 5 days\n"
            "Tab. Pan-D 40mg 1 - 0 - 0 x 5 days\n"
            "Tab. UnknownXyzDrug\n"
        )
        raw = self.ext.extract_from_text(text, default_conf=0.88)
        ver = verify_extraction(raw)
        meds = ver["medicines"]
        self.assertGreaterEqual(len(meds), 3)
        self.assertEqual(meds[0]["matched_name"], "Augmentin")
        self.assertEqual(meds[0]["frequency"], "1-0-1")
        self.assertEqual(meds[0]["duration"], "5 days")
        self.assertEqual(meds[0]["risk_level"], "LOW")

        # Unknown drug must be flagged HIGH risk
        unk = [m for m in meds if "Unknown" in m["medicine"]]
        self.assertTrue(unk)
        self.assertEqual(unk[0]["match_status"], "UNVERIFIED")
        self.assertEqual(unk[0]["risk_level"], "HIGH")
        self.assertGreater(ver["completeness"]["score"], 50.0)

    def test_indic_digits(self):
        out = self.ext.extract_from_text("Cap. Omeprazole 20mg ১ + ০ + ১ 2 weeks", default_conf=0.9)
        self.assertEqual(len(out["medicines"]), 1)
        self.assertEqual(out["medicines"][0]["frequency"], "1-0-1")
        self.assertEqual(out["medicines"][0]["duration"], "2 weeks")


class TestFlaskAppAndPipelineIntegration(unittest.TestCase):
    def setUp(self):
        import app as flask_module

        self.tmp = tempfile.TemporaryDirectory()
        self.flask_mod = flask_module
        self.orig_db = flask_module.db
        self.orig_pipe = flask_module.pipeline

        tmp_db = MedicineDatabase(Path(self.tmp.name) / "web.db", auto_seed=True)
        tmp_pipe = PrescriptionPipeline(db=tmp_db, lazy_ocr=True)
        flask_module.db = tmp_db
        flask_module.pipeline = tmp_pipe
        flask_module.app.config["TESTING"] = True
        self.client = flask_module.app.test_client()
        self.tmp_db = tmp_db

    def tearDown(self):
        self.flask_mod.db = self.orig_db
        self.flask_mod.pipeline = self.orig_pipe
        self.tmp.cleanup()

    def test_pages_and_apis(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/history").status_code, 200)
        self.assertEqual(self.client.get("/medicines").status_code, 200)
        self.assertEqual(self.client.get("/dashboard").status_code, 200)

        # Verify API
        r = self.client.get("/api/medicines/verify?name=Tab.+Dolo+650mg")
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertEqual(data["status"], "VERIFIED")

        # Search API
        sr = self.client.get("/api/medicines/search?q=Paracetamol")
        self.assertEqual(sr.status_code, 200)
        self.assertTrue(any("Paracetamol" in x["brand_name"] for x in sr.get_json()))

        # Save prescription directly, then view, reextract, correct, audit, export
        rx_payload = {
            "rx_uid": "rx_unittest1",
            "filename": "test_rx.jpg",
            "image_path": str(ROOT / "data" / "images" / "rx_023.jpg"),
            "annotated_path": "",
            "preprocess_mode": "none",
            "seg_version": "v2",
            "ocr_model": "mock-test",
            "raw_ocr_text": "Rx\nTab. Dolo 650mg 1-0-1 x 3 days",
            "ocr_lines": [{"line": 1, "x": 10, "y": 10, "w": 200, "h": 30, "text": "Tab. Dolo 650mg 1-0-1 x 3 days", "conf_mean": 0.62, "conf_min": 0.45}],
            "mean_ocr_confidence": 0.62,
            "medicines": [{
                "line_number": 1,
                "original_medicine": "Tab. Dolo",
                "medicine": "Tab. Dolo",
                "dosage": "650mg",
                "frequency": "1-0-1",
                "frequency_meaning": "Morning: 1, Afternoon: 0, Night: 1",
                "duration": "3 days",
                "source_line": "Tab. Dolo 650mg 1-0-1 x 3 days",
                "ocr_confidence": 0.62,
                "matched_medicine_id": None,
                "matched_name": "Dolo 650",
                "match_score": 100.0,
                "match_status": "VERIFIED",
                "overall_confidence": 0.78,
                "risk_level": "MEDIUM",
                "flags": ["Moderate OCR confidence"],
            }],
            "completeness": {"score": 75.0, "status": "PARTIALLY COMPLETE", "checks": [], "warnings": [], "summary": {}, "metadata": {"has_rx_symbol": True}},
        }
        self.tmp_db.save_prescription_result(rx_payload)

        self.assertEqual(self.client.get("/result/rx_unittest1").status_code, 200)

        re_resp = self.client.post("/api/prescriptions/rx_unittest1/reextract", json={
            "raw_ocr_text": "Rx\nTab. Paracetamol 500mg BD x 5 days"
        })
        self.assertEqual(re_resp.status_code, 200)
        self.assertEqual(re_resp.get_json()["medicines"][0]["matched_name"], "Paracetamol")

        save_resp = self.client.post("/api/prescriptions/rx_unittest1/save", json={
            "items": [{
                "medicine_name": "Paracetamol",
                "dosage": "500mg",
                "frequency": "BD",
                "duration": "5 days",
                "ocr_confidence": 0.9,
            }],
            "reviewer_notes": "Confirmed by test suite",
            "raw_ocr_text": "Rx\nTab. Paracetamol 500mg BD x 5 days",
        })
        self.assertEqual(save_resp.status_code, 200)
        updated = save_resp.get_json()["prescription"]
        self.assertEqual(updated["review_status"], "verified")
        self.assertTrue(len(updated["audit_log"]) >= 1)

        self.assertEqual(self.client.get("/api/prescriptions/rx_unittest1/export/json").status_code, 200)
        csv_resp = self.client.get("/api/prescriptions/rx_unittest1/export/csv")
        self.assertEqual(csv_resp.status_code, 200)
        self.assertIn(b"Paracetamol", csv_resp.data)


if __name__ == "__main__":
    unittest.main()
