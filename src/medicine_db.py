"""Custom SQLite Medicine Database & Prescription History Store (Module 4).

Provides zero-setup SQLite persistence matching the MySQL schema in
data/medicine_db/schema_mysql.sql.
"""
from __future__ import annotations

import csv
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = ROOT / "data" / "medicine_db" / "medicines.db"
SEED_CSV_PATH = ROOT / "data" / "medicine_db" / "medicines_seed.csv"


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class MedicineDatabase:
    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH, auto_seed: bool = True):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()
        if auto_seed and self.count_medicines() == 0 and SEED_CSV_PATH.exists():
            self.seed_from_csv(SEED_CSV_PATH)

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS medicines (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    brand_name TEXT NOT NULL,
                    generic_name TEXT NOT NULL,
                    category TEXT DEFAULT '',
                    dosage_form TEXT DEFAULT '',
                    common_strengths TEXT DEFAULT '',
                    route TEXT DEFAULT '',
                    aliases TEXT DEFAULT '',
                    source TEXT DEFAULT 'curated_seed',
                    notes TEXT DEFAULT '',
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(brand_name, dosage_form)
                );

                CREATE TABLE IF NOT EXISTS prescriptions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    rx_uid TEXT NOT NULL UNIQUE,
                    filename TEXT NOT NULL,
                    image_path TEXT NOT NULL,
                    annotated_path TEXT DEFAULT '',
                    preprocess_mode TEXT DEFAULT 'none',
                    seg_version TEXT DEFAULT 'v2',
                    ocr_model TEXT DEFAULT '',
                    raw_ocr_text TEXT DEFAULT '',
                    ocr_lines_json TEXT DEFAULT '[]',
                    mean_ocr_confidence REAL DEFAULT 0.0,
                    completeness_score REAL DEFAULT 0.0,
                    completeness_status TEXT DEFAULT 'INCOMPLETE',
                    completeness_details_json TEXT DEFAULT '{}',
                    review_status TEXT DEFAULT 'pending_review',
                    reviewer_notes TEXT DEFAULT '',
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS prescription_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prescription_id INTEGER NOT NULL,
                    line_number INTEGER DEFAULT 0,
                    original_medicine TEXT DEFAULT '',
                    medicine_name TEXT NOT NULL,
                    matched_medicine_id INTEGER,
                    matched_name TEXT DEFAULT '',
                    match_score REAL DEFAULT 0.0,
                    match_status TEXT DEFAULT 'UNVERIFIED',
                    dosage TEXT DEFAULT '',
                    frequency TEXT DEFAULT '',
                    frequency_meaning TEXT DEFAULT '',
                    duration TEXT DEFAULT '',
                    source_line TEXT DEFAULT '',
                    ocr_confidence REAL DEFAULT 0.0,
                    overall_confidence REAL DEFAULT 0.0,
                    risk_level TEXT DEFAULT 'HIGH',
                    flags_json TEXT DEFAULT '[]',
                    manually_corrected INTEGER DEFAULT 0,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (prescription_id) REFERENCES prescriptions(id) ON DELETE CASCADE,
                    FOREIGN KEY (matched_medicine_id) REFERENCES medicines(id) ON DELETE SET NULL
                );

                CREATE TABLE IF NOT EXISTS correction_audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prescription_id INTEGER NOT NULL,
                    item_id INTEGER,
                    field_name TEXT NOT NULL,
                    old_value TEXT DEFAULT '',
                    new_value TEXT DEFAULT '',
                    corrected_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (prescription_id) REFERENCES prescriptions(id) ON DELETE CASCADE
                );
                """
            )

    def seed_from_csv(self, csv_path: Path | str = SEED_CSV_PATH) -> int:
        csv_path = Path(csv_path)
        inserted = 0
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            with self.connect() as conn:
                for row in reader:
                    brand = (row.get("brand_name") or "").strip()
                    generic = (row.get("generic_name") or "").strip()
                    if not brand:
                        continue
                    cur = conn.execute(
                        """
                        INSERT OR IGNORE INTO medicines
                        (brand_name, generic_name, category, dosage_form, common_strengths, route, aliases, source, notes, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            brand,
                            generic or brand,
                            (row.get("category") or "").strip(),
                            (row.get("dosage_form") or "").strip(),
                            (row.get("common_strengths") or "").strip(),
                            (row.get("route") or "").strip(),
                            (row.get("aliases") or "").strip(),
                            "curated_seed",
                            (row.get("notes") or "").strip(),
                            _now(),
                        ),
                    )
                    inserted += cur.rowcount
        return inserted

    # ------------------------------------------------------------ medicines CRUD
    def count_medicines(self) -> int:
        with self.connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM medicines").fetchone()[0])

    def list_medicines(self, query: str = "", dosage_form: str = "", category: str = "") -> List[Dict[str, Any]]:
        sql = "SELECT * FROM medicines WHERE 1=1"
        params: List[Any] = []
        if query:
            q = f"%{query.strip()}%"
            sql += " AND (brand_name LIKE ? OR generic_name LIKE ? OR aliases LIKE ? OR category LIKE ?)"
            params.extend([q, q, q, q])
        if dosage_form:
            sql += " AND LOWER(dosage_form) = LOWER(?)"
            params.append(dosage_form.strip())
        if category:
            sql += " AND LOWER(category) LIKE LOWER(?)"
            params.append(f"%{category.strip()}%")
        sql += " ORDER BY brand_name COLLATE NOCASE ASC"
        with self.connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def get_medicine(self, med_id: int) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM medicines WHERE id = ?", (med_id,)).fetchone()
            return dict(row) if row else None

    def get_forms(self) -> List[str]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT dosage_form FROM medicines WHERE dosage_form != '' ORDER BY dosage_form"
            ).fetchall()
            return [r[0] for r in rows]

    def get_categories(self) -> List[str]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT category FROM medicines WHERE category != '' ORDER BY category"
            ).fetchall()
            return [r[0] for r in rows]

    def add_medicine(self, data: Dict[str, Any]) -> int:
        brand = (data.get("brand_name") or "").strip()
        if not brand:
            raise ValueError("brand_name is required")
        generic = (data.get("generic_name") or brand).strip()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO medicines
                (brand_name, generic_name, category, dosage_form, common_strengths, route, aliases, source, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    brand,
                    generic,
                    (data.get("category") or "").strip(),
                    (data.get("dosage_form") or "").strip(),
                    (data.get("common_strengths") or "").strip(),
                    (data.get("route") or "").strip(),
                    (data.get("aliases") or "").strip(),
                    (data.get("source") or "user_added").strip(),
                    (data.get("notes") or "").strip(),
                    _now(),
                ),
            )
            return int(cur.lastrowid)

    def update_medicine(self, med_id: int, data: Dict[str, Any]) -> bool:
        allowed = ["brand_name", "generic_name", "category", "dosage_form", "common_strengths", "route", "aliases", "notes"]
        sets, params = [], []
        for k in allowed:
            if k in data:
                sets.append(f"{k} = ?")
                params.append((data[k] or "").strip())
        if not sets:
            return False
        params.append(med_id)
        with self.connect() as conn:
            cur = conn.execute(f"UPDATE medicines SET {', '.join(sets)} WHERE id = ?", params)
            return cur.rowcount > 0

    def delete_medicine(self, med_id: int) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM medicines WHERE id = ?", (med_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------ prescriptions CRUD
    def save_prescription_result(self, result: Dict[str, Any]) -> int:
        """Persist a full pipeline output dict into prescriptions + prescription_items."""
        comp = result.get("completeness", {}) or {}
        now = _now()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO prescriptions
                (rx_uid, filename, image_path, annotated_path, preprocess_mode, seg_version, ocr_model,
                 raw_ocr_text, ocr_lines_json, mean_ocr_confidence, completeness_score, completeness_status,
                 completeness_details_json, review_status, reviewer_notes, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result["rx_uid"],
                    result["filename"],
                    result["image_path"],
                    result.get("annotated_path", ""),
                    result.get("preprocess_mode", "none"),
                    result.get("seg_version", "v2"),
                    result.get("ocr_model", ""),
                    result.get("raw_ocr_text", ""),
                    json.dumps(result.get("ocr_lines", []), ensure_ascii=False),
                    float(result.get("mean_ocr_confidence", 0.0)),
                    float(comp.get("score", 0.0)),
                    comp.get("status", "INCOMPLETE"),
                    json.dumps(comp, ensure_ascii=False),
                    result.get("review_status", "pending_review"),
                    result.get("reviewer_notes", ""),
                    now,
                    now,
                ),
            )
            rx_id = int(cur.lastrowid)
            for item in result.get("medicines", []):
                conn.execute(
                    """
                    INSERT INTO prescription_items
                    (prescription_id, line_number, original_medicine, medicine_name,
                     matched_medicine_id, matched_name, match_score, match_status,
                     dosage, frequency, frequency_meaning, duration, source_line,
                     ocr_confidence, overall_confidence, risk_level, flags_json, manually_corrected, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rx_id,
                        int(item.get("line_number", 0)),
                        item.get("original_medicine", item.get("medicine", "")),
                        item.get("medicine", ""),
                        item.get("matched_medicine_id"),
                        item.get("matched_name", ""),
                        float(item.get("match_score", 0.0)),
                        item.get("match_status", "UNVERIFIED"),
                        item.get("dosage", ""),
                        item.get("frequency", ""),
                        item.get("frequency_meaning", ""),
                        item.get("duration", ""),
                        item.get("source_line", ""),
                        float(item.get("ocr_confidence", 0.0)),
                        float(item.get("overall_confidence", 0.0)),
                        item.get("risk_level", "HIGH"),
                        json.dumps(item.get("flags", []), ensure_ascii=False),
                        int(bool(item.get("manually_corrected", False))),
                        now,
                    ),
                )
            return rx_id

    def get_prescription(self, rx_uid: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM prescriptions WHERE rx_uid = ?", (rx_uid,)).fetchone()
            if not row:
                return None
            rx = dict(row)
            rx["ocr_lines"] = json.loads(rx.get("ocr_lines_json") or "[]")
            rx["completeness"] = json.loads(rx.get("completeness_details_json") or "{}")
            items = conn.execute(
                "SELECT * FROM prescription_items WHERE prescription_id = ? ORDER BY id ASC",
                (rx["id"],),
            ).fetchall()
            rx["items"] = []
            for it in items:
                d = dict(it)
                d["flags"] = json.loads(d.get("flags_json") or "[]")
                rx["items"].append(d)
            audit = conn.execute(
                "SELECT * FROM correction_audit_log WHERE prescription_id = ? ORDER BY id DESC LIMIT 100",
                (rx["id"],),
            ).fetchall()
            rx["audit_log"] = [dict(a) for a in audit]
            return rx

    def list_prescriptions(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT p.*,
                       (SELECT COUNT(*) FROM prescription_items pi WHERE pi.prescription_id = p.id) AS item_count,
                       (SELECT COUNT(*) FROM prescription_items pi WHERE pi.prescription_id = p.id AND pi.match_status = 'VERIFIED') AS verified_count,
                       (SELECT COUNT(*) FROM prescription_items pi WHERE pi.prescription_id = p.id AND pi.risk_level = 'HIGH') AS flagged_count
                FROM prescriptions p
                ORDER BY p.id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def update_prescription_items(
        self,
        rx_uid: str,
        new_items: List[Dict[str, Any]],
        completeness: Dict[str, Any],
        review_status: str = "verified",
        reviewer_notes: str = "",
        raw_ocr_text: Optional[str] = None,
    ) -> bool:
        now = _now()
        with self.connect() as conn:
            row = conn.execute("SELECT id, raw_ocr_text FROM prescriptions WHERE rx_uid = ?", (rx_uid,)).fetchone()
            if not row:
                return False
            rx_id = row["id"]
            old_items = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM prescription_items WHERE prescription_id = ? ORDER BY id ASC",
                    (rx_id,),
                ).fetchall()
            ]
            old_by_id = {str(x["id"]): x for x in old_items}

            conn.execute("DELETE FROM prescription_items WHERE prescription_id = ?", (rx_id,))
            for it in new_items:
                old_row = old_by_id.get(str(it.get("id", "")))
                changed = False
                if old_row:
                    for fld in ("medicine_name", "dosage", "frequency", "duration"):
                        ov = str(old_row.get(fld) or "").strip()
                        nv = str(it.get(fld if fld != "medicine_name" else "medicine", it.get(fld, "")) or "").strip()
                        if ov != nv:
                            changed = True
                            conn.execute(
                                """
                                INSERT INTO correction_audit_log
                                (prescription_id, item_id, field_name, old_value, new_value, corrected_at)
                                VALUES (?, ?, ?, ?, ?, ?)
                                """,
                                (rx_id, old_row["id"], fld, ov, nv, now),
                            )
                else:
                    changed = True
                    conn.execute(
                        """
                        INSERT INTO correction_audit_log
                        (prescription_id, item_id, field_name, old_value, new_value, corrected_at)
                        VALUES (?, NULL, 'added_item', '', ?, ?)
                        """,
                        (rx_id, str(it.get("medicine_name", "")), now),
                    )
                med_name = (it.get("medicine_name") or it.get("medicine") or "").strip()
                if not med_name:
                    continue
                conn.execute(
                    """
                    INSERT INTO prescription_items
                    (prescription_id, line_number, original_medicine, medicine_name,
                     matched_medicine_id, matched_name, match_score, match_status,
                     dosage, frequency, frequency_meaning, duration, source_line,
                     ocr_confidence, overall_confidence, risk_level, flags_json, manually_corrected, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rx_id,
                        int(it.get("line_number", 0)),
                        it.get("original_medicine") or (old_row["original_medicine"] if old_row else med_name),
                        med_name,
                        it.get("matched_medicine_id"),
                        it.get("matched_name", ""),
                        float(it.get("match_score", 0.0)),
                        it.get("match_status", "UNVERIFIED"),
                        (it.get("dosage") or "").strip(),
                        (it.get("frequency") or "").strip(),
                        (it.get("frequency_meaning") or "").strip(),
                        (it.get("duration") or "").strip(),
                        (it.get("source_line") or "").strip(),
                        float(it.get("ocr_confidence", old_row["ocr_confidence"] if old_row else 1.0)),
                        float(it.get("overall_confidence", 0.0)),
                        it.get("risk_level", "MEDIUM"),
                        json.dumps(it.get("flags", []), ensure_ascii=False),
                        int(bool(changed or it.get("manually_corrected") or (old_row and old_row["manually_corrected"]))),
                        now,
                    ),
                )

            if raw_ocr_text is not None:
                conn.execute(
                    """
                    UPDATE prescriptions
                    SET raw_ocr_text = ?, completeness_score = ?, completeness_status = ?,
                        completeness_details_json = ?, review_status = ?, reviewer_notes = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        raw_ocr_text,
                        float(completeness.get("score", 0.0)),
                        completeness.get("status", "INCOMPLETE"),
                        json.dumps(completeness, ensure_ascii=False),
                        review_status,
                        reviewer_notes,
                        now,
                        rx_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE prescriptions
                    SET completeness_score = ?, completeness_status = ?,
                        completeness_details_json = ?, review_status = ?, reviewer_notes = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        float(completeness.get("score", 0.0)),
                        completeness.get("status", "INCOMPLETE"),
                        json.dumps(completeness, ensure_ascii=False),
                        review_status,
                        reviewer_notes,
                        now,
                        rx_id,
                    ),
                )
        return True

    def delete_prescription(self, rx_uid: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM prescriptions WHERE rx_uid = ?", (rx_uid,))
            return cur.rowcount > 0


if __name__ == "__main__":
    db = MedicineDatabase()
    print(f"Medicine DB initialized at {db.db_path} with {db.count_medicines()} medicines.")
