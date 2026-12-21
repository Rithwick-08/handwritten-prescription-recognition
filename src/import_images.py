import csv
import hashlib
import shutil
from pathlib import Path

SRC = Path("data/raw")
DST = Path("data/images")
DST.mkdir(parents=True, exist_ok=True)

found = {p.name: p for p in SRC.rglob("*.jpg")}
ok = 0

with open("data/inventory.csv", newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        src = found.get(r["original_filename"])

        if src is None:
            print("MISSING:", r["original_filename"])
            continue

        if hashlib.sha256(src.read_bytes()).hexdigest() != r["sha256"]:
            print("HASH MISMATCH:", r["original_filename"])
            continue

        shutil.copy2(src, DST / f'{r["image_id"]}.jpg')
        ok += 1

print(f"Copied {ok} of 129 images")