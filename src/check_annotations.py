"""Checks the annotation files for gaps and mistakes.

Run from the project root:   python src/check_annotations.py
Reads   data/splits/split.csv, data/annotations/transcriptions.csv, data/annotations/fields.csv
Writes  results/annotation_check.txt  (also printed on screen)
"""
import csv
import re
from collections import Counter
from pathlib import Path

try:
    from rapidfuzz import fuzz
except ImportError:          # simple fallback if rapidfuzz is not installed yet
    fuzz = None

ROOT = Path(__file__).resolve().parent.parent
SPLIT = ROOT / "data" / "splits" / "split.csv"
TR = ROOT / "data" / "annotations" / "transcriptions.csv"
FIELDS = ROOT / "data" / "annotations" / "fields.csv"
REPORT = ROOT / "results" / "annotation_check.txt"

PHONE = re.compile(r"\d[\d\s\-]{7,}\d")
EMAIL = re.compile(r"\S+@\S+")
URL = re.compile(r"(https?://|www\.)", re.I)


def read(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _tokens(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).split()


def appears(value, text):
    """True if the field value is (approximately) present in the transcription.
    Line breaks, punctuation and case are ignored; small spelling differences are allowed."""
    vt, tt = _tokens(value), _tokens(text)
    if not vt:
        return True
    joined_t, joined_v = " ".join(tt), " ".join(vt)
    if joined_v in joined_t:
        return True
    if fuzz and fuzz.partial_ratio(joined_v, joined_t) >= 80:
        return True
    # token fallback: most value words must have a close match somewhere in the text
    import difflib
    hits = sum(1 for w in vt if w in tt or difflib.get_close_matches(w, tt, n=1, cutoff=0.75))
    return hits / len(vt) >= 0.7


out = []
def say(s=""):
    out.append(s)
    print(s)


split = read(SPLIT)
tr = {r["image_id"]: r for r in read(TR)}
fields = read(FIELDS)
fields_by = {}
for r in fields:
    fields_by.setdefault(r["image_id"], []).append(r)

say("ANNOTATION CHECK")
say("=" * 60)
if not split:
    say("ERROR: data/splits/split.csv not found or empty.")
if not tr:
    say("ERROR: data/annotations/transcriptions.csv not found or empty.")

ids = [r["image_id"] for r in split]
split_of = {r["image_id"]: r["split"] for r in split}
problems = 0

# 1. coverage and status
missing = [i for i in ids if i not in tr]
todo = [i for i in ids if i in tr and tr[i]["status"] == "todo"]
extra = [i for i in tr if i not in split_of]
counts = Counter(tr[i]["status"] for i in ids if i in tr)
say(f"Images in split: {len(ids)}")
say(f"Status counts: done={counts['done']}  unreadable={counts['unreadable']}  todo={counts['todo']}  no row yet={len(missing)}")
for s in ("val", "test", "train"):
    members = [i for i in ids if split_of[i] == s]
    d = sum(1 for i in members if i in tr and tr[i]["status"] == "done")
    say(f"  {s:<5} done {d}/{len(members)}")
if missing:
    problems += 1; say(f"\nNo annotation row yet ({len(missing)}): {', '.join(missing)}")
if todo:
    problems += 1; say(f"\nStill marked todo ({len(todo)}): {', '.join(todo)}")
if extra:
    problems += 1; say(f"\nAnnotated but not in the split ({len(extra)}): {', '.join(extra)}")

# 2. transcription content
say("\nTRANSCRIPTION CHECKS")
bad = []
for i in ids:
    r = tr.get(i)
    if not r:
        continue
    text = r["text"]
    lines = [l for l in text.split("\n") if l.strip()]
    if r["status"] == "done" and not lines:
        bad.append((i, "marked done but the text is empty"))
    if r["status"] == "unreadable" and lines:
        bad.append((i, "marked unreadable but has text (check status)"))
    if PHONE.search(text):
        bad.append((i, "possible phone/ID number in text, replace with [PII]"))
    if EMAIL.search(text) or URL.search(text):
        bad.append((i, "possible email or web address in text"))
    if lines and text.count("[?]") > 0.4 * max(1, len(text.split())):
        bad.append((i, "more than 40% of words are [?], consider status unreadable"))
for i, why in bad:
    say(f"  {i}: {why}")
if not bad:
    say("  no problems found")
problems += len(bad)

# 3. field checks
say("\nFIELD CHECKS")
fb = []
for i in ids:
    r = tr.get(i)
    if not r or r["status"] != "done":
        continue
    rows = fields_by.get(i, [])
    if not rows:
        fb.append((i, "done but no field rows (fine if the image has no medicine lines)"))
    for f in rows:
        if not f["medicine"].strip() and any(f[k].strip() for k in ("dosage", "frequency", "duration")):
            fb.append((i, f"row {f['row']} has dosage/frequency/duration but no medicine name"))
        for k in ("medicine", "dosage", "frequency", "duration"):
            if f[k].strip() and not appears(f[k], r["text"]):
                fb.append((i, f"row {f['row']} {k} '{f[k]}' not found in the transcription"))
orphan = [i for i in fields_by if i not in tr or tr[i]["status"] == "unreadable"]
for i in orphan:
    fb.append((i, "has field rows but no usable transcription"))
for i, why in fb:
    say(f"  {i}: {why}")
if not fb:
    say("  no problems found")
problems += sum(1 for _, w in fb if not w.startswith("done but no field rows"))

# 4. overview
say("\nOVERVIEW")
done_ids = [i for i in ids if i in tr and tr[i]["status"] == "done"]
n_lines = sum(len([l for l in tr[i]["text"].split("\n") if l.strip()]) for i in done_ids)
n_chars = sum(len(tr[i]["text"].replace("\n", " ")) for i in done_ids)
say(f"  done images: {len(done_ids)} | transcribed lines: {n_lines} | characters: {n_chars}")
say(f"  medicine rows in fields.csv: {len(fields)}")

say("\n" + ("READY: no blocking problems found." if problems == 0
            else f"{problems} item(s) above to look at (the 'done but no field rows' notes are only hints)."))

REPORT.parent.mkdir(parents=True, exist_ok=True)
REPORT.write_text("\n".join(out), encoding="utf-8")
print(f"\nSaved: {REPORT}")