"""Local annotation tool for the prescription project.

Save as  src/annotate.py  and run from the project root:
    pip install flask
    python src/annotate.py
Then open http://127.0.0.1:5000 in your browser.

It reads   data/metadata.csv, data/splits/split.csv, data/images/rx_XXX.jpg
It writes  data/annotations/transcriptions.csv   (one row per image)
           data/annotations/fields.csv           (one row per medicine line)
Everything stays on your computer (the server listens on 127.0.0.1 only).
"""
import csv
import os
from datetime import datetime
from pathlib import Path

from flask import Flask, abort, redirect, render_template_string, request, send_file, url_for

ROOT = Path(__file__).resolve().parent.parent
META = ROOT / "data" / "metadata.csv"
SPLIT = ROOT / "data" / "splits" / "split.csv"
IMG_DIR = ROOT / "data" / "images"
OUT_DIR = ROOT / "data" / "annotations"
TR_CSV = OUT_DIR / "transcriptions.csv"
FIELD_CSV = OUT_DIR / "fields.csv"

TR_COLS = ["image_id", "split", "status", "text", "notes", "updated"]
FIELD_COLS = ["image_id", "row", "medicine", "dosage", "frequency", "duration"]
STATUSES = ["todo", "done", "unreadable"]
ORDER = {"val": 0, "test": 1, "train": 2}   # validation and test first (needed for the baseline)

app = Flask(__name__)


# ---------- data helpers ----------
def read_csv(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, cols, rows):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def load_items():
    meta = {r["image_id"]: r for r in read_csv(META)}
    items = []
    for r in read_csv(SPLIT):
        m = meta.get(r["image_id"], {})
        items.append({
            "image_id": r["image_id"], "split": r["split"],
            "quality": m.get("quality", ""), "issues": m.get("issues", ""),
            "language": m.get("language_notes", ""),
        })
    items.sort(key=lambda x: (ORDER.get(x["split"], 9), x["image_id"]))
    return items


def load_tr():
    return {r["image_id"]: r for r in read_csv(TR_CSV)}


def status_of(tr, image_id):
    return tr.get(image_id, {}).get("status", "todo") or "todo"


def next_todo(items, tr, after=None):
    ids = [i["image_id"] for i in items]
    start = ids.index(after) + 1 if after in ids else 0
    for i in ids[start:] + ids[:start]:
        if status_of(tr, i) == "todo" and i != after:
            return i
    return None


# ---------- pages ----------
PAGE = """
<!doctype html><html><head><meta charset="utf-8"><title>{{ item.image_id }} - annotate</title>
<style>
 body{font-family:Segoe UI,Arial,sans-serif;margin:0;background:#f4f5f7;color:#1c1e21}
 header{background:#1f3a5f;color:#fff;padding:8px 16px;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
 header a{color:#cfe0ff} .badge{background:#fff;color:#1f3a5f;border-radius:10px;padding:1px 9px;font-size:13px}
 main{display:grid;grid-template-columns:1.1fr 1fr;gap:12px;padding:12px}
 #imgbox{background:#fff;border:1px solid #c8cdd3;height:calc(100vh - 110px);overflow:auto}
 #imgbox img{width:100%;cursor:zoom-in;display:block} #imgbox img.zoom{width:220%;cursor:zoom-out}
 form{background:#fff;border:1px solid #c8cdd3;padding:12px;height:calc(100vh - 134px);overflow:auto}
 label{font-weight:600;font-size:14px;display:block;margin:8px 0 3px}
 textarea{width:100%;box-sizing:border-box;font-family:Consolas,monospace;font-size:15px}
 input[type=text]{width:100%;box-sizing:border-box;padding:3px}
 table{width:100%;border-collapse:collapse} td,th{padding:2px;font-size:13px;text-align:left}
 button{padding:6px 14px;margin:6px 6px 0 0;cursor:pointer}
 .meta{font-size:13px;color:#555} details{margin-top:8px;font-size:13px} .saved{color:#0a7a2f;font-weight:600}
</style></head><body>
<header>
 <b>{{ item.image_id }}</b><span class="badge">{{ item.split }}</span>
 <span>{{ pos }} of {{ total }} | done {{ done }}</span>
 <a href="{{ url_for('list_page') }}">all images</a>
 {% if prev_id %}<a href="{{ url_for('item_page', image_id=prev_id) }}">&larr; previous</a>{% endif %}
 {% if next_id %}<a href="{{ url_for('item_page', image_id=next_id) }}">next &rarr;</a>{% endif %}
 {% if saved %}<span class="saved">saved</span>{% endif %}
</header>
<main>
 <div id="imgbox"><img id="im" src="{{ url_for('image', image_id=item.image_id) }}" onclick="this.classList.toggle('zoom')"></div>
 <form method="post" action="{{ url_for('save', image_id=item.image_id) }}" id="f">
  <div class="meta">Quality: {{ item.quality }} | Issues: {{ item.issues }}<br>{{ item.language }}</div>
  <details><summary>Annotation rules (click to open)</summary><ol>
   <li>Type all <b>handwritten</b> text, one handwritten line per line, in reading order. Skip printed text.</li>
   <li>Replace patient name, address, phone and ID numbers with <code>[PII]</code>.</li>
   <li>Write exactly what you see: keep spelling mistakes and abbreviations (BD, TDS, tab). Do not correct or expand.</li>
   <li>Unreadable word: <code>[?]</code>. Guessed word: the guess followed by <code>[?]</code>. Ignore crossed-out text.</li>
   <li>Fields table: one row per medicine, copied as written. Medicine = name only (no Tab/Syp/Cap). Leave blank if not written. Do not infer.</li>
   <li>Status: <b>done</b> when finished; <b>unreadable</b> if you cannot read it at all; leave <b>todo</b> to come back later.</li></ol></details>
  <label>Status</label>
  <select name="status">{% for s in statuses %}<option value="{{ s }}" {{ 'selected' if s==status else '' }}>{{ s }}</option>{% endfor %}</select>
  <label>Transcription (handwritten text, one line per line)</label>
  <textarea name="text" rows="11">{{ text }}</textarea>
  <label>Fields (one row per medicine)</label>
  <table id="ft"><tr><th>Medicine</th><th>Dosage</th><th>Frequency</th><th>Duration</th></tr>
  {% for r in rows %}<tr>
   <td><input type="text" name="medicine" value="{{ r.medicine }}"></td>
   <td><input type="text" name="dosage" value="{{ r.dosage }}"></td>
   <td><input type="text" name="frequency" value="{{ r.frequency }}"></td>
   <td><input type="text" name="duration" value="{{ r.duration }}"></td></tr>{% endfor %}
  </table>
  <button type="button" onclick="addRow()">+ add medicine row</button>
  <label>Notes</label><input type="text" name="notes" value="{{ notes }}">
  <div><button name="action" value="save">Save</button>
       <button name="action" value="next" style="font-weight:700">Save &amp; next to-do (Ctrl+Enter)</button></div>
 </form>
</main>
<script>
 function addRow(){var t=document.getElementById('ft');var r=t.insertRow(-1);
  ['medicine','dosage','frequency','duration'].forEach(function(n){var c=r.insertCell(-1);
   c.innerHTML='<input type="text" name="'+n+'">';});}
 document.addEventListener('keydown',function(e){if(e.ctrlKey&&e.key==='Enter'){
  var b=document.createElement('input');b.type='hidden';b.name='action';b.value='next';
  document.getElementById('f').appendChild(b);document.getElementById('f').submit();}});
</script></body></html>
"""

LIST = """
<!doctype html><html><head><meta charset="utf-8"><title>Annotation progress</title>
<style>body{font-family:Segoe UI,Arial,sans-serif;margin:20px}table{border-collapse:collapse}
td,th{border:1px solid #c8cdd3;padding:3px 10px;font-size:14px}th{background:#1f3a5f;color:#fff}
.done{background:#dff3df}.unreadable{background:#fde2e2}</style></head><body>
<h2>Annotation progress</h2>
<p>{% for s,(d,t) in summary.items() %}<b>{{ s }}</b>: {{ d }}/{{ t }} done &nbsp; {% endfor %}
 | <a href="{{ url_for('index') }}">go to next to-do</a></p>
<table><tr><th>image</th><th>split</th><th>quality</th><th>status</th></tr>
{% for i in items %}<tr class="{{ i.status }}"><td><a href="{{ url_for('item_page', image_id=i.image_id) }}">{{ i.image_id }}</a></td>
<td>{{ i.split }}</td><td>{{ i.quality }}</td><td>{{ i.status }}</td></tr>{% endfor %}</table></body></html>
"""


@app.route("/")
def index():
    items, tr = load_items(), load_tr()
    target = next_todo(items, tr)
    return redirect(url_for("item_page", image_id=target)) if target else redirect(url_for("list_page"))


@app.route("/list")
def list_page():
    items, tr = load_items(), load_tr()
    summary = {}
    for it in items:
        it["status"] = status_of(tr, it["image_id"])
        d, t = summary.get(it["split"], (0, 0))
        summary[it["split"]] = (d + (it["status"] != "todo"), t + 1)
    return render_template_string(LIST, items=items, summary=summary)


@app.route("/item/<image_id>")
def item_page(image_id):
    items, tr = load_items(), load_tr()
    ids = [i["image_id"] for i in items]
    if image_id not in ids:
        abort(404)
    k = ids.index(image_id)
    rec = tr.get(image_id, {})
    rows = [r for r in read_csv(FIELD_CSV) if r["image_id"] == image_id] or [
        {"medicine": "", "dosage": "", "frequency": "", "duration": ""}]
    done = sum(1 for i in ids if status_of(tr, i) != "todo")
    return render_template_string(
        PAGE, item=items[k], pos=k + 1, total=len(ids), done=done,
        prev_id=ids[k - 1] if k > 0 else None, next_id=ids[k + 1] if k + 1 < len(ids) else None,
        statuses=STATUSES, status=rec.get("status", "todo") or "todo", text=rec.get("text", ""),
        notes=rec.get("notes", ""), rows=rows, saved=request.args.get("saved"))


@app.route("/img/<image_id>")
def image(image_id):
    p = IMG_DIR / f"{image_id}.jpg"
    if not p.exists():
        abort(404, f"{p} not found")
    return send_file(p)


@app.route("/save/<image_id>", methods=["POST"])
def save(image_id):
    items = load_items()
    meta = next((i for i in items if i["image_id"] == image_id), None)
    if meta is None:
        abort(404)
    text = "\n".join(l.rstrip() for l in request.form.get("text", "").replace("\r\n", "\n").split("\n")).strip("\n")
    tr = load_tr()
    tr[image_id] = {"image_id": image_id, "split": meta["split"], "status": request.form.get("status", "todo"),
                    "text": text, "notes": request.form.get("notes", "").strip(),
                    "updated": datetime.now().isoformat(timespec="seconds")}
    write_csv(TR_CSV, TR_COLS, [tr[k] for k in sorted(tr)])

    others = [r for r in read_csv(FIELD_CSV) if r["image_id"] != image_id]
    cols = [request.form.getlist(c) for c in ("medicine", "dosage", "frequency", "duration")]
    new = []
    for n, vals in enumerate(zip(*cols), start=1):
        vals = [v.strip() for v in vals]
        if any(vals):
            new.append(dict(zip(FIELD_COLS, [image_id, n] + vals)))
    write_csv(FIELD_CSV, FIELD_COLS, sorted(others + new, key=lambda r: (r["image_id"], int(r["row"]))))

    if request.form.get("action") == "next":
        tr = load_tr()
        target = next_todo(items, tr, after=image_id)
        if target:
            return redirect(url_for("item_page", image_id=target, saved=1))
        return redirect(url_for("list_page"))
    return redirect(url_for("item_page", image_id=image_id, saved=1))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)