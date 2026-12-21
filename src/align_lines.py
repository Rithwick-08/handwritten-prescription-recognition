"""Line alignment tool: pair each detected line crop with its true text (for fine-tuning and line-level scoring).

Save as src/align_lines.py. Steps before using it (run from the project root):
    python src/run_preprocess.py --mode none --lines
    python src/baseline_trocr.py --splits train val --preprocess none --small      (gives the tool its suggestions)
Then:
    python src/align_lines.py                      # train + validation images, opens http://127.0.0.1:5001
    python src/align_lines.py --splits train       # only training images
    python src/align_lines.py --stats              # progress and counts, then exit

For every crop you choose:  aligned (the crop shows exactly the text typed in the box)  or  skip
(printed text, a fragment, a blurred crop, anything you cannot match exactly).
The model's reading is shown only to help you; suggestions are NOT trusted until you save the page.

Reads   data/processed/<mode>/lines_index.csv, manifest.csv, lines/*.png, rx_XXX.png
        data/annotations/transcriptions.csv, results/baseline/<mode>/predictions.csv (optional)
Writes  data/annotations/line_pairs.csv          one row per crop you reviewed
        data/annotations/line_pairs_status.csv   which images are finished
Use only text that is really visible in the crop. Remove [?] and [PII] words, or skip the crop.
Do not align test images until the final evaluation. Everything stays on your computer.
"""
import argparse
import csv
import difflib
import os
import re
from datetime import datetime
from pathlib import Path

import cv2
from flask import Flask, Response, abort, redirect, render_template_string, request, send_file, url_for

ROOT = Path(__file__).resolve().parent.parent
TR_CSV = ROOT / "data" / "annotations" / "transcriptions.csv"
PAIRS = ROOT / "data" / "annotations" / "line_pairs.csv"
STATUS = ROOT / "data" / "annotations" / "line_pairs_status.csv"
PAIR_COLS = ["line_id", "image_id", "split", "crop_path", "status", "text", "has_markers", "updated"]
STATUS_COLS = ["image_id", "split", "n_crops", "n_aligned", "updated"]
SUGGEST_MIN = 0.35            # minimum similarity for a suggestion (the pretrained model is weak, so this is low)
CFG = {"mode": "none", "splits": ["train", "val"]}

app = Flask(__name__)


# ------------------------------------------------------------------ data helpers
def read_csv(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, cols, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def proc_dir():
    return ROOT / "data" / "processed" / CFG["mode"]


def load_crops():
    """image_id -> list of crop rows (reading order), limited to the chosen splits."""
    manifest = {r["image_id"]: r for r in read_csv(proc_dir() / "manifest.csv")}
    out = {}
    for r in read_csv(proc_dir() / "lines_index.csv"):
        m = manifest.get(r["image_id"])
        if m and m["split"] in CFG["splits"]:
            r["split"] = m["split"]
            out.setdefault(r["image_id"], []).append(r)
    for rows in out.values():
        rows.sort(key=lambda r: int(r["line_no"]))
    return out


def load_predictions():
    path = ROOT / "results" / "baseline" / CFG["mode"] / "predictions.csv"
    return {f"{r['image_id']}_line_{int(r['line']):03d}": r["text"] for r in read_csv(path)}


def ref_lines(image_id):
    for r in read_csv(TR_CSV):
        if r["image_id"] == image_id:
            return [l.strip() for l in r["text"].split("\n") if l.strip()]
    return []


def clean(s):
    return re.sub(r"\s+", " ", s.replace("[PII]", " ").replace("[?]", " ")).strip().lower()


def suggest(crops, preds, refs):
    """Greedy one-to-one matching of crops to annotated lines by text similarity. Returns {line_id: ref_index}."""
    scored = []
    for c in crops:
        p = clean(preds.get(c["line_id"], ""))
        if len(p) < 2:
            continue
        for j, r in enumerate(refs):
            rr = clean(r)
            if rr:
                scored.append((difflib.SequenceMatcher(None, p, rr).ratio(), c["line_id"], j))
    scored.sort(reverse=True)
    used_c, used_r, out = set(), set(), {}
    for s, lid, j in scored:
        if s < SUGGEST_MIN:
            break
        if lid in used_c or j in used_r:
            continue
        used_c.add(lid)
        used_r.add(j)
        out[lid] = j
    return out


def status_map():
    return {r["image_id"]: r for r in read_csv(STATUS)}


# ------------------------------------------------------------------ pages
PAGE = """
<!doctype html><html><head><meta charset="utf-8"><title>{{ image_id }} - align lines</title>
<style>
 body{font-family:Segoe UI,Arial,sans-serif;margin:0;background:#f4f5f7;color:#1c1e21}
 header{background:#1f3a5f;color:#fff;padding:8px 16px;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
 header a{color:#cfe0ff} .badge{background:#fff;color:#1f3a5f;border-radius:10px;padding:1px 9px;font-size:13px}
 main{display:grid;grid-template-columns:minmax(300px,0.8fr) 1.6fr;gap:12px;padding:12px}
 .left{background:#fff;border:1px solid #c8cdd3;padding:8px;height:calc(100vh - 90px);overflow:auto}
 .left img{width:100%} .refs{font-family:Consolas,monospace;font-size:13px;margin-top:8px}
 .right{background:#fff;border:1px solid #c8cdd3;padding:8px;height:calc(100vh - 90px);overflow:auto}
 table{border-collapse:collapse;width:100%} td,th{border-bottom:1px solid #e3e6ea;padding:4px;font-size:13px;vertical-align:middle}
 td img{max-width:340px;max-height:60px;display:block;border:1px solid #ddd}
 tr.sug{background:#fff8d6} input[type=text]{width:100%;box-sizing:border-box;font-family:Consolas,monospace}
 .pred{color:#777;font-family:Consolas,monospace;max-width:200px} button{padding:6px 14px;margin:6px 6px 0 0;cursor:pointer}
 .saved{color:#0a7a2f;font-weight:600} select{max-width:170px}
</style></head><body>
<header><b>{{ image_id }}</b><span class="badge">{{ split }}</span>
 <span>image {{ pos }} of {{ total }} | finished {{ done }}</span>
 <a href="{{ url_for('list_page') }}">all images</a>
 {% if prev_id %}<a href="{{ url_for('item_page', image_id=prev_id) }}">&larr; previous</a>{% endif %}
 {% if next_id %}<a href="{{ url_for('item_page', image_id=next_id) }}">next &rarr;</a>{% endif %}
 {% if saved %}<span class="saved">saved</span>{% endif %}</header>
<main>
 <div class="left"><img src="{{ url_for('overlay', image_id=image_id) }}">
  <div class="refs"><b>Your transcription</b><br>{% for r in refs %}{{ loop.index }}: {{ r }}<br>{% endfor %}</div></div>
 <form class="right" method="post" action="{{ url_for('save', image_id=image_id) }}">
  <div style="font-size:13px;margin-bottom:6px">Yellow rows are suggestions: check each one. Choose <b>aligned</b> only if the typed text is exactly what the crop shows.
   Use <b>skip</b> for printed text, fragments or anything unclear. Remove [?] and [PII].</div>
  <input type="hidden" name="n" value="{{ rows|length }}">
  <table><tr><th>#</th><th>crop</th><th>model reading</th><th>status</th><th>text in the crop</th><th>fill from</th></tr>
  {% for r in rows %}<tr class="{{ 'sug' if r.sug else '' }}">
   <td>{{ r.no }}<input type="hidden" name="lid_{{ loop.index0 }}" value="{{ r.lid }}"></td>
   <td><img src="{{ url_for('crop', line_id=r.lid) }}"></td>
   <td class="pred">{{ r.pred }}</td>
   <td><select name="status_{{ loop.index0 }}" id="st{{ loop.index0 }}">
     <option value="aligned" {{ 'selected' if r.status=='aligned' else '' }}>aligned</option>
     <option value="skip" {{ 'selected' if r.status!='aligned' else '' }}>skip</option></select></td>
   <td><input type="text" name="text_{{ loop.index0 }}" id="tx{{ loop.index0 }}" value="{{ r.text }}"></td>
   <td><select onchange="fillFrom(this,{{ loop.index0 }})"><option value="">-</option>
     {% for t in refs %}<option value="{{ t }}">{{ loop.index }}: {{ t[:22] }}</option>{% endfor %}</select></td></tr>{% endfor %}
  </table>
  <button name="action" value="save">Save</button>
  <button name="action" value="next" style="font-weight:700">Save &amp; next image</button>
 </form></main>
<script>function fillFrom(sel,k){if(!sel.value)return;document.getElementById('tx'+k).value=sel.value;
 document.getElementById('st'+k).value='aligned';sel.value='';}</script></body></html>
"""

LIST = """
<!doctype html><html><head><meta charset="utf-8"><title>Line alignment progress</title>
<style>body{font-family:Segoe UI,Arial,sans-serif;margin:20px}table{border-collapse:collapse}
td,th{border:1px solid #c8cdd3;padding:3px 10px;font-size:14px}th{background:#1f3a5f;color:#fff}.done{background:#dff3df}</style></head><body>
<h2>Line alignment progress</h2><p>{{ summary }} | <a href="{{ url_for('index') }}">go to next unfinished image</a></p>
<table><tr><th>image</th><th>split</th><th>crops</th><th>aligned</th><th>status</th></tr>
{% for i in items %}<tr class="{{ 'done' if i.done else '' }}"><td><a href="{{ url_for('item_page', image_id=i.id) }}">{{ i.id }}</a></td>
<td>{{ i.split }}</td><td>{{ i.n }}</td><td>{{ i.aligned }}</td><td>{{ 'finished' if i.done else 'to do' }}</td></tr>{% endfor %}</table></body></html>
"""


def ordered_ids(crops):
    return sorted(crops, key=lambda i: ({"train": 0, "val": 1, "test": 2}.get(crops[i][0]["split"], 3), i))


@app.route("/")
def index():
    crops, st = load_crops(), status_map()
    for i in ordered_ids(crops):
        if i not in st:
            return redirect(url_for("item_page", image_id=i))
    return redirect(url_for("list_page"))


@app.route("/list")
def list_page():
    crops, st = load_crops(), status_map()
    items = [{"id": i, "split": crops[i][0]["split"], "n": len(crops[i]), "done": i in st,
              "aligned": st[i]["n_aligned"] if i in st else ""} for i in ordered_ids(crops)]
    pairs = [r for r in read_csv(PAIRS) if r["status"] == "aligned" and r["image_id"] in crops]
    summary = f"{sum(i['done'] for i in items)}/{len(items)} images finished | {len(pairs)} aligned pairs so far"
    return render_template_string(LIST, items=items, summary=summary)


@app.route("/item/<image_id>")
def item_page(image_id):
    crops, st = load_crops(), status_map()
    if image_id not in crops:
        abort(404)
    ids = ordered_ids(crops)
    k = ids.index(image_id)
    refs, preds = ref_lines(image_id), load_predictions()
    saved_rows = {r["line_id"]: r for r in read_csv(PAIRS) if r["image_id"] == image_id}
    sug = suggest(crops[image_id], preds, refs) if image_id not in st else {}
    rows = []
    for c in crops[image_id]:
        lid = c["line_id"]
        if lid in saved_rows:
            s = saved_rows[lid]
            rows.append({"lid": lid, "no": c["line_no"], "pred": preds.get(lid, ""), "status": s["status"],
                         "text": s["text"], "sug": False})
        elif lid in sug:
            rows.append({"lid": lid, "no": c["line_no"], "pred": preds.get(lid, ""), "status": "aligned",
                         "text": refs[sug[lid]], "sug": True})
        else:
            rows.append({"lid": lid, "no": c["line_no"], "pred": preds.get(lid, ""), "status": "skip", "text": "", "sug": False})
    return render_template_string(
        PAGE, image_id=image_id, split=crops[image_id][0]["split"], pos=k + 1, total=len(ids), done=len(st),
        prev_id=ids[k - 1] if k > 0 else None, next_id=ids[k + 1] if k + 1 < len(ids) else None,
        refs=refs, rows=rows, saved=request.args.get("saved"))


@app.route("/crop/<line_id>")
def crop(line_id):
    for r in read_csv(proc_dir() / "lines_index.csv"):
        if r["line_id"] == line_id:
            p = ROOT / r["crop_path"]
            if p.exists():
                return send_file(p)
    abort(404)


@app.route("/overlay/<image_id>")
def overlay(image_id):
    crops = load_crops()
    if image_id not in crops:
        abort(404)
    page = cv2.imread(str(ROOT / crops[image_id][0]["processed_image"]), cv2.IMREAD_GRAYSCALE)
    if page is None:
        abort(404)
    img = cv2.cvtColor(page, cv2.COLOR_GRAY2BGR)
    t = max(2, img.shape[1] // 500)
    for c in crops[image_id]:
        x, y, w, h = (int(c[k]) for k in ("x", "y", "w", "h"))
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), t)
        cv2.putText(img, c["line_no"], (x + 4, y + 10 * t + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * t, (255, 0, 0), t)
    s = 1100.0 / img.shape[1]
    if s < 1:
        img = cv2.resize(img, (1100, int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", img)
    return Response(buf.tobytes(), mimetype="image/png")


@app.route("/save/<image_id>", methods=["POST"])
def save(image_id):
    crops = load_crops()
    if image_id not in crops:
        abort(404)
    valid = {c["line_id"]: c for c in crops[image_id]}
    now = datetime.now().isoformat(timespec="seconds")
    new, n_aligned = [], 0
    for k in range(int(request.form.get("n", 0))):
        lid = request.form.get(f"lid_{k}", "")
        if lid not in valid:
            continue
        text = " ".join(request.form.get(f"text_{k}", "").split())
        status = request.form.get(f"status_{k}", "skip")
        if status == "aligned" and not text:
            status = "skip"
        if status != "aligned":
            text = ""
        n_aligned += status == "aligned"
        new.append({"line_id": lid, "image_id": image_id, "split": valid[lid]["split"], "crop_path": valid[lid]["crop_path"],
                    "status": status, "text": text, "has_markers": "yes" if ("[?]" in text or "[PII]" in text) else "no",
                    "updated": now})
    old = [r for r in read_csv(PAIRS) if r["image_id"] != image_id]
    write_csv(PAIRS, PAIR_COLS, sorted(old + new, key=lambda r: r["line_id"]))
    st = status_map()
    st[image_id] = {"image_id": image_id, "split": crops[image_id][0]["split"], "n_crops": len(new),
                    "n_aligned": n_aligned, "updated": now}
    write_csv(STATUS, STATUS_COLS, [st[k] for k in sorted(st)])
    if request.form.get("action") == "next":
        for i in ordered_ids(crops):
            if i not in st:
                return redirect(url_for("item_page", image_id=i, saved=1))
        return redirect(url_for("list_page"))
    return redirect(url_for("item_page", image_id=image_id, saved=1))


def print_stats():
    pairs, st = read_csv(PAIRS), read_csv(STATUS)
    print(f"Images finished: {len(st)}")
    for s in ("train", "val", "test"):
        p = [r for r in pairs if r["split"] == s]
        a = [r for r in p if r["status"] == "aligned"]
        m = [r for r in a if r["has_markers"] == "yes"]
        print(f"  {s:<5} images {sum(1 for r in st if r['split'] == s):>3} | reviewed crops {len(p):>4} | "
              f"aligned {len(a):>4} | with [?]/[PII] markers {len(m):>3} | usable {len(a) - len(m):>4}")


def main():
    ap = argparse.ArgumentParser(description="Pair line crops with their true text. Local tool, opens in your browser.")
    ap.add_argument("--mode", default="none", help="preprocessing mode folder to use (default: none)")
    ap.add_argument("--splits", nargs="+", choices=["train", "val", "test"], default=["train", "val"],
                    help="which images to align (default: train val). Leave test for the final evaluation.")
    ap.add_argument("--port", type=int, default=5001, help="local port (default 5001)")
    ap.add_argument("--stats", action="store_true", help="print progress and exit")
    args = ap.parse_args()
    CFG["mode"], CFG["splits"] = args.mode, args.splits
    if args.stats:
        print_stats()
        return
    if not (proc_dir() / "lines_index.csv").exists():
        raise SystemExit(f"Missing {proc_dir() / 'lines_index.csv'}. Run first:\n"
                         f"  python src/run_preprocess.py --mode {args.mode} --lines")
    if "test" in args.splits:
        print("WARNING: aligning test images. Do this only for the final evaluation, never to tune anything.")
    if not (ROOT / "results" / "baseline" / args.mode / "predictions.csv").exists():
        print("Note: no predictions.csv found, so there will be no suggestions. For suggestions run:\n"
              f"  python src/baseline_trocr.py --splits train val --preprocess {args.mode} --small")
    print(f"Open http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    app.run(host="127.0.0.1", port=args.port, debug=False)


if __name__ == "__main__":
    main()