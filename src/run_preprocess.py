"""Run Module 1 preprocessing on the dataset (run from the project root).

Examples
  python src/run_preprocess.py --mode enhance                 process all usable images
  python src/run_preprocess.py --mode full --lines            also cut and save text-line crops
  python src/run_preprocess.py --mode enhance --lines --splits val --limit 3     quick trial
  python src/run_preprocess.py --figure                       make the before/after figure only
  python src/run_preprocess.py --figure --examples rx_005 rx_023 rx_098
  python src/run_preprocess.py --report-only                  rewrite the report from existing outputs

Reads   data/metadata.csv, data/splits/split.csv, data/images/rx_XXX.jpg   (never modified)
Writes  data/processed/<mode>/rx_XXX.png                preprocessed page
        data/processed/<mode>/lines/rx_XXX_line_001.png  line crops (with --lines)
        data/processed/<mode>/manifest.csv               one row per image: status, reason, sizes, parameters
        data/processed/<mode>/lines_index.csv            one row per line crop: source image and box coordinates
        data/processed/<mode>/params.json                operations and parameters used
        results/preprocessing_report.md                  summary of all modes
        results/preprocessing_examples.png, results/line_crops_examples.png   (with --figure)
The existing split is only read: this script never creates or changes splits.
"""
import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from preprocess import MODES, PARAMS, crop_lines, edge_map, load_gray, run_mode, segment_lines

ROOT = Path(__file__).resolve().parent.parent
META = ROOT / "data" / "metadata.csv"
SPLIT = ROOT / "data" / "splits" / "split.csv"
IMG_DIR = ROOT / "data" / "images"
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

MANIFEST_COLS = ["image_id", "split", "source_path", "source_sha256", "status", "reason", "orig_w", "orig_h",
                 "mode", "out_path", "out_w", "out_h", "scale_to_processed", "skew_angle_deg",
                 "n_lines", "lines_saved", "params_hash", "processed_at"]
LINE_COLS = ["line_id", "image_id", "line_no", "crop_path", "x", "y", "w", "h", "crop_w", "crop_h",
             "processed_image", "mode", "skew_angle_deg"]
MANY_LINES = 40


# ------------------------------------------------------------------ small helpers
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
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def find_source(image_id):
    for ext in IMG_EXT:
        p = IMG_DIR / f"{image_id}{ext}"
        if p.exists():
            return p
    return None


def make_params(mode, threshold_method):
    p = deepcopy(PARAMS)
    if threshold_method:
        p["threshold"]["method"] = threshold_method
    return p


def params_hash(mode, params):
    blob = json.dumps({"mode": mode, "ops": MODES[mode], "params": params}, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


def load_dataset(splits, ids):
    """Images to process = images in the existing split.csv (which already excludes unusable images)."""
    if not SPLIT.exists():
        sys.exit("ERROR: data/splits/split.csv not found. Create the split first (src/make_split.py). "
                 "This script does not create splits.")
    rows = read_csv(SPLIT)
    if not rows:
        sys.exit("ERROR: data/splits/split.csv is empty.")
    known = {r["image_id"] for r in rows}
    if ids:
        bad = [i for i in ids if i not in known]
        if bad:
            sys.exit(f"ERROR: not in split.csv: {', '.join(bad)}")
    rows = [r for r in rows if r["split"] in splits and (not ids or r["image_id"] in ids)]
    return sorted(rows, key=lambda r: r["image_id"])


# ------------------------------------------------------------------ processing
def process_dataset(args):
    mode = args.mode
    params = make_params(mode, args.threshold_method if mode == "threshold" else None)
    ph = params_hash(mode, params)
    out_dir = PROC / mode
    lines_dir = out_dir / "lines"
    out_dir.mkdir(parents=True, exist_ok=True)

    todo = load_dataset(args.splits, args.ids)
    if args.limit:
        todo = todo[:args.limit]
    print(f"Mode: {mode} | images selected: {len(todo)} | line crops: {'yes' if args.lines else 'no'}")
    print("Operations:", " > ".join(MODES[mode]))

    manifest = {r["image_id"]: r for r in read_csv(out_dir / "manifest.csv")}
    lines_rows = read_csv(out_dir / "lines_index.csv")
    stats = {"processed": 0, "skipped (already up to date)": 0, "failed": 0, "missing": 0}
    t0 = time.time()

    for n, item in enumerate(todo, 1):
        iid, split = item["image_id"], item["split"]
        row = {c: "" for c in MANIFEST_COLS}
        row.update(image_id=iid, split=split, mode=mode, params_hash=ph,
                   processed_at=datetime.now().isoformat(timespec="seconds"))
        src = find_source(iid)
        if src is None:
            row.update(status="missing", reason="source image not found in data/images/")
            manifest[iid] = row
            stats["missing"] += 1
            print(f"[{n}/{len(todo)}] {iid}: MISSING source image")
            continue
        row["source_path"] = rel(src)
        row["source_sha256"] = sha256(src)

        old = manifest.get(iid)
        out_path = out_dir / f"{iid}.png"
        if (not args.force and old and old.get("status") == "ok" and old.get("source_sha256") == row["source_sha256"]
                and old.get("params_hash") == ph and out_path.exists()
                and (not args.lines or old.get("lines_saved") == "yes")):
            stats["skipped (already up to date)"] += 1
            continue

        try:
            gray, (ow, oh) = load_gray(src)
            res = run_mode(gray, mode, params)
            if not cv2.imwrite(str(out_path), res.rec):
                raise RuntimeError("could not write the output file")
            check = cv2.imread(str(out_path), cv2.IMREAD_GRAYSCALE)
            if check is None or check.shape != res.rec.shape:
                raise RuntimeError("output file did not read back correctly")

            # remove stale crops / index rows of this image before writing new ones
            for p in lines_dir.glob(f"{iid}_line_*.png"):
                p.unlink()
            lines_rows = [r for r in lines_rows if r["image_id"] != iid]

            n_lines = 0
            if args.lines:
                boxes = segment_lines(res.seg, params["lines"])
                lines_dir.mkdir(parents=True, exist_ok=True)
                for k, ((x, y, w, h), crop) in enumerate(zip(boxes, crop_lines(res.rec, boxes)), 1):
                    if crop.size == 0:
                        continue
                    cp = lines_dir / f"{iid}_line_{k:03d}.png"
                    if not cv2.imwrite(str(cp), crop) or cv2.imread(str(cp), cv2.IMREAD_GRAYSCALE) is None:
                        raise RuntimeError(f"line crop {k} could not be written")
                    n_lines += 1
                    lines_rows.append({"line_id": f"{iid}_line_{k:03d}", "image_id": iid, "line_no": k,
                                       "crop_path": rel(cp), "x": x, "y": y, "w": w, "h": h,
                                       "crop_w": crop.shape[1], "crop_h": crop.shape[0],
                                       "processed_image": rel(out_path), "mode": mode,
                                       "skew_angle_deg": round(res.angle, 2)})
            row.update(status="ok", reason="" if (n_lines or not args.lines) else "no text lines detected",
                       orig_w=ow, orig_h=oh, out_path=rel(out_path), out_w=res.rec.shape[1], out_h=res.rec.shape[0],
                       scale_to_processed=round(res.scale, 5), skew_angle_deg=round(res.angle, 2),
                       n_lines=n_lines if args.lines else "", lines_saved="yes" if args.lines else "no")
            stats["processed"] += 1
            if n % 10 == 0 or n == len(todo):
                print(f"[{n}/{len(todo)}] {iid} ok" + (f" ({n_lines} lines)" if args.lines else ""))
        except Exception as e:
            row.update(status="failed", reason=f"{type(e).__name__}: {e}")
            stats["failed"] += 1
            print(f"[{n}/{len(todo)}] {iid}: FAILED - {e}")
        manifest[iid] = row

    write_csv(out_dir / "manifest.csv", MANIFEST_COLS, [manifest[k] for k in sorted(manifest)])
    write_csv(out_dir / "lines_index.csv", LINE_COLS, sorted(lines_rows, key=lambda r: (r["image_id"], int(r["line_no"]))))
    (out_dir / "params.json").write_text(json.dumps({
        "mode": mode, "operations": MODES[mode], "params": params, "params_hash": ph,
        "software": {"python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__},
        "updated": datetime.now().isoformat(timespec="seconds")}, indent=2), encoding="utf-8")

    print(f"\nDone in {time.time() - t0:.0f} s: " + ", ".join(f"{k}: {v}" for k, v in stats.items()))
    print(f"Output folder: {out_dir}")
    write_report()
    if stats["failed"] or stats["missing"]:
        print("Some images were not processed; see the table at the end of results/preprocessing_report.md")


# ------------------------------------------------------------------ report
def write_report():
    RESULTS.mkdir(exist_ok=True)
    L = ["# Preprocessing report", f"Generated: {datetime.now().isoformat(timespec='seconds')}", ""]
    modes = [m for m in MODES if (PROC / m / "manifest.csv").exists()]
    if not modes:
        L.append("No processed output found yet. Run `python src/run_preprocess.py --mode enhance --lines`.")
    split_n = {}
    for r in read_csv(SPLIT):
        split_n[r["split"]] = split_n.get(r["split"], 0) + 1
    if split_n:
        L += ["Existing split (unchanged by this script): " + ", ".join(f"{k} {v}" for k, v in sorted(split_n.items())), ""]
    for m in modes:
        man = read_csv(PROC / m / "manifest.csv")
        pj = json.loads((PROC / m / "params.json").read_text(encoding="utf-8")) if (PROC / m / "params.json").exists() else {}
        ok = [r for r in man if r["status"] == "ok"]
        bad = [r for r in man if r["status"] != "ok"]
        L += [f"## Mode: {m}", f"- Operations (in order): {' > '.join(MODES[m])}",
              f"- Images in manifest: {len(man)} | ok: {len(ok)} | failed or missing: {len(bad)}"]
        by_split = {}
        for r in ok:
            by_split[r["split"]] = by_split.get(r["split"], 0) + 1
        L.append("- Processed per split: " + ", ".join(f"{k} {v}" for k, v in sorted(by_split.items())))
        if ok:
            ws, hs = [int(r["out_w"]) for r in ok], [int(r["out_h"]) for r in ok]
            L.append(f"- Output size (px): width {min(ws)}-{max(ws)}, height {min(hs)}-{max(hs)}; format PNG, 8-bit grayscale")
            ang = [float(r["skew_angle_deg"]) for r in ok if r["skew_angle_deg"] not in ("", "0.0", "0")]
            if "deskew" in MODES[m]:
                L.append(f"- Deskew applied to {len(ang)} of {len(ok)} images (only when a clear tilt of at least "
                         f"{PARAMS['deskew']['min_apply']} degree was measured)")
            lined = [r for r in ok if r["lines_saved"] == "yes"]
            if lined:
                nl = sorted(int(r["n_lines"]) for r in lined)
                L.append(f"- Line crops: {sum(nl)} crops from {len(lined)} images "
                         f"(per image: min {nl[0]}, median {nl[len(nl) // 2]}, max {nl[-1]})")
                zero = [r["image_id"] for r in lined if int(r["n_lines"]) == 0]
                many = [r["image_id"] for r in lined if int(r["n_lines"]) > MANY_LINES]
                if zero:
                    L.append(f"- WARNING no lines detected: {', '.join(zero)}")
                if many:
                    L.append(f"- WARNING more than {MANY_LINES} line boxes (dense, ruled or noisy page, check "
                             f"manually): {', '.join(many)}")
        if pj:
            L += ["", "Parameters used:", "```json", json.dumps(pj.get("params", {}), indent=1), "```"]
        if bad:
            L += ["", "Images not processed:", "", "| image | status | reason |", "|---|---|---|"]
            L += [f"| {r['image_id']} | {r['status']} | {r['reason']} |" for r in bad]
        L.append("")
    L += ["## Notes",
          "- Original images in data/images/ are never modified. Processed pages and crops are in data/processed/.",
          "- Coordinates in lines_index.csv are in the processed page (data/processed/<mode>/rx_XXX.png).",
          "  The processed page equals the original after EXIF orientation, an optional resize "
          "(scale_to_processed in manifest.csv) and an optional rotation (skew_angle_deg).",
          "- Line detection is heuristic and also finds printed text. Dense, ruled or noisy pages may be split badly.",
          "- 'threshold' output is experimental and binary; it is not recommended as TrOCR input.",
          "- Do not claim that preprocessing improves recognition until validation CER/WER confirm it."]
    (RESULTS / "preprocessing_report.md").write_text("\n".join(L), encoding="utf-8")
    print(f"Report written: {rel(RESULTS / 'preprocessing_report.md')}")


# ------------------------------------------------------------------ figure
CATEGORIES = [
    ("clear handwriting", lambda m: m["quality"] == "Good"),
    ("shadow / uneven lighting", lambda m: any(k in m["issues"] for k in ("shadow", "uneven lighting")) and m["quality"] != "Poor"),
    ("faint / low contrast", lambda m: any(k in m["issues"] for k in ("faint", "low contrast"))),
    ("tilted page", lambda m: "skew" in m["issues"]),
    ("ruled or dense", lambda m: any(k in m["issues"] for k in ("ruled", "dense"))),
]


def auto_examples():
    """One example per image condition, taken from train/validation images only (never the test set)."""
    meta = {r["image_id"]: r for r in read_csv(META)}
    pool = [r["image_id"] for r in sorted(read_csv(SPLIT), key=lambda r: r["image_id"])
            if r["split"] in ("train", "val") and find_source(r["image_id"]) and r["image_id"] in meta]
    picked = []
    for label, test in CATEGORIES:
        for iid in pool:
            if iid not in [p[0] for p in picked] and test(meta[iid]):
                picked.append((iid, label))
                break
    return picked


def make_figure(examples, with_edges):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageOps

    labels = dict(examples) if isinstance(examples, list) and examples and isinstance(examples[0], tuple) else {}
    ids = [e[0] if isinstance(e, tuple) else e for e in examples]
    cols = ["Original", "Grayscale", "Enhanced\n(lighting + denoise + contrast)", "Deskewed ('full')",
            "Thresholded\n(experimental)", "Detected text lines"] + (["Edges\n(diagnostic)"] if with_edges else [])
    fig, axes = plt.subplots(len(ids), len(cols), figsize=(3.1 * len(cols), 4.4 * len(ids)), squeeze=False)

    def small(a, side=700):
        s = side / max(a.shape[:2])
        return cv2.resize(a, (int(a.shape[1] * s), int(a.shape[0] * s)), interpolation=cv2.INTER_AREA) if s < 1 else a

    for r, iid in enumerate(ids):
        src = find_source(iid)
        with Image.open(src) as im:
            color = np.array(ImageOps.exif_transpose(im).convert("RGB"))
        gray, _ = load_gray(src)
        enh, full, thr = run_mode(gray, "enhance"), run_mode(gray, "full"), run_mode(gray, "threshold")
        boxes = segment_lines(enh.seg)
        overlay = cv2.cvtColor(enh.seg, cv2.COLOR_GRAY2RGB)
        for k, (x, y, w, h) in enumerate(boxes, 1):
            cv2.rectangle(overlay, (x, y), (x + w, y + h), (255, 0, 0), max(2, overlay.shape[1] // 400))
        tiles = [color, gray, enh.rec, full.rec, thr.rec, overlay] + ([edge_map(enh.seg)] if with_edges else [])
        for c, tile in enumerate(tiles):
            ax = axes[r][c]
            ax.imshow(small(tile), cmap="gray" if tile.ndim == 2 else None)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=9)
        axes[r][0].set_ylabel(f"{iid}\n{labels.get(iid, '')}", fontsize=9)
        axes[r][3].set_xlabel(f"deskew: {full.angle:.1f} deg" if full.angle else "deskew: not needed", fontsize=8)
        axes[r][5].set_xlabel(f"{len(boxes)} line boxes", fontsize=8)
    fig.suptitle("Preprocessing examples. Contains real prescriptions: check or mask personal data before publishing.",
                 fontsize=10, color="darkred")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "preprocessing_examples.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"Figure saved: {rel(out)}")

    # line-crop examples for the first example image
    gray, _ = load_gray(find_source(ids[0]))
    enh = run_mode(gray, "enhance")
    crops = crop_lines(enh.rec, segment_lines(enh.seg))[:12]
    if crops:
        fig, axes = plt.subplots(len(crops), 1, figsize=(9, 0.9 * len(crops) + 0.6), squeeze=False)
        for k, (ax, c) in enumerate(zip(axes[:, 0], crops), 1):
            ax.imshow(c, cmap="gray", aspect="equal")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_ylabel(f"{k}", rotation=0, labelpad=10, fontsize=8)
        fig.suptitle(f"Line crops from {ids[0]} (first {len(crops)}). Contains real prescription text.", fontsize=9, color="darkred")
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        out2 = RESULTS / "line_crops_examples.png"
        fig.savefig(out2, dpi=110)
        plt.close(fig)
        print(f"Figure saved: {rel(out2)}")
    print("\nWARNING: these figures show real prescriptions and may contain patient names, dates or phone numbers.")
    print("Names are NOT detected automatically. Check every panel and mask personal data before using a figure in a report.")


# ------------------------------------------------------------------ command line
def main():
    ap = argparse.ArgumentParser(
        description="Module 1: preprocess prescription images, cut text-line crops, write a report. "
                    "Original images are never modified; the existing train/val/test split is only read.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Examples:\n"
               "  python src/run_preprocess.py --mode enhance --lines\n"
               "  python src/run_preprocess.py --mode full --lines --force\n"
               "  python src/run_preprocess.py --figure --examples rx_005 rx_023 rx_098")
    ap.add_argument("--mode", choices=list(MODES), default="enhance",
                    help="none = grayscale only | enhance = + lighting, denoise, contrast | "
                         "full = enhance + deskew | threshold = experimental binarisation (default: enhance)")
    ap.add_argument("--lines", action="store_true",
                    help="also detect text lines and save line crops + lines_index.csv")
    ap.add_argument("--splits", nargs="+", choices=["train", "val", "test"], default=["train", "val", "test"],
                    help="which parts of the existing split to process (default: all three)")
    ap.add_argument("--ids", nargs="+", metavar="ID", help="only these image ids, e.g. rx_005 rx_023")
    ap.add_argument("--limit", type=int, metavar="N", help="only the first N selected images (quick tests)")
    ap.add_argument("--force", action="store_true", help="reprocess even if a valid output already exists")
    ap.add_argument("--threshold-method", choices=["adaptive", "otsu"], default="adaptive",
                    help="binarisation method for --mode threshold (default: adaptive)")
    ap.add_argument("--figure", action="store_true",
                    help="only create the before/after figure and the line-crop figure (no dataset processing)")
    ap.add_argument("--examples", nargs="+", metavar="ID",
                    help="image ids for the figure (default: one train/val image per image condition)")
    ap.add_argument("--with-edges", action="store_true", help="add a Canny edge column to the figure (diagnostic)")
    ap.add_argument("--report-only", action="store_true", help="rewrite results/preprocessing_report.md and exit")
    args = ap.parse_args()

    if args.report_only:
        write_report()
        return
    if args.figure:
        if args.examples:
            known = {r["image_id"] for r in read_csv(SPLIT)}
            bad = [e for e in args.examples if e not in known or not find_source(e)]
            if bad:
                sys.exit(f"ERROR: unknown or missing example image(s): {', '.join(bad)}")
            examples = args.examples
        else:
            examples = auto_examples()
            if not examples:
                sys.exit("ERROR: could not choose example images automatically; use --examples.")
            print("Selected examples:", ", ".join(f"{i} ({l})" for i, l in examples))
        make_figure(examples, args.with_edges)
        return
    process_dataset(args)


if __name__ == "__main__":
    main()