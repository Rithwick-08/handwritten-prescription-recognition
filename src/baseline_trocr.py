"""Baseline: pretrained TrOCR on your annotated prescription images (Module 2).

Run from the project root (activated environment):
    pip install torch transformers opencv-python pillow numpy pandas rapidfuzz

    python src/baseline_trocr.py --segment-only --limit 10     # 1) check line splitting first (no model needed)
    python src/baseline_trocr.py --splits val test             # 2) real baseline on validation + test images
    python src/baseline_trocr.py --splits val test --small     # lighter model if the PC is slow / low memory
    python src/baseline_trocr.py --splits val test --preprocess enhance   # also try: --preprocess full

Reads   data/metadata.csv, data/splits/split.csv, data/images/, data/annotations/transcriptions.csv
Writes  results/baseline/<preprocess mode>/  (predictions.csv, scores_per_image.csv, summary.txt, debug/*.jpg)
The first real run downloads the model (about 1.3 GB, or about 250 MB with --small); this needs internet once.
The debug images show real prescriptions: keep results/ out of Git.
"""
import argparse
import csv
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from preprocess import MODES, crop_lines, load_gray, run_mode, segment_lines

try:
    from rapidfuzz.distance import Levenshtein
except ImportError:                      # pure-Python fallback so the script works without rapidfuzz
    class Levenshtein:
        @staticmethod
        def distance(a, b):
            prev = list(range(len(b) + 1))
            for i, x in enumerate(a, 1):
                cur = [i]
                for j, y in enumerate(b, 1):
                    cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
                prev = cur
            return prev[-1]

ROOT = Path(__file__).resolve().parent.parent
SPLIT = ROOT / "data" / "splits" / "split.csv"
IMG_DIR = ROOT / "data" / "images"
TR_CSV = ROOT / "data" / "annotations" / "transcriptions.csv"
OUT = ROOT / "results" / "baseline"


# ---------------------------------------------------------------- recognition
class Recognizer:
    def __init__(self, small=False):
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        name = "microsoft/trocr-small-handwritten" if small else "microsoft/trocr-base-handwritten"
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading {name} on {self.device} ...")
        self.processor = TrOCRProcessor.from_pretrained(name)
        self.model = VisionEncoderDecoderModel.from_pretrained(name).to(self.device).eval()
        self.name = name

    def read(self, pil_images, batch=8):
        torch = self.torch
        results = []
        for i in range(0, len(pil_images), batch):
            chunk = pil_images[i:i + batch]
            pix = self.processor(images=chunk, return_tensors="pt").pixel_values.to(self.device)
            with torch.no_grad():
                gen = self.model.generate(pix, max_new_tokens=64, num_beams=1,
                                          output_scores=True, return_dict_in_generate=True)
            texts = self.processor.batch_decode(gen.sequences, skip_special_tokens=True)
            trans = self.model.compute_transition_scores(gen.sequences, gen.scores, normalize_logits=True)
            tokens = gen.sequences[:, -len(gen.scores):]
            pad = self.processor.tokenizer.pad_token_id
            for k, t in enumerate(texts):
                mask = tokens[k] != pad
                lp = trans[k][mask]
                probs = lp.exp()
                results.append((t.strip(),
                                float(probs.mean()) if len(probs) else 0.0,
                                float(probs.min()) if len(probs) else 0.0))
        return results


# ---------------------------------------------------------------- scoring
def clean_ref(text):
    text = text.replace("[PII]", " ").replace("[?]", " ")
    lines = [re.sub(r"\s+", " ", l).strip() for l in text.split("\n")]
    return [l for l in lines if l]


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def cer(ref, hyp):
    return Levenshtein.distance(ref, hyp) / max(1, len(ref))


def wer(ref, hyp):
    r, h = ref.split(), hyp.split()
    return Levenshtein.distance(r, h) / max(1, len(r))


def line_matched_cer(ref_lines, pred_lines):
    """For each reference line take the closest unused predicted line.
    This ignores printed-text lines and splitting errors, so it is an optimistic view of recognition alone."""
    used, edits, total = set(), 0, 0
    for r in ref_lines:
        best, best_d = None, None
        for j, p in enumerate(pred_lines):
            if j in used:
                continue
            d = Levenshtein.distance(r.lower(), p.lower())
            if best_d is None or d < best_d:
                best, best_d = j, d
        if best is None:
            best_d = len(r)
        else:
            used.add(best)
        edits += best_d
        total += len(r)
    return edits / max(1, total), edits, total


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--limit", type=int, default=None, help="only the first N images (for quick tests)")
    ap.add_argument("--segment-only", action="store_true", help="only split lines and save debug images")
    ap.add_argument("--small", action="store_true", help="use the smaller TrOCR model")
    ap.add_argument("--preprocess", choices=list(MODES), default="none",
                    help="same modes as run_preprocess.py (threshold is experimental)")
    args = ap.parse_args()

    global OUT
    OUT = OUT / args.preprocess              # each variant gets its own results folder
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "debug").mkdir(exist_ok=True)

    with open(SPLIT, newline="", encoding="utf-8") as f:
        split_rows = [r for r in csv.DictReader(f) if r["split"] in args.splits]
    tr = {}
    if TR_CSV.exists():
        with open(TR_CSV, newline="", encoding="utf-8") as f:
            tr = {r["image_id"]: r for r in csv.DictReader(f)}

    if args.segment_only:
        targets = split_rows
    else:
        targets = [r for r in split_rows if r["image_id"] in tr and tr[r["image_id"]]["status"] == "done"
                   and clean_ref(tr[r["image_id"]]["text"])]
        skipped = len(split_rows) - len(targets)
        if skipped:
            print(f"Skipping {skipped} image(s) without a finished transcription.")
    if args.limit:
        targets = targets[:args.limit]
    if not targets:
        print("Nothing to process."); return

    rec = None if args.segment_only else Recognizer(small=args.small)
    pred_rows, score_rows = [], []

    for n, r in enumerate(targets, 1):
        iid = r["image_id"]
        path = IMG_DIR / f"{iid}.jpg"
        if not path.exists():
            print(f"[{n}/{len(targets)}] {iid}: image file missing, skipped"); continue
        try:
            gray, _ = load_gray(path)
        except ValueError as e:
            print(f"[{n}/{len(targets)}] {iid}: {e}, skipped"); continue
        res = run_mode(gray, args.preprocess)            # same code as run_preprocess.py
        boxes = segment_lines(res.seg)
        dbg = cv2.cvtColor(res.seg, cv2.COLOR_GRAY2BGR)
        t = max(2, dbg.shape[1] // 600)
        for k, (x, y, w, h) in enumerate(boxes, 1):
            cv2.rectangle(dbg, (x, y), (x + w, y + h), (0, 0, 255), t)
            cv2.putText(dbg, str(k), (x + 3, y + 8 * t + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.35 * t, (0, 0, 255), t)
        cv2.imwrite(str(OUT / "debug" / f"{iid}.jpg"), dbg)

        if args.segment_only:
            print(f"[{n}/{len(targets)}] {iid}: {len(boxes)} line boxes"); continue

        crops = [Image.fromarray(c).convert("RGB") for c in crop_lines(res.rec, boxes)]
        reads = rec.read(crops) if crops else []
        for k, ((x, y, w, h), (txt, cm, cmin)) in enumerate(zip(boxes, reads), 1):
            pred_rows.append({"image_id": iid, "split": r["split"], "line": k, "x": x, "y": y, "w": w, "h": h,
                              "text": txt, "conf_mean": round(cm, 4), "conf_min": round(cmin, 4)})
        ref_lines = clean_ref(tr[iid]["text"])
        pred_lines = [t for t, _, _ in reads if t]
        ref, hyp = norm(" ".join(ref_lines)), norm(" ".join(pred_lines))
        lm, le, lt = line_matched_cer(ref_lines, pred_lines)
        score_rows.append({
            "image_id": iid, "split": r["split"], "ref_chars": len(ref), "ref_words": len(ref.split()),
            "n_ref_lines": len(ref_lines), "n_pred_lines": len(pred_lines),
            "cer": round(cer(ref, hyp), 4), "wer": round(wer(ref, hyp), 4),
            "cer_ignore_case": round(cer(ref.lower(), hyp.lower()), 4),
            "line_matched_cer": round(lm, 4), "lm_edits": le, "lm_chars": lt,
            "mean_conf": round(float(np.mean([c for _, c, _ in reads])) if reads else 0, 4),
            "ref": ref, "pred": hyp})
        print(f"[{n}/{len(targets)}] {iid}: {len(boxes)} lines | CER {score_rows[-1]['cer']:.2f} | "
              f"line-matched CER {lm:.2f}")

    if args.segment_only:
        print(f"\nDebug images saved in {OUT / 'debug'}. Open some and check the red boxes cover the handwriting.")
        return

    import pandas as pd
    pd.DataFrame(pred_rows).to_csv(OUT / "predictions.csv", index=False, encoding="utf-8")
    sc = pd.DataFrame(score_rows)
    sc.to_csv(OUT / "scores_per_image.csv", index=False, encoding="utf-8")

    lines = [f"BASELINE  model={rec.name}  preprocess={args.preprocess}  images={len(sc)}", "=" * 60]
    for name, part in [("ALL", sc)] + [(s, sc[sc.split == s]) for s in args.splits]:
        if part.empty:
            continue
        # edits are re-derived from rates x lengths for the pooled (micro) figure
        micro_cer = (part.cer * part.ref_chars).sum() / part.ref_chars.sum()
        micro_wer = (part.wer * part.ref_words).sum() / part.ref_words.sum()
        lm_micro = part.lm_edits.sum() / max(1, part.lm_chars.sum())
        lines += [f"{name:<5} n={len(part):<3} CER {micro_cer:.3f} (mean {part.cer.mean():.3f}, median {part.cer.median():.3f})"
                  f" | WER {micro_wer:.3f} | CER ignoring case {(part.cer_ignore_case * part.ref_chars).sum() / part.ref_chars.sum():.3f}"
                  f" | line-matched CER {lm_micro:.3f}"]
    lines += ["", "Notes:",
              "- CER/WER compare ALL predicted lines (printed text included) with your handwritten-only transcription, so printed",
              "  header text counts as insertions. This is the strict, honest end-to-end figure.",
              "- Line-matched CER pairs each of your lines with its closest predicted line. It is optimistic and isolates recognition.",
              "- [PII] and [?] markers are removed from the references before scoring.",
              "- Small test sets (about 14 images) are noisy: report the validation and test results together with the spread.",
              "", "Worst 5 images by CER:"]
    for _, w in sc.sort_values("cer", ascending=False).head(5).iterrows():
        lines.append(f"  {w.image_id} ({w.split}) CER {w.cer:.2f}")
    text = "\n".join(lines)
    (OUT / "summary.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"\nFiles saved in {OUT}")


if __name__ == "__main__":
    main()