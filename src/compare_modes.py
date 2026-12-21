"""Compares the preprocessing modes image by image against the 'none' baseline.

Run from the project root after you have run baseline_trocr.py for several modes:
    python src/compare_modes.py

Reads   results/baseline/<mode>/scores_per_image.csv   (every mode folder that has one)
Writes  results/baseline/mode_comparison.txt

For each mode it reports, per metric, on how many images it was better / worse than 'none', the average
difference and a 95% bootstrap interval. Negative difference = lower error = better.
A mode counts as clearly different only if the whole interval is on one side of zero.
Use validation results only; keep the test set for the final run of the chosen mode.
"""
import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "results" / "baseline"
METRICS = [("line_matched_cer", "line-matched CER (recognition)"), ("cer", "strict CER (whole page)"), ("wer", "strict WER")]
random.seed(0)


def load(mode):
    with open(BASE / mode / "scores_per_image.csv", newline="", encoding="utf-8") as f:
        return {r["image_id"]: r for r in csv.DictReader(f)}


def bootstrap_ci(diffs, n=5000):
    means = []
    for _ in range(n):
        s = [random.choice(diffs) for _ in diffs]
        means.append(sum(s) / len(s))
    means.sort()
    return means[int(0.025 * n)], means[int(0.975 * n)]


def main():
    modes = sorted(d.name for d in BASE.iterdir() if d.is_dir() and (d / "scores_per_image.csv").exists())
    if "none" not in modes:
        raise SystemExit("Run the baseline with --preprocess none first (results/baseline/none is missing).")
    data = {m: load(m) for m in modes}
    out = ["MODE COMPARISON against 'none' (negative difference = better)", "=" * 64]
    for m in modes:
        if m == "none":
            continue
        ids = sorted(set(data[m]) & set(data["none"]))
        out.append(f"\n{m}  ({len(ids)} images in common)")
        for key, label in METRICS:
            diffs = [float(data[m][i][key]) - float(data["none"][i][key]) for i in ids]
            if not diffs:
                continue
            better, worse = sum(d < 0 for d in diffs), sum(d > 0 for d in diffs)
            mean = sum(diffs) / len(diffs)
            lo, hi = bootstrap_ci(diffs)
            verdict = "clearly better" if hi < 0 else "clearly worse" if lo > 0 else "no clear difference"
            out.append(f"  {label:<32} better on {better}, worse on {worse}, same on {len(diffs) - better - worse} | "
                       f"mean diff {mean:+.3f} (95% interval {lo:+.3f} to {hi:+.3f}) -> {verdict}")
    out += ["", "Keep a preprocessing mode only if it is 'clearly better' on line-matched CER and does not hurt WER.",
            "With about 15 images most differences will be 'no clear difference'; that is a valid finding."]
    text = "\n".join(out)
    (BASE / "mode_comparison.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"\nSaved: {BASE / 'mode_comparison.txt'}")


if __name__ == "__main__":
    main()