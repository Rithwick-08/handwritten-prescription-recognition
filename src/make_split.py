"""Group-aware train/validation/test split.
Run from the project root:  python src/make_split.py
Reads data/metadata.csv, writes data/splits/split.csv (and train/val/test lists).
Whole split_groups stay together, so related images never appear in two splits.
"""
import sys, random
from pathlib import Path
import pandas as pd

SEED = 42
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
CHECK_FILES = "--no-file-check" not in sys.argv

df = pd.read_csv("data/metadata.csv", dtype=str, keep_default_na=False)
use = df[df.use_in_dataset == "Yes"].copy()

if CHECK_FILES:
    gone = [i for i in use.image_id if not Path(f"data/images/{i}.jpg").exists()]
    if gone:
        print("WARNING: images not found on disk, left out of the split:", gone)
        use = use[~use.image_id.isin(gone)]

groups = []
for g, d in use.groupby("split_group"):
    groups.append({"g": g, "ids": list(d.image_id), "size": len(d),
                   "can_test": (d.test_eligible == "Yes").all()})

total = len(use)
target = {k: total * v for k, v in RATIOS.items()}
count = {k: 0 for k in RATIOS}
rng = random.Random(SEED)
rng.shuffle(groups)
groups.sort(key=lambda x: -x["size"])          # big groups first, random order inside ties

assign = {}
for grp in groups:
    options = [k for k in RATIOS if k != "test" or grp["can_test"]]
    best = max(options, key=lambda k: (target[k] - count[k]) / target[k])
    for i in grp["ids"]:
        assign[i] = best
    count[best] += grp["size"]

use["split"] = use.image_id.map(assign)
out = use[["image_id", "split", "split_group", "quality"]]
Path("data/splits").mkdir(parents=True, exist_ok=True)
out.to_csv("data/splits/split.csv", index=False)
for s in RATIOS:
    out[out.split == s][["image_id"]].to_csv(f"data/splits/{s}.csv", index=False)

# safety checks
assert out.groupby("split_group").split.nunique().max() == 1, "a group spans two splits"
fonts = use[(use.split == "test") & (use.test_eligible != "Yes")]
assert fonts.empty, "a test-ineligible image is in the test set"
print("images in split:", len(out))
print(out.split.value_counts().to_dict())
print(pd.crosstab(out.split, out.quality))