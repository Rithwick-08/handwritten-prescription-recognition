
from pathlib import Path
import cv2
import pandas as pd
import matplotlib.pyplot as plt

# Project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
METADATA_FILE = DATA_DIR / "metadata.csv"
OUTPUT_FILE = DATA_DIR / "review_dataset.csv"
CONTACT_SHEET = DATA_DIR / "review_contact_sheet.png"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Find images inside the data folder and its subfolders
image_files = sorted(
    p for p in DATA_DIR.rglob("*")
    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    and p.name.lower() not in {
        "review_contact_sheet.png"
    }
)

if not image_files:
    raise SystemExit(
        f"No images found inside: {DATA_DIR}\n"
        "Check where your 129 prescription images are stored."
    )

# Load existing metadata if available
metadata = None
filename_column = None

if METADATA_FILE.exists():
    metadata = pd.read_csv(METADATA_FILE)

    candidates = [
        "filename", "file_name", "image_name",
        "image_filename", "image_file", "image_path",
        "file", "path"
    ]

    lower_columns = {
        str(column).strip().lower(): column
        for column in metadata.columns
    }

    for candidate in candidates:
        if candidate in lower_columns:
            filename_column = lower_columns[candidate]
            break

# Calculate image quality measurements
records = []

for image_path in image_files:
    image = cv2.imread(str(image_path))

    if image is None:
        records.append({
            "filename": image_path.name,
            "image_path": str(image_path.relative_to(PROJECT_DIR)),
            "width": 0,
            "height": 0,
            "brightness": None,
            "blur_score": None,
            "review_status": "UNREADABLE_FILE",
            "review_reason": "OpenCV could not read image"
        })
        continue

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    height, width = gray.shape
    brightness = round(float(gray.mean()), 2)
    blur_score = round(
        float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2
    )

    reasons = []

    # These are initial screening thresholds, not final judgments.
    if width < 600 or height < 600:
        reasons.append("LOW_RESOLUTION")

    if blur_score < 50:
        reasons.append("POSSIBLY_BLURRY")

    if brightness < 40:
        reasons.append("TOO_DARK")
    elif brightness > 220:
        reasons.append("POSSIBLY_OVEREXPOSED")

    records.append({
        "filename": image_path.name,
        "image_path": str(image_path.relative_to(PROJECT_DIR)),
        "width": width,
        "height": height,
        "brightness": brightness,
        "blur_score": blur_score,
        "review_status": "REVIEW" if reasons else "CHECK_MANUALLY",
        "review_reason": "; ".join(reasons) if reasons
                         else "No automatic warning; verify handwriting manually"
    })

results = pd.DataFrame(records)

# Attach matching metadata columns, if a filename column was found.
if metadata is not None and filename_column is not None:
    metadata = metadata.copy()
    metadata["_match_name"] = (
        metadata[filename_column].astype(str)
        .map(lambda value: Path(value.replace("\\", "/")).name)
        .str.lower()
    )

    results["_match_name"] = results["filename"].str.lower()

    metadata = metadata.drop_duplicates("_match_name")
    results = results.merge(
        metadata.drop(columns=[filename_column], errors="ignore"),
        on="_match_name",
        how="left",
        suffixes=("", "_metadata")
    )

    results = results.drop(columns=["_match_name"])

# Save the review report; original images are not modified.
results.to_csv(OUTPUT_FILE, index=False)

print(f"Images examined: {len(results)}")
print("\nReview status:")
print(results["review_status"].value_counts().to_string())
print(f"\nReview report saved to: {OUTPUT_FILE}")

# Create a contact sheet for images with automatic warnings.

# Generate contact sheets for ALL flagged images, 30 per sheet
flagged = results[results["review_status"] == "REVIEW"]

if not flagged.empty:
    batch_size = 30
    columns = 3

    for start in range(0, len(flagged), batch_size):
        batch = flagged.iloc[start:start + batch_size]
        rows = (len(batch) + columns - 1) // columns

        fig, axes = plt.subplots(
            rows, columns,
            figsize=(15, 4 * rows),
            squeeze=False
        )

        for ax in axes.flat:
            ax.axis("off")

        for ax, (_, record) in zip(axes.flat, batch.iterrows()):
            image_path = PROJECT_DIR / record["image_path"]
            image = cv2.imread(str(image_path))

            if image is not None:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                ax.imshow(image)
                ax.set_title(
                    f"{record['filename']}\n"
                    f"{record['review_reason']}",
                    fontsize=8
                )
                ax.axis("off")

        sheet_number = start // batch_size + 1
        output_path = DATA_DIR / f"review_contact_sheet_{sheet_number}.png"

        plt.tight_layout()
        plt.savefig(output_path, dpi=120, bbox_inches="tight")
        plt.close(fig)

        print(f"Contact sheet saved: {output_path}")

    print(f"Total flagged images: {len(flagged)}")
else:
    print("No images triggered automatic quality warnings.")
