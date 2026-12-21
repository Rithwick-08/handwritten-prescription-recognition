from pathlib import Path
import csv

import cv2
import numpy as np
from PIL import Image

# Project folders
PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
OUTPUT_CSV = PROJECT_DIR / "data" / "metadata.csv"

# Supported image formats
IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp"
}

# Check the input folder
if not RAW_DIR.exists():
    raise FileNotFoundError(
        f"Image folder not found: {RAW_DIR}"
    )

# Find images directly inside raw/
images = sorted(
    [
        p for p in RAW_DIR.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
    ],
    key=lambda p: p.name.lower()
)

if not images:
    raise RuntimeError(
        "No supported images found in data/raw/"
    )

# Create the output folder if needed
OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

columns = [
    "image_id",
    "original_filename",
    "patient_group",
    "writer_group",
    "quality",
    "issues",
    "language_notes",
    "width_px",
    "height_px",
    "brightness_measure",
    "blur_measure",
    "processing_status",
]

with OUTPUT_CSV.open(
    "w", newline="", encoding="utf-8-sig"
) as csvfile:

    writer = csv.DictWriter(
        csvfile, fieldnames=columns
    )
    writer.writeheader()

    for number, image_path in enumerate(images, start=1):
        image_id = f"rx_{number:03d}"

        row = {
            "image_id": image_id,
            "original_filename": image_path.name,
            "patient_group": "",
            "writer_group": "",
            "quality": "",
            "issues": "",
            "language_notes": "",
            "width_px": "",
            "height_px": "",
            "brightness_measure": "",
            "blur_measure": "",
            "processing_status": "",
        }

        try:
            # Read dimensions
            with Image.open(image_path) as img:
                width, height = img.size

            # Read image for measurements
            image = cv2.imread(str(image_path))

            if image is None:
                raise ValueError(
                    "OpenCV could not read this image"
                )

            gray = cv2.cvtColor(
                image, cv2.COLOR_BGR2GRAY
            )

            # Mean grayscale brightness: 0 to 255
            brightness = float(np.mean(gray))

            # Estimate sharpness using Laplacian variance
            blur_measure = float(
                cv2.Laplacian(
                    gray, cv2.CV_64F
                ).var()
            )

            row.update({
                "width_px": width,
                "height_px": height,
                "brightness_measure": round(
                    brightness, 2
                ),
                "blur_measure": round(
                    blur_measure, 2
                ),
                "processing_status": "OK",
            })

        except Exception as error:
            row["processing_status"] = (
                f"Needs review: {error}"
            )

        writer.writerow(row)

print(f"Images found: {len(images)}")
print(f"CSV saved to: {OUTPUT_CSV}")
print("Image files were not renamed or modified.")