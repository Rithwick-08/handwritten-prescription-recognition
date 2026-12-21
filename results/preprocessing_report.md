# Preprocessing report
Generated: 2026-10-22T13:16:56

Existing split (unchanged by this script): test 14, train 66, val 15

## Mode: none
- Operations (in order): gray > limit
- Images in manifest: 95 | ok: 95 | failed or missing: 0
- Processed per split: test 14, train 66, val 15
- Output size (px): width 191-2061, height 173-2400; format PNG, 8-bit grayscale
- Line crops: 2519 crops from 95 images (per image: min 1, median 22, max 105)
- WARNING more than 40 line boxes (dense, ruled or noisy page, check manually): rx_002, rx_036, rx_038, rx_043, rx_045, rx_053, rx_060, rx_062, rx_066, rx_067, rx_074, rx_091, rx_108, rx_115

Parameters used:
```json
{
 "max_side": 2400,
 "denoise": {
  "method": "median",
  "ksize": 3
 },
 "flatten": {
  "downscale": 8,
  "kernel": 15,
  "sigma": 6
 },
 "clahe": {
  "clip": 2.0,
  "tile": 8
 },
 "threshold": {
  "method": "adaptive",
  "block": 41,
  "C": 16
 },
 "deskew": {
  "max_angle": 8.0,
  "step": 0.5,
  "min_apply": 1.0,
  "min_gain": 1.05
 },
 "edges": {
  "low": 50,
  "high": 150
 },
 "lines": {
  "work_width": 1600,
  "block": 41,
  "C": 16,
  "min_area": 30,
  "merge_kernel_factor": 2.4,
  "tall_blob_factor": 1.7,
  "fragment_gap_factor": 2.5,
  "pad": 8
 }
}
```

## Mode: enhance
- Operations (in order): gray > limit > flatten > denoise > clahe
- Images in manifest: 95 | ok: 95 | failed or missing: 0
- Processed per split: test 14, train 66, val 15
- Output size (px): width 191-2061, height 173-2400; format PNG, 8-bit grayscale
- Line crops: 2519 crops from 95 images (per image: min 1, median 22, max 105)
- WARNING more than 40 line boxes (dense, ruled or noisy page, check manually): rx_002, rx_036, rx_038, rx_043, rx_045, rx_053, rx_060, rx_062, rx_066, rx_067, rx_074, rx_091, rx_108, rx_115

Parameters used:
```json
{
 "max_side": 2400,
 "denoise": {
  "method": "median",
  "ksize": 3
 },
 "flatten": {
  "downscale": 8,
  "kernel": 15,
  "sigma": 6
 },
 "clahe": {
  "clip": 2.0,
  "tile": 8
 },
 "threshold": {
  "method": "adaptive",
  "block": 41,
  "C": 16
 },
 "deskew": {
  "max_angle": 8.0,
  "step": 0.5,
  "min_apply": 1.0,
  "min_gain": 1.05
 },
 "edges": {
  "low": 50,
  "high": 150
 },
 "lines": {
  "work_width": 1600,
  "block": 41,
  "C": 16,
  "min_area": 30,
  "merge_kernel_factor": 2.4,
  "tall_blob_factor": 1.7,
  "fragment_gap_factor": 2.5,
  "pad": 8
 }
}
```

## Mode: full
- Operations (in order): gray > limit > flatten > denoise > clahe > deskew
- Images in manifest: 95 | ok: 95 | failed or missing: 0
- Processed per split: test 14, train 66, val 15
- Output size (px): width 191-2061, height 173-2495; format PNG, 8-bit grayscale
- Deskew applied to 27 of 95 images (only when a clear tilt of at least 1.0 degree was measured)
- Line crops: 2539 crops from 95 images (per image: min 1, median 22, max 108)
- WARNING more than 40 line boxes (dense, ruled or noisy page, check manually): rx_002, rx_036, rx_038, rx_043, rx_045, rx_053, rx_060, rx_062, rx_066, rx_067, rx_074, rx_085, rx_091, rx_108, rx_115

Parameters used:
```json
{
 "max_side": 2400,
 "denoise": {
  "method": "median",
  "ksize": 3
 },
 "flatten": {
  "downscale": 8,
  "kernel": 15,
  "sigma": 6
 },
 "clahe": {
  "clip": 2.0,
  "tile": 8
 },
 "threshold": {
  "method": "adaptive",
  "block": 41,
  "C": 16
 },
 "deskew": {
  "max_angle": 8.0,
  "step": 0.5,
  "min_apply": 1.0,
  "min_gain": 1.05
 },
 "edges": {
  "low": 50,
  "high": 150
 },
 "lines": {
  "work_width": 1600,
  "block": 41,
  "C": 16,
  "min_area": 30,
  "merge_kernel_factor": 2.4,
  "tall_blob_factor": 1.7,
  "fragment_gap_factor": 2.5,
  "pad": 8
 }
}
```

## Notes
- Original images in data/images/ are never modified. Processed pages and crops are in data/processed/.
- Coordinates in lines_index.csv are in the processed page (data/processed/<mode>/rx_XXX.png).
  The processed page equals the original after EXIF orientation, an optional resize (scale_to_processed in manifest.csv) and an optional rotation (skew_angle_deg).
- Line detection is heuristic and also finds printed text. Dense, ruled or noisy pages may be split badly.
- 'threshold' output is experimental and binary; it is not recommended as TrOCR input.
- Do not claim that preprocessing improves recognition until validation CER/WER confirm it.