"""Image preprocessing and text-line segmentation (Module 1).

Save as src/preprocess.py. It is imported by run_preprocess.py and baseline_trocr.py,
so both use exactly the same code.

Pipeline modes (see MODES):
  none       grayscale only
  enhance    grayscale + lighting correction + light denoising + local contrast (CLAHE)
  full       enhance + deskew (only when a clear tilt is measured)
  threshold  enhance + binarisation (EXPERIMENTAL; not a good default input for TrOCR)

Two images are produced per run and share the same geometry:
  seg  plain grayscale, used to FIND text lines (the line finder is tuned for it)
  rec  the preprocessed image, which the line crops for TrOCR are cut from

No annotation, label or test result is ever used here.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageOps

# ------------------------------------------------------------------ parameters
PARAMS = {
    "max_side": 2400,                                                  # larger photos are shrunk (area interpolation)
    "denoise": {"method": "median", "ksize": 3},                       # median | bilateral | nlm
    "flatten": {"downscale": 8, "kernel": 15, "sigma": 6},             # background estimate for shadow removal
    "clahe": {"clip": 2.0, "tile": 8},
    "threshold": {"method": "adaptive", "block": 41, "C": 16},         # adaptive | otsu
    "deskew": {"max_angle": 8.0, "step": 0.5, "min_apply": 1.0, "min_gain": 1.05},
    "edges": {"low": 50, "high": 150},                                 # diagnostic only
    "lines": {"work_width": 1600, "block": 41, "C": 16, "min_area": 30, "merge_kernel_factor": 2.4,
              "tall_blob_factor": 1.7, "fragment_gap_factor": 2.5, "pad": 8},
}

MODES = {
    "none":      ["gray", "limit"],
    "enhance":   ["gray", "limit", "flatten", "denoise", "clahe"],
    "full":      ["gray", "limit", "flatten", "denoise", "clahe", "deskew"],
    "threshold": ["gray", "limit", "flatten", "denoise", "clahe", "threshold"],
}


@dataclass
class Result:
    seg: np.ndarray                    # plain grayscale (after resize / deskew), used to find lines
    rec: np.ndarray                    # preprocessed image, used for the TrOCR crops
    angle: float = 0.0                 # rotation applied by deskew (degrees, 0 = none)
    scale: float = 1.0                 # resize factor applied by 'limit' (1 = unchanged)
    ops: list = field(default_factory=list)
    params: dict = field(default_factory=dict)


# ------------------------------------------------------------------ loading
def load_gray(path):
    """Read an image as grayscale, honouring EXIF orientation. Returns (gray, (width, height)).
    Raises ValueError with a readable reason for missing, empty or corrupted files."""
    try:
        with Image.open(path) as im:
            im.load()
            im = ImageOps.exif_transpose(im)
            gray = np.array(im.convert("L"))
    except FileNotFoundError:
        raise ValueError("file not found")
    except Exception as e:
        raise ValueError(f"cannot be opened ({type(e).__name__}: {e})")
    if gray.ndim != 2 or gray.size == 0 or min(gray.shape) < 8:
        raise ValueError("image is empty or too small")
    return gray, (gray.shape[1], gray.shape[0])


# ------------------------------------------------------------------ single operations
def limit_size(gray, max_side):
    h, w = gray.shape
    s = max_side / float(max(h, w))
    if s >= 1:
        return gray, 1.0
    return cv2.resize(gray, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA), s


def flatten_lighting(gray, downscale=8, kernel=15, sigma=6):
    """Divide by an estimate of the paper background so shadows and gradients disappear.
    The kernel is larger than a pen stroke, so strokes do not enter the background estimate."""
    h, w = gray.shape
    small = cv2.resize(gray, (max(8, w // downscale), max(8, h // downscale)), interpolation=cv2.INTER_AREA)
    bg = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel)))
    bg = cv2.GaussianBlur(bg, (0, 0), sigma)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.divide(gray, np.maximum(bg, 1), scale=255)


def denoise(gray, method="median", ksize=3):
    """Light noise reduction. A 3x3 median keeps thin strokes, dots and decimal points."""
    if method == "median":
        return cv2.medianBlur(gray, ksize)
    if method == "bilateral":
        return cv2.bilateralFilter(gray, 5, 25, 25)
    if method == "nlm":
        return cv2.fastNlMeansDenoising(gray, None, 5, 7, 21)
    raise ValueError(f"unknown denoise method: {method}")


def enhance_contrast(gray, clip=2.0, tile=8):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(gray)


def threshold(gray, method="adaptive", block=41, C=16):
    """Binarise (EXPERIMENTAL). Returns 0/255 image, ink = 0."""
    if method == "otsu":
        return cv2.threshold(cv2.GaussianBlur(gray, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    if method == "adaptive":
        return cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (5, 5), 0), 255,
                                     cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block | 1, C)
    raise ValueError(f"unknown threshold method: {method}")


def estimate_skew(gray, max_angle=8.0, step=0.5, min_gain=1.05):
    """Rotation (degrees) that lines text rows up best; 0.0 when no clear improvement is found."""
    h, w = gray.shape
    small = cv2.resize(gray, (800, max(1, int(h * 800.0 / w))), interpolation=cv2.INTER_AREA)
    ink = cv2.adaptiveThreshold(cv2.GaussianBlur(small, (5, 5), 0), 255,
                                cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 16)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    H, W = ink.shape
    best, best_score, base_score = 0.0, -1.0, None
    for ang in np.arange(-max_angle, max_angle + 1e-6, step):
        M = cv2.getRotationMatrix2D((W / 2, H / 2), float(ang), 1.0)
        score = float(np.var(cv2.warpAffine(ink, M, (W, H), flags=cv2.INTER_NEAREST).sum(axis=1)))
        if abs(ang) < 1e-9:
            base_score = score
        if score > best_score:
            best, best_score = float(ang), score
    if base_score and best_score < min_gain * base_score:
        return 0.0
    return best


def rotate_keep_all(gray, angle):
    """Rotate without cutting off corners; the new border is filled with the paper tone."""
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(gray, M, (nw, nh), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=int(np.median(gray)))


def edge_map(gray, low=50, high=150):
    """Canny edges. DIAGNOSTIC ONLY (to see text regions); never used as OCR input."""
    return cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), low, high)


# ------------------------------------------------------------------ mode runner
def run_mode(gray, mode="enhance", params=None):
    """Apply a preset pipeline. `params` can override entries of PARAMS (nested dicts are merged)."""
    if mode not in MODES:
        raise ValueError(f"unknown mode '{mode}'. Choose from: {', '.join(MODES)}")
    p = {k: (dict(v) if isinstance(v, dict) else v) for k, v in PARAMS.items()}
    for k, v in (params or {}).items():
        if isinstance(v, dict) and isinstance(p.get(k), dict):
            p[k].update(v)
        else:
            p[k] = v
    ops = MODES[mode]
    res = Result(seg=gray, rec=gray, ops=list(ops), params=p)
    img = gray
    for op in ops:
        if op == "limit":
            img, res.scale = limit_size(img, p["max_side"])
            res.seg = img
        elif op == "flatten":
            img = flatten_lighting(img, **p["flatten"])
        elif op == "denoise":
            img = denoise(img, **p["denoise"])
        elif op == "clahe":
            img = enhance_contrast(img, **p["clahe"])
        elif op == "threshold":
            img = threshold(img, **p["threshold"])
        elif op == "deskew":
            d = p["deskew"]
            ang = estimate_skew(img, d["max_angle"], d["step"], d["min_gain"])
            if abs(ang) >= d["min_apply"]:
                res.angle = ang
                res.seg = rotate_keep_all(res.seg, ang)
                img = rotate_keep_all(img, ang)
    res.rec = img
    return res


def preprocess(gray, mode="none"):
    """Compatibility helper: returns (seg, rec)."""
    r = run_mode(gray, mode)
    return r.seg, r.rec


# ------------------------------------------------------------------ text-line segmentation
def _split_tall(ink, x, y, w, h, ref_h):
    """Cut a tall blob (several lines glued together) at the row-profile valleys."""
    prof = ink[y:y + h, x:x + w].sum(axis=1) / 255.0
    prof = np.convolve(prof, np.ones(5) / 5, mode="same")
    nz = prof[prof > 0]
    if len(nz) == 0:
        return [(x, y, w, h)]
    level = 0.45 * nz.mean()
    win = max(6, int(0.45 * ref_h))
    cuts = [0]
    for r in range(win, h - win):
        seg = prof[r - win:r + win + 1]
        if prof[r] == seg.min() and prof[r] < level and r - cuts[-1] >= ref_h * 0.8:
            cuts.append(r)
    cuts.append(h)
    return [(x, y + c0, w, c1 - c0) for c0, c1 in zip(cuts[:-1], cuts[1:]) if c1 - c0 >= 12]


def segment_lines(gray, params=None):
    """Find text lines in a plain grayscale page.

    Returns a list of (x, y, w, h) boxes in the coordinates of `gray`, in reading order
    (top to bottom, then left to right). Heuristic, no training: binarise, remove ruled lines and
    borders, merge letters into line blobs with a wide horizontal dilation (tilted lines stay
    separate), cut blobs that contain several lines, then join fragments on the same line.
    It also finds printed lines; tell them apart later by comparing with the annotations.
    """
    lp = dict(PARAMS["lines"])
    lp.update(params or {})
    h0, w0 = gray.shape
    scale = lp["work_width"] / float(w0)
    g = cv2.resize(gray, (lp["work_width"], max(1, int(h0 * scale))),
                   interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    H, W = g.shape
    ink = cv2.adaptiveThreshold(cv2.GaussianBlur(g, (5, 5), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, lp["block"] | 1, lp["C"])

    # remove long horizontal / vertical lines (ruled paper, borders, underlines)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, W // 6), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, H // 8)))
    ruled = cv2.bitwise_or(cv2.morphologyEx(ink, cv2.MORPH_OPEN, hk), cv2.morphologyEx(ink, cv2.MORPH_OPEN, vk))
    ink = cv2.subtract(ink, cv2.dilate(ruled, np.ones((3, 3), np.uint8)))

    # drop specks and huge blobs; remember the typical letter-group height
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = np.zeros_like(ink)
    comp_h = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < lp["min_area"] or h > 0.35 * H or w > 0.9 * W:
            continue
        keep[lab == i] = 255
        if area >= 60:
            comp_h.append(h)
    ink = keep
    mh = float(np.percentile(comp_h, 75)) if comp_h else 30.0

    merged = cv2.dilate(ink, cv2.getStructuringElement(
        cv2.MORPH_RECT, (int(np.clip(lp["merge_kernel_factor"] * mh, W // 30, W // 7)), 5)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    blobs = [tuple(int(v) for v in stats[i][:4]) for i in range(1, n)
             if stats[i][2] >= 40 and stats[i][3] >= 16 and stats[i][4] >= 600]
    if not blobs:
        return []
    hs = sorted(b[3] for b in blobs)
    ref_h = max(30, hs[len(hs) // 3])

    boxes = []
    for (x, y, w, h) in blobs:
        parts = _split_tall(ink, x, y, w, h, ref_h) if h > lp["tall_blob_factor"] * ref_h else [(x, y, w, h)]
        for (px, py, pw, ph) in parts:
            ys, xs = np.where(ink[py:py + ph, px:px + pw] > 0)
            if len(ys) < 30:
                continue
            x0, x1 = px + int(xs.min()), px + int(xs.max()) + 1
            y0, y1 = py + int(ys.min()), py + int(ys.max()) + 1
            pad = lp["pad"]
            bx, by = max(0, x0 - pad), max(0, y0 - pad)
            bw, bh = min(W, x1 + pad) - bx, min(H, y1 + pad) - by
            if bw >= 40 and bh >= 20:
                boxes.append((bx, by, bw, bh))

    # join fragments that sit on the same text line (e.g. "4 ml" next to its medicine name)
    changed = True
    while changed:
        changed = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                overlap = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
                xgap = max(0, max(a[0], b[0]) - min(a[0] + a[2], b[0] + b[2]))
                top, bottom = min(a[1], b[1]), max(a[1] + a[3], b[1] + b[3])
                if (overlap > 0.5 * min(a[3], b[3]) and xgap < max(0.06 * W, lp["fragment_gap_factor"] * mh)
                        and bottom - top < 2.2 * ref_h):
                    left, right = min(a[0], b[0]), max(a[0] + a[2], b[0] + b[2])
                    boxes[i] = (left, top, right - left, bottom - top)
                    del boxes[j]
                    changed = True
                    break
            if changed:
                break

    boxes.sort(key=lambda b: (round((b[1] + b[3] / 2) / max(25, ref_h * 0.7)), b[0]))

    # map back to the coordinates of the input image
    out = []
    for (x, y, w, h) in boxes:
        x0, y0 = int(round(x / scale)), int(round(y / scale))
        x1, y1 = int(round((x + w) / scale)), int(round((y + h) / scale))
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w0, x1), min(h0, y1)
        if x1 - x0 >= 8 and y1 - y0 >= 8:
            out.append((x0, y0, x1 - x0, y1 - y0))
    return out


def crop_lines(rec, boxes):
    """Cut the line crops from the preprocessed image (same coordinates as the boxes)."""
    return [rec[y:y + h, x:x + w] for (x, y, w, h) in boxes]


def _box_iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix0, iy0 = max(ax, bx), max(ay, by)
    ix1, iy1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / max(1, union)


def _box_contain_ratio(inner, outer):
    ax, ay, aw, ah = inner
    bx, by, bw, bh = outer
    ix0, iy0 = max(ax, bx), max(ay, by)
    ix1, iy1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    return inter / max(1, aw * ah)


def segment_lines_v2(gray, params=None):
    """Improved text-line segmentation (v2).

    Improvements over v1:
      - Caps upscaling at 2.0x so low-res scans do not turn tiny specks into fake lines.
      - Uses relative ink/geometry filters to drop specks, borders, and extreme-aspect rules.
      - Adds ink-density and border-hugging checks to suppress scanner edges and shadows.
      - Applies height-proportional padding so TrOCR keeps ascenders and descenders.
      - Suppresses nested/duplicate boxes and merges aligned fragments cleanly.

    Returns a list of (x, y, w, h) boxes in the coordinates of `gray`, in reading order.
    """
    lp = dict(PARAMS["lines"])
    lp.update({
        "max_upscale": 2.0,
        "min_rel_w": 0.06,
        "min_rel_h": 0.014,
        "min_abs_w": 24,
        "min_abs_h": 11,
        "min_ink_density": 0.035,
        "max_ink_density": 0.72,
        "merge_kernel_factor": 2.8,
        "tall_blob_factor": 1.65,
        "fragment_gap_factor": 3.0,
        "pad_y_factor": 0.16,
        "pad_x_factor": 0.12,
        "max_boxes": 60,
    })
    lp.update(params or {})

    h0, w0 = gray.shape
    scale = min(lp["max_upscale"], lp["work_width"] / float(max(1, w0)))
    new_w = max(1, int(round(w0 * scale)))
    new_h = max(1, int(round(h0 * scale)))
    g = cv2.resize(gray, (new_w, new_h),
                   interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    H, W = g.shape

    # Adaptive block scaled to working width (always odd >= 15)
    block = int(np.clip(round(W * 0.035), 15, 51)) | 1
    ink = cv2.adaptiveThreshold(
        cv2.GaussianBlur(g, (3, 3), 0), 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, lp["C"]
    )

    # Remove long horizontal / vertical ruled lines and form borders
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(36, W // 7), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(36, H // 8)))
    ruled = cv2.bitwise_or(
        cv2.morphologyEx(ink, cv2.MORPH_OPEN, hk),
        cv2.morphologyEx(ink, cv2.MORPH_OPEN, vk),
    )
    ink = cv2.subtract(ink, cv2.dilate(ruled, np.ones((3, 3), np.uint8)))

    # Clear thin frame border noise (1% margin if solid black frame)
    border_pad = max(2, int(0.008 * min(W, H)))
    if ink[:border_pad, :].mean() > 140:
        ink[:border_pad, :] = 0
    if ink[-border_pad:, :].mean() > 140:
        ink[-border_pad:, :] = 0
    if ink[:, :border_pad].mean() > 140:
        ink[:, :border_pad] = 0
    if ink[:, -border_pad:].mean() > 140:
        ink[:, -border_pad:] = 0

    # Connected-component noise filtering
    min_cc_area = max(14, int((W * H) * 0.000025))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = np.zeros_like(ink)
    comp_h = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_cc_area or h > 0.30 * H or w > 0.92 * W:
            continue
        # Drop extremely thin horizontal/vertical leftover rule fragments
        if (w > 12 * h and h <= 4) or (h > 10 * w and w <= 4):
            continue
        keep[lab == i] = 255
        if area >= max(28, min_cc_area * 1.5) and h >= 8:
            comp_h.append(h)
    ink = keep
    if not comp_h:
        return []
    mh = float(np.clip(np.percentile(comp_h, 70), 12.0, max(24.0, H * 0.08)))

    # Horizontal dilation merges characters/words on the same line without merging vertically
    kw = int(np.clip(lp["merge_kernel_factor"] * mh, max(16, W // 35), W // 7))
    kh = max(3, int(round(0.14 * mh)))
    merged = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)

    min_blob_w = max(lp["min_abs_w"] * scale, lp["min_rel_w"] * W)
    min_blob_h = max(lp["min_abs_h"] * scale, lp["min_rel_h"] * H)
    min_blob_area = max(180, int(min_blob_w * min_blob_h * 0.45))
    blobs = [
        tuple(int(v) for v in stats[i][:4])
        for i in range(1, n)
        if stats[i][2] >= min_blob_w and stats[i][3] >= min_blob_h and stats[i][4] >= min_blob_area
    ]
    if not blobs:
        return []

    hs = sorted(b[3] for b in blobs)
    ref_h = max(16.0, float(np.percentile(hs, 40)))

    boxes = []
    for (x, y, w, h) in blobs:
        parts = _split_tall(ink, x, y, w, h, ref_h) if h > lp["tall_blob_factor"] * ref_h else [(x, y, w, h)]
        for (px, py, pw, ph) in parts:
            region = ink[py:py + ph, px:px + pw]
            ys, xs = np.where(region > 0)
            if len(ys) < max(25, int(min_cc_area * 1.4)):
                continue
            x0, x1 = px + int(xs.min()), px + int(xs.max()) + 1
            y0, y1 = py + int(ys.min()), py + int(ys.max()) + 1
            tw, th = x1 - x0, y1 - y0
            if tw < min_blob_w * 0.85 or th < min_blob_h * 0.8:
                continue
            # Ink density check filters blank margins, solid bars, and stamps
            dens = float((ink[y0:y1, x0:x1] > 0).mean())
            if dens < lp["min_ink_density"] or dens > lp["max_ink_density"]:
                continue
            # Reject extreme vertical bars / decorative lines
            if th > 3.2 * tw and tw < 0.08 * W:
                continue
            boxes.append((x0, y0, tw, th))

    # Merge fragments on the same horizontal text line (e.g., "Tab. Dolo" + "650mg" + "SOS")
    changed = True
    while changed:
        changed = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                overlap = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
                cy_diff = abs((a[1] + a[3] / 2.0) - (b[1] + b[3] / 2.0))
                xgap = max(0, max(a[0], b[0]) - min(a[0] + a[2], b[0] + b[2]))
                top, bottom = min(a[1], b[1]), max(a[1] + a[3], b[1] + b[3])
                same_row = (overlap > 0.42 * min(a[3], b[3])) or (cy_diff < 0.45 * min(a[3], b[3]))
                if (same_row
                        and xgap < max(0.075 * W, lp["fragment_gap_factor"] * mh)
                        and (bottom - top) < 2.2 * ref_h):
                    left, right = min(a[0], b[0]), max(a[0] + a[2], b[0] + b[2])
                    boxes[i] = (left, top, right - left, bottom - top)
                    del boxes[j]
                    changed = True
                    break
            if changed:
                break

    # Suppress boxes mostly contained inside a larger box
    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    kept = []
    for cand in boxes:
        if any(_box_contain_ratio(cand, other) > 0.72 or _box_iou(cand, other) > 0.65 for other in kept):
            continue
        kept.append(cand)
    boxes = kept

    # Drop tiny residual fragments if the page already has many clear text lines
    if len(boxes) > 12:
        med_area = float(np.median([b[2] * b[3] for b in boxes]))
        boxes = [b for b in boxes if (b[2] * b[3]) >= 0.08 * med_area or b[2] >= 0.14 * W]

    # Sort in reading order (top to bottom, then left to right)
    row_bin = max(18.0, ref_h * 0.72)
    boxes.sort(key=lambda b: (round((b[1] + b[3] / 2.0) / row_bin), b[0]))

    # Cap pathological noisy pages by keeping the largest/widest lines in reading order
    if len(boxes) > lp["max_boxes"]:
        boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)[:lp["max_boxes"]]
        boxes.sort(key=lambda b: (round((b[1] + b[3] / 2.0) / row_bin), b[0]))

    # Add height-proportional padding and map back to input image coordinates
    out = []
    for (x, y, w, h) in boxes:
        px = max(4, int(round(lp["pad_x_factor"] * h)))
        py = max(4, int(round(lp["pad_y_factor"] * h)))
        bx, by = max(0, x - px), max(0, y - py)
        bw, bh = min(W, x + w + px) - bx, min(H, y + h + py) - by
        x0, y0 = int(round(bx / scale)), int(round(by / scale))
        x1, y1 = int(round((bx + bw) / scale)), int(round((by + bh) / scale))
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w0, x1), min(h0, y1)
        if x1 - x0 >= lp["min_abs_w"] and y1 - y0 >= lp["min_abs_h"]:
            out.append((x0, y0, x1 - x0, y1 - y0))
    return out


def detect_lines(gray, seg_version="v2", params=None):
    """Unified dispatcher for line segmentation ('v1' baseline or 'v2' improved)."""
    if seg_version == "v1":
        return segment_lines(gray, params=params)
    if seg_version == "v2":
        return segment_lines_v2(gray, params=params)
    raise ValueError(f"Unknown segmentation version '{seg_version}'. Choose 'v1' or 'v2'.")