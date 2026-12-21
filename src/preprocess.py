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