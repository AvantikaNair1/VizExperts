"""
CAD-to-Real Component Inspection  -  Problem Statement 1: part presence verification.

Pipeline (per assembly, per real photograph):
    1. Discover assemblies (CAD render + stencil mask + part-name JSON + one or more real photos).
    2. Decode the stencil mask and extract every CAD component (mask, contours, bbox, area, CAD crop).
    3. Pre-process the real photo (resize, denoise, CLAHE, Canny edges + edge orientation).
    4. Register CAD -> real. Feature matching (SIFT + ratio test + RANSAC) is tried first and only
       accepted if it is geometrically plausible; otherwise intensity-based ECC alignment on
       gradient-magnitude images is used (this is what works on the supplied data - see README).
    5. For every component: orientation-aware chamfer matching of its CAD boundary against real
       edges, with a local search window to absorb residual parallax, plus a local "background"
       baseline to reject matches that are explained by clutter.
    6. Classify PRESENT / ABSENT / UNCERTAIN with configurable thresholds.
    7. Save visualisations and JSON/CSV reports.

Run from the repository root:
    python project/main.py
"""

from __future__ import annotations

import csv
import json
import logging
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # headless rendering - we only save figures
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from skimage.metrics import structural_similarity  # noqa: E402

# --------------------------------------------------------------------------------------
# Paths and configuration
# --------------------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
REPO_DIR = PROJECT_DIR.parent
DATASET_DIR = PROJECT_DIR / "dataset"
REPORT_DIR = PROJECT_DIR / "reports"
SCREENSHOT_DIR = REPO_DIR / "output_screenshots"
SHOT_DIRS = {
    name: SCREENSHOT_DIR / name
    for name in ("dataset_preview", "cad_segmentation", "real_detection", "missing_parts", "final_results")
}

CONFIG = {
    # Processing resolution: long side of the working image (photos are 12 MP; matching at
    # ~2000 px keeps bolts at ~90 px across, which is plenty for boundary matching).
    "work_long_side": 2000,
    # --- registration -----------------------------------------------------------------
    "sift_min_inliers": 25,          # feature-based registration accepted only above this
    "ecc_pyramid": (0.25, 0.5),      # ECC scales relative to the working image
    "ecc_min_correlation": 0.35,     # below this the global alignment is flagged unreliable
    "max_scale_change": 0.18,        # |scale - 1| allowed for a plausible near-same-view transform
    "max_rotation_deg": 8.0,
    "max_translation_frac": 0.10,    # of the image long side
    # --- mask cleaning ----------------------------------------------------------------
    "mask_open_kernel": 3,           # opening removes 1-2 px anti-aliasing fringes between labels
    "min_fragment_px": 50,           # connected fragments smaller than this (full res) are dropped ...
    "min_fragment_frac": 0.02,       # ... as are fragments < 2 % of the part's largest fragment
    # --- edges --------------------------------------------------------------------------
    "canny_otsu_fractions": (0.25, 0.5),  # Canny low/high thresholds as fractions of Otsu level
    # --- chamfer matching -------------------------------------------------------------
    "orientation_bins": 8,           # 22.5 deg bins; a template point may match bin +-1 (~34 deg)
    "edge_tolerance_px": 2.5,        # a template boundary point is "supported" if a real edge of
                                     # compatible orientation lies within this distance
    "context_window_frac": 1.0,      # context window = part bbox grown by this * max(w, h)
    "context_search_px": 30,         # search radius for neighbourhood (context) alignment
    "context_min_score": 0.15,       # context alignment trusted only above this corrected score
    "part_search_px": 6,             # residual search for the part itself after context alignment
    "rotation_search_deg": 30,       # fasteners may sit at any rotation about their axis (hex: 60 deg
    "rotation_step_deg": 5,          #   symmetry, so +-30 covers every hex orientation)
    "scale_search": (0.9, 1.0, 1.1), # +-10 % size tolerance (perspective, CAD-vs-real modelling);
                                     #   a hole is ~70 % of a bolt head, so it must NOT fit
    "min_run_px": 8,                 # edge support only counts in unbroken runs >= this length
    "coverage_sectors": 8,           # angular sectors around the part centroid
    "coverage_min_frac": 0.25,       # a sector is "covered" if >= this fraction of it is supported
    "large_part_frac": 0.25,         # parts larger than this fraction of the image skip context step
    "max_template_points": 900,
    # --- evidence requirements --------------------------------------------------------
    "min_visible_area_px": 1500,     # cleaned CAD-visible area (full-res px) needed to judge a part
    "min_template_points": 60,
    # --- decision thresholds on the orientation-corrected score (see README) -----------
    # PRESENT needs both cues; ABSENT needs either one to be clearly low; otherwise UNCERTAIN.
    "present_threshold": 0.40,       # continuous, orientation-corrected outline support
    "present_min_coverage": 0.60,    # fraction of angular sectors with outline support
    "absent_threshold": 0.20,
    "absent_max_coverage": 0.40,
}

STATUS_COLOURS_BGR = {"PRESENT": (40, 200, 40), "ABSENT": (30, 30, 230), "UNCERTAIN": (0, 190, 255)}
STATUS_COLOURS_RGB = {k: tuple(c / 255 for c in v[::-1]) for k, v in STATUS_COLOURS_BGR.items()}

log = logging.getLogger("inspection")


# --------------------------------------------------------------------------------------
# Data containers
# --------------------------------------------------------------------------------------
@dataclass
class Assembly:
    assembly_id: str
    folder: Path
    cad_path: Path
    mask_path: Path
    json_path: Path
    real_paths: list[Path]


@dataclass
class CadPart:
    name: str
    stencil_value: int
    area_px: int                       # cleaned visible area in the CAD view (full resolution)
    raw_area_px: int                   # pixel count before removing anti-aliasing fragments
    bbox: tuple[int, int, int, int]    # x, y, w, h (full resolution, CAD coordinates)
    centroid: tuple[float, float]
    contours: list = field(default_factory=list)
    cad_crop: np.ndarray | None = None  # CAD render pixels of the part (others blacked out)


# --------------------------------------------------------------------------------------
# 1. Data discovery and loading
# --------------------------------------------------------------------------------------
# Two naming schemes are supported. The supplied dataset uses the FG/BG/Mask scheme; the
# *_CAD/_Mask/_Real/_PartNamesToPixelMap scheme is the one described in the task brief.
IMAGE_EXT = r"\.(png|jpe?g|bmp)$"


def discover_assemblies(dataset_dir: Path) -> list[Assembly]:
    """Find every folder holding a CAD render, mask, JSON map and at least one real photo."""
    assemblies = []
    for folder in sorted({p.parent for p in dataset_dir.rglob("*.json")}):
        files = [p for p in folder.iterdir() if p.is_file()]
        names = {p.name: p for p in files}
        jsons = [p for p in files if p.suffix.lower() == ".json"]

        # Scheme A: FG_<id>.png (CAD), Mask_<id>_*.bmp (mask), BG_<id>*.png (real photos)
        for cad in sorted(p for p in files if re.match(r"^FG_(\w+?)" + IMAGE_EXT, p.name, re.I)):
            idx = re.match(r"^FG_(\w+?)\.", cad.name).group(1)
            masks = sorted(p for p in files if re.match(rf"^Mask_{idx}(_\w+)?" + IMAGE_EXT, p.name, re.I))
            reals = sorted(p for p in files if re.match(rf"^BG_{idx}\w*" + IMAGE_EXT, p.name, re.I))
            json_path = _pick_json(jsons, masks[0].name if masks else None)
            if masks and reals and json_path:
                rel = folder.relative_to(dataset_dir).as_posix()
                aid = rel if rel != "." else dataset_dir.name
                assemblies.append(Assembly(f"{aid}/{idx}", folder, cad, masks[0], json_path, reals))
            else:
                log.warning("Incomplete assembly in %s for %s (mask=%s reals=%d json=%s)",
                            folder, cad.name, bool(masks), len(reals), json_path)

        # Scheme B: <prefix>_CAD.png, <prefix>_Mask.png, <prefix>_Real.jpeg, <prefix>_PartNamesToPixelMap.json
        for cad in sorted(p for p in files if re.match(r"^(.+)_CAD" + IMAGE_EXT, p.name, re.I)):
            prefix = re.match(r"^(.+)_CAD\.", cad.name, re.I).group(1)
            mask = next((names[n] for n in names if re.match(rf"^{re.escape(prefix)}_Mask" + IMAGE_EXT, n, re.I)), None)
            reals = sorted(names[n] for n in names if re.match(rf"^{re.escape(prefix)}_Real" + IMAGE_EXT, n, re.I))
            jpath = names.get(f"{prefix}_PartNamesToPixelMap.json")
            if mask and reals and jpath:
                assemblies.append(Assembly(prefix, folder, cad, mask, jpath, reals))
    return assemblies


def _pick_json(jsons: list[Path], mask_name: str | None) -> Path | None:
    """Prefer the JSON whose top-level key names the mask file; fall back to the only JSON."""
    for jp in jsons:
        try:
            if mask_name and mask_name in json.loads(jp.read_text(encoding="utf-8")):
                return jp
        except (json.JSONDecodeError, UnicodeDecodeError, AttributeError, TypeError):
            continue
    return jsons[0] if len(jsons) == 1 else None


def load_image_bgr(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read image {path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = img[..., :3]  # the PNGs carry an (essentially opaque) alpha channel - drop it
    return img


def load_part_mapping(json_path: Path, mask_name: str) -> tuple[dict[int, str], list[str]]:
    """Parse the part-name -> stencil-value JSON. Returns ({value: name}, warnings)."""
    warnings: list[str] = []
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON {json_path}: {exc}") from exc

    entries = None
    if isinstance(data, dict) and mask_name in data:
        entries = data[mask_name]
    elif isinstance(data, dict) and len(data) == 1 and isinstance(next(iter(data.values())), list):
        key = next(iter(data))
        warnings.append(f"JSON key '{key}' does not match mask filename '{mask_name}'; "
                        f"using it because it is the only entry.")
        entries = data[key]
    elif isinstance(data, dict) and all(isinstance(v, int) for v in data.values()):
        entries = [{"Name": k, "StencilValue": v} for k, v in data.items()]  # plain {name: value}
    elif isinstance(data, list):
        entries = data
    if entries is None:
        raise ValueError(f"Unrecognised JSON structure in {json_path}")

    mapping: dict[int, str] = {}
    for e in entries:
        name = e.get("Name") or e.get("name")
        value = e.get("StencilValue", e.get("PixelValue", e.get("value")))
        if name is None or value is None:
            warnings.append(f"Skipping malformed JSON entry: {e}")
            continue
        if int(value) in mapping:
            warnings.append(f"Stencil value {value} used by both '{mapping[int(value)]}' and '{name}'")
        mapping[int(value)] = str(name)
    return mapping, warnings


def decode_label_mask(raw: np.ndarray) -> tuple[np.ndarray, str]:
    """Turn the stored mask into a single-channel label image of stencil values."""
    if raw.ndim == 2:
        return raw, "single-channel (grayscale / indexed)"
    raw = raw[..., :3]
    if np.array_equal(raw[..., 0], raw[..., 1]) and np.array_equal(raw[..., 1], raw[..., 2]):
        return raw[..., 0].copy(), "3-channel grayscale (B=G=R)"
    used = [c for c in range(3) if raw[..., c].any()]
    if len(used) == 1:
        channel = "BGR"[used[0]]
        return raw[..., used[0]].copy(), f"3-channel, stencil value stored in the {channel} channel only (others 0)"
    raise ValueError("Mask is colour-coded across several channels; no single stencil channel found")


# --------------------------------------------------------------------------------------
# 2. CAD component extraction
# --------------------------------------------------------------------------------------
def clean_label_mask(labels: np.ndarray, cfg: dict) -> tuple[np.ndarray, dict[int, int]]:
    """Remove anti-aliasing fragments from the stencil mask.

    The supplied masks were resampled with interpolation: on the boundary between e.g. label 2
    and label 25 there are 1-2 px fringes with in-between values (9, 16, ...) that look like
    other parts. Each label is opened morphologically and small fragments are discarded; the
    removed pixels are then given the label of the nearest surviving pixel so no gaps appear.
    Returns the cleaned label image and the raw pixel count per label.
    """
    from scipy import ndimage  # scipy is a dependency of scikit-image

    kernel = np.ones((cfg["mask_open_kernel"],) * 2, np.uint8)
    raw_counts = {int(v): int(c) for v, c in zip(*np.unique(labels, return_counts=True))}
    keep = labels == 0  # background is always kept
    for v in raw_counts:
        if v == 0:
            continue
        b = cv2.morphologyEx((labels == v).astype(np.uint8), cv2.MORPH_OPEN, kernel)
        n, cc, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
        if n <= 1:
            continue
        largest = stats[1:, cv2.CC_STAT_AREA].max()
        min_area = max(cfg["min_fragment_px"], cfg["min_fragment_frac"] * largest)
        good = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= min_area)
        good = good[good > 0]
        keep |= np.isin(cc, good)
    # Re-assign every removed pixel to its nearest kept pixel's label.
    _, (iy, ix) = ndimage.distance_transform_edt(~keep, return_indices=True)
    return labels[iy, ix], raw_counts


def extract_cad_parts(cad_bgr: np.ndarray, labels: np.ndarray, mapping: dict[int, str],
                      raw_counts: dict[int, int] | None = None) -> list[CadPart]:
    raw_counts = raw_counts or {}
    parts = []
    for value, name in sorted(mapping.items()):
        binary = (labels == value).astype(np.uint8)
        area = int(binary.sum())
        raw = raw_counts.get(value, area)
        if area == 0:
            parts.append(CadPart(name, value, 0, raw, (0, 0, 0, 0), (math.nan, math.nan)))
            continue
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        x, y, w, h = cv2.boundingRect(np.vstack(contours))
        m = cv2.moments(binary, binaryImage=True)
        crop = cad_bgr[y:y + h, x:x + w].copy()
        crop[binary[y:y + h, x:x + w] == 0] = 0
        parts.append(CadPart(name, value, area, raw, (x, y, w, h), (m["m10"] / m["m00"], m["m01"] / m["m00"]),
                             contours, crop))
    return parts


# --------------------------------------------------------------------------------------
# 3. Pre-processing
# --------------------------------------------------------------------------------------
def resize_long_side(img: np.ndarray, long_side: int, interp=cv2.INTER_AREA) -> tuple[np.ndarray, float]:
    scale = long_side / max(img.shape[:2])
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=interp), scale


def enhance_gray(bgr: np.ndarray) -> np.ndarray:
    """Grayscale + edge-preserving denoising + local contrast enhancement.

    Bilateral filtering removes sensor noise / fabric micro-texture without blurring part
    boundaries; CLAHE normalises the very different global exposure of render and photo.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 7, 40, 7)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


def gradient_magnitude(gray: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigma)
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return mag / (mag.max() + 1e-6)


def orientation_bins(gray_f: np.ndarray, n_bins: int) -> np.ndarray:
    """Quantised gradient orientation modulo 180 deg (contrast-polarity invariant).

    Polarity invariance matters: a bolt is darker than the plate in the render but brighter
    in the photo, so only the edge *direction* is comparable across domains.
    """
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1)
    theta = np.mod(np.arctan2(gy, gx), np.pi)
    return (np.floor(theta / (np.pi / n_bins)).astype(np.int32)) % n_bins


def preprocess_real(real_bgr: np.ndarray, cfg: dict) -> dict:
    work, scale = resize_long_side(real_bgr, cfg["work_long_side"])
    gray = enhance_gray(work)
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.2)
    otsu, _ = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    lo, hi = cfg["canny_otsu_fractions"]
    edges = cv2.Canny(smooth, lo * otsu, hi * otsu, L2gradient=True) > 0
    bins = orientation_bins(smooth.astype(np.float32), cfg["orientation_bins"])

    # One distance transform per orientation bin; each accepts edges from bins b-1, b, b+1.
    nb = cfg["orientation_bins"]
    dt_stack = np.empty((nb,) + edges.shape, np.float32)
    for b in range(nb):
        sel = edges & np.isin(bins, [(b - 1) % nb, b, (b + 1) % nb])
        dt_stack[b] = cv2.distanceTransform(np.where(sel, 0, 255).astype(np.uint8), cv2.DIST_L2, 3)
    return {"work": work, "scale": scale, "gray": gray, "edges": edges, "dt_stack": dt_stack}


# --------------------------------------------------------------------------------------
# 4. CAD -> real registration
# --------------------------------------------------------------------------------------
def _transform_is_plausible(A: np.ndarray, shape: tuple[int, int], cfg: dict) -> tuple[bool, dict]:
    """Check that a 2x3 affine is a small correction (render and photo share a viewpoint)."""
    M = A[:2, :2]
    scale = math.sqrt(abs(np.linalg.det(M)))
    rot = math.degrees(math.atan2(M[1, 0] - M[0, 1], M[0, 0] + M[1, 1]))
    trans = float(np.hypot(A[0, 2], A[1, 2]))
    info = {"scale": round(scale, 4), "rotation_deg": round(rot, 3), "translation_px": round(trans, 2)}
    ok = (abs(scale - 1) <= cfg["max_scale_change"] and abs(rot) <= cfg["max_rotation_deg"]
          and trans <= cfg["max_translation_frac"] * max(shape))
    return ok, info


def register_cad_to_real(cad_work: np.ndarray, real_gray: np.ndarray, cad_fg: np.ndarray, cfg: dict) -> dict:
    """Estimate a 2x3 affine mapping CAD working coords -> real working coords."""
    cad_gray = enhance_gray(cad_work)
    result = {"method": None, "valid": False, "matrix": np.eye(2, 3, dtype=np.float32)}

    # (a) Feature-based: SIFT + Lowe ratio test + RANSAC. Accept only if well supported AND plausible.
    sift = cv2.SIFT_create(nfeatures=5000)
    fg_region = cv2.dilate(cad_fg, np.ones((25, 25), np.uint8))
    kc, dc = sift.detectAndCompute(cad_gray, fg_region)
    kr, dr = sift.detectAndCompute(real_gray, None)
    n_good, n_inliers = 0, 0
    if dc is not None and dr is not None and len(kc) >= 4 and len(kr) >= 4:
        knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(dc, dr, k=2)
        good = [p[0] for p in knn if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
        n_good = len(good)
        if n_good >= 4:
            src = np.float32([kc[m.queryIdx].pt for m in good])
            dst = np.float32([kr[m.trainIdx].pt for m in good])
            A, inl = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
            n_inliers = int(inl.sum()) if inl is not None else 0
            if A is not None and n_inliers >= cfg["sift_min_inliers"]:
                ok, info = _transform_is_plausible(A, real_gray.shape, cfg)
                if ok:
                    result.update(method="SIFT+RANSAC affine", valid=True, matrix=A.astype(np.float32), **info)
    result["sift_ratio_matches"] = n_good
    result["sift_ransac_inliers"] = n_inliers
    if result["valid"]:
        return result

    # (b) ECC on gradient-magnitude images, coarse to fine. Gradient magnitude (not raw
    # intensity) is used because shape edges survive the render/photo appearance gap.
    A = np.eye(2, 3, dtype=np.float32)
    cc = 0.0
    try:
        for s in cfg["ecc_pyramid"]:
            t = cv2.resize(gradient_magnitude(cad_gray), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            i = cv2.resize(gradient_magnitude(real_gray), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            m = cv2.resize(fg_region, (t.shape[1], t.shape[0]), interpolation=cv2.INTER_NEAREST)
            A_s = A.copy()
            A_s[:, 2] *= s
            cc, A_s = cv2.findTransformECC(t, i, A_s, cv2.MOTION_AFFINE,
                                           (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6), m, 5)
            A = A_s.copy()
            A[:, 2] /= s
        ok, info = _transform_is_plausible(A, real_gray.shape, cfg)
        ok = ok and cc >= cfg["ecc_min_correlation"]
        result.update(method="ECC affine (gradient magnitude)", valid=ok, ecc_correlation=round(float(cc), 4), **info)
        result["matrix"] = A if ok else np.eye(2, 3, dtype=np.float32)
        if not ok:
            log.warning("ECC alignment implausible (cc=%.3f, %s) - falling back to identity", cc, info)
            result["method"] = "identity (registration rejected)"
    except cv2.error as exc:
        log.warning("ECC failed (%s) - falling back to identity", str(exc).splitlines()[0])
        result.update(method="identity (ECC failed)", valid=False)
    return result


# --------------------------------------------------------------------------------------
# 5. Per-part matching (orientation-aware chamfer matching with an orientation null)
# --------------------------------------------------------------------------------------
def label_extents(labels: np.ndarray) -> dict[int, tuple[int, int, int, int, int]]:
    """Bounding box (x0, y0, x1, y1) and area of every label in a label image."""
    out = {}
    for v in np.unique(labels):
        if v == 0:
            continue
        ys, xs = np.nonzero(labels == v)
        out[int(v)] = (xs.min(), ys.min(), xs.max(), ys.max(), len(xs))
    return out


def is_in_front(front: int, back: int, extents: dict) -> bool:
    """Heuristic occlusion ownership from the 2-D mask alone.

    A shared boundary between two parts is the occluding contour of the part in FRONT. A part
    that is smaller and lies inside the other's extent (bolt head on washer, washer on plate)
    is taken to be in front. Without depth information this is the most defensible rule, and
    it matches how fasteners sit on top of plates in an assembly.
    """
    if front not in extents or back not in extents:
        return False
    fx0, fy0, fx1, fy1, fa = extents[front]
    bx0, by0, bx1, by1, ba = extents[back]
    m = 0.05 * max(bx1 - bx0, by1 - by0)
    return fa < ba and fx0 >= bx0 - m and fy0 >= by0 - m and fx1 <= bx1 + m and fy1 <= by1 + m


def part_boundary_template(binary: np.ndarray, labels: np.ndarray, value: int, extents: dict, cfg: dict,
                           border_exclude: int = 0):
    """Ordered boundary points of a part that are its OWN contour, with continuous edge-normal angle.

    Points are taken in contour order (cv2.findContours) so that the continuity of edge support
    along the outline can be measured. Boundary pixels shared with a part in front of this one
    are dropped: they are that part's occluding contour and would disappear together with it.
    Returns (ys, xs, theta, connected) where connected[i] says point i and i+1 are neighbours
    on the same contour.
    """
    empty = (np.zeros(0, np.int64),) * 2 + (np.zeros(0, np.float32), np.zeros(0, bool))
    cs, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return empty
    pts = np.concatenate([c[:, 0, :] for c in cs])
    cid = np.concatenate([np.full(len(c), i) for i, c in enumerate(cs)])
    xs, ys = pts[:, 0].astype(np.int64), pts[:, 1].astype(np.int64)
    keep = np.ones(len(xs), bool)
    if border_exclude:
        H, W = binary.shape
        b = border_exclude
        keep &= (xs >= b) & (ys >= b) & (xs < W - b) & (ys < H - b)
    others = labels.copy()
    others[binary] = 0
    neighbour = cv2.dilate(others, np.ones((5, 5), np.uint8))[ys, xs]  # label just outside
    front = [int(v) for v in np.unique(neighbour) if v and is_in_front(int(v), value, extents)]
    if front:
        keep &= ~np.isin(neighbour, front)
    step = max(1, int(math.ceil(keep.sum() / cfg["max_template_points"])))
    idx = np.flatnonzero(keep)[::step]  # uniform subsample, contour order preserved
    if len(idx) == 0:
        return empty
    xs, ys, cid = xs[idx], ys[idx], cid[idx]
    connected = np.zeros(len(xs), bool)
    connected[:-1] = (cid[:-1] == cid[1:]) & (np.maximum(np.abs(np.diff(xs)), np.abs(np.diff(ys))) <= step + 1)
    soft = cv2.GaussianBlur(binary.astype(np.float32), (0, 0), 1.5)
    gx = cv2.Sobel(soft, cv2.CV_32F, 1, 0)[ys, xs]
    gy = cv2.Sobel(soft, cv2.CV_32F, 0, 1)[ys, xs]
    theta = np.mod(np.arctan2(gy, gx), np.pi)
    return ys, xs, theta, connected


def continuous_support(supported: np.ndarray, connected: np.ndarray, min_run: int) -> np.ndarray:
    """Fraction of template points whose support lies in a run of >= min_run consecutive points.

    A real outline produces long unbroken stretches of matching edges; texture, scribbles and
    noise produce short scattered hits. Discarding short runs removes most chance support.
    """
    n = len(supported)
    kept = np.zeros(n, bool)
    run_start = None
    for i in range(n + 1):
        on = i < n and supported[i] and (run_start is None or connected[i - 1])
        if on and run_start is None:
            run_start = i
        elif not on and run_start is not None:
            if i - run_start >= min_run:
                kept[run_start:i] = True
            run_start = i if (i < n and supported[i]) else None
    return kept


def sector_coverage(xs, ys, centre, kept: np.ndarray, n_sectors: int, min_frac: float) -> float:
    """Fraction of angular sectors (around the part centroid) whose outline is supported.

    A present part is outlined all the way round; coincidental structure (the straight rim of a
    plate next to an empty bolt hole, a single long scratch) supports only one or two sectors.
    Sectors containing no template points (e.g. an occluded side) are ignored.
    """
    ang = np.mod(np.arctan2(ys - centre[1], xs - centre[0]), 2 * np.pi)
    sec = np.minimum((ang / (2 * np.pi / n_sectors)).astype(int), n_sectors - 1)
    fracs = [kept[sec == k].mean() for k in range(n_sectors) if np.any(sec == k)]
    return float(np.mean([f >= min_frac for f in fracs])) if fracs else 0.0


def to_bins(theta: np.ndarray, cfg: dict) -> np.ndarray:
    nb = cfg["orientation_bins"]
    return (np.floor(np.mod(theta, np.pi) / (np.pi / nb)).astype(np.int32)) % nb


def chamfer_scores(dt_stack, ys, xs, bins, offsets, tol) -> np.ndarray:
    """Fraction of template points supported by a compatible real edge, for each offset."""
    H, W = dt_stack.shape[1:]
    yy = ys[None, :] + offsets[:, 1:2]
    xx = xs[None, :] + offsets[:, 0:1]
    inside = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
    d = dt_stack[bins[None, :], yy.clip(0, H - 1), xx.clip(0, W - 1)]
    return ((d <= tol) & inside).mean(axis=1)


def corrected_scores(dt_stack, ys, xs, bins, offsets, cfg):
    """Orientation-corrected boundary support.

    s_par  = support by real edges with the SAME orientation as the CAD boundary (+-34 deg)
    s_perp = support by real edges at the PERPENDICULAR orientation, same positions
    In isotropic clutter (patterned fabric, pasted scribbles, noise) s_par ~= s_perp, so the
    difference is ~0; a genuine boundary gives s_par high and s_perp low. This makes the score
    robust to dense texture without needing a separate background model.
    """
    nb, tol = cfg["orientation_bins"], cfg["edge_tolerance_px"]
    s_par = chamfer_scores(dt_stack, ys, xs, bins, offsets, tol)
    s_perp = chamfer_scores(dt_stack, ys, xs, (bins + nb // 2) % nb, offsets, tol)
    return s_par - s_perp, s_par, s_perp


def square_offsets(radius: int, step: int = 1, centre=(0, 0)) -> np.ndarray:
    r = np.arange(-radius, radius + 1, step)
    gx, gy = np.meshgrid(r, r)
    return np.stack([gx.ravel() + centre[0], gy.ravel() + centre[1]], axis=1)


def pose_points(xs, ys, theta, centre, angle_deg, scale):
    """Rotate/scale template points (and their edge orientations) about `centre`."""
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    dx, dy = xs - centre[0], ys - centre[1]
    rx = centre[0] + scale * (c * dx - s * dy)
    ry = centre[1] + scale * (s * dx + c * dy)
    return np.round(rx).astype(np.int64), np.round(ry).astype(np.int64), theta + a


def context_offset(part_binary, labels, extents, real, cfg) -> tuple[tuple[int, int], float]:
    """Align the part's neighbourhood (all CAD label boundaries around it) to the photo.

    Protruding parts (bolt heads, washers) show parallax that a single global transform cannot
    absorb. The neighbourhood - washer, plate edges, adjacent parts - fixes the local offset, so
    the part itself only needs a small residual search. This prevents a missing part's template
    from wandering off and latching onto unrelated edges.
    """
    H, W = labels.shape
    x, y, w, h = cv2.boundingRect(part_binary.astype(np.uint8))
    g = int(cfg["context_window_frac"] * max(w, h))
    x0, y0, x1, y1 = max(0, x - g), max(0, y - g), min(W, x + w + g), min(H, y + h + g)
    win = labels[y0:y1, x0:x1]
    pts = []
    for v in np.unique(win):
        if v == 0:
            continue
        ys, xs, th, _ = part_boundary_template(win == v, win, int(v), extents, cfg, border_exclude=3)
        pts.append((ys + y0, xs + x0, th))
    if not pts:
        return (0, 0), 0.0
    ys, xs, th = (np.concatenate(a) for a in zip(*pts))
    if len(ys) > 2 * cfg["max_template_points"]:
        keep = np.linspace(0, len(ys) - 1, 2 * cfg["max_template_points"]).astype(int)
        ys, xs, th = ys[keep], xs[keep], th[keep]
    offsets = square_offsets(cfg["context_search_px"])
    score, _, _ = corrected_scores(real["dt_stack"], ys, xs, to_bins(th, cfg), offsets, cfg)
    best = int(np.argmax(score))
    if score[best] < cfg["context_min_score"]:
        return (0, 0), float(score[best])
    return (int(offsets[best][0]), int(offsets[best][1])), float(score[best])


def match_part(part_binary_work: np.ndarray, value: int, labels_work: np.ndarray, extents: dict, real: dict,
               cad_crop_gray: np.ndarray | None, cfg: dict) -> dict:
    """Evidence for one part at its expected location in the real photo."""
    ys, xs, theta, connected = part_boundary_template(part_binary_work, labels_work, value, extents, cfg)
    ev = {"template_points": int(len(ys))}
    if len(ys) < cfg["min_template_points"]:
        return ev
    x0, y0, w, h = cv2.boundingRect(part_binary_work.astype(np.uint8))
    H, W = labels_work.shape
    centre = (float(xs.mean()), float(ys.mean()))
    if w * h > cfg["large_part_frac"] * H * W:
        # Large structural parts: the global registration already aligns them; no pose search.
        ctx, ctx_score, radius, poses = (0, 0), None, cfg["context_search_px"] // 3, [(0.0, 1.0)]
    else:
        ctx, ctx_score = context_offset(part_binary_work, labels_work, extents, real, cfg)
        radius = cfg["part_search_px"]
        # Fasteners can sit at any rotation about their axis and appear slightly smaller/larger
        # through perspective; presence verification must tolerate that (checking the rotation
        # is Problem Statement 2), so a small similarity-pose search is done about the centroid.
        r, st = cfg["rotation_search_deg"], cfg["rotation_step_deg"]
        poses = [(a, s) for a in np.arange(-r, r + 1e-6, st) for s in cfg["scale_search"]]
    offsets = square_offsets(radius, centre=ctx)
    best = (-1.0, None)
    for angle, scale in poses:
        px, py, pth = pose_points(xs, ys, theta, centre, angle, scale)
        score, s_par, s_perp = corrected_scores(real["dt_stack"], py, px, to_bins(pth, cfg), offsets, cfg)
        k = int(np.argmax(score))
        if score[k] > best[0]:
            best = (float(score[k]), (angle, scale, offsets[k], float(s_par[k]), float(s_perp[k])))
    raw_score, (angle, scale, (dx, dy), s_par, s_perp) = best

    # Continuity check at the best pose: only support in unbroken runs along the outline counts.
    nb, tol = cfg["orientation_bins"], cfg["edge_tolerance_px"]
    px, py, pth = pose_points(xs, ys, theta, centre, angle, scale)
    # Run length is specified in pixels; convert using the actual spacing of template points.
    gaps = np.maximum(np.abs(np.diff(xs)), np.abs(np.diff(ys)))[connected[:-1]]
    spacing = float(np.median(gaps)) if len(gaps) else 1.0
    min_run = max(3, int(round(cfg["min_run_px"] / max(spacing, 1.0))))
    def supported(bins):
        Hh, Ww = real["dt_stack"].shape[1:]
        yy, xx = py + dy, px + dx
        ins = (yy >= 0) & (yy < Hh) & (xx >= 0) & (xx < Ww)
        return (real["dt_stack"][bins, yy.clip(0, Hh - 1), xx.clip(0, Ww - 1)] <= tol) & ins
    kept_par = continuous_support(supported(to_bins(pth, cfg)), connected, min_run)
    kept_perp = continuous_support(supported((to_bins(pth, cfg) + nb // 2) % nb), connected, min_run)
    c_par, c_perp = float(kept_par.mean()), float(kept_perp.mean())
    coverage = sector_coverage(px, py, centre, kept_par & ~kept_perp, cfg["coverage_sectors"],
                               cfg["coverage_min_frac"])
    score = c_par - c_perp

    # Supplementary (NOT used for the decision): SSIM between CAD crop and real crop.
    # Reported to document that raw appearance similarity does not separate present/absent here.
    ssim_val = None
    if cad_crop_gray is not None:
        X0, Y0 = x0 + int(dx), y0 + int(dy)
        if 0 <= X0 and 0 <= Y0 and X0 + w <= W and Y0 + h <= H and min(w, h) >= 7:
            ssim_val = float(structural_similarity(cad_crop_gray, real["gray"][Y0:Y0 + h, X0:X0 + w], data_range=255))

    ev.update(match_score=round(score, 4), raw_oriented_score=round(raw_score, 4),
              parallel_edge_support=round(c_par, 4), perpendicular_edge_support=round(c_perp, 4),
              sector_coverage=round(coverage, 4),
              best_offset_px=[int(dx), int(dy)], best_rotation_deg=float(angle), best_scale=float(scale),
              pose_centre_work_px=[round(centre[0], 1), round(centre[1], 1)],
              context_offset_px=list(ctx), context_score=None if ctx_score is None else round(ctx_score, 4),
              supplementary_ssim=None if ssim_val is None else round(ssim_val, 4))
    return ev


def posed_contours(binary: np.ndarray, res: dict) -> list[np.ndarray]:
    """CAD contour of a part transformed by the pose found during matching (for drawing)."""
    cs, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if "best_offset_px" not in res:
        return cs
    cx, cy = res["pose_centre_work_px"]
    out = []
    for c in cs:
        pts = c[:, 0, :].astype(np.float64)
        px, py, _ = pose_points(pts[:, 0], pts[:, 1], np.zeros(len(pts)), (cx, cy),
                                res["best_rotation_deg"], res["best_scale"])
        out.append(np.stack([px + res["best_offset_px"][0], py + res["best_offset_px"][1]], 1)
                   .astype(np.int32)[:, None, :])
    return out


# --------------------------------------------------------------------------------------
# 6. Classification
# --------------------------------------------------------------------------------------
def classify(part: CadPart, ev: dict, registration_valid: bool, cfg: dict) -> tuple[str, float, str]:
    """Return (status, confidence in that status [0..1], reason)."""
    if part.area_px == 0:
        why = ("only anti-aliasing fringe pixels in the mask" if part.raw_area_px else "no pixels in the mask")
        return "UNCERTAIN", 0.0, (f"Not visible in the CAD view ({why}; part is occluded from this viewpoint) - "
                                  f"cannot be verified from this photograph.")
    if part.area_px < cfg["min_visible_area_px"] or "match_score" not in ev:
        return "UNCERTAIN", 0.0, (f"Only {part.area_px} px visible in the CAD view - too little visible boundary "
                                  f"to verify reliably.")
    s, cov = ev["match_score"], ev["sector_coverage"]
    tp, ta = cfg["present_threshold"], cfg["absent_threshold"]
    cp, ca = cfg["present_min_coverage"], cfg["absent_max_coverage"]
    evidence = (f"outline support {s:.2f} (same-orientation {ev['parallel_edge_support']:.0%}, "
                f"perpendicular clutter {ev['perpendicular_edge_support']:.0%}), "
                f"angular coverage {cov:.0%}")
    if s >= tp and cov >= cp:
        # Confidence grows with how far BOTH cues clear their thresholds (the weaker cue limits it).
        conf = 0.5 + 0.5 * min(1.0, (s - tp) / 0.25, (cov - cp) / (1 - cp))
        status, reason = "PRESENT", f"CAD outline found all round the expected location: {evidence}."
    elif s <= ta or cov <= ca:
        # Confidence grows with how far the stronger "absent" cue lies below its threshold.
        margin = max((ta - s) / ta if s <= ta else 0.0, (ca - cov) / ca if cov <= ca else 0.0)
        conf = 0.5 + 0.5 * min(1.0, margin + 0.2)
        status, reason = "ABSENT", f"CAD outline not found at the expected location: {evidence}."
    else:
        # Neither decision is supported; a fixed low confidence flags it for manual review.
        conf = 0.25
        status, reason = "UNCERTAIN", f"Ambiguous evidence between thresholds: {evidence}."
    if not registration_valid and status == "ABSENT":
        # Without a valid CAD->photo alignment the expected location itself is unknown, so a
        # missing outline is not evidence of a missing part (wrong photo, failed alignment).
        status, conf = "UNCERTAIN", 0.25
        reason = f"Global registration failed - expected location unreliable, cannot claim absence ({evidence})."
    elif not registration_valid and status == "PRESENT":
        # Positive outline evidence remains meaningful, but with reduced confidence.
        conf *= 0.6
        reason += " Global registration unreliable - confidence reduced."
    return status, round(float(max(conf, 0.0)), 3), reason


# --------------------------------------------------------------------------------------
# Inspection driver
# --------------------------------------------------------------------------------------
def inspect_real_image(assembly: Assembly, cad_bgr, labels, parts, real_path: Path, cfg: dict) -> dict:
    real_bgr = load_image_bgr(real_path)
    real = preprocess_real(real_bgr, cfg)
    work_shape = real["gray"].shape

    # Bring CAD render + label mask to the working resolution of this photo.
    cad_work = cv2.resize(cad_bgr, (work_shape[1], work_shape[0]), interpolation=cv2.INTER_AREA)
    labels_work = cv2.resize(labels, (work_shape[1], work_shape[0]), interpolation=cv2.INTER_NEAREST)
    if cad_bgr.shape[:2] != real_bgr.shape[:2]:
        log.warning("CAD (%s) and real (%s) resolutions differ - registration must absorb it",
                    cad_bgr.shape[:2], real_bgr.shape[:2])
    reg = register_cad_to_real(cad_work, real["gray"], (labels_work > 0).astype(np.uint8) * 255, cfg)
    A = reg["matrix"]
    warped_labels = cv2.warpAffine(labels_work, A, (work_shape[1], work_shape[0]), flags=cv2.INTER_NEAREST)
    cad_gray_warped = cv2.warpAffine(enhance_gray(cad_work), A, (work_shape[1], work_shape[0]))

    extents = label_extents(warped_labels)
    results = []
    for part in parts:
        binary = (warped_labels == part.stencil_value)
        ev = {"template_points": 0}
        if binary.any():
            x, y, w, h = cv2.boundingRect(binary.astype(np.uint8))
            ev = match_part(binary, part.stencil_value, warped_labels, extents, real, cad_gray_warped[y:y + h, x:x + w], cfg)
        status, conf, reason = classify(part, ev, reg["valid"], cfg)
        results.append({
            "component": part.name, "stencil_value": part.stencil_value, "status": status,
            "confidence": conf, "reason": reason, "cad_visible_area_px": part.area_px,
            "cad_raw_mask_px": part.raw_area_px,
            "cad_bbox_xywh": list(part.bbox), **ev,
        })

    counts = {s: sum(r["status"] == s for r in results) for s in ("PRESENT", "ABSENT", "UNCERTAIN")}
    reg_report = {k: v for k, v in reg.items() if k != "matrix"}
    reg_report["affine_cad_to_real_work"] = np.round(A, 5).tolist()
    return {
        "assembly_id": assembly.assembly_id,
        "real_image": real_path.name,
        "cad_image": assembly.cad_path.name,
        "mask_image": assembly.mask_path.name,
        "part_map_json": assembly.json_path.name,
        "note": "Algorithmic prediction - no ground-truth presence labels were supplied with the dataset.",
        "registration": reg_report,
        "total_expected_parts": len(results),
        "total_present": counts["PRESENT"],
        "total_absent": counts["ABSENT"],
        "total_uncertain": counts["UNCERTAIN"],
        "thresholds": {k: cfg[k] for k in ("present_threshold", "present_min_coverage", "absent_threshold",
                                            "absent_max_coverage", "edge_tolerance_px",
                                            "part_search_px", "context_search_px", "min_visible_area_px")},
        "components": results,
        # runtime-only (stripped before saving)
        "_real_bgr": real_bgr, "_real_work": real["work"], "_warped_labels": warped_labels,
        "_scale": real["scale"], "_edges": real["edges"],
    }


# --------------------------------------------------------------------------------------
# 7. Visualisation
# --------------------------------------------------------------------------------------
def distinct_colours(n: int) -> list[tuple[int, int, int]]:
    """Well-separated BGR colours (golden-ratio hue stepping)."""
    cols = []
    for i in range(n):
        h = int((i * 0.618033988749895 % 1.0) * 179)
        s, v = (255, 255) if i % 2 == 0 else (200, 230)
        cols.append(tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0]))
    return cols


def to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def colourise_labels(labels: np.ndarray, parts: list[CadPart]) -> np.ndarray:
    out = np.zeros(labels.shape + (3,), np.uint8)
    for part, col in zip(parts, distinct_colours(len(parts))):
        out[labels == part.stencil_value] = col
    return out


def short_name(name: str, n: int = 28) -> str:
    return name if len(name) <= n else name[: n - 3] + "..."


def bbox_of(binary):
    ys, xs = np.nonzero(binary)
    return xs.min(), ys.min(), xs.max(), ys.max()


def crop_to_content(*imgs, ref_mask, pad_frac=0.08):
    x0, y0, x1, y1 = bbox_of(ref_mask)
    p = int(pad_frac * max(x1 - x0, y1 - y0))
    H, W = ref_mask.shape
    x0, y0, x1, y1 = max(0, x0 - p), max(0, y0 - p), min(W, x1 + p), min(H, y1 + p)
    return [im[y0:y1, x0:x1] for im in imgs]


def save_dataset_preview(assembly: Assembly, cad_bgr, raw_mask, labels, mapping, parts, mask_info, warnings):
    reals, real_paths = [], []
    for p in assembly.real_paths:
        try:
            reals.append(load_image_bgr(p))
            real_paths.append(p)
        except FileNotFoundError:
            log.error("Unreadable photo %s - left out of the preview", p.name)
    raw_labels = decode_label_mask(raw_mask)[0]
    show = [("CAD render: " + assembly.cad_path.name, to_rgb(cad_bgr)),
            ("Raw mask (false colour): " + assembly.mask_path.name, to_rgb(colourise_labels(raw_labels, parts)))]
    show += [("Real: " + p.name, to_rgb(im)) for p, im in zip(real_paths, reals)]
    cols = min(3, len(show))
    img_rows = math.ceil(len(show) / cols)
    fig = plt.figure(figsize=(6.5 * cols, 4.6 * img_rows + 3.6))
    gs = fig.add_gridspec(img_rows + 1, cols, height_ratios=[4.6] * img_rows + [3.4])
    for k, (title, im) in enumerate(show):
        ax = fig.add_subplot(gs[k // cols, k % cols])
        ax.imshow(cv2.resize(im, None, fx=0.3, fy=0.3, interpolation=cv2.INTER_AREA))
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    mask_vals = set(np.unique(raw_labels).tolist()) - {0}
    json_vals = set(mapping)
    fringe_only = [p.stencil_value for p in parts if p.raw_area_px and not p.area_px]
    raw_cad = cv2.imread(str(assembly.cad_path), cv2.IMREAD_UNCHANGED)
    lines = [f"Assembly: {assembly.assembly_id}",
             f"CAD  {assembly.cad_path.name}: {raw_cad.shape} {raw_cad.dtype}",
             f"Mask {assembly.mask_path.name}: {raw_mask.shape} {raw_mask.dtype}",
             f"  format: {mask_info}"]
    for p in assembly.real_paths:
        r = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        lines.append(f"Real {p.name}: {r.shape} {r.dtype}" if r is not None else f"Real {p.name}: UNREADABLE")
    lines += [f"JSON {assembly.json_path.name}: {len(mapping)} parts, values {min(json_vals)}..{max(json_vals)}",
              f"Mask unique non-zero values: {len(mask_vals)}",
              f"In JSON but 0 px in mask: {sorted(json_vals - mask_vals) or 'none'}",
              f"In mask but not in JSON: {sorted(mask_vals - json_vals) or 'none'}",
              f"Only anti-aliasing fringe pixels (removed): {fringe_only or 'none'}",
              f"Visible parts after fringe cleaning: {sum(p.area_px > 0 for p in parts)}"]
    lines += [f"WARNING: {w}" for w in warnings]
    ax = fig.add_subplot(gs[img_rows, :])
    ax.axis("off")
    ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=8.5,
            transform=ax.transAxes, wrap=True)
    fig.suptitle(f"Dataset preview - {assembly.assembly_id}", fontsize=14)
    fig.tight_layout()
    out = SHOT_DIRS["dataset_preview"] / f"{safe(assembly.assembly_id)}_preview.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)

    # Per-part pixel count vs JSON table
    fig, ax = plt.subplots(figsize=(14, 0.32 * len(parts) + 1.5))
    names = [f"{p.stencil_value:>3}  {short_name(p.name, 44)}" for p in parts]
    areas = [p.area_px for p in parts]
    ys = np.arange(len(parts))
    ax.barh(ys, [p.raw_area_px or np.nan for p in parts], color="#d9a441", label="raw mask pixels")
    ax.barh(ys, [a or np.nan for a in areas], color="#3a7bd5", height=0.5, label="after removing anti-aliasing fringes")
    ax.set_yticks(ys, names)
    ax.set_xlim(left=1)
    ax.set_xscale("log")
    ax.invert_yaxis()
    ax.legend(loc="lower right")
    ax.set_xlabel("pixels in CAD mask (log scale); no blue bar = not genuinely visible in the CAD view")
    ax.set_title(f"JSON stencil value -> part name -> mask pixel count ({assembly.assembly_id})")
    for i, p in enumerate(parts):
        ax.text(max(areas[i], p.raw_area_px, 1) * 1.15, i, f"{p.area_px} (raw {p.raw_area_px})", va="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(SHOT_DIRS["dataset_preview"] / f"{safe(assembly.assembly_id)}_mask_vs_json.png", dpi=110)
    plt.close(fig)
    return lines


def save_cad_segmentation(assembly: Assembly, cad_bgr, labels, parts):
    colours = distinct_colours(len(parts))
    overlay = cad_bgr.copy()
    seg = colourise_labels(labels, parts)
    fg = labels > 0
    overlay[fg] = (0.35 * cad_bgr[fg] + 0.65 * seg[fg]).astype(np.uint8)
    for part, col in zip(parts, colours):
        if part.area_px:
            cv2.drawContours(overlay, part.contours, -1, (255, 255, 255), 2)
    cad_c, ov_c = crop_to_content(cad_bgr, overlay, ref_mask=fg)
    x_off, y_off = bbox_of(fg)[:2]
    pad = int(0.08 * max(bbox_of(fg)[2] - x_off, bbox_of(fg)[3] - y_off))
    x_off, y_off = max(0, x_off - pad), max(0, y_off - pad)

    fig = plt.figure(figsize=(22, 11))
    ax1 = fig.add_axes([0.0, 0.03, 0.33, 0.9]); ax1.imshow(to_rgb(cad_c)); ax1.set_title("CAD render"); ax1.axis("off")
    ax2 = fig.add_axes([0.33, 0.03, 0.40, 0.9]); ax2.imshow(to_rgb(ov_c)); ax2.axis("off")
    ax2.set_title("CAD components (distinct colour per part, index = legend)")
    for i, (part, col) in enumerate(zip(parts, colours)):
        if part.area_px:
            cx, cy = part.centroid
            ax2.annotate(str(i + 1), (cx - x_off, cy - y_off), color="white", fontsize=8, ha="center", va="center",
                         bbox=dict(boxstyle="round,pad=0.15", fc=tuple(c / 255 for c in col[::-1]), ec="white", lw=0.5))
    handles = [Patch(color=tuple(c / 255 for c in col[::-1]),
                     label=f"{i + 1:>2}. {short_name(p.name, 40)}  (v={p.stencil_value}, {p.area_px} px)"
                     + ("  [not visible]" if p.area_px == 0 else ""))
               for i, (p, col) in enumerate(zip(parts, colours))]
    ax3 = fig.add_axes([0.74, 0.03, 0.26, 0.9]); ax3.axis("off")
    ax3.legend(handles=handles, loc="upper left", fontsize=8, frameon=False)
    fig.suptitle(f"CAD segmentation - {assembly.assembly_id} ({len(parts)} parts in JSON, "
                 f"{sum(p.area_px > 0 for p in parts)} visible)", fontsize=14)
    fig.savefig(SHOT_DIRS["cad_segmentation"] / f"{safe(assembly.assembly_id)}_cad_segmentation.png", dpi=100)
    plt.close(fig)
    return overlay


def draw_detection_overlay(report: dict, parts: list[CadPart], show_status=("PRESENT", "UNCERTAIN")):
    """Draw each part's CAD boundary at its matched position on the (working-resolution) photo."""
    img = report["_real_work"].copy()
    fill = img.copy()
    wl = report["_warped_labels"]
    for part, res in zip(parts, report["components"]):
        if res["status"] not in show_status or not (wl == part.stencil_value).any():
            continue
        binary = wl == part.stencil_value
        if res["status"] == "PRESENT":
            cs = posed_contours(binary, res)
        else:
            cs, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        col = STATUS_COLOURS_BGR[res["status"]]
        cv2.drawContours(fill, cs, -1, col, -1)
        cv2.drawContours(img, cs, -1, col, 2)
    return cv2.addWeighted(fill, 0.30, img, 0.70, 0)


def label_parts(ax, report, parts, statuses, x_off=0, y_off=0, offset=True):
    wl = report["_warped_labels"]
    for i, (part, res) in enumerate(zip(parts, report["components"])):
        if res["status"] not in statuses or not (wl == part.stencil_value).any():
            continue
        ys, xs = np.nonzero(wl == part.stencil_value)
        dx, dy = res.get("best_offset_px", [0, 0]) if (offset and res["status"] == "PRESENT") else (0, 0)
        ax.annotate(f"{i + 1}", (xs.mean() + dx - x_off, ys.mean() + dy - y_off), color="white", fontsize=7,
                    ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.12", fc=STATUS_COLOURS_RGB[res["status"]], ec="none", alpha=0.9))


def save_real_detection(report: dict, parts: list[CadPart], tag: str):
    overlay = draw_detection_overlay(report, parts, ("PRESENT", "UNCERTAIN"))
    fg = report["_warped_labels"] > 0
    (ov_c,) = crop_to_content(overlay, ref_mask=fg, pad_frac=0.12)
    x0, y0, x1, y1 = bbox_of(fg)
    p = int(0.12 * max(x1 - x0, y1 - y0))
    x_off, y_off = max(0, x0 - p), max(0, y0 - p)
    fig = plt.figure(figsize=(20, 11))
    ax = fig.add_axes([0.0, 0.02, 0.62, 0.9]); ax.imshow(to_rgb(ov_c)); ax.axis("off")
    label_parts(ax, report, parts, ("PRESENT", "UNCERTAIN"), x_off, y_off)
    ax.set_title("Green = PRESENT (CAD boundary drawn at its matched position)   Amber = UNCERTAIN (expected position)")
    rows = [f"{i + 1:>2}. {short_name(r['component'], 34):<34} {r['status']:<9} "
            + (f"score={r['match_score']:.2f} cov={r['sector_coverage']:.2f} conf={r['confidence']:.2f}"
               if "match_score" in r else "not verifiable (not visible in CAD view)")
            for i, r in enumerate(report["components"])]
    ax2 = fig.add_axes([0.63, 0.02, 0.37, 0.9]); ax2.axis("off")
    for k, (row, r) in enumerate(zip(rows, report["components"])):
        ax2.text(0, 1 - k * (0.95 / max(len(rows), 30)), row, family="monospace", fontsize=7.6,
                 color=STATUS_COLOURS_RGB[r["status"]] if r["status"] != "PRESENT" else (0, 0.5, 0),
                 transform=ax2.transAxes, va="top")
    fig.suptitle(f"Real-image detection - {report['assembly_id']} / {report['real_image']}  |  "
                 f"present {report['total_present']}, absent {report['total_absent']}, "
                 f"uncertain {report['total_uncertain']} of {report['total_expected_parts']}", fontsize=13)
    fig.savefig(SHOT_DIRS["real_detection"] / f"{tag}_detection.png", dpi=100)
    plt.close(fig)
    return overlay


def save_missing_parts(report: dict, parts: list[CadPart], cad_bgr, tag: str):
    absent = [(i, p, r) for i, (p, r) in enumerate(zip(parts, report["components"])) if r["status"] == "ABSENT"]
    wl = report["_warped_labels"]
    work = report["_real_work"].copy()
    scale = report["_scale"]
    for i, p, r in absent:
        cs, _ = cv2.findContours((wl == p.stencil_value).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(work, cs, -1, STATUS_COLOURS_BGR["ABSENT"], 3)
        x, y, w, h = cv2.boundingRect(np.vstack(cs))
        cv2.putText(work, f"{i + 1}", (x + w + 4, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 230), 2)

    n = len(absent)
    fig = plt.figure(figsize=(20, 7 + 3.2 * max(1, math.ceil(n / 3))))
    gs = fig.add_gridspec(1 + max(1, math.ceil(n / 3)), 6, height_ratios=[2.2] + [1] * max(1, math.ceil(n / 3)))
    ax = fig.add_subplot(gs[0, :])
    (crop,) = crop_to_content(work, ref_mask=wl > 0, pad_frac=0.1)
    ax.imshow(to_rgb(crop)); ax.axis("off")
    if n:
        ax.set_title(f"{n} part(s) classified ABSENT. Red outline = where the CAD model EXPECTS the part "
                     f"(projected CAD outline, not a detection).")
    else:
        ax.set_title("No component classified ABSENT in this image.")
    for k, (i, p, r) in enumerate(absent):
        row, col = 1 + k // 3, (k % 3) * 2
        # CAD reference crop (full-resolution CAD) and real crop at the expected location.
        x, y, w, h = p.bbox
        pad = int(0.6 * max(w, h))
        cad_c = cad_bgr[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad].copy()
        cv2.drawContours(cad_c, [c - [max(0, x - pad), max(0, y - pad)] for c in p.contours], -1, (30, 30, 230), 3)
        b = (wl == p.stencil_value).astype(np.uint8)
        X, Y, W, Hh = cv2.boundingRect(b)
        pd = int(0.6 * max(W, Hh))
        real_c = report["_real_work"][max(0, Y - pd):Y + Hh + pd, max(0, X - pd):X + W + pd].copy()
        cs, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(real_c, [c - [max(0, X - pd), max(0, Y - pd)] for c in cs], -1, (30, 30, 230), 1)
        a1, a2 = fig.add_subplot(gs[row, col]), fig.add_subplot(gs[row, col + 1])
        a1.imshow(to_rgb(cad_c)); a1.axis("off"); a1.set_title(f"{i + 1}. CAD: {short_name(p.name, 24)}", fontsize=9, color="red")
        a2.imshow(to_rgb(real_c)); a2.axis("off")
        a2.set_title(f"real @ expected pos.  score {r['match_score']:.2f}", fontsize=9, color="red")
    if not n:
        ax2 = fig.add_subplot(gs[1, :]); ax2.axis("off")
        unc = [r["component"] for r in report["components"] if r["status"] == "UNCERTAIN"]
        ax2.text(0.01, 0.9, f"UNCERTAIN (not verifiable, not counted as missing): {len(unc)}\n" +
                 "\n".join(textwrap_list(unc)), va="top", family="monospace", fontsize=9)
    fig.suptitle(f"Missing components - {report['assembly_id']} / {report['real_image']}", fontsize=14)
    fig.tight_layout()
    fig.savefig(SHOT_DIRS["missing_parts"] / f"{tag}_missing.png", dpi=100)
    plt.close(fig)


def textwrap_list(items, width=150):
    lines, cur = [], ""
    for it in items:
        if len(cur) + len(it) + 2 > width:
            lines.append(cur)
            cur = ""
        cur += it + ";  "
    return lines + [cur] if cur else lines


def save_final_comparison(report, parts, cad_bgr, cad_seg_overlay, detection_overlay, tag):
    labels_full_fg = cv2.resize((report["_warped_labels"] > 0).astype(np.uint8),
                                (report["_real_bgr"].shape[1], report["_real_bgr"].shape[0]),
                                interpolation=cv2.INTER_NEAREST)
    cad_c, seg_c = crop_to_content(cad_bgr, cad_seg_overlay, ref_mask=labels_full_fg > 0 if cad_bgr.shape[:2] == labels_full_fg.shape else cad_seg_overlay.any(axis=2))
    (real_c,) = crop_to_content(report["_real_work"], ref_mask=report["_warped_labels"] > 0)
    det_all = draw_detection_overlay(report, parts, ("PRESENT", "UNCERTAIN", "ABSENT"))
    (det_c,) = crop_to_content(det_all, ref_mask=report["_warped_labels"] > 0)

    fig = plt.figure(figsize=(24, 13))
    gs = fig.add_gridspec(2, 3)
    for k, (title, im) in enumerate([("1. CAD render", cad_c), ("2. CAD segmentation", seg_c), ("3. Real photograph", real_c),
                                     ("4. Inspection result (green present / red absent-expected / amber uncertain)", det_c)]):
        ax = fig.add_subplot(gs[k // 3, k % 3]); ax.imshow(to_rgb(im)); ax.axis("off"); ax.set_title(title, fontsize=12)
    ax = fig.add_subplot(gs[1, 1:]); ax.axis("off")
    absent = [r for r in report["components"] if r["status"] == "ABSENT"]
    unc = [r for r in report["components"] if r["status"] == "UNCERTAIN"]
    reg = report["registration"]
    txt = [f"5. SUMMARY  ({report['note']})", "",
           f"Expected parts (JSON): {report['total_expected_parts']}",
           f"PRESENT  : {report['total_present']}",
           f"ABSENT   : {report['total_absent']}",
           f"UNCERTAIN: {report['total_uncertain']}", "",
           f"Registration: {reg['method']}  valid={reg['valid']}  "
           f"(ECC cc={reg.get('ecc_correlation', '-')}, SIFT inliers={reg['sift_ransac_inliers']})", "",
           "MISSING (ABSENT):"]
    txt += [f"  - {r['component']}  (score {r['match_score']:.2f}, conf {r['confidence']:.2f})" for r in absent] or ["  none"]
    txt += ["", f"UNCERTAIN ({len(unc)}): mostly parts hidden or only a few pixels visible in the CAD view"]
    txt += ["  " + l for l in textwrap_list([short_name(r["component"], 30) for r in unc], 95)]
    ax.text(0.0, 1.0, "\n".join(txt), va="top", family="monospace", fontsize=10.5, transform=ax.transAxes)
    fig.suptitle(f"CAD vs Real inspection - {report['assembly_id']} / {report['real_image']}", fontsize=16)
    fig.tight_layout()
    fig.savefig(SHOT_DIRS["final_results"] / f"{tag}_final.png", dpi=95)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------------------
def safe(s: str) -> str:
    return re.sub(r"[^\w.-]+", "_", s).strip("_")


def save_reports(report: dict, tag: str):
    clean = {k: v for k, v in report.items() if not k.startswith("_")}
    (REPORT_DIR / f"{tag}_report.json").write_text(json.dumps(clean, indent=2), encoding="utf-8")
    cols = ["assembly_id", "real_image", "component", "stencil_value", "status", "confidence", "match_score",
            "sector_coverage", "parallel_edge_support", "perpendicular_edge_support", "best_offset_px",
            "best_rotation_deg",
            "best_scale", "context_offset_px",
            "context_score", "template_points", "cad_visible_area_px", "cad_raw_mask_px", "supplementary_ssim",
            "reason"]
    with open(REPORT_DIR / f"{tag}_report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in report["components"]:
            row = {c: r.get(c, "") for c in cols}
            row.update(assembly_id=report["assembly_id"], real_image=report["real_image"])
            w.writerow(row)


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def process_assembly(assembly: Assembly, cfg: dict) -> list[dict]:
    log.info("=== Assembly %s (%d real image(s)) ===", assembly.assembly_id, len(assembly.real_paths))
    cad_bgr = load_image_bgr(assembly.cad_path)
    raw_mask = cv2.imread(str(assembly.mask_path), cv2.IMREAD_UNCHANGED)
    if raw_mask is None:
        raise FileNotFoundError(assembly.mask_path)
    labels, mask_info = decode_label_mask(raw_mask)
    mapping, warnings = load_part_mapping(assembly.json_path, assembly.mask_path.name)
    for w in warnings:
        log.warning(w)
    if labels.shape != cad_bgr.shape[:2]:
        log.warning("Mask %s and CAD %s differ in size - resizing mask", labels.shape, cad_bgr.shape[:2])
        labels = cv2.resize(labels, (cad_bgr.shape[1], cad_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
    labels, raw_counts = clean_label_mask(labels, cfg)
    parts = extract_cad_parts(cad_bgr, labels, mapping, raw_counts)
    log.info("Mask format: %s | %d parts in JSON, %d with raw mask pixels, %d visible after fringe cleaning",
             mask_info, len(parts), sum(p.raw_area_px > 0 for p in parts), sum(p.area_px > 0 for p in parts))

    preview_lines = save_dataset_preview(assembly, cad_bgr, raw_mask, labels, mapping, parts, mask_info, warnings)
    seg_overlay = save_cad_segmentation(assembly, cad_bgr, labels, parts)

    reports = []
    for real_path in assembly.real_paths:
        tag = safe(f"{assembly.assembly_id}__{real_path.stem}")
        log.info("Inspecting %s", real_path.name)
        try:
            report = inspect_real_image(assembly, cad_bgr, labels, parts, real_path, cfg)
        except (FileNotFoundError, cv2.error) as exc:  # one unreadable photo must not stop the others
            log.error("Skipping photo %s: %s", real_path.name, exc)
            continue
        report["dataset_inspection"] = preview_lines
        det = save_real_detection(report, parts, tag)
        save_missing_parts(report, parts, cad_bgr, tag)
        save_final_comparison(report, parts, cad_bgr, seg_overlay, det, tag)
        save_reports(report, tag)
        log.info("  registration: %s (valid=%s) | PRESENT %d  ABSENT %d  UNCERTAIN %d",
                 report["registration"]["method"], report["registration"]["valid"],
                 report["total_present"], report["total_absent"], report["total_uncertain"])
        for r in report["components"]:
            if r["status"] == "ABSENT":
                log.info("    ABSENT: %s (score %.2f)", r["component"], r["match_score"])
        reports.append({k: v for k, v in report.items() if not k.startswith("_")})
    return reports


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="CAD-to-real part presence inspection")
    parser.add_argument("--dataset", type=Path, default=DATASET_DIR, help="dataset root (default: project/dataset)")
    dataset_dir = parser.parse_args().dataset.resolve()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for d in [REPORT_DIR, *SHOT_DIRS.values()]:
        d.mkdir(parents=True, exist_ok=True)
    if not dataset_dir.exists():
        log.error("Dataset folder %s not found. Download the dataset into it first (see README).", dataset_dir)
        return 1
    assemblies = discover_assemblies(dataset_dir)
    if not assemblies:
        log.error("No complete assemblies (CAD + mask + JSON + real photo) found under %s", dataset_dir)
        return 1
    log.info("Discovered %d assemblies", len(assemblies))

    summary = []
    for asm in assemblies:
        try:
            for r in process_assembly(asm, CONFIG):
                summary.append({k: r[k] for k in ("assembly_id", "real_image", "total_expected_parts", "total_present",
                                                  "total_absent", "total_uncertain")}
                               | {"absent_parts": [c["component"] for c in r["components"] if c["status"] == "ABSENT"],
                                  "registration": r["registration"]["method"]})
        except (FileNotFoundError, ValueError, cv2.error) as exc:
            log.error("Skipping assembly %s: %s", asm.assembly_id, exc)
    (REPORT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSUMMARY")
    for s in summary:
        print(f"  {s['assembly_id']:<22} {s['real_image']:<24} expected={s['total_expected_parts']:>2} "
              f"present={s['total_present']:>2} absent={s['total_absent']:>2} uncertain={s['total_uncertain']:>2} "
              f"absent_parts={s['absent_parts']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
