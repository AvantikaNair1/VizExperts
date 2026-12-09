# CAD-to-Real Component Inspection (Problem Statement 1: part presence)

This tool checks a photograph of a physical assembly against the CAD model's rendered view. For each
component in the CAD part list it decides whether the part is **PRESENT**, **ABSENT** or
**UNCERTAIN** in the photograph. It saves annotated images and JSON/CSV reports.

Everything is classical computer vision (OpenCV, NumPy). No deep-learning model is used or downloaded.

> **Results are algorithmic predictions.** The dataset has no ground-truth presence labels. In the
> evaluation section below, "truth" means what I established by looking at the photographs and by
> pixel-differencing the edited test images against the original. It has not been independently
> verified.

The Problem Statement 2 architecture (position, orientation, dimensions, tolerances) is in
[architecture.md](architecture.md).

---

## 1. Problem statement

Given:
- a CAD render of an assembly,
- a per-pixel stencil mask that says which CAD part each pixel belongs to,
- a JSON map from part names to stencil values,
- one or more real photographs of the assembly,

decide for every part in the JSON whether it can be seen in the photograph where the CAD model
expects it.

## 2. Dataset

The dataset was downloaded from the shared Google Drive folder with `gdown` into
`project/dataset/` (107 MB). Its real structure **differs from the naming in the task brief**:

```
project/dataset/
├── 0000.json                 part map   {"Mask_00_00.bmp": [{"Name", "StencilValue", "NodeId"}, ...]}
├── FG_00.png                 CAD render (4032x3024, RGBA, black background)
├── Mask_00_00.bmp            stencil mask (4032x3024, 24-bit)
├── BG_00.png                 real photograph (reference, fully assembled)
├── BG_00_TestImage.png       BG_00 digitally edited: top-right bolt + washer painted out
├── BG_00_TestImage2.png      BG_00 edited: top-right bolt cut out and re-pasted at a different pose
├── BG_00_TestImage3.png      BG_00 edited: top-left bolt head replaced by a scribble
└── TestCase2/
    ├── 0000.json             part map (key is "0000_00.bmp" - does NOT match the mask filename)
    ├── FG_00.png             CAD render (2902x2176)
    ├── Mask_00_00.bmp        stencil mask
    └── BG_00.png             real photograph (the two top plate bolts are physically missing)
```

How the files belong together: `FG_<id>` is the CAD render, `Mask_<id>_*` its mask, `BG_<id>*`
are the real photos to inspect, and the single `*.json` in the folder is the part map. `main.py`
also recognises the `*_CAD.png / *_Mask.png / *_Real.jpeg / *_PartNamesToPixelMap.json` naming
from the brief, so either layout works without code changes.

### What inspecting the data showed (`output_screenshots/dataset_preview/`)

| Finding | Consequence for the implementation |
|---|---|
| The mask is a 3-channel BMP. B = G = 0, and the **red channel holds the StencilValue**. | `decode_label_mask()` detects which channel carries the labels rather than assuming. |
| The CAD render, mask and photo have the **same resolution** and are rendered from almost the same camera pose. | Registration only needs a small correction. A wide-baseline matcher is unnecessary. |
| The mask has **anti-aliasing fringes**. Where label 2 meets label 25, the interpolated edge pixels take values 9, 16 and so on, producing hundreds of 1–30 px fragments of unrelated labels. | 15 of 32 parts in assembly 1 and 14 of 32 in TestCase2 consist *only* of such fringes. A morphological opening plus fragment filter removes them (`clean_label_mask`). Without it, those parts were wrongly reported ABSENT. |
| Some JSON values have **0 pixels** (assembly 1: 29, 30, 31; TestCase2: 1, 3, 6, 10, ...). | These parts are hidden in this view. They are reported UNCERTAIN ("not verifiable from this viewpoint"), never ABSENT. |
| TestCase2's JSON key `0000_00.bmp` ≠ mask filename `Mask_00_00.bmp`. | The single key is used, and a warning is logged and printed in the preview. |
| Visible after cleaning: **14** parts (assembly 1), **8** parts (TestCase2). | The other parts cannot be checked from one photo. |

## 3. Algorithm

```
discover assemblies -> decode + clean mask -> extract CAD parts
      -> pre-process photo -> register CAD->photo (global)
      -> per part: context alignment -> pose-tolerant oriented chamfer matching
      -> continuity + angular-coverage evidence -> PRESENT / ABSENT / UNCERTAIN
      -> figures + JSON/CSV reports
```

**1. CAD part extraction.** For each JSON entry the code builds a binary mask from the cleaned label
image. From it, it computes contours, bounding box, area (raw and cleaned), centroid, and a crop of
the CAD render.

**2. Photo pre-processing.** Steps:
- Resize to a 2000 px long side, keeping the aspect ratio.
- Bilateral filter, which removes noise and fabric micro-texture but keeps edges.
- CLAHE (local contrast).
- Canny, with thresholds derived from Otsu's level.
- Edge orientation quantised into 8 bins, modulo 180°.

**3. Global registration: chosen by testing on the data.**
- *SIFT + Lowe ratio test + RANSAC* is tried first. On this data it **fails**. A dark, textured render and a grey painted photo share almost no local appearance:
  2–7 ratio-test matches and at most 3 RANSAC inliers per photo. These counts are logged in every
  report (`sift_ratio_matches`, `sift_ransac_inliers`); feature registration is rejected below 25
  inliers or for implausible transforms.
- *ECC* (enhanced correlation coefficient) **affine** alignment on gradient-magnitude images,
  coarse to fine, masked to the CAD silhouette. It converges to near-identity corrections
  (correlation 0.60–0.63; scale 0.99–1.01; rotation < 1°; shift 14–27 px). It is accepted only if scale stays within ±18%, rotation within 8° and
  translation within 10% of the image size.
- A full homography gave almost the same result. Affine was kept because the scene is 3-D, so a
  plane-induced homography is not physically justified.

**4. Per-part matching.** One global transform cannot absorb the parallax of protruding bolts
(10–30 px). Raw pixel similarity is meaningless across the render/photo domain gap. Matching
therefore uses **shape (outline) evidence**:
- *Occlusion-aware templates.* A boundary shared with a smaller part that lies in front (bolt
  head on washer, washer on plate) belongs to the front part. It is excluded from the back part's
  template, so a missing bolt does not count against its washer.
- *Context alignment.* The outlines of all CAD parts around the target (washer, plate edge,
  neighbours) are matched first (±30 px) to find the local offset. The part itself then gets
  only ±6 px of freedom, so a missing part's template cannot drift onto unrelated edges.
- *Pose tolerance.* The template is also searched over ±30° rotation (step 5°) and 0.9–1.1× scale.
  A bolt can sit at any rotation about its axis; whether the rotation is *correct* belongs to
  Problem Statement 2.
- *Orientation-corrected support.* Support counts template points that have a real edge within
  2.5 px *with the same orientation*, minus the support from edges at the *perpendicular*
  orientation. Isotropic clutter (patterned bedsheet, scribbles) supports both orientations
  equally and nets out to about 0. Orientation is taken modulo 180°, so it works even though
  contrast polarity flips between render and photo.
- *Continuity.* Support only counts in unbroken runs of at least 8 px along the ordered CAD
  outline. Texture gives short scattered hits; a real outline gives long runs.
- *Angular coverage.* The fraction of 8 sectors around the centroid whose outline is supported.
  This rejects coincidental straight edges, such as the plate rim next to an empty bolt hole.

**5. Classification** (all thresholds are in `CONFIG` at the top of `main.py`):

| Status | Rule |
|---|---|
| PRESENT | score ≥ 0.40 **and** coverage ≥ 0.60 |
| ABSENT | score ≤ 0.20 **or** coverage ≤ 0.40 |
| UNCERTAIN | anything in between, *or* the part is not visible in the CAD view, *or* < 1500 px visible, *or* global registration failed (an ABSENT verdict is never issued without a valid alignment) |

**How the thresholds were chosen.** I picked them by inspecting score and coverage distributions on
24 part instances whose state I established visually: 19 present, 5 missing. The scale range (±10%)
comes from a scale sweep. Empty holes score best at 0.7× (a bolt head is larger than its hole),
while present bolts peak at 0.9–1.2×. A size tolerance wide enough to admit a hole would accept the
wrong part. **No held-out data exists.** The thresholds should be re-validated on new assemblies.

`confidence` is a 0–1 value expressing how far the evidence clears the decision thresholds. It is
not a calibrated probability.

## 4. Installation

```bash
python -m pip install -r project/requirements.txt
```

If `project/dataset/` is empty, download the data (the Drive folder is public):

```bash
python -m gdown --folder "https://drive.google.com/drive/folders/1Jp_nGoG2EEFBWZ1fMJTdEDb9Kz5BJzCa" -O project/dataset
```

## 5. Execution

From the repository root:

```bash
python project/main.py
```

A full run (2 assemblies, 5 photographs) takes about 45 s on a laptop CPU. Output folders are created
automatically.

## 6. Outputs and how to read them

| Location | Content |
|---|---|
| `output_screenshots/dataset_preview/` | CAD render, raw mask, all photos, image sizes and channels, mask format, JSON ↔ mask consistency; a bar chart of raw vs cleaned pixels per stencil value. |
| `output_screenshots/cad_segmentation/` | Every visible CAD part in a distinct colour, numbered, with a legend (name, stencil value, area). |
| `output_screenshots/real_detection/` | The photo with **green** = PRESENT (the CAD outline drawn at the pose where it matched) and **amber** = UNCERTAIN (expected position), plus a per-part table. |
| `output_screenshots/missing_parts/` | **Red** = where the CAD model *expects* each ABSENT part (projected CAD outline, **not** a detection). Each part is shown with its CAD reference crop next to the photo crop at that location. |
| `output_screenshots/final_results/` | Side by side: CAD render, CAD segmentation, photo, inspection result, summary. |
| `project/reports/*_report.json` / `.csv` | Per-photo results: assembly id, component, status, confidence, score, coverage, edge support, matched offset/rotation/scale, context score, CAD areas, supplementary SSIM, reason. |
| `project/reports/summary.json` | One line per inspected photo. |

## 7. Results on the supplied data

| Photo | Visible parts | PRESENT | ABSENT | UNCERTAIN* | Parts reported ABSENT |
|---|---|---|---|---|---|
| `BG_00.png` (reference) | 14 | 13 | 0 | 19 | – |
| `BG_00_TestImage.png` | 14 | 11 | 2 | 19 | `large_washer_1`, `hex nut ... 1.021` (top-right bolt) |
| `BG_00_TestImage2.png` | 14 | 12 | 0 | 20 | – |
| `BG_00_TestImage3.png` | 14 | 13 | 0 | 19 | – |
| `TestCase2/BG_00.png` | 8 | 5 | 2 | 25 | `Bolts_M8_1`, `Bolts_M8_2` (two top plate bolts) |

\*Most UNCERTAIN parts are listed in the JSON but not visible in the CAD view (32 listed per
assembly; 14 and 8 visible).

Comparison with the visually established state:

| Case | Truth (visual) | Prediction | |
|---|---|---|---|
| TestImage: top-right bolt + washer painted out | missing | ABSENT (score 0.00, both parts) | ✔ |
| TestCase2: two top plate bolts (empty holes) | missing | ABSENT (score 0.26 / 0.29, coverage 0.38) | ✔ |
| TestImage2: top-right bolt re-pasted at a new pose | present | bolt PRESENT; washer UNCERTAIN | ✔ / partial |
| TestCase2: bottom-left plate bolt (low-contrast outline) | present | UNCERTAIN (score 0.27, coverage 0.50) | conservative |
| TestImage3: top-left bolt head replaced by a scribble | missing | **PRESENT** (score 0.40, coverage 0.63; reference 0.51 / 0.75) | ✘ known failure |
| All other visible parts in the reference photo | present | PRESENT | ✔ |
| `M8_nuts_3` (inner bolt seen through the box) | present | UNCERTAIN (0.30) | conservative |

Supplementary SSIM between the CAD crop and the photo crop does **not** separate the classes. Missing
parts score 0.49–0.56 and present ones 0.22–0.44, so it is reported but never used in the decision.

## 8. Known limitations

- **The scribble edit (TestImage3) is missed.** Hand-drawn strokes on top of the washer produce
  continuous, partly hexagon-aligned edges that pass both the continuity and coverage tests. A
  material/appearance cue (metal vs paint) or a learned verifier would be needed.
- **Thresholds come from this small dataset** (24 instances whose state I judged visually, no held-out set). Treat them
  as a starting point.
- **Low-contrast outlines** (light grey bolt on light grey plate) give weak Canny edges. Such parts
  come out UNCERTAIN instead of PRESENT: a safe failure, but it needs a human.
- **Hidden parts cannot be verified from one view.** 18 of 32 (assembly 1) and 24 of 32 (TestCase2)
  listed parts are invisible or only anti-aliasing fringes in this CAD view.
- **The approach assumes the photo is taken from roughly the rendered viewpoint.** That is the case
  in this dataset. If the photo cannot be aligned (very different viewpoint, wrong assembly), the
  registration check fails and every part is reported UNCERTAIN rather than ABSENT; a pose
  estimate and re-render would be needed (see architecture.md).
- **Occlusion ownership is a 2-D heuristic** (smaller part inside a larger part is in front). The
  correct source would be depth from the CAD renderer.
- **Presence only.** A part found at a slightly wrong place or rotation is still PRESENT. Position,
  orientation and dimensions are Problem Statement 2.
