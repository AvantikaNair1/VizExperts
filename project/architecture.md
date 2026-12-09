# Problem Statement 2: high-level architecture for geometric inspection

**Goal.** Extend part *presence* checking (Problem Statement 1, implemented in `main.py`) to
verify, for every component:

1. **Position:** is it where the CAD model puts it?
2. **Orientation:** is it rotated correctly?
3. **Dimensions:** do its physical sizes match the CAD specification?
4. **Tolerance:** are all deviations within engineering tolerances (pass/fail)?

This document is a design. It is not implemented.

---

## 1. What changes from Problem Statement 1

| | PS1 (implemented) | PS2 (proposed) |
|---|---|---|
| CAD input | A pre-rendered image, a 2-D stencil mask and a name map | The original **3-D geometry** (STEP / STL / assembly tree with part poses and PMI tolerances) |
| Camera | Unknown, uncalibrated, single photo | **Calibrated** intrinsics; multiple views and/or a depth sensor |
| Matching space | 2-D image plane (pixels) | **3-D object space (mm)** |
| Question answered | "Is there evidence of this part's outline where the render expects it?" | "Where is this part in 3-D, how is it rotated, how big is it, and by how much does it deviate from nominal?" |
| Output | PRESENT / ABSENT / UNCERTAIN + confidence | Per-part deviation vectors (mm, degrees), dimensional deltas, PASS / FAIL against tolerance |
| Reused from PS1 | | Data discovery, presence gate, part-level reporting, visual overlays |

PS1 becomes the **first gate** of PS2. Geometric measurement is attempted only for parts that are
present.

---

## 2. Why a single uncalibrated 2-D photo is not enough

The current dataset (one uncalibrated phone photo per assembly) **cannot support metric
inspection**:

- **Scale ambiguity.** Under perspective projection, an object twice as large and twice as far away
  gives the same image. Without a known reference length or depth, millimetres cannot be recovered.
- **Depth is lost.** A displacement along the viewing ray (e.g. a bolt not fully tightened) produces
  almost no image change. In-plane errors are visible; out-of-plane errors mostly are not.
- **Unknown intrinsics and lens distortion.** Focal length, principal point and radial distortion
  are unknown. Phone pipelines also crop, stabilise and resample. A pixel cannot be converted into a
  viewing ray, so even angles are biased.
- **Perspective foreshortening.** A 10 mm feature measures differently depending on its distance
  and its angle to the camera. That is why PS1 needs a ±10% scale tolerance just to *find* parts.
- **Orientation of symmetric parts is ambiguous.** A hex bolt looks identical every 60°, and a
  washer at every angle. Orientation is only defined up to the part's symmetry group.
- **Occlusion.** Hidden parts cannot be measured at all. In the supplied views, 18 of 32 and 24 of
  32 listed parts are not visible.

A single photo can at best give **relative, in-plane, qualitative** checks, such as "this bolt
is noticeably offset relative to its neighbours". It cannot give engineering-grade numbers.
PS2 therefore requires calibrated sensing.

---

## 3. Architecture

```mermaid
flowchart TB
    subgraph CAD["CAD side (offline, per product)"]
        A1["STEP / STL assembly<br/>+ PMI tolerances"] --> A2["Geometry extraction<br/>(OpenCascade / pythonocc)"]
        A2 --> A3["Per-part model:<br/>mesh, nominal pose T_cad,<br/>key features (axes, faces, holes),<br/>symmetry group, tolerances"]
        A3 --> A4["Synthetic renderer<br/>(RGB, depth, part-ID masks)"]
        A4 --> A5["Training data for<br/>detector / segmenter"]
    end

    subgraph ACQ["Acquisition (per inspection)"]
        B0["Camera calibration<br/>(intrinsics K, distortion,<br/>hand-eye / fixture extrinsics)"] --> B1
        B1["Calibrated multi-view RGB<br/>and/or RGB-D / structured light"] --> B2["Undistort, rectify,<br/>colour / exposure normalise"]
    end

    subgraph PERC["Perception"]
        B2 --> C1["Instance segmentation<br/>+ part classification<br/>(Mask R-CNN / YOLO-seg<br/>trained on renders + real)"]
        C1 --> C2["PS1 presence gate<br/>(present / absent / uncertain)"]
        B2 --> C3["Point cloud<br/>(depth sensor or<br/>multi-view stereo / SfM)"]
    end

    subgraph REG["Registration and pose"]
        C3 --> D1["Global assembly registration<br/>(FPFH + RANSAC, then ICP)<br/>-> T_world_from_cad"]
        A3 --> D1
        C2 --> D2["Per-part 6-DoF pose<br/>2D-3D: PnP on keypoints / edges<br/>3D-3D: ICP on segmented points"]
        C1 --> D2
        D1 --> D2
    end

    subgraph MEAS["Measurement"]
        D2 --> E1["Positional deviation<br/>dt = t_meas - t_nominal (mm)"]
        D2 --> E2["Angular deviation<br/>dR = R_nom^T R_meas,<br/>angle modulo symmetry group"]
        C3 --> E3["Dimensional comparison<br/>fit primitives (planes, cylinders, circles);<br/>cloud-to-mesh distances"]
        A3 --> E1 & E2 & E3
    end

    subgraph DEC["Decision and reporting"]
        E1 & E2 & E3 --> F1["Tolerance evaluation<br/>(PMI / drawing tolerances,<br/>measurement uncertainty budget)"]
        F1 --> F2["PASS / FAIL / REVIEW per part"]
        F2 --> F3["Reports (JSON / CSV / PDF)<br/>+ 3-D deviation heat-maps<br/>+ image overlays"]
    end
```

---

## 4. Components

### 4.1 CAD geometry extraction
- Load the **STEP** assembly with **OpenCascade** (`pythonocc-core`) or CadQuery. Walk the
  assembly tree to get each part instance, its **nominal pose `T_cad`** and its B-rep solid.
- Tessellate to a mesh for rendering and ICP. Keep the exact B-rep for measurement: true cylinder
  radii, plane normals and hole axes, rather than mesh approximations.
- Extract **inspection features** per part: axis of each bolt, seating plane of each washer, hole
  centres, key edges. Extract the **symmetry group** (hex bolt: C6 about its axis; washer: SO(2)).
- Read **PMI / GD&T** (position, perpendicularity, size tolerances) from STEP AP242 if present.
  Otherwise use a tolerance table.
- Replace the current 2-D stencil mask with masks **rendered on demand** from the real camera pose.
  The renderer also outputs per-pixel depth, which resolves the occlusion-ownership heuristic
  needed in PS1.

### 4.2 Camera calibration
- **Intrinsics and distortion:** checkerboard or ChArUco (`cv2.calibrateCamera`). Aim for a
  re-projection error below 0.3 px.
- **Extrinsics:** a fixed fixture with fiducials (ArUco / AprilTag at known positions on the jig).
  This gives each camera's pose in the fixture frame, and fixes **metric scale**.
- Calibrate again whenever focus or zoom changes. Fixed-focus industrial cameras are strongly
  preferred to phones.

### 4.3 Acquisition
- **Preferred:** a structured-light or stereo **RGB-D sensor**, giving a dense metric point cloud,
  with 2–4 calibrated colour views around the part.
- **Alternative:** a calibrated multi-view RGB rig with multi-view stereo or SfM, scaled by the
  fiducials.
- Controlled, diffuse lighting. Painted and zinc-plated surfaces produce specular highlights that
  disturb both stereo and segmentation (visible in the supplied photos).

### 4.4 Detection and instance segmentation
- A **Mask R-CNN / YOLOv8-seg** style model classifies and segments each part instance.
- Train mainly on **synthetic renders** from 4.1: randomised materials, lighting and backgrounds
  (domain randomisation). Fine-tune on a small set of labelled real images. This addresses the
  CAD↔photo domain gap that forced PS1 to rely on outline evidence only.
- The output feeds the **PS1 presence gate**. Absent parts are reported immediately. Present parts
  go on to pose estimation.

### 4.5 Registration and pose estimation
1. **Global registration.** Register the whole assembly (dominant rigid parts such as the box) to
   the scene cloud: **FPFH features + RANSAC** for a coarse pose, then **point-to-plane ICP**
   (Open3D) for refinement. Result: `T_world_from_cad`.
2. **Per-part 6-DoF pose,** initialised at `T_world_from_cad · T_cad` (the nominal pose):
   - *3-D/3-D:* ICP between the part's CAD mesh and the scene points inside its instance mask.
     Use a trimmed or robust ICP so the plate under a bolt does not pull the fit.
   - *2-D/3-D (RGB only):* PnP with RANSAC on detected keypoints or edges (e.g. hex corners, hole
     centres), refined by edge-based pose optimisation.
   - Small parts with few points (nuts, washers): constrain the pose by their **mating feature**.
     For example, a washer must sit coaxial with its bolt and lie on the plate plane, which reduces
     the free parameters.
3. Each pose carries a **covariance** (from ICP Hessian / PnP Jacobian). This is needed for the
   uncertainty budget in 4.7.

### 4.6 Deviation measurement
- **Position:** `Δt = t_measured − t_nominal`, expressed in the **part's datum frame** (e.g. along
  the bolt axis vs. in the plate plane), because tolerances are defined per axis.
- **Orientation:** `ΔR = R_nominalᵀ · R_measured`, converted to axis-angle. Before taking the
  angle, minimise over the part's **symmetry group**, so a hex bolt rotated by 60° reads 0°.
  Report the tilt of the functional axis separately from the free spin about it.
- **Dimensions:** fit primitives to the segmented points: planes (thickness, flatness), cylinders
  and circles (hole / bolt diameters), RANSAC edges (lengths). Compare with the B-rep nominal.
  Also compute signed **cloud-to-mesh distances** for a full-surface deviation map.
- **Assembly-level checks:** gaps, flushness and coaxiality between mating parts.

### 4.7 Tolerance decision
- For each requirement: `PASS` if |deviation| + k·σ_measurement ≤ tolerance; `FAIL` if
  |deviation| − k·σ_measurement > tolerance; otherwise `REVIEW` (the measurement uncertainty
  straddles the limit). This mirrors the three-state logic already used in PS1.
- σ_measurement comes from calibration residuals, sensor noise and the pose covariance.
  A **gauge R&R study** on reference assemblies validates it before the system is used for
  acceptance decisions.

### 4.8 Reporting and visualisation
- Per part: presence, Δt (mm, per datum axis), Δθ (degrees, symmetry-reduced), measured vs.
  nominal dimensions, tolerance, uncertainty, PASS/FAIL/REVIEW.
- **3-D deviation heat-map** of cloud-to-CAD distances. Image overlays of the CAD rendered at the
  *measured* pose (green) and at the *nominal* pose (red), the 3-D version of PS1's overlays.
- Machine-readable JSON/CSV (as in PS1), plus a PDF for the quality record, with traceability:
  sensor id, calibration id, software version.

---

## 5. Suggested technology choices

| Function | Option |
|---|---|
| CAD / B-rep | OpenCascade (`pythonocc-core`), CadQuery, `trimesh` for meshes |
| Rendering (synthetic data, depth, masks) | Blender (bpy) / BlenderProc, PyRender |
| Calibration | OpenCV (`calibrateCamera`, ChArUco), fixture fiducials |
| Segmentation | Detectron2 Mask R-CNN, Ultralytics YOLO-seg |
| Point clouds, ICP, FPFH | Open3D |
| Pose (RGB) | OpenCV `solvePnPRansac`, edge-based refinement |
| Reporting | Pandas → CSV/JSON, Matplotlib / Open3D visualisation, ReportLab → PDF |

---

## 6. Path from the current implementation

1. Keep PS1 as the presence gate. Replace its handcrafted outline matcher with the learned
   segmenter once labelled real data exists, keeping the outline matcher as a cross-check.
2. Obtain the STEP model and render masks/depth from the *calibrated* camera pose. This replaces
   the pre-rendered `FG/Mask` pair and removes the anti-aliasing and occlusion problems found in
   the current masks.
3. Add calibrated acquisition (fixture + fiducials, ideally RGB-D).
4. Add global ICP registration, then per-part pose, then deviations and tolerances, validating
   each stage against parts with deliberately introduced known offsets.

With the current data (one uncalibrated photo, no 3-D CAD), only step 1 is possible. Some
*relative* checks are feasible, such as comparing the in-plane offsets PS1 already measures
(`best_offset_px`, `best_rotation_deg` in the reports) between sibling parts. They must be labelled
**qualitative indications, not measurements**.
