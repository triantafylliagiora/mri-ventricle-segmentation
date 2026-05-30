# CO4 Project Plan — Lateral Ventricle Segmentation in T2 Brain MRI

**Deadline: 31.05.2026** (4 days from today, 2026-05-27)  
**Dataset:** IXI T2, 10 subjects from Guys hospital (NIfTI, 3D volumes)  
**Target:** Lateral ventricles (hyperintense in T2 = CSF)  
**Story:** Interpretable classical pipeline vs. TotalSegmentator (AI benchmark)

---

## Deliverables Checklist

- [ ] Jupyter notebook (`.ipynb`)
- [ ] HTML export of notebook with all outputs
- [ ] Raw images: `data/raw/*.nii.gz` ✅ (10 files present)
- [ ] Preprocessed images: `data/preprocessed/*.nii.gz`
- [ ] Manual segmentation masks: `masks/manual/*.nii.gz` (≥10)
- [ ] Automated segmentation masks: `masks/auto/*.nii.gz` (≥10)
- [ ] `requirements.txt` ✅ (exists, needs final check)
- [ ] Summary slide (PowerPoint or similar)
- [ ] Presentation video (max 3 min)
- [ ] ZIP of all materials

---

## Priority Order (by urgency)

### TODAY — Day 1 (2026-05-27)
1. **Manual segmentation in ITK-SNAP** — create all 10 masks  
   - This is the longest human task; start immediately  
   - Target: lateral ventricles (both left and right) on axial slices  
   - Save as binary NIfTI to `masks/manual/IXI002-Guys-0828-T2_mask.nii.gz` etc.  
   - Tip: use the active contour / snake tool or label all slices where ventricles are bright

2. **Set up main notebook** from course template (`04-notebook-template.ipynb`)

### DAY 2 (2026-05-28)
3. **Preprocessing pipeline** (Section 2 of notebook)
4. **Automated segmentation pipeline** (Section 4 of notebook)

### DAY 3 (2026-05-29)
5. **TotalSegmentator benchmark** (Section 4, subsection)
6. **Evaluation** — Dice, IoU, volume error (Section 5)
7. **Discussion** (Section 6)

### DAY 4 (2026-05-30)
8. **Polish notebook** — text, figures, visual examples per section
9. **Export to HTML**
10. **Summary slide** + **video recording** (screencast ≤3 min)
11. **ZIP and submit**

---

## Pipeline Architecture

### Step 1 — Load & Inspect
```python
import nibabel as nib
import numpy as np

vol = nib.load("data/raw/IXI002-Guys-0828-T2.nii.gz")
data = vol.get_fdata()   # shape: (H, W, slices)
```
Work slice-by-slice on the axial plane (axis=2).  
Identify the slice range where ventricles appear (roughly central third).

---

### Step 2 — Preprocessing

**a) N4 Bias Field Correction**  
Corrects MRI intensity inhomogeneity (coil effect).  
Library: `SimpleITK` (`sitk.N4BiasFieldCorrectionImageFilter`)

```python
import SimpleITK as sitk

def n4_correction(nib_img):
    sitk_img = sitk.GetImageFromArray(nib_img.get_fdata())
    sitk_img = sitk.Cast(sitk_img, sitk.sitkFloat32)
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrected = corrector.Execute(sitk_img)
    return sitk.GetArrayFromImage(corrected)
```

**b) Gaussian Denoising**  
Smooth noise while preserving ventricle edges.  
```python
from scipy.ndimage import gaussian_filter
smoothed = gaussian_filter(data, sigma=1.0)
```
- Sigma 0.5–1.5 is the right range for 1mm isotropic MRI
- Too large → ventricles blur into surrounding tissue

**c) Skull Stripping (optional but recommended)**  
Remove skull/background to prevent false CSF detections.  
Option A: Otsu threshold + keep largest connected component = rough brain mask  
Option B: use `antspyx` or `bet2` via `nipype` if available  
Keep it simple: Otsu-based brain mask is fine here.

**Save preprocessed volumes** to `data/preprocessed/`.

---

### Step 3 — Automated Segmentation

Work per 2D axial slice; merge back into 3D volume.

**Function signature (as required by course):**
```python
def segment(image, threshold_method='otsu', min_size=200, center_crop=0.4):
    """
    Args:
        image: 2D numpy array (single axial slice, already preprocessed)
    Returns:
        mask: 2D binary numpy array
    """
```

**Pipeline per slice:**

```
1. Otsu threshold → binary mask of bright CSF regions
2. Morphological opening (disk r=2) → remove isolated noise pixels
3. Morphological closing (disk r=4) + fill_holes → seal ventricle interior
4. Label connected components (skimage.measure.label)
5. Filter by:
   a. Minimum area (e.g. > 200 px) — removes tiny specks
   b. Location: centroid must be within central X% of image width & height
      (ventricles are medial; sulci are peripheral)
   c. Eccentricity < 0.97 — ventricles are elongated but not razor-thin
6. Return binary union of surviving components
```

**Multi-Otsu alternative:** use 3 classes (background / gray matter / CSF)  
→ threshold at class 2 boundary to capture only the brightest CSF.

**3D assembly:**
```python
mask_3d = np.zeros_like(data, dtype=np.uint8)
for z in range(data.shape[2]):
    mask_3d[:, :, z] = segment(data[:, :, z])
```

**Save** using nibabel with the same affine as the input volume.

---

### Step 4 — TotalSegmentator Benchmark

Install: `pip install TotalSegmentator`  
Run on each NIfTI volume:
```python
from totalsegmentator.python_api import totalsegmentator
totalsegmentator(input="data/raw/IXI002...", output="masks/ts_output/IXI002/", 
                 task="total", roi_subset=["brain_ventricular_system"])
```
Extract the ventricle label and binarize → compare to manual masks.

> Only used as benchmark — we did not build it, so it goes in a separate evaluation column.

---

### Step 5 — Evaluation

Metrics (implement from scratch, numpy only):
```python
def dice(pred, gt):
    intersection = np.logical_and(pred, gt).sum()
    return 2 * intersection / (pred.sum() + gt.sum())

def iou(pred, gt):
    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return intersection / union

def volume_error(pred, gt, voxel_volume_mm3):
    return abs(pred.sum() - gt.sum()) * voxel_volume_mm3  # in mm³
```

Report:
| Subject | Dice (ours) | IoU (ours) | VolErr mm³ (ours) | Dice (TotalSeg) |
|---------|-------------|------------|-------------------|-----------------|
| IXI002  | …           | …          | …                 | …               |
| …       |             |            |                   |                 |
| **Mean ± SD** |       |            |                   |                 |

Visualize: overlay pred vs. GT on best/worst/median subject.

---

## Notebook Structure (follows course template exactly)

```
04-notebook-template.ipynb → copy → ventricle_segmentation.ipynb
```

| Section | Content |
|---------|---------|
| Abstract | 2–3 sentences: dataset, method, key result |
| Prerequisites | imports, paths, helper functions |
| 1. Dataset | IXI T2, Guys hospital, 10 subjects, NIfTI format, license (CC BY) |
| 2. Preprocessing | N4 correction → Gaussian denoising; before/after figures |
| 3. Manual Segmentation | ITK-SNAP walkthrough, time taken, difficulties, 10 example slices |
| 4. Automated Segmentation | Pipeline code + step-by-step figure showing each stage |
| 5. Evaluation | Dice/IoU/VolErr table, bar chart, qualitative overlay |
| 6. Discussion | Strengths, failures (sulci leakage?), improvements (region growing), TotalSeg comparison |
| Appendix | AI disclosure (generative AI used for pipeline design and code help) |

---

## Key Technical Decisions

| Decision | Choice | Why |
|----------|--------|-----|
| Modality | T2 (not T1) | Ventricles are bright (hyperintense CSF) → easier threshold |
| 2D vs 3D | 2D slice-by-slice | Simpler, course says 2D is fine |
| Threshold | Multi-Otsu (3 class) preferred over single Otsu | Separates CSF from WM more cleanly |
| CC filter | Size + centroid location | Removes sulci (peripheral), keeps ventricles (central) |
| Benchmark | TotalSegmentator | State-of-art tool, fair comparison for discussion |
| Manual tool | ITK-SNAP | Recommended by course, good NIfTI support |

---

## Folder Structure (final submission)

```
CO4_ImagingProject/
├── ventricle_segmentation.ipynb    ← main notebook
├── ventricle_segmentation.html     ← exported output
├── requirements.txt
├── PLAN.md                         ← this file
├── data/
│   ├── raw/          IXI002…T2.nii.gz  (×10)
│   └── preprocessed/ IXI002…T2_prep.nii.gz  (×10)
├── masks/
│   ├── manual/       IXI002…T2_mask.nii.gz  (×10)
│   └── auto/         IXI002…T2_pred.nii.gz  (×10)
├── slides/
│   └── summary.pptx
└── scripts/
    ├── extract_subjects.py
    ├── preprocess.py     ← to create
    ├── segment.py        ← to create
    └── evaluate.py       ← to create
```

---

## Risks & Mitigations

| Risk | Mitigation |
|------|-----------|
| Manual segmentation takes too long | Segment coarser on some slices; ventricles are large and distinctive |
| Sulci leak into mask | Tighten centroid filter to inner 30% of image; raise min size |
| TotalSegmentator install fails | Skip or run on single subject only; it's bonus content |
| N4 correction slow on 10 volumes | Pre-run once, save to `data/preprocessed/`, load from there |
| Video recording | Screencast of notebook + slides, ≤3 min, no need to be fancy |
