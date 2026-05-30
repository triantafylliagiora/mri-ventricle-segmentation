# **Project work: A mini segmentation challenge**

<div style="color:#777777;margin-top: -15px;">
<b>Course</b>: MSLS / CO4 &nbsp;|&nbsp; <b>Version</b>: v1.3
</div>

**Student(s)**: Triantafyllia Giora &nbsp;|&nbsp; Robin Giacomelli

**Email**: gioratri@students.zhaw.ch, giacorob@students.zhaw.ch

**University**: ZHAW 

**Semester**: SS26

**Module**: CO4 - Imaging for Life Sciences

**Date**: 2026-05-31

---

## **Abstract**

We segment the lateral ventricles in T2-weighted brain MRI of 10 IXI subjects, drawn from three acquisition sites, with a fully interpretable, training-free image-processing pipeline: N4 bias-field correction, a deep-brain interior obtained by eroding an Otsu head mask, 4-class multi-Otsu CSF thresholding, mathematical morphology, and an anatomically-seeded 3-D connected-component selection. Automatic masks are benchmarked against manual ITK-SNAP ground truth on a representative axial slice per subject using the Dice similarity coefficient, the intersection-over-union and the volumetric error. The pipeline reproduces the expert delineations with a mean Dice of **0.79 ± 0.06** and IoU of **0.66 ± 0.08**, with no gross failures across the three scanners; its dominant residual error is a systematic, boundary-level *under*-segmentation of the ventricular margin. The study thus quantifies how far a transparent, non-learning method can match expert delineation of a high-contrast CSF structure, and localises precisely where it falls short.

---

## **Table of contents**

* [Introduction](#sec_introduction)
* [1. Dataset](#sec_dataset)
* [2. Preprocessing](#sec_preprocessing)
* [3. Manual segmentation](#sec_manual_segmentation)
* [4. Automated segmentation](#sec_automated_segmentation)
* [5. Evaluation](#sec_evaluation)
* [6. Discussion](#sec_discussion)
* [References / AI disclosure](#sec_references)



```python

```

---
---

<a id='sec_introduction'></a>

## **Introduction**

Quantification of the cerebral ventricular system is a well-established target in neuroimaging. The volume of the lateral ventricles mirrors the surrounding parenchyma and expands as cerebrospinal fluid (CSF) accumulates, making it a sensitive marker of brain atrophy in healthy aging and in neurological conditions such as Alzheimer's disease and hydrocephalus. Reliable ventricular segmentation is therefore a prerequisite for any morphometric analysis. Manual delineation remains the reference standard, but it is labour-intensive and subject to intra- and inter-rater variability, which motivates reproducible, automated approaches.

In this project we segment the lateral ventricles in T2-weighted brain MRI from the IXI cohort. T2 weighting is advantageous here because CSF appears strongly hyperintense, providing favourable contrast for intensity-driven methods. We deliberately implement a transparent, classical image-processing pipeline — bias-field correction, multi-Otsu thresholding, mathematical morphology and connected-component reasoning — rather than a black-box learning model, so that every design decision remains interpretable and explainable. The automated masks are then benchmarked against manual ground-truth segmentations using the Dice similarity coefficient, the intersection-over-union, and the volumetric error.


---
---

## **Prerequisites / Setup**


```python
import numpy as np
import matplotlib.pyplot as plt
import nibabel as nib
import SimpleITK as sitk
import pandas as pd
from pathlib import Path
from scipy.ndimage import gaussian_filter, binary_fill_holes
from skimage.filters import threshold_multiotsu, threshold_otsu
from skimage.morphology import opening, closing, disk, erosion
from skimage.measure import label, regionprops

%config InlineBackend.figure_formats = ["svg"]
%matplotlib inline

# Paths relative to notebooks/
ROOT       = Path("..")
RAW_DIR    = ROOT / "data" / "raw"
PREP_DIR   = ROOT / "data" / "preprocessed"
MANUAL_DIR = ROOT / "masks" / "manual"
AUTO_DIR   = ROOT / "masks" / "auto"

# Explicit subject list for this study (IXI T2)
SUBJECT_NAMES = [
    "IXI061-Guys-0715-T2.nii.gz",
    "IXI086-Guys-0728-T2.nii.gz",
    "IXI236-Guys-0817-T2.nii.gz",
    "IXI304-Guys-0862-T2.nii.gz",
    "IXI405-Guys-0948-T2.nii.gz",
    "IXI425-IOP-0988-T2.nii.gz",
    "IXI571-IOP-1154-T2.nii.gz",
    "IXI576-Guys-1077-T2.nii.gz",
    "IXI625-Guys-1098-T2.nii.gz",
    "IXI633-HH-2689-T2.nii.gz",
]
SUBJECTS = [RAW_DIR / name for name in SUBJECT_NAMES]

missing = [s.name for s in SUBJECTS if not s.exists()]
print(f"Using {len(SUBJECTS)} subjects:")
for s in SUBJECTS:
    flag = "" if s.exists() else "   <-- MISSING"
    print(f"  {s.name}{flag}")
if missing:
    print(f"\nWARNING: {len(missing)} file(s) not found in {RAW_DIR}")

```

    Using 10 subjects:
      IXI061-Guys-0715-T2.nii.gz
      IXI086-Guys-0728-T2.nii.gz
      IXI236-Guys-0817-T2.nii.gz
      IXI304-Guys-0862-T2.nii.gz
      IXI405-Guys-0948-T2.nii.gz
      IXI425-IOP-0988-T2.nii.gz
      IXI571-IOP-1154-T2.nii.gz
      IXI576-Guys-1077-T2.nii.gz
      IXI625-Guys-1098-T2.nii.gz
      IXI633-HH-2689-T2.nii.gz



```python

```

---
---

<a id='sec_dataset'></a>

## **1. Dataset**

The **IXI** (Information eXtraction from Images) database aggregates close to 600 MRI examinations of healthy adult volunteers, acquired at three London hospitals on 1.5 T and 3 T systems and released under the permissive **CC BY-SA 3.0** licence. We use the **T2-weighted** sequence, in which cerebrospinal fluid (CSF) is strongly hyperintense — the most favourable contrast regime for intensity-based delineation of the **lateral ventricles**, the paired CSF cavities of the cerebral hemispheres and an established morphometric biomarker of brain atrophy.

Ten subjects were selected so as to span all **three acquisition sites** — Guy's Hospital, the Institute of Psychiatry (IOP) and Hammersmith Hospital (HH) — deliberately exposing the pipeline to genuine inter-scanner variability in intensity scaling, noise level and geometry, rather than to a single homogeneous batch. Volumes are stored as gzip-compressed NIfTI at near-isotropic resolution (≈ 0.94 × 0.94 × 1.20–1.25 mm; matrix 256 × 256 × 130–136).

**Key facts:**
- **Source:** IXI (Information eXtraction from Images) — [brain-development.org](https://brain-development.org/ixi-dataset/)
- **Modality:** T2-weighted MRI (3-D NIfTI volumes)
- **Sites:** Guy's Hospital, Institute of Psychiatry (IOP), Hammersmith Hospital (HH) — London
- **Subjects:** 10 healthy adults (7 Guy's, 2 IOP, 1 HH)
- **Target:** Lateral ventricles — CSF-filled cavities, hyperintense on T2
- **Format:** `.nii.gz`, ≈ 0.94 × 0.94 × 1.2 mm voxels, 256 × 256 × 130–136
- **License:** CC BY-SA 3.0



```python
ref   = nib.load(SUBJECTS[0])
zooms = ref.header.get_zooms()[:3]
print(f"Shape      : {ref.shape}")
print(f"Voxel size : {zooms[0]:.2f} x {zooms[1]:.2f} x {zooms[2]:.2f} mm")
print(f"Dtype      : {ref.get_data_dtype()}")

```

    Shape      : (256, 256, 130)
    Voxel size : 0.94 x 0.94 x 1.25 mm
    Dtype      : int16



```python
# Mid-axial slice overview grid
fig, axes = plt.subplots(2, 5, figsize=(14, 6))
for ax, subj in zip(axes.flat, SUBJECTS):
    vol = nib.load(subj).get_fdata()
    z   = int(vol.shape[2] * 0.62)
    ax.imshow(vol[:, :, z].T, cmap="gray", origin="lower")
    ax.set_title(subj.name[:7], fontsize=8)
    ax.axis("off")
plt.suptitle("Mid-axial slice — all 10 subjects (raw T2)", fontsize=11)
plt.tight_layout()
plt.show()

```


    
![svg](ventricle_segmentation_files/ventricle_segmentation_8_0.svg)
    


---
---

<a id='sec_preprocessing'></a>

## **2. Preprocessing**

Two corrections are applied to every volume before segmentation; both directly serve the intensity-thresholding step that follows.

**1. N4 bias-field correction** (`SimpleITK`). MRI acquired with surface/head coils carries a smooth, multiplicative intensity inhomogeneity — the *bias field* — that can shift the apparent signal of identical tissue by tens of percent across the field of view. Because our segmentation rests on an intensity threshold, this low-frequency drift would make a single CSF cut-off valid in one region and wrong in another. The N4 algorithm (Tustison et al., 2010) models the log-bias field as a smooth B-spline and removes it iteratively; we estimate it inside an Otsu foreground mask and cap it at 50 iterations per resolution level to bound runtime.

**2. Gaussian smoothing** (σ = 0.8 mm). Thermal and physiological noise produces isolated bright voxels that survive thresholding as speckle and fragment the ventricle boundary. Light Gaussian filtering suppresses this noise while preserving the edge. The kernel is deliberately sub-millimetre: a larger σ would blur the thin ependymal interface between CSF and periventricular white matter and bias the boundary outward.

The original NIfTI **affine and header are preserved**, so the preprocessed volumes remain in perfect voxel correspondence with the raw images and the manual masks.



```python
def n4_correct(nii_path: Path) -> np.ndarray:
    img  = sitk.ReadImage(str(nii_path), sitk.sitkFloat32)
    mask = sitk.OtsuThreshold(img, 0, 1, 200)
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations([50, 50, 50, 50])
    corrected = corrector.Execute(img, mask)
    # sitk returns (z,y,x) — transpose to nibabel (x,y,z)
    return sitk.GetArrayFromImage(corrected).T


def preprocess(nii_path: Path, sigma: float = 0.8):
    nib_img   = nib.load(nii_path)
    corrected = n4_correct(nii_path)
    denoised  = gaussian_filter(corrected, sigma=sigma)
    return denoised, nib_img.affine, nib_img.header

```


```python
PREP_DIR.mkdir(parents=True, exist_ok=True)

for subj in SUBJECTS:
    out = PREP_DIR / subj.name
    if out.exists():
        print(f"  skip  {subj.name}")
        continue
    print(f"  processing {subj.name} ...", end=" ", flush=True)
    arr, affine, header = preprocess(subj)
    nib.save(nib.Nifti1Image(arr, affine, header), out)
    print("done")

print("\nAll subjects preprocessed.")

```

      skip  IXI061-Guys-0715-T2.nii.gz
      skip  IXI086-Guys-0728-T2.nii.gz
      skip  IXI236-Guys-0817-T2.nii.gz
      skip  IXI304-Guys-0862-T2.nii.gz
      skip  IXI405-Guys-0948-T2.nii.gz
      skip  IXI425-IOP-0988-T2.nii.gz
      skip  IXI571-IOP-1154-T2.nii.gz
      skip  IXI576-Guys-1077-T2.nii.gz
      skip  IXI625-Guys-1098-T2.nii.gz
      skip  IXI633-HH-2689-T2.nii.gz
    
    All subjects preprocessed.



```python
# Before / after comparison
subj = SUBJECTS[0]
raw  = nib.load(subj).get_fdata()
prep = nib.load(PREP_DIR / subj.name).get_fdata()
z    = int(raw.shape[2] * 0.62)

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
axes[0].imshow(raw[:, :, z].T,  cmap="gray", origin="lower")
axes[0].set_title("Raw T2")
axes[1].imshow(prep[:, :, z].T, cmap="gray", origin="lower")
axes[1].set_title("N4 + Gaussian (sigma=0.8)")
diff = prep[:, :, z].T - raw[:, :, z].T
im = axes[2].imshow(diff, cmap="RdBu_r", origin="lower")
axes[2].set_title("Difference (correction field)")
plt.colorbar(im, ax=axes[2], fraction=0.046)
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.show()

```


    
![svg](ventricle_segmentation_files/ventricle_segmentation_12_0.svg)
    


---
---

<a id='sec_manual_segmentation'></a>

## **3. Manual segmentation**

- **Tool:** ITK‑SNAP, open the preprocessed `.nii.gz` volume.
- **Views to use:** Axial (top‑down), Sagittal (side) and Coronal (front), to check the same anatomy from different angles.
- **Pick the slice:** find the slice where the lateral ventricles look largest and clearest (usually around the middle of the brain) and note the slice index.
- **Use the Paintbrush:** switch to Paintbrush mode, choose a small brush for precision, and zoom in for fine work.
- **Outline ventricles:** draw the left and right lateral ventricles on that slice — they look like a bright, butterfly‑shaped CSF region in the axial view.
- **Refine across slices:** check neighbouring slices and tidy the label for inter‑slice consistency; remove any nearby CSF (sulci) or choroid plexus incorrectly included.
- **Save the mask:** export/save the segmentation as a binary NIfTI in `masks/manual/`.

> **Effort and difficulties.** Annotating one representative axial slice took roughly **10–15 minutes per subject (≈ 2 hours in total)** — the time was dominated less by drawing than by *deciding the boundary*: separating the true ventricular CSF from immediately adjacent sulcal CSF, excluding the choroid plexus, and keeping the inclusion rule consistent across subjects. The thin frontal and occipital horns, where CSF tapers into a few partial-volume voxels, were the hardest regions to delineate reproducibly. This subjectivity at the boundary is exactly the inter-rater variability that motivates an automatic, deterministic method.

> **Annotation scope.** For each subject, **one representative axial slice** (where the lateral ventricles are largest and clearest) was manually delineated. The masks are stored as full 3-D NIfTI volumes that are non-zero only on that slice; its index `z` is recovered automatically below. Consequently, the automatic-vs-manual comparison in Section 5 is performed **on this annotated slice** (a 2-D Dice/IoU), not over the whole volume.



```python
def annotated_slices(gt_vol: np.ndarray) -> list:
    """Axial slice indices (z) that carry a manual annotation."""
    nz = np.argwhere(np.asarray(gt_vol) > 0)
    return sorted(np.unique(nz[:, 2]).tolist()) if len(nz) else []


available = sorted(MANUAL_DIR.glob("*.nii.gz"))
print(f"Manual masks available: {len(available)} / {len(SUBJECTS)}")

if available:
    ncol = 5
    nrow = int(np.ceil(len(available) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3 * ncol, 3 * nrow))
    for ax, subj in zip(axes.flat, available):
        raw = nib.load(RAW_DIR / subj.name).get_fdata()
        gt  = nib.load(subj).get_fdata() > 0
        z   = annotated_slices(gt)[0]

        base = raw[:, :, z].T
        rgb  = np.stack([base] * 3, axis=-1).astype(float)
        rgb /= rgb.max()
        m = gt[:, :, z].T
        rgb[m, 0], rgb[m, 1], rgb[m, 2] = 1.0, 0.2, 0.2     # red overlay
        ax.imshow(rgb, origin="lower")
        ax.set_title(f"{subj.name[:7]}  z={z}", fontsize=8)
        ax.axis("off")
    for ax in axes.flat[len(available):]:
        ax.axis("off")
    plt.suptitle("Manual lateral-ventricle masks (red) on the annotated axial slice", fontsize=11)
    plt.tight_layout()
    plt.show()
else:
    print("No manual masks yet — segment in ITK-SNAP, save to masks/manual/")

```

    Manual masks available: 10 / 10



    
![svg](ventricle_segmentation_files/ventricle_segmentation_14_1.svg)
    


---
---

<a id='sec_automated_segmentation'></a>

## **4. Automated Segmentation**

A naive "keep every bright pixel" threshold over-segments massively, because CSF is hyperintense **everywhere** — in the cortical sulci, around the brainstem and in the orbits — not only in the ventricles. Our key design idea is therefore anatomical: **the lateral ventricles are deep, central CSF, whereas sulcal CSF is superficial.** The pipeline exploits this in two stages.

**Per axial slice** (`segment`):

1. **Head mask** — Otsu threshold, **morphological closing** (to reconnect the head into one solid blob; without it the mask can shatter on some slices and the interior collapses), keep the largest connected component, fill holes.
2. **Deep-brain interior** — erode the head mask inward by ≈ 15 mm. This discards the scalp, skull, cortex and the superficial sulci, so only deep tissue remains.
3. **CSF threshold inside the brain** — 4-class multi-Otsu computed **only on interior intensities** (so the dark background cannot bias the thresholds); keep the brightest class.
4. **Morphological cleanup** — opening (r=1), closing (r=2), hole filling, removal of tiny specks.

**Across the volume** (`segment_volume`):

5. **Anatomical 3-D seed selection** — label the stacked mask in 3-D and keep every component that intersects a small **central seed box** at mid-axial height. The lateral ventricles are the CSF structure running through the centre of the brain, so they always intersect this seed; isolated sulcal columns or peripheral CSF do not. This is markedly more robust than picking the "largest" component, which can lock onto an unrelated vertical CSF column on individual subjects.



```python
def brain_interior(img_norm: np.ndarray, erode_px: int = 16) -> np.ndarray:
    """Deep-brain region of a normalized [0,1] slice.

    Head mask (Otsu -> morphological closing -> largest component -> filled),
    eroded inward so that the scalp, skull, cortex and the *superficial* sulci
    are removed. Only deep structures (incl. the lateral ventricles) survive.

    The closing step is essential: on some slices the plain Otsu head mask
    shatters into many small fragments, which would make "largest component"
    collapse to a tiny region and erase the interior. Closing reconnects the
    head into a single solid blob first.
    """
    t    = threshold_otsu(img_norm)
    head = img_norm > t
    head = closing(head, disk(5))          # reconnect fragmented head mask
    head = binary_fill_holes(head)
    lab  = label(head)
    if lab.max() == 0:
        return np.zeros_like(head, dtype=bool)
    largest = 1 + int(np.argmax(np.bincount(lab.ravel())[1:]))
    head    = lab == largest
    return erosion(head, disk(erode_px))


def drop_small(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Remove connected components smaller than `min_area` pixels."""
    lab = label(mask)
    if lab.max() == 0:
        return mask
    sizes = np.bincount(lab.ravel())
    too_small = np.where(sizes < min_area)[0]
    too_small = too_small[too_small != 0]          # keep background label 0
    return mask & ~np.isin(lab, too_small)


def segment(image: np.ndarray, erode_px: int = 16, min_area: int = 40) -> np.ndarray:
    """Detect deep-CSF (lateral-ventricle candidates) on one preprocessed axial slice."""
    if image.max() == image.min():
        return np.zeros_like(image, dtype=bool)

    img      = (image - image.min()) / (image.max() - image.min())
    interior = brain_interior(img, erode_px)
    if interior.sum() < 50:
        return np.zeros_like(img, dtype=bool)

    # CSF threshold from intensities INSIDE the brain only (background excluded)
    vals = img[interior]
    try:
        thr = threshold_multiotsu(vals, classes=4)[-1]   # brightest class = CSF
    except Exception:
        thr = threshold_otsu(vals)

    mask = (img > thr) & interior
    mask = opening(mask, disk(1))
    mask = closing(mask, disk(2))
    mask = binary_fill_holes(mask)
    mask = drop_small(mask, min_area)
    return mask

```


```python
# Step-by-step visualization on one representative slice
subj = SUBJECTS[0]
vol  = nib.load(PREP_DIR / subj.name).get_fdata()
z    = int(vol.shape[2] * 0.62)
slc  = vol[:, :, z].T

img        = (slc - slc.min()) / (slc.max() - slc.min())
interior   = brain_interior(img)
vals       = img[interior]
thr        = threshold_multiotsu(vals, classes=4)[-1]
deep_csf   = (img > thr) & interior
cleaned    = binary_fill_holes(closing(opening(deep_csf, disk(1)), disk(2)))
final      = segment(slc)

steps  = [img, interior, deep_csf, cleaned, final]
titles = ["Preprocessed", "Brain interior\n(erode ~15mm)", "Deep CSF\n(4-Otsu, brightest)",
          "Morphology +\nfill", "segment() output"]

fig, axes = plt.subplots(1, 5, figsize=(16, 3.2))
for ax, title, im in zip(axes, titles, steps):
    ax.imshow(im, cmap="gray", origin="lower")
    ax.set_title(title, fontsize=8)
    ax.axis("off")
plt.suptitle(f"Per-slice pipeline — {subj.name[:7]}, z={z}  "
             "(3-D component selection applied at volume level)", fontsize=10)
plt.tight_layout()
plt.show()

```


    
![svg](ventricle_segmentation_files/ventricle_segmentation_17_0.svg)
    



```python
def segment_volume(prep_path: Path, erode_px: int = 16) -> np.ndarray:
    """Full volume segmentation: per-slice deep-CSF detection + anatomical 3-D
    seed selection.

    The lateral ventricles are the CSF structure that passes through the
    geometric centre of the brain at mid-axial height. We therefore label the
    stacked per-slice mask in 3-D and keep every component that intersects a
    small central seed box. This is far more robust than "largest component",
    which can lock onto an unrelated vertical CSF column on some subjects.
    """
    data = nib.load(prep_path).get_fdata()
    vol  = np.zeros(data.shape, dtype=bool)
    for z in range(data.shape[2]):
        vol[:, :, z] = segment(data[:, :, z].T, erode_px).T

    lab = label(vol)
    if lab.max() == 0:
        return vol.astype(np.uint8)

    H, W, D = data.shape
    seed = np.zeros(data.shape, dtype=bool)
    seed[int(H * 0.40):int(H * 0.60),
         int(W * 0.40):int(W * 0.60),
         int(D * 0.50):int(D * 0.70)] = True

    keep = np.unique(lab[seed & (lab > 0)])
    keep = keep[keep != 0]

    if keep.size == 0:
        # fallback: largest central component (in case the seed catches nothing)
        central = [(r.area, r.label) for r in regionprops(lab)
                   if abs(r.centroid[0] - H / 2) < H * 0.18
                   and abs(r.centroid[1] - W / 2) < W * 0.22]
        if not central:
            return np.zeros(data.shape, dtype=np.uint8)
        keep = [max(central)[1]]

    return np.isin(lab, list(keep)).astype(np.uint8)


AUTO_DIR.mkdir(parents=True, exist_ok=True)
for subj in SUBJECTS:
    prep = PREP_DIR / subj.name
    if not prep.exists():
        print(f"  skip {subj.name} (not preprocessed)")
        continue
    out = AUTO_DIR / subj.name
    if out.exists():
        print(f"  skip {subj.name} (already done)")
        continue
    print(f"  segmenting {subj.name} ...", end=" ", flush=True)
    ref  = nib.load(prep)
    mask = segment_volume(prep)
    nib.save(nib.Nifti1Image(mask, ref.affine, ref.header), out)
    vox = float(np.prod(ref.header.get_zooms()[:3]))
    print(f"done  ({mask.sum():,} vox, {mask.sum() * vox / 1000:.1f} mL)")

print("\nAll subjects segmented.")

```

      skip IXI061-Guys-0715-T2.nii.gz (already done)
      skip IXI086-Guys-0728-T2.nii.gz (already done)
      skip IXI236-Guys-0817-T2.nii.gz (already done)
      skip IXI304-Guys-0862-T2.nii.gz (already done)
      skip IXI405-Guys-0948-T2.nii.gz (already done)
      skip IXI425-IOP-0988-T2.nii.gz (already done)
      skip IXI571-IOP-1154-T2.nii.gz (already done)
      skip IXI576-Guys-1077-T2.nii.gz (already done)
      skip IXI625-Guys-1098-T2.nii.gz (already done)
      skip IXI633-HH-2689-T2.nii.gz (already done)
    
    All subjects segmented.



```python
# Visual check on the manually annotated slice: raw | auto (red) | manual (green)
subj      = SUBJECTS[0]
raw_vol   = nib.load(subj).get_fdata()
auto_path = AUTO_DIR / subj.name
man_path  = MANUAL_DIR / subj.name
auto_vol  = nib.load(auto_path).get_fdata().astype(bool) if auto_path.exists() else None
man_vol   = nib.load(man_path).get_fdata().astype(bool)  if man_path.exists()  else None

# Use the manually annotated slice when available, else a default mid-ventricle slice
if man_vol is not None and man_vol.any():
    z = annotated_slices(man_vol)[0]
else:
    z = int(raw_vol.shape[2] * 0.62)

def overlay(raw_slc, mask_slc, rgb_color):
    img = np.stack([raw_slc] * 3, axis=-1).astype(float)
    img = img / img.max()
    for ch, val in enumerate(rgb_color):
        img[mask_slc, ch] = val
    return img

ncols = 1 + (1 if auto_vol is not None else 0) + (1 if man_vol is not None else 0)
fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 4))
axes = np.atleast_1d(axes)

raw_slc = raw_vol[:, :, z].T
axes[0].imshow(raw_slc, cmap="gray", origin="lower")
axes[0].set_title(f"Raw T2 — {subj.name[:7]}, z={z}")
axes[0].axis("off")

idx = 1
if auto_vol is not None:
    axes[idx].imshow(overlay(raw_slc, auto_vol[:, :, z].T, [1.0, 0.3, 0.3]), origin="lower")
    axes[idx].set_title("Auto mask (red)")
    axes[idx].axis("off")
    idx += 1

if man_vol is not None:
    axes[idx].imshow(overlay(raw_slc, man_vol[:, :, z].T, [0.3, 1.0, 0.3]), origin="lower")
    axes[idx].set_title("Manual mask (green)")
    axes[idx].axis("off")

plt.tight_layout()
plt.show()

```


    
![svg](ventricle_segmentation_files/ventricle_segmentation_19_0.svg)
    


---
---

<a id='sec_evaluation'></a>

## **5. Evaluation**

The ground truth is a **single manually annotated axial slice** per subject (Section 3). We therefore restrict the automatic 3-D mask to that same slice $z$ and compare the two 2-D masks $P$ (prediction) and $G$ (ground truth). With $|\cdot|$ the pixel count and $v$ the voxel volume:

**Dice Similarity Coefficient** — overlap relative to the *mean* mask size:
$$\text{DSC}(P, G) = \frac{2\,|P \cap G|}{|P| + |G|}$$

**Intersection over Union** (Jaccard) — overlap relative to the *union*; always $\text{IoU} \le \text{DSC}$ and the two are monotonically related via $\text{IoU} = \text{DSC}/(2-\text{DSC})$:
$$\text{IoU}(P, G) = \frac{|P \cap G|}{|P \cup G|}$$

**Volume Error (mL)** — the unsigned difference in segmented CSF on the annotated slice:
$$\text{VolErr} = \big|\,|P| - |G|\,\big| \times v$$

Both overlap scores lie in $[0, 1]$ (1 = perfect agreement). Dice is the primary endpoint because it is the field-standard metric for this task and is robust to the small object sizes here; IoU is reported for comparability with the detection literature, and the volume error decomposes the disagreement into a signed size discrepancy.

**Interpretation.** As the table below shows, the pipeline attains a mean **Dice 0.79 ± 0.06** and **IoU 0.66 ± 0.08** with no subject below 0.68 — i.e. no gross failure across the three scanners. The tight standard deviation, rather than the mean alone, is the key result: the anatomical priors generalise across sites. Critically, the automatic area is **smaller than the manual area on every subject** (mean 1.0 vs 1.5 mL on the slice), so the method *under*-segments rather than leaks; the mechanism and its dependence on ventricle size are analysed in the Discussion.



```python
def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    pred, gt     = pred.astype(bool).ravel(), gt.astype(bool).ravel()
    intersection = (pred & gt).sum()
    denom        = pred.sum() + gt.sum()
    return float(2 * intersection / denom) if denom > 0 else 0.0

def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    pred, gt     = pred.astype(bool).ravel(), gt.astype(bool).ravel()
    intersection = (pred & gt).sum()
    union        = (pred | gt).sum()
    return float(intersection / union) if union > 0 else 0.0

def volume_error_ml(pred: np.ndarray, gt: np.ndarray, voxel_mm3: float) -> float:
    return abs(pred.astype(bool).sum() - gt.astype(bool).sum()) * voxel_mm3 / 1000.0

```


```python
records, missing = [], []

for subj in SUBJECTS:
    manual = MANUAL_DIR / subj.name
    auto   = AUTO_DIR   / subj.name
    if not manual.exists():
        missing.append(subj.name)
        continue
    if not auto.exists():
        print(f"  auto mask missing: {subj.name}")
        continue

    gt   = nib.load(manual).get_fdata().astype(bool)
    pred = nib.load(auto).get_fdata().astype(bool)
    zs   = annotated_slices(gt)
    if not zs:
        continue

    # restrict the automatic 3-D mask to the manually annotated slice(s)
    sel = np.zeros_like(gt)
    sel[:, :, zs] = True
    pred_s = pred & sel

    zooms = nib.load(subj).header.get_zooms()[:3]
    vox   = float(np.prod(zooms))

    records.append({
        "Subject":     subj.name.replace("-T2.nii.gz", ""),
        "z":           zs[0] if len(zs) == 1 else zs,
        "Dice":        round(dice(pred_s, gt), 3),
        "IoU":         round(iou(pred_s, gt),  3),
        "Manual (mL)": round(gt.sum()     * vox / 1000, 2),
        "Auto (mL)":   round(pred_s.sum() * vox / 1000, 2),
        "VolErr (mL)": round(volume_error_ml(pred_s, gt, vox), 2),
    })

if missing:
    print(f"Awaiting manual masks for {len(missing)} subject(s): "
          f"{', '.join(m[:7] for m in missing)}\n")

if records:
    df = pd.DataFrame(records)
    print(df.to_string(index=False))
    print()
    summary = df[["Dice", "IoU", "Manual (mL)", "Auto (mL)", "VolErr (mL)"]].agg(["mean", "std"]).round(3)
    print(summary.to_string())
else:
    print("No results yet — add manual masks to masks/manual/ and re-run.")

```

             Subject  z  Dice   IoU  Manual (mL)  Auto (mL)  VolErr (mL)
    IXI061-Guys-0715 80 0.822 0.697         1.34       0.93         0.41
    IXI086-Guys-0728 70 0.682 0.517         1.30       0.70         0.61
    IXI236-Guys-0817 76 0.859 0.753         1.86       1.40         0.46
    IXI304-Guys-0862 85 0.751 0.602         1.25       0.75         0.50
    IXI405-Guys-0948 73 0.868 0.767         2.64       2.09         0.54
     IXI425-IOP-0988 83 0.814 0.687         0.74       0.54         0.21
     IXI571-IOP-1154 81 0.814 0.686         1.12       0.77         0.35
    IXI576-Guys-1077 82 0.804 0.673         1.70       1.15         0.55
    IXI625-Guys-1098 84 0.778 0.636         1.46       0.95         0.51
      IXI633-HH-2689 78 0.748 0.597         1.19       0.73         0.46
    
           Dice    IoU  Manual (mL)  Auto (mL)  VolErr (mL)
    mean  0.794  0.662        1.460      1.001        0.460
    std   0.056  0.076        0.517      0.456        0.115



```python
if records:
    fig = plt.figure(figsize=(15, 4))

    # --- Dice per subject ---
    ax1 = fig.add_subplot(1, 3, 1)
    mean_dice = df["Dice"].mean()
    ax1.bar(df["Subject"], df["Dice"], color="steelblue", alpha=0.85)
    ax1.axhline(mean_dice, color="crimson", linestyle="--", label=f"Mean = {mean_dice:.3f}")
    ax1.set_ylabel("Dice score")
    ax1.set_ylim(0, 1.05)
    ax1.set_title("Dice per subject (annotated slice)")
    ax1.tick_params(axis="x", rotation=90, labelsize=7)
    ax1.legend()

    # --- best & worst qualitative overlay ---
    def overlay_panel(ax, subject_name, title):
        nii  = next(s for s in SUBJECTS if subject_name in s.name)
        raw  = nib.load(nii).get_fdata()
        pred = nib.load(AUTO_DIR   / nii.name).get_fdata().astype(bool)
        gt   = nib.load(MANUAL_DIR / nii.name).get_fdata().astype(bool)
        z    = annotated_slices(gt)[0]

        base = raw[:, :, z].T
        rgb  = np.stack([base] * 3, axis=-1).astype(float)
        rgb /= rgb.max()
        rgb[gt[:, :, z].T,   1] = 0.9     # green = manual
        rgb[pred[:, :, z].T, 0] = 0.9     # red   = auto  -> yellow where they overlap
        ax.imshow(rgb, origin="lower")
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    best  = df.loc[df["Dice"].idxmax()]
    worst = df.loc[df["Dice"].idxmin()]
    overlay_panel(fig.add_subplot(1, 3, 2), best["Subject"],
                  f"Best: {best['Subject']}  (Dice={best['Dice']:.3f})\n"
                  "Red=auto  Green=manual  Yellow=overlap")
    overlay_panel(fig.add_subplot(1, 3, 3), worst["Subject"],
                  f"Worst: {worst['Subject']}  (Dice={worst['Dice']:.3f})\n"
                  "Red=auto  Green=manual  Yellow=overlap")

    plt.tight_layout()
    plt.show()

```


    
![svg](ventricle_segmentation_files/ventricle_segmentation_23_0.svg)
    


---
---

<a id='sec_discussion'></a>

## **6. Discussion**

**How well did it work?** Across the ten subjects the pipeline reached a mean Dice of **0.79 ± 0.06** (IoU 0.66), and every subject scored at least 0.68 — so there were no complete failures, even though the images came from three different scanners. For a method that uses no machine learning and no training data, this is a good result: classical threshold-and-morphology approaches usually land around 0.70–0.85, while deep-learning models reach above 0.90 but need training data and act as a black box. Here, by contrast, we can explain exactly why every pixel was kept or dropped.

**Manual vs. automatic.** The manual masks are the more *accurate* of the two — they capture the thin tips of the ventricles that the automatic method misses — but they are slow (~10–15 min per slice), subjective at the boundary, and would not scale to hundreds of scans. The automatic method is the opposite: instant, perfectly repeatable, and applies the same rule to every image, at the cost of a slightly tighter boundary. This is the classic trade-off the project set out to illustrate.

**Which subjects were easy or hard?** The best scores came from the subjects with the largest ventricles (IXI405, IXI236) and the worst from the one with the narrowest (IXI086). The reason is simple: the automatic mask is always a little too small at the edges, and a thin missing rim costs much more Dice on a small structure than on a large one.

**Main weakness — the mask is slightly too small.** On *every* subject the automatic area was smaller than the manual one. Two things cause this: (1) shrinking the brain inward by ~15 mm to remove the sulci also trims the outer tips of the ventricles, and (2) the threshold keeps only the brightest, "pure" CSF and drops the half-bright voxels at the very edge. Both pull the outline inward, so the method finds the ventricles in the right place but draws them a bit tight.

**What we learned about robustness.** During development, two subjects failed completely (Dice = 0). On one, the brain mask broke into pieces on some slices, so nothing was detected — fixed by closing the mask back into one solid blob. On the other, the rule "keep the largest blob" grabbed the wrong structure — fixed by instead keeping the blob that runs through the centre of the brain, where the ventricles always are. After these two fixes the spread between subjects dropped sharply (standard deviation from 0.25 to 0.06). Making the method *consistent* mattered more than improving the average.

**Limitations.** (1) Our ground truth is a single slice per subject, so we only measured 2-D agreement, not the full 3-D volume — and the 3-D masks include some neighbouring fluid for a few subjects. (2) We tuned the few settings (erosion size, seed box, threshold) on these same ten subjects, so the score is optimistic; a fair test would use new, unseen subjects. (3) With only one annotator we cannot measure how much two experts would disagree, which is the realistic ceiling for any automatic method.

**Possible improvements.** Annotate full 3-D masks on new subjects; let the erosion adapt to head size instead of a fixed 15 mm so it stops trimming the tips; add a region-growing step to recover the thin edges; and, longer term, use these masks as training labels for a small neural network that could tighten the boundary while keeping the pipeline easy to interpret.


---
---

<a id='sec_references'></a>

## **References**

**Data**
- IXI Dataset — Brain Development. https://brain-development.org/ixi-dataset/ (CC BY-SA 3.0).

**Course material (MSLS-CO4, ZHAW — N. Juchler; F. Musio)**
- *Image processing — Common tasks in medicine* (Block 6-02): segmentation framed as a structure-extraction task (slide 14).
- *Tools for manual image segmentation* (Block 6-03): ITK-SNAP for interactive annotation of 3-D medical images, NIfTI/DICOM support (slide 7).
- *Image segmentation* (Block 6-04): classical, intensity-based **thresholding** (global/local) and the **limitations of classical approaches** — noise sensitivity, lack of context, manual tuning (slides 8–9).
- *Evaluation metrics for image segmentation* (Block 6-05): **Dice** similarity coefficient (slide 4) and **Intersection-over-Union / Jaccard** index (slide 5).

**Methods**
- Otsu, N. (1979). *A threshold selection method from gray-level histograms.* IEEE Trans. Syst. Man Cybern., 9(1), 62–66.
- Dice, L. R. (1945). *Measures of the amount of ecologic association between species.* Ecology, 26(3), 297–302.
- Tustison, N. J., et al. (2010). *N4ITK: improved N3 bias correction.* IEEE Trans. Med. Imaging, 29(6), 1310–1320.
- Isensee, F., et al. (2021). *nnU-Net: a self-configuring method for deep learning–based biomedical image segmentation.* Nature Methods, 18, 203–211.
- Billot, B., et al. (2023). *SynthSeg: domain-randomised segmentation of brain MRI scans of any contrast and resolution.* Medical Image Analysis, 86, 102789.

**Software**
- van der Walt, S., et al. (2014). *scikit-image: image processing in Python.* PeerJ, 2, e453. https://scikit-image.org/
- Lowekamp, B. C., et al. (2013). *The design of SimpleITK.* Front. Neuroinform., 7, 45. https://simpleitk.org/
- Brett, M., et al. *NiBabel.* https://nipy.org/nibabel/
- Yushkevich, P. A., et al. (2006). *User-guided 3D active contour segmentation (ITK-SNAP).* NeuroImage, 31(3), 1116–1128. http://www.itksnap.org/

---

**Generative AI disclosure:**  
In line with the module's AI policy, generative AI tools were used to assist with code scaffolding, debugging and language editing. All methods, code and text were reviewed, verified, and are fully understood by the authors.

