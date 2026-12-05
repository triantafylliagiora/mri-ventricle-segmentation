# Lateral ventricle segmentation in brain MRI, without training data

The lateral ventricles are fluid-filled cavities in the centre of the brain, and they enlarge with ageing and neurodegenerative disease. On a T2-weighted MRI they look bright, but so does fluid everywhere else in the head, so a simple threshold fails. We built a fully interpretable, training-free pipeline that finds them, and scored it against masks we traced by hand.

Course project for CO4 *Imaging for the Life Sciences* (MSc Applied Computational Life Sciences, ZHAW, spring 2026), by Triantafyllia Giora and Robin Giacomelli.

![Raw T2 slice, automatic mask (red) and manual mask (green)](figures/auto_vs_manual.png)

## Result

**Dice 0.79 ± 0.06** (IoU 0.66) over 10 healthy adults scanned at 3 London hospitals (IXI dataset). No subject scored below 0.68. The automatic outline is consistently a little tighter than the manual one: deep erosion clips the tips of the ventricles, and mixed-intensity edge voxels are dropped.

![Dice per subject, best and worst case](figures/dice_per_subject.png)

## Pipeline

1. **Preprocessing:** N4 bias-field correction (SimpleITK) and light Gaussian smoothing (σ = 0.8 mm).
2. **Head mask:** Otsu threshold, closing and hole filling, then keep the largest component.
3. **Deep-brain interior:** erode about 15 mm inwards to remove skull, scalp and surface fluid.
4. **Fluid threshold:** 4-class multi-Otsu on the interior only; keep the brightest class.
5. **Cleanup:** opening, closing and hole filling.
6. **3D seed selection:** label connected blobs across slices and keep those that pass through a central seed box, where the ventricles always are.

![Pipeline steps on one slice](figures/pipeline_steps.png)

Two fixes during development, closing before picking the head component and choosing the blob at the brain centre instead of the largest one, cut the spread of Dice from 0.25 to 0.06.

## Limitations

- The ground truth is **one hand-traced axial slice per subject** (ITK-SNAP), not a full 3D volume, and comes from a single annotator.
- The parameters were tuned on the same 10 subjects, so performance on new scans would likely be lower.
- Deep-learning models reach Dice above 0.9 but need large labelled datasets; the point here was a method where every step can be explained.

## Repository

```text
notebooks/ventricle_segmentation_v2.ipynb   main notebook (implementation, figures, discussion)
notebooks/ventricle_segmentation.pdf/html   exported report
data/raw/                                   10 IXI T2 volumes (CC BY-SA 3.0)
masks/manual/, masks/auto/                  hand-traced and automatic masks
figures/                                    plots used in this README
```

## Setup

**1. Python.** Use Python **3.10–3.12** (developed on 3.14; the version floors in
`requirements.txt` resolve to compatible releases on 3.10+).

**2. Create & activate a virtual environment** — from the project root:

```bash
# macOS / Linux
python -m venv .venv
source .venv/bin/activate
```
```powershell
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**3. Install the dependencies:**
```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**4. Run.** Open `notebooks/ventricle_segmentation_v2.ipynb` in VS Code / Jupyter,
select the **`.venv`** interpreter as the kernel, and run all cells.

> ⚠️ **Regenerated data — important.** `data/preprocessed/` and `masks/auto/` are **not in git**
> (large and fully regenerable). Running the notebook recreates them automatically from
> `data/raw/`: the preprocessing and segmentation cells skip any file that already exists, so the
> first full run produces them. After a fresh clone you therefore have `data/raw/` and
> `masks/manual/`; run the notebook once to generate the rest.

---

## Dataset

**IXI Dataset** — [brain-development.org](https://brain-development.org/ixi-dataset/)
(Imperial College London). License: **CC BY-SA 3.0**.

The 10 selected T2 volumes (`data/raw/`, ~61 MB) are already included, so **no download is
needed** to run the notebook. The full IXI-T2 dataset (~3.6 GB) can be obtained from the IXI
website if required; the 10 subject IDs used here are listed in the notebook's setup cell.

---

Forked from [xgunnarx/CO4-ImagingProject](https://github.com/xgunnarx/CO4-ImagingProject).
