# CO4 Imaging Project – Lateral Ventricle Segmentation in Brain MRI

MSLS / CO4 / Imaging for the Life Sciences  
ZHAW – Institute of Computational Life Sciences  
Deadline: 31.05.2026

## Project overview

Segmentation of the **lateral ventricles** in T2-weighted brain MRI from the IXI dataset.  
Two approaches are compared: manual segmentation (ITK-SNAP) and automatic segmentation in Python.

## Dataset

**IXI Dataset** – Brain development, Imperial College London  
Source: https://brain-development.org/ixi-dataset/  
License: CC BY-SA 3.0

The full dataset is large (~3.6 GB for T2 alone) and is **not included in this repository**.

### Download instructions

1. Go to https://brain-development.org/ixi-dataset/
2. Download `IXI-T2.tar` (~3.6 GB)
3. Extract into `IXI Dataset/` at the project root:
   ```
   tar -xf IXI-T2.tar -C "IXI Dataset/"
   ```
4. Run `scripts/extract_subjects.py` to copy the 10 selected subjects into `data/raw/`

## Project structure

```
CO4_ImagingProject/
├── data/
│   ├── raw/            # 10 selected T2 NIfTI volumes (.nii.gz)
│   └── preprocessed/   # Preprocessed 2D slices (.png)
├── masks/
│   ├── manual/         # Ground-truth masks from ITK-SNAP (.png)
│   └── auto/           # Automatically generated masks (.png)
├── notebooks/
│   └── project.ipynb   # Main project notebook
├── scripts/
│   └── extract_subjects.py
├── IXI Dataset/        # Raw download (git-ignored)
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Team

- Robin Giacomelli
- [Teammate name]
