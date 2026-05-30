"""
3D quicklook: shows axial, sagittal and coronal mid-slices for all 10 subjects.
"""

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

RAW = Path(__file__).parent.parent / "data" / "raw"
files = sorted(RAW.glob("*.nii.gz"))

PLANES = ["Axial", "Sagittal", "Coronal"]
fig, axes = plt.subplots(len(files), 3, figsize=(10, 3.5 * len(files)))
fig.suptitle("IXI T2 – orthogonal mid-slices (10 subjects)", fontsize=14, y=1.01)

for row, f in enumerate(files):
    vol = nib.load(f).get_fdata()
    cx, cy, cz = [s // 2 for s in vol.shape]

    slices = [
        np.rot90(vol[:, :, cz]),   # axial
        np.rot90(vol[cx, :, :]),   # sagittal
        np.rot90(vol[:, cy, :]),   # coronal
    ]

    for col, (slc, plane) in enumerate(zip(slices, PLANES)):
        ax = axes[row, col]
        ax.imshow(slc, cmap="gray", interpolation="bilinear")
        ax.axis("off")
        if row == 0:
            ax.set_title(plane, fontsize=11, fontweight="bold")
        if col == 0:
            ax.set_ylabel(f.name[:10], fontsize=7, rotation=0, labelpad=55, va="center")

plt.tight_layout()
out = Path(__file__).parent.parent / "notebooks" / "quicklook_3D.png"
plt.savefig(out, dpi=120, bbox_inches="tight")
print(f"Saved: {out}")
plt.show()
