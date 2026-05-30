"""
Quick visual overview of the 10 T2 subjects.
Shows the axial slice with the largest ventricle cross-section for each subject.
"""

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

RAW = Path(__file__).parent.parent / "data" / "raw"
files = sorted(RAW.glob("*.nii.gz"))

fig, axes = plt.subplots(2, 5, figsize=(18, 8))
fig.suptitle("IXI T2 – axial mid-slice (10 subjects)", fontsize=14)

for ax, f in zip(axes.flat, files):
    img = nib.load(f)
    vol = img.get_fdata()
    # pick axial slice closest to the middle of the volume
    mid = vol.shape[2] // 2
    slc = vol[:, :, mid]
    # rotate so anterior is up (standard radiological view)
    slc = np.rot90(slc)
    ax.imshow(slc, cmap="gray", interpolation="bilinear")
    ax.set_title(f.name[:10], fontsize=8)
    ax.axis("off")

plt.tight_layout()
out = Path(__file__).parent.parent / "notebooks" / "quicklook.png"
plt.savefig(out, dpi=120)
print(f"Saved: {out}")
plt.show()
