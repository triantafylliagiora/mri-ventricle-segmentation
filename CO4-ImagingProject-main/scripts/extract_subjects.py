"""
Extract 10 T2 subjects from the IXI tar archive into data/raw/.
Run once after downloading IXI-T2.tar.
"""

import tarfile
import shutil
from pathlib import Path

ROOT = Path(__file__).parent.parent
ARCHIVE = ROOT / "IXI Dataset" / "IXI-T2.tar"
OUT = ROOT / "data" / "raw"

# 10 subjects chosen from Guys hospital for scanner consistency
SUBJECTS = [
    "IXI002-Guys-0828-T2.nii.gz",
    "IXI016-Guys-0697-T2.nii.gz",
    "IXI017-Guys-0698-T2.nii.gz",
    "IXI019-Guys-0702-T2.nii.gz",
    "IXI020-Guys-0700-T2.nii.gz",
    "IXI021-Guys-0703-T2.nii.gz",
    "IXI022-Guys-0701-T2.nii.gz",
    "IXI023-Guys-0699-T2.nii.gz",
    "IXI024-Guys-0705-T2.nii.gz",
    "IXI025-Guys-0852-T2.nii.gz",
]

def main():
    OUT.mkdir(parents=True, exist_ok=True)

    already = {f.name for f in OUT.glob("*.nii.gz")}
    missing = [s for s in SUBJECTS if s not in already]

    if not missing:
        print("All subjects already extracted.")
        return

    if not ARCHIVE.exists():
        print(f"Archive not found: {ARCHIVE}")
        print("Download IXI-T2.tar from https://brain-development.org/ixi-dataset/")
        return

    print(f"Extracting {len(missing)} subjects from {ARCHIVE.name} ...")
    with tarfile.open(ARCHIVE) as tar:
        for member in tar.getmembers():
            if member.name in missing:
                tar.extract(member, path=OUT, filter="data")
                print(f"  extracted: {member.name}")

    print(f"Done. Files in {OUT}/")

if __name__ == "__main__":
    main()
