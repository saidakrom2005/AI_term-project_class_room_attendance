"""Read-only summary of the currently downloaded face datasets."""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from recognition import IMAGE_EXTENSIONS,list_labeled_faces


def count_images(path):
    return sum(1 for p in path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS) if path.exists() else 0


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parent.parent/"datasets"/"faces")
    args=parser.parse_args();root=args.root
    crops=root/"Faces"/"Faces"; originals=root/"Original Images"/"Original Images"
    human=root/"Human Faces Dataset"/"Real Images"; synthetic=root/"Human Faces Dataset"/"AI-Generated Images"
    samples=list_labeled_faces(crops) if crops.exists() else []
    crop_counts=Counter(identity for _,identity in samples)
    original_counts={p.name:count_images(p) for p in originals.iterdir() if p.is_dir()} if originals.exists() else {}
    print(f"Root: {root.resolve()}")
    print(f"Identity face crops: {len(samples)} images / {len(crop_counts)} identities")
    print(f"Original identity images: {sum(original_counts.values())} images / {len(original_counts)} folders")
    print(f"Unlabeled real-face dataset: {count_images(human)} images")
    print(f"AI-generated dataset (not used here): {count_images(synthetic)} images")
    print("\nIdentity                         CROP  ORIGINAL")
    for identity in sorted(set(crop_counts)|set(original_counts)):
        print(f"{identity[:32]:32s} {crop_counts[identity]:5d} {original_counts.get(identity,0):9d}")
    csv_path=root/"Dataset.csv"
    if csv_path.exists():
        with csv_path.open(encoding="utf-8-sig",newline="") as f: rows=sum(1 for _ in csv.DictReader(f))
        print(f"Binary face dataset CSV: {rows} labeled rows (separate from the 31-person identity set)")
    print("\nDetection labels: not found. Original images need face boxes before detector training.")
    print("Pairing note: crop and original filenames share identity/index; use source-image groups for leakage-safe splits.")


if __name__=="__main__":main()
