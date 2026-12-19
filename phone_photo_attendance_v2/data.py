"""Folder-based dataset helpers. Each identity directory contains one-face crops."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import Dataset


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def identity_folders(root: Path) -> list[Path]:
    return sorted(
        path for path in root.iterdir()
        if path.is_dir() and not path.name.startswith(".")
        and any(child.is_file() and child.suffix.lower() in IMAGE_EXTENSIONS for child in path.iterdir())
    )


class FaceCropDataset(Dataset):
    def __init__(self, root: Path, classes: list[str], image_size: int = 112, augment: bool = False):
        self.root = root
        self.classes = classes
        self.class_to_index = {name: index for index, name in enumerate(classes)}
        self.image_size = image_size
        self.augment = augment
        self.samples: list[tuple[Path, int]] = []
        for class_name in classes:
            folder = root / class_name
            if not folder.is_dir():
                continue
            self.samples.extend(
                (path, self.class_to_index[class_name])
                for path in sorted(folder.iterdir())
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
        if not self.samples:
            raise ValueError(f"No face images found under {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        with Image.open(path) as source:
            image = source.convert("RGB")
        if self.augment:
            if random.random() < 0.5:
                image = ImageOps.mirror(image)
            if random.random() < 0.7:
                image = image.rotate(random.uniform(-8.0, 8.0), resample=Image.Resampling.BILINEAR)
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.75, 1.25))
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.8, 1.2))
        image = ImageOps.fit(image, (self.image_size, self.image_size), method=Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32) / 255.0
        array = (array - 0.5) / 0.5
        tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
        return tensor, label
