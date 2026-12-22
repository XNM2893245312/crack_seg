"""Paired RGB images and binary masks. Paths are relative to the dataset root."""

import csv
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT.parent / "DinoUNet-main" / "dataset"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def image_paths(root: Path, split: str) -> list[Path]:
    return sorted(
        p.relative_to(root)
        for p in (root / split / "images").iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    )


def read_split(root: Path, split: str, manifest: Path | None) -> list[Path]:
    if manifest is None:
        return image_paths(root, split)
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        return [Path(row["image"]) for row in csv.DictReader(f) if row["split"] == split]


def augment(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    k = random.randrange(4)
    image, mask = np.rot90(image, k), np.rot90(mask, k)
    if random.random() < 0.5:
        image, mask = np.fliplr(image), np.fliplr(mask)
    if random.random() < 0.6:
        image = np.clip(image * random.uniform(0.8, 1.2) + random.uniform(-0.1, 0.1), 0, 1)
    return image, mask


class CrackDataset(Dataset):
    def __init__(self, root: Path, paths: list[Path], size: int, training: bool = False):
        if not paths or size <= 0 or size % 16:
            raise ValueError("Expected a nonempty split and a positive image size divisible by 16.")
        self.root = root
        self.paths = paths
        self.size = (size, size)
        self.training = training

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        relative = self.paths[index]
        path = self.root / relative
        mask_path = path.parents[1] / "masks" / path.name
        image = cv2.imread(str(path))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise OSError(f"Unreadable pair: {path}, {mask_path}")
        image = cv2.cvtColor(cv2.resize(image, self.size), cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32) / 255.0
        mask = cv2.resize(mask, self.size, interpolation=cv2.INTER_NEAREST)
        if self.training:
            image, mask = augment(image, mask)
        image = ((image - MEAN) / STD).transpose(2, 0, 1)
        mask = (mask > (0 if mask.max() <= 1 else 127)).astype(np.float32)
        return torch.from_numpy(image.copy()), torch.from_numpy(mask[None]), relative.as_posix()
