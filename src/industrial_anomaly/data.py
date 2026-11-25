"""MVTec AD loading and deterministic train/validation splits."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.transforms import functional as TF

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MVTecDataset(Dataset):
    """Reads one MVTec AD category, optionally with its test masks."""

    def __init__(self, root: str | Path, category: str, split: str, image_size: int = 256):
        if image_size <= 0 or image_size % 16:
            raise ValueError("image_size must be a positive multiple of 16 for the encoder/decoder")
        self.root = Path(root)
        self.category = category
        self.split = split
        self.image_size = image_size
        self.category_dir = self.root / category
        if not self.category_dir.is_dir():
            raise FileNotFoundError(
                f"Category directory not found: {self.category_dir}. "
                "Set --data-root to the extracted MVTec AD folder."
            )
        if split == "train":
            paths = sorted((self.category_dir / "train" / "good").glob("*"))
            self.samples = [(p, None, 0) for p in paths if p.suffix.lower() in IMAGE_SUFFIXES]
        elif split == "test":
            self.samples = self._test_samples()
        else:
            raise ValueError("split must be 'train' or 'test'")
        if not self.samples:
            raise FileNotFoundError(f"No images found for {category!r} in {split!r} split")

    def _test_samples(self):
        test_dir = self.category_dir / "test"
        mask_dir = self.category_dir / "ground_truth"
        samples = []
        for defect_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
            for image_path in sorted(defect_dir.iterdir()):
                if image_path.suffix.lower() not in IMAGE_SUFFIXES:
                    continue
                is_defect = defect_dir.name != "good"
                mask_path = mask_dir / defect_dir.name / f"{image_path.stem}_mask.png"
                if is_defect and not mask_path.is_file():
                    raise FileNotFoundError(f"Missing ground-truth mask: {mask_path}")
                samples.append((image_path, mask_path if is_defect else None, int(is_defect)))
        return samples

    def __len__(self):
        return len(self.samples)

    def _image_tensor(self, path: Path):
        image = Image.open(path).convert("RGB").resize(
            (self.image_size, self.image_size), Image.Resampling.BILINEAR
        )
        return TF.to_tensor(image)

    def __getitem__(self, index):
        image_path, mask_path, label = self.samples[index]
        image = self._image_tensor(image_path)
        if mask_path is None:
            mask = torch.zeros((1, self.image_size, self.image_size), dtype=torch.float32)
        else:
            mask_image = Image.open(mask_path).convert("L").resize(
                (self.image_size, self.image_size), Image.Resampling.NEAREST
            )
            mask = torch.from_numpy((np.asarray(mask_image) > 0).astype(np.float32))[None]
        return {"image": image, "mask": mask, "label": torch.tensor(label), "path": str(image_path)}


def make_loaders(data_root, category, image_size=256, batch_size=32, seed=42, val_fraction=0.15):
    full_train = MVTecDataset(data_root, category, "train", image_size)
    count = len(full_train)
    if count < 2:
        raise ValueError("At least two fault-free training images are needed for a train/validation split")
    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(count, generator=generator).tolist()
    val_count = max(1, round(count * val_fraction))
    val_count = min(val_count, count - 1)
    val_indices, train_indices = permutation[:val_count], permutation[val_count:]
    train_loader = DataLoader(Subset(full_train, train_indices), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(Subset(full_train, val_indices), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(
        MVTecDataset(data_root, category, "test", image_size), batch_size=batch_size, shuffle=False
    )
    return train_loader, val_loader, test_loader
