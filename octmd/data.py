"""Image discovery and dataset helpers used during testing."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

from PIL import Image
from torch.utils.data import Dataset

from .constants import CLASS_NAMES, IMAGE_EXTENSIONS


def discover_images(source: Path) -> tuple[list[Path], list[int | None]]:
    """Find supported images and infer labels from class-named parent folders."""
    source = source.expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(f"Input path does not exist: {source}")

    if source.is_file():
        if source.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image extension: {source.suffix}")
        paths = [source]
    else:
        paths = sorted(
            path for path in source.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )

    if not paths:
        raise ValueError(f"No supported images found under: {source}")

    class_to_index = {name: index for index, name in enumerate(CLASS_NAMES)}
    labels = [class_to_index.get(path.parent.name) for path in paths]
    return paths, labels


class OCTImageDataset(Dataset):
    """Minimal inference-only OCT dataset."""

    def __init__(self, paths: Sequence[Path], transform: Callable):
        self.paths = list(paths)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        path = self.paths[index]
        try:
            with Image.open(path) as image:
                image = image.convert("RGB")
                tensor = self.transform(image)
        except Exception as exc:
            raise RuntimeError(f"Could not read image: {path}") from exc
        return tensor, index

