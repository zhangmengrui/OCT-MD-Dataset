"""Training implementations for the four OCT classifiers."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from tqdm import tqdm

from .constants import CLASS_NAMES
from .models import build_transform, create_torch_model


def set_reproducibility(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_training_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return device


def _validate_classes(dataset: datasets.ImageFolder) -> None:
    if tuple(dataset.classes) != CLASS_NAMES:
        raise ValueError(
            f"Expected class order {CLASS_NAMES}, found {tuple(dataset.classes)}."
        )


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_loaders(fold_dir: Path, config: dict) -> tuple[DataLoader, DataLoader]:
    image_size = int(config["image_size"])
    train_data = datasets.ImageFolder(
        fold_dir / "train",
        transform=build_transform(image_size, training=True, augmentation=config),
    )
    val_data = datasets.ImageFolder(
        fold_dir / "val", transform=build_transform(image_size, training=False)
    )
    _validate_classes(train_data)
    _validate_classes(val_data)

    generator = torch.Generator()
    generator.manual_seed(int(config["seed"]))
    common = {
        "batch_size": int(config["batch_size"]),
        "num_workers": int(config["num_workers"]),
        "pin_memory": torch.cuda.is_available(),
        "worker_init_fn": _seed_worker,
        "generator": generator,
    }
    return (
        DataLoader(train_data, shuffle=True, **common),
        DataLoader(val_data, shuffle=False, **common),
    )


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler,
    amp_enabled: bool,
    description: str,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    progress = tqdm(loader, desc=description, leave=False)
    for images, labels in progress:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                logits = model(images)
                loss = criterion(logits, labels)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        batch_size = labels.size(0)
        total_samples += batch_size
        total_loss += float(loss.item()) * batch_size
        total_correct += int((logits.argmax(dim=1) == labels).sum().item())
        progress.set_postfix(
            loss=f"{total_loss / total_samples:.4f}",
            accuracy=f"{total_correct / total_samples:.4f}",
        )
    return total_loss / total_samples, total_correct / total_samples


def _write_history(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train_torch_fold(
    model_name: str,
    fold_index: int,
    fold_dir: Path,
    output_dir: Path,
    config: dict,
    requested_device: str,
) -> dict:
    seed = int(config["seed"])
    set_reproducibility(seed)
    device = resolve_training_device(requested_device)
    output_dir.mkdir(parents=True, exist_ok=False)
    train_loader, val_loader = build_loaders(fold_dir, config)

    model = create_torch_model(
        model_name,
        num_classes=len(CLASS_NAMES),
        pretrained=bool(config.get("pretrained", True)),
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    amp_enabled = bool(config.get("amp", True)) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    history = []
    best_accuracy = -1.0
    best_epoch = -1
    checkpoint_path = output_dir / "best.pth"
    for epoch in range(1, int(config["epochs"]) + 1):
        train_loss, train_accuracy = _run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
            scaler,
            amp_enabled,
            f"Fold {fold_index} train {epoch}",
        )
        with torch.inference_mode():
            val_loss, val_accuracy = _run_epoch(
                model,
                val_loader,
                criterion,
                device,
                None,
                scaler,
                amp_enabled,
                f"Fold {fold_index} val {epoch}",
            )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
            }
        )
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_epoch = epoch
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_name": model_name,
                    "classes": list(CLASS_NAMES),
                    "fold": fold_index,
                    "epoch": epoch,
                    "val_accuracy": val_accuracy,
                    "config": config,
                },
                checkpoint_path,
            )
        print(
            f"fold={fold_index} epoch={epoch} train_acc={train_accuracy:.4f} "
            f"val_acc={val_accuracy:.4f}"
        )

    _write_history(output_dir / "history.csv", history)
    summary = {
        "model": model_name,
        "fold": fold_index,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_accuracy,
        "checkpoint": str(checkpoint_path),
        "device": str(device),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def train_yolo_fold(
    fold_index: int,
    fold_dir: Path,
    output_root: Path,
    config: dict,
    requested_device: str,
) -> dict:
    from ultralytics import YOLO

    set_reproducibility(int(config["seed"]))
    run_dir = output_root / f"fold{fold_index}"
    if run_dir.exists():
        raise FileExistsError(f"YOLO output already exists: {run_dir}")

    source = config.get("pretrained_model", "yolov8n-cls.pt")
    if not bool(config.get("pretrained", True)):
        source = config.get("model_yaml", "yolov8n-cls.yaml")
    model = YOLO(source)
    device = requested_device
    if device == "auto":
        device = 0 if torch.cuda.is_available() else "cpu"

    results = model.train(
        data=str(fold_dir.resolve()),
        project=str(output_root.resolve()),
        name=f"fold{fold_index}",
        exist_ok=False,
        epochs=int(config["epochs"]),
        batch=int(config["batch_size"]),
        imgsz=int(config["image_size"]),
        optimizer="AdamW",
        lr0=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
        workers=int(config["num_workers"]),
        seed=int(config["seed"]),
        deterministic=True,
        device=device,
        amp=bool(config.get("amp", True)),
        degrees=float(config.get("degrees", 10.0)),
        fliplr=float(config.get("fliplr", 0.5)),
        flipud=0.0,
        translate=0.0,
        scale=0.0,
        shear=0.0,
        perspective=0.0,
        hsv_h=float(config.get("hsv_h", 0.015)),
        hsv_s=float(config.get("hsv_s", 0.4)),
        hsv_v=float(config.get("hsv_v", 0.4)),
        auto_augment=None,
        erasing=0.0,
        verbose=True,
    )
    results_dict = getattr(results, "results_dict", {}) or {}
    serializable_results = {
        str(key): float(value) if hasattr(value, "__float__") else str(value)
        for key, value in results_dict.items()
    }
    summary = {
        "model": "yolo",
        "architecture": "yolov8n-cls",
        "fold": fold_index,
        "checkpoint": str(run_dir / "weights" / "best.pt"),
        "results": serializable_results,
    }
    (run_dir / "reproducibility_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
