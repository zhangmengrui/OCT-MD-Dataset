"""Inference, feature export, and classification metric calculation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from .constants import CLASS_NAMES
from .data import OCTImageDataset, discover_images
from .models import build_transform, classifier_module, load_torch_model


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return device


@torch.inference_mode()
def _predict_torch(
    model_name: str,
    checkpoint: Path,
    paths: Sequence[Path],
    image_size: int,
    batch_size: int,
    workers: int,
    device: torch.device,
    save_features: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    dataset = OCTImageDataset(paths, build_transform(image_size, training=False))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )
    model = load_torch_model(model_name, checkpoint, device)
    probabilities = np.empty((len(dataset), len(CLASS_NAMES)), dtype=np.float32)
    features_by_index: dict[int, np.ndarray] = {}
    captured: list[torch.Tensor] = []

    hook = None
    if save_features:
        def capture_input(_module, inputs):
            captured.append(torch.flatten(inputs[0].detach().cpu(), 1))

        hook = classifier_module(model_name, model).register_forward_pre_hook(capture_input)

    try:
        for images, indices in tqdm(loader, desc=f"Testing {model_name}"):
            captured.clear()
            logits = model(images.to(device, non_blocking=True))
            probabilities[indices.numpy()] = torch.softmax(logits, dim=1).cpu().numpy()
            if save_features:
                if not captured:
                    raise RuntimeError("The classifier feature hook was not triggered.")
                batch_features = captured[-1].numpy()
                for index, feature in zip(indices.tolist(), batch_features):
                    features_by_index[index] = feature
    finally:
        if hook is not None:
            hook.remove()

    features = None
    if save_features:
        if len(features_by_index) != len(dataset):
            raise RuntimeError("Feature export did not cover every image.")
        features = np.stack([features_by_index[index] for index in range(len(dataset))])
    return probabilities, features


def _yolo_name_mapping(model_names) -> dict[str, int]:
    if isinstance(model_names, dict):
        return {str(name): int(index) for index, name in model_names.items()}
    return {str(name): index for index, name in enumerate(model_names)}


def _predict_yolo(
    checkpoint: Path,
    paths: Sequence[Path],
    image_size: int,
    batch_size: int,
    device: torch.device,
    save_features: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    from ultralytics import YOLO

    model = YOLO(str(checkpoint))
    index_for_name = _yolo_name_mapping(model.names)
    missing = set(CLASS_NAMES) - set(index_for_name)
    if missing:
        raise ValueError(f"YOLO checkpoint is missing classes: {sorted(missing)}")

    captured: list[torch.Tensor] = []
    feature_rows: list[np.ndarray] = []
    hook = None
    if save_features:
        classify_module = model.model.model[-1]
        pool = getattr(classify_module, "pool", None)
        if pool is None:
            raise RuntimeError("Could not locate the YOLO classification pooling layer.")

        def capture_output(_module, _inputs, output):
            captured.append(torch.flatten(output.detach().cpu(), 1))

        hook = pool.register_forward_hook(capture_output)

    probability_rows = []
    try:
        for start in tqdm(range(0, len(paths), batch_size), desc="Testing yolo"):
            captured.clear()
            batch_paths = [str(path) for path in paths[start : start + batch_size]]
            results = model.predict(
                source=batch_paths,
                imgsz=image_size,
                device=str(device),
                verbose=False,
            )
            for result in results:
                raw = result.probs.data.detach().cpu().numpy()
                probability_rows.append(
                    [raw[index_for_name[name]] for name in CLASS_NAMES]
                )
            if save_features:
                if not captured:
                    raise RuntimeError("The YOLO feature hook was not triggered.")
                batch_features = torch.cat(captured, dim=0).numpy()
                feature_rows.extend(batch_features[-len(results):])
    finally:
        if hook is not None:
            hook.remove()

    probabilities = np.asarray(probability_rows, dtype=np.float32)
    features = np.asarray(feature_rows, dtype=np.float32) if save_features else None
    if features is not None and len(features) != len(paths):
        raise RuntimeError("YOLO feature export did not cover every image.")
    return probabilities, features


def calculate_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    predictions = probabilities.argmax(axis=1)
    class_indices = np.arange(len(CLASS_NAMES))
    matrix = confusion_matrix(labels, predictions, labels=class_indices)
    precision, sensitivity, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=class_indices, zero_division=0
    )

    per_class = {}
    specificity_values = []
    for index, name in enumerate(CLASS_NAMES):
        tp = int(matrix[index, index])
        fn = int(matrix[index, :].sum() - tp)
        fp = int(matrix[:, index].sum() - tp)
        tn = int(matrix.sum() - tp - fn - fp)
        specificity = tn / (tn + fp) if tn + fp else None
        if specificity is not None:
            specificity_values.append(specificity)
        binary_labels = labels == index
        class_auc = None
        if binary_labels.any() and (~binary_labels).any():
            class_auc = float(roc_auc_score(binary_labels, probabilities[:, index]))
        per_class[name] = {
            "precision": float(precision[index]),
            "sensitivity": float(sensitivity[index]),
            "specificity": specificity,
            "f1": float(f1[index]),
            "auc_ovr": class_auc,
            "support": int(support[index]),
        }

    macro_auc = None
    if set(labels.tolist()) == set(class_indices.tolist()):
        one_hot = np.eye(len(CLASS_NAMES), dtype=np.uint8)[labels]
        macro_auc = float(
            roc_auc_score(one_hot, probabilities, average="macro", multi_class="ovr")
        )
    kappa = float(cohen_kappa_score(labels, predictions))
    return {
        "n_images": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_auc_ovr": macro_auc,
        "macro_precision": float(np.mean(precision)),
        "macro_sensitivity": float(np.mean(sensitivity)),
        "macro_specificity": (
            float(np.mean(specificity_values)) if specificity_values else None
        ),
        "macro_f1": float(np.mean(f1)),
        "kappa": kappa if np.isfinite(kappa) else None,
        "classes": list(CLASS_NAMES),
        "confusion_matrix": matrix.tolist(),
        "per_class": per_class,
    }


def _write_predictions(
    output: Path,
    paths: Sequence[Path],
    labels: Sequence[int | None],
    probabilities: np.ndarray,
) -> None:
    predictions = probabilities.argmax(axis=1)
    with output.open("w", newline="", encoding="utf-8-sig") as stream:
        fields = [
            "image_path",
            "true_label",
            "predicted_label",
            "confidence",
            *(f"prob_{name}" for name in CLASS_NAMES),
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for path, label, prediction, probability in zip(
            paths, labels, predictions, probabilities
        ):
            row = {
                "image_path": str(path),
                "true_label": "" if label is None else CLASS_NAMES[label],
                "predicted_label": CLASS_NAMES[int(prediction)],
                "confidence": float(probability[prediction]),
            }
            row.update(
                {f"prob_{name}": float(probability[i]) for i, name in enumerate(CLASS_NAMES)}
            )
            writer.writerow(row)


def _write_features(
    output: Path,
    paths: Sequence[Path],
    labels: Sequence[int | None],
    features: np.ndarray,
) -> None:
    fields = ["image_path", "true_label", *(f"feature_{i}" for i in range(features.shape[1]))]
    with output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for path, label, feature in zip(paths, labels, features):
            row = {
                "image_path": str(path),
                "true_label": "" if label is None else CLASS_NAMES[label],
            }
            row.update({f"feature_{i}": float(value) for i, value in enumerate(feature)})
            writer.writerow(row)


def run_evaluation(
    model_name: str,
    data_path: Path,
    checkpoint: Path,
    output_dir: Path,
    image_size: int = 320,
    batch_size: int = 16,
    workers: int = 0,
    requested_device: str = "auto",
    save_features: bool = False,
) -> tuple[Path, Path | None, Path | None]:
    checkpoint = checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
    paths, labels = discover_images(data_path)
    device = resolve_device(requested_device)
    if model_name == "yolo":
        probabilities, features = _predict_yolo(
            checkpoint, paths, image_size, batch_size, device, save_features
        )
    else:
        probabilities, features = _predict_torch(
            model_name,
            checkpoint,
            paths,
            image_size,
            batch_size,
            workers,
            device,
            save_features,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.csv"
    _write_predictions(predictions_path, paths, labels, probabilities)

    metrics_path = None
    if all(label is not None for label in labels):
        metrics = calculate_metrics(np.asarray(labels, dtype=np.int64), probabilities)
        metrics.update(
            {
                "model": model_name,
                "checkpoint": checkpoint.name,
                "device": str(device),
                "image_size": image_size,
            }
        )
        metrics_path = output_dir / "metrics.json"
        metrics_path.write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    features_path = None
    if features is not None:
        features_path = output_dir / "features.csv"
        _write_features(features_path, paths, labels, features)
    return predictions_path, metrics_path, features_path
