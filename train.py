"""Train one OCT model across one or all patient-level folds."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

MODEL_NAMES = ("convnext", "resnet50", "swin", "yolo")


def parse_folds(value: str, n_splits: int) -> list[int]:
    if value.lower() == "all":
        return list(range(n_splits))
    folds = sorted({int(item.strip()) for item in value.split(",")})
    if not folds or min(folds) < 0 or max(folds) >= n_splits:
        raise ValueError(f"Fold selection must be between 0 and {n_splits - 1}.")
    return folds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--fold-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--folds", default="all", help="all or comma-separated indices")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    model_name = str(config["model"])
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model in config: {model_name}")
    n_splits = int(config.get("n_splits", 5))
    selected_folds = parse_folds(args.folds, n_splits)

    from octmd.training import train_torch_fold, train_yolo_fold

    summaries = []
    for fold in selected_folds:
        fold_dir = args.fold_root / f"fold{fold}"
        if not (fold_dir / "train").is_dir() or not (fold_dir / "val").is_dir():
            raise NotADirectoryError(f"Incomplete fold directory: {fold_dir}")
        if model_name == "yolo":
            summary = train_yolo_fold(
                fold, fold_dir, args.output, config, args.device
            )
        else:
            summary = train_torch_fold(
                model_name,
                fold,
                fold_dir,
                args.output / f"fold{fold}",
                config,
                args.device,
            )
        summaries.append(summary)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "training_summary.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )
    scalar_fields = [
        "model",
        "fold",
        "best_epoch",
        "best_val_accuracy",
        "checkpoint",
    ]
    with (args.output / "training_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=scalar_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == "__main__":
    main()

