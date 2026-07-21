"""Evaluate all five fold checkpoints on the fixed independent test set."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

MODEL_NAMES = ("convnext", "resnet50", "swin", "yolo")
SUMMARY_METRICS = (
    "accuracy",
    "macro_auc_ovr",
    "macro_precision",
    "macro_sensitivity",
    "macro_specificity",
    "macro_f1",
    "kappa",
)


def checkpoint_for(model_name: str, root: Path, fold: int) -> Path:
    if model_name == "yolo":
        return root / f"fold{fold}" / "weights" / "best.pt"
    return root / f"fold{fold}" / "best.pth"


def aggregate_metric(metrics: list[dict], key: str) -> dict[str, float | None]:
    values = [float(item[key]) for item in metrics if item.get(key) is not None]
    if not values:
        return {"mean": None, "std": None}
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument("--checkpoint-root", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--img-size", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--save-features",
        action="store_true",
        help="Export per-fold features for t-SNE (uses additional disk space).",
    )
    args = parser.parse_args()

    from octmd.constants import CLASS_NAMES
    from octmd.evaluation import run_evaluation

    fold_metrics = []
    for fold in range(args.n_splits):
        checkpoint = checkpoint_for(args.model, args.checkpoint_root, fold)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing fold checkpoint: {checkpoint}")
        fold_output = args.output / f"fold{fold}"
        _, metrics_path, _ = run_evaluation(
            model_name=args.model,
            data_path=args.data,
            checkpoint=checkpoint,
            output_dir=fold_output,
            image_size=args.img_size,
            batch_size=args.batch_size,
            workers=args.workers,
            requested_device=args.device,
            save_features=args.save_features,
        )
        if metrics_path is None:
            raise ValueError("A labeled test directory is required for fold evaluation.")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        metrics["fold"] = fold
        fold_metrics.append(metrics)

    aggregate = {key: aggregate_metric(fold_metrics, key) for key in SUMMARY_METRICS}
    per_class = {}
    for class_name in CLASS_NAMES:
        per_class[class_name] = {
            key: aggregate_metric(
                [item["per_class"][class_name] for item in fold_metrics], key
            )
            for key in ("auc_ovr", "precision", "sensitivity", "specificity", "f1")
        }
    summary = {
        "model": args.model,
        "n_splits": args.n_splits,
        "metrics": aggregate,
        "per_class": per_class,
        "folds": fold_metrics,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "cross_validation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    with (args.output / "cross_validation_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=["metric", "mean", "std"])
        writer.writeheader()
        for metric, values in aggregate.items():
            writer.writerow({"metric": metric, **values})
    print(f"Five-fold summary: {args.output / 'cross_validation_summary.json'}")


if __name__ == "__main__":
    main()

