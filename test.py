"""Test one trained OCT classifier checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from octmd.constants import MODEL_NAMES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument(
        "--data",
        required=True,
        type=Path,
        help="Image file, image directory, or labeled ImageFolder test directory.",
    )
    parser.add_argument(
        "--weights",
        required=True,
        type=Path,
        help="Checkpoint generated locally by train.py.",
    )
    parser.add_argument("--output", type=Path, help="Default: results/<model>.")
    parser.add_argument("--img-size", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--save-features",
        action="store_true",
        help="Export classifier features for PCA/t-SNE plotting.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from octmd.evaluation import run_evaluation

    output_dir = args.output or Path("results") / args.model
    predictions_path, metrics_path, features_path = run_evaluation(
        model_name=args.model,
        data_path=args.data,
        checkpoint=args.weights,
        output_dir=output_dir,
        image_size=args.img_size,
        batch_size=args.batch_size,
        workers=args.workers,
        requested_device=args.device,
        save_features=args.save_features,
    )
    print(f"Predictions: {predictions_path}")
    print(f"Metrics: {metrics_path or 'skipped (labels unavailable)'}")
    if features_path:
        print(f"Features: {features_path}")


if __name__ == "__main__":
    main()

