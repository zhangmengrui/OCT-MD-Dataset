"""Prepare patient-disjoint train/test data and five cross-validation folds.

The expected source layout is ``SOURCE/<class>/<patient_id>_<rest>.<ext>``.
No images are bundled with this repository. By default, this script copies files
so that the downloaded source data remains unchanged.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from sklearn.model_selection import StratifiedKFold

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}


@dataclass(frozen=True)
class ImageRecord:
    patient_id: str
    label: str
    filename: str
    source: Path


def patient_id_from_filename(filename: str) -> str:
    """Extract the patient identifier before the first underscore."""
    if "_" not in filename:
        raise ValueError(
            f"Filename does not contain the required '_' separator: {filename}"
        )
    patient_id = filename.split("_", 1)[0].strip()
    if not patient_id:
        raise ValueError(f"Filename has an empty patient identifier: {filename}")
    return patient_id


def scan_classification_directory(root: Path) -> list[ImageRecord]:
    """Scan immediate class directories and return a deterministic image list."""
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Dataset directory does not exist: {root}")

    records = []
    for label_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        for path in sorted(label_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                records.append(
                    ImageRecord(
                        patient_id=patient_id_from_filename(path.name),
                        label=label_dir.name,
                        filename=path.name,
                        source=path.resolve(),
                    )
                )
    if not records:
        raise ValueError(f"No supported images were found under: {root}")
    return records


def ensure_output_is_available(paths: Iterable[Path]) -> None:
    """Refuse to mix a new split with image files from a previous run."""
    for path in paths:
        if not path.exists():
            continue
        existing = [
            item
            for item in path.rglob("*")
            if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if existing:
            raise FileExistsError(
                f"Output already contains images: {path}. "
                "Use a new/empty output directory to avoid mixing split runs."
            )


def group_by_patient(records: Iterable[ImageRecord]) -> dict[str, list[ImageRecord]]:
    groups: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        groups[record.patient_id].append(record)
    return dict(groups)


def assign_independent_test_patients(
    records: list[ImageRecord],
    test_ratio: float,
    seed: int,
    overshoot_tolerance: float,
) -> tuple[dict[str, str], dict]:
    """Reproduce the study's patient-level, approximately balanced test split."""
    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio must be between 0 and 1.")
    if overshoot_tolerance < 1:
        raise ValueError("overshoot_tolerance must be at least 1.0.")

    groups = group_by_patient(records)
    labels = sorted({record.label for record in records})
    label_totals = Counter(record.label for record in records)
    label_targets = {
        label: int(round(label_totals[label] * test_ratio)) for label in labels
    }
    total_target = int(round(len(records) * test_ratio))

    patient_label_counts = {
        patient_id: Counter(record.label for record in patient_records)
        for patient_id, patient_records in groups.items()
    }
    multi_label_ids = sorted(
        patient_id
        for patient_id, counts in patient_label_counts.items()
        if len(counts) > 1
    )
    single_label_ids = sorted(
        patient_id
        for patient_id, counts in patient_label_counts.items()
        if len(counts) == 1
    )
    rng = random.Random(seed)
    rng.shuffle(multi_label_ids)
    rng.shuffle(single_label_ids)

    test_counts = Counter({label: 0 for label in labels})
    total_test = 0
    assignments: dict[str, str] = {}

    # Multi-label patients are assigned first, following the original notebook.
    for patient_id in multi_label_ids:
        counts = patient_label_counts[patient_id]
        patient_total = sum(counts.values())
        within_class_limits = all(
            test_counts[label] + count
            <= label_targets[label] * overshoot_tolerance
            for label, count in counts.items()
        )
        within_total_limit = (
            total_test + patient_total <= total_target * overshoot_tolerance
        )
        if within_class_limits and within_total_limit:
            assignments[patient_id] = "test"
            test_counts.update(counts)
            total_test += patient_total
        else:
            assignments[patient_id] = "train"

    # Single-label patients provide finer adjustment toward each target count.
    for patient_id in single_label_ids:
        counts = patient_label_counts[patient_id]
        label, count = next(iter(counts.items()))
        if (
            test_counts[label] + count <= label_targets[label]
            and total_test + count <= total_target
        ):
            assignments[patient_id] = "test"
            test_counts[label] += count
            total_test += count
        else:
            assignments[patient_id] = "train"

    train_ids = {pid for pid, split in assignments.items() if split == "train"}
    test_ids = {pid for pid, split in assignments.items() if split == "test"}
    if train_ids & test_ids:
        raise RuntimeError("Patient leakage detected between train and test.")
    if set(groups) != train_ids | test_ids:
        raise RuntimeError("Some patients were not assigned to a split.")

    actual_counts = {
        split: Counter(
            record.label
            for record in records
            if assignments[record.patient_id] == split
        )
        for split in ("train", "test")
    }
    summary = {
        "seed": seed,
        "target_test_ratio": test_ratio,
        "overshoot_tolerance": overshoot_tolerance,
        "total_images": len(records),
        "total_patients": len(groups),
        "target_test_images": total_target,
        "images": {
            split: int(sum(actual_counts[split].values()))
            for split in ("train", "test")
        },
        "patients": {"train": len(train_ids), "test": len(test_ids)},
        "class_totals": dict(sorted(label_totals.items())),
        "class_target_test": dict(sorted(label_targets.items())),
        "class_counts": {
            split: dict(sorted(actual_counts[split].items()))
            for split in ("train", "test")
        },
    }
    summary["actual_test_ratio"] = summary["images"]["test"] / len(records)
    return assignments, summary


def transfer_file(source: Path, destination: Path, mode: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Destination already exists: {destination}")
    if mode == "copy":
        shutil.copy2(source, destination)
    elif mode == "move":
        shutil.move(str(source), str(destination))
    elif mode == "hardlink":
        destination.hardlink_to(source)
    else:
        raise ValueError(f"Unknown transfer mode: {mode}")


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def create_train_test_split(
    source: Path,
    output: Path,
    test_ratio: float,
    seed: int,
    overshoot_tolerance: float,
    transfer_mode: str,
) -> dict:
    records = scan_classification_directory(source)
    ensure_output_is_available([output / "train", output / "test"])
    assignments, summary = assign_independent_test_patients(
        records, test_ratio, seed, overshoot_tolerance
    )

    manifest_rows = []
    for record in records:
        split = assignments[record.patient_id]
        relative_path = Path(split) / record.label / record.filename
        transfer_file(record.source, output / relative_path, transfer_mode)
        manifest_rows.append(
            {
                "patient_id": record.patient_id,
                "label": record.label,
                "split": split,
                "relative_path": relative_path.as_posix(),
            }
        )

    write_csv(
        output / "split_manifest.csv",
        ["patient_id", "label", "split", "relative_path"],
        manifest_rows,
    )
    write_json(output / "split_summary.json", summary)
    return summary


def primary_patient_label(records: list[ImageRecord]) -> str:
    counts = Counter(record.label for record in records)
    # Alphabetical tie-breaking makes fold assignment deterministic.
    return min(counts, key=lambda label: (-counts[label], label))


def create_cross_validation_folds(
    train_root: Path,
    fold_root: Path,
    n_splits: int,
    seed: int,
    transfer_mode: str,
) -> dict:
    records = scan_classification_directory(train_root)
    ensure_output_is_available([fold_root])
    groups = group_by_patient(records)
    patient_ids = sorted(groups)
    primary_labels = [primary_patient_label(groups[pid]) for pid in patient_ids]

    patients_per_class = Counter(primary_labels)
    insufficient = {
        label: count for label, count in patients_per_class.items() if count < n_splits
    }
    if insufficient:
        raise ValueError(
            f"Each primary class needs at least {n_splits} patients; "
            f"insufficient counts: {insufficient}"
        )

    splitter = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=seed
    )
    manifest_rows = []
    fold_summaries = []
    for fold, (train_indices, val_indices) in enumerate(
        splitter.split(patient_ids, primary_labels)
    ):
        fold_train_ids = {patient_ids[index] for index in train_indices}
        fold_val_ids = {patient_ids[index] for index in val_indices}
        if fold_train_ids & fold_val_ids:
            raise RuntimeError(f"Patient leakage detected in fold {fold}.")

        split_counts = {"train": Counter(), "val": Counter()}
        split_images = Counter()
        for record in records:
            split = "train" if record.patient_id in fold_train_ids else "val"
            relative_path = (
                Path(f"fold{fold}") / split / record.label / record.filename
            )
            transfer_file(record.source, fold_root / relative_path, transfer_mode)
            split_counts[split][record.label] += 1
            split_images[split] += 1
            manifest_rows.append(
                {
                    "fold": fold,
                    "patient_id": record.patient_id,
                    "primary_label": primary_patient_label(groups[record.patient_id]),
                    "image_label": record.label,
                    "split": split,
                    "relative_path": relative_path.as_posix(),
                }
            )

        fold_summaries.append(
            {
                "fold": fold,
                "patients": {
                    "train": len(fold_train_ids),
                    "val": len(fold_val_ids),
                },
                "images": dict(split_images),
                "class_counts": {
                    split: dict(sorted(split_counts[split].items()))
                    for split in ("train", "val")
                },
            }
        )

    write_csv(
        fold_root / "fold_manifest.csv",
        [
            "fold",
            "patient_id",
            "primary_label",
            "image_label",
            "split",
            "relative_path",
        ],
        manifest_rows,
    )
    summary = {
        "seed": seed,
        "n_splits": n_splits,
        "source_train_images": len(records),
        "source_train_patients": len(groups),
        "primary_label_patient_counts": dict(sorted(patients_per_class.items())),
        "folds": fold_summaries,
    }
    write_json(fold_root / "fold_summary.json", summary)
    return summary


def print_split_summary(summary: dict) -> None:
    print("\nTrain/test split complete")
    print(
        f"Images: train={summary['images']['train']}, "
        f"test={summary['images']['test']}, "
        f"test ratio={summary['actual_test_ratio']:.3f}"
    )
    for label in sorted(summary["class_totals"]):
        total = summary["class_totals"][label]
        test = summary["class_counts"]["test"].get(label, 0)
        train = summary["class_counts"]["train"].get(label, 0)
        print(f"  {label}: train={train}, test={test}, test ratio={test / total:.3f}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    split = subparsers.add_parser("split", help="Create patient-level train/test data.")
    split.add_argument("--source", required=True, type=Path)
    split.add_argument("--output", required=True, type=Path)
    split.add_argument("--test-ratio", type=float, default=0.15)
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--overshoot-tolerance", type=float, default=1.25)
    split.add_argument("--transfer", choices=("copy", "move"), default="copy")

    folds = subparsers.add_parser("folds", help="Create folds from an existing train set.")
    folds.add_argument("--train", required=True, type=Path)
    folds.add_argument("--output", required=True, type=Path)
    folds.add_argument("--n-splits", type=int, default=5)
    folds.add_argument("--seed", type=int, default=42)
    folds.add_argument(
        "--transfer", choices=("copy", "hardlink"), default="copy"
    )

    all_steps = subparsers.add_parser("all", help="Run train/test split, then folds.")
    all_steps.add_argument("--source", required=True, type=Path)
    all_steps.add_argument("--output", required=True, type=Path)
    all_steps.add_argument("--test-ratio", type=float, default=0.15)
    all_steps.add_argument("--n-splits", type=int, default=5)
    all_steps.add_argument("--seed", type=int, default=42)
    all_steps.add_argument("--overshoot-tolerance", type=float, default=1.25)
    all_steps.add_argument(
        "--fold-transfer", choices=("copy", "hardlink"), default="copy"
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "split":
        summary = create_train_test_split(
            args.source,
            args.output,
            args.test_ratio,
            args.seed,
            args.overshoot_tolerance,
            args.transfer,
        )
        print_split_summary(summary)
    elif args.command == "folds":
        summary = create_cross_validation_folds(
            args.train, args.output, args.n_splits, args.seed, args.transfer
        )
        print(
            f"Created {summary['n_splits']} folds under: "
            f"{args.output.expanduser().resolve()}"
        )
    else:
        split_summary = create_train_test_split(
            args.source,
            args.output,
            args.test_ratio,
            args.seed,
            args.overshoot_tolerance,
            "copy",
        )
        print_split_summary(split_summary)
        fold_summary = create_cross_validation_folds(
            args.output / "train",
            args.output / "folds",
            args.n_splits,
            args.seed,
            args.fold_transfer,
        )
        print(
            f"Created {fold_summary['n_splits']} folds under: "
            f"{(args.output / 'folds').expanduser().resolve()}"
        )


if __name__ == "__main__":
    main()
