"""Plot confusion matrix, multiclass ROC curves, and t-SNE results.

The classification plots consume ``predictions.csv`` produced by ``test.py``.
The optional t-SNE input is a CSV containing ``true_label`` (or ``label``) and
either precomputed ``tsne_x``/``tsne_y`` columns or numeric ``feature_*`` columns.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import auc, confusion_matrix, roc_curve
from sklearn.preprocessing import label_binarize

CLASS_NAMES = ("AMD", "CSC", "ME", "Normal")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.expanduser().resolve().open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"CSV contains no rows: {path}")
    return rows


def label_column(rows: list[dict[str, str]]) -> str:
    for candidate in ("true_label", "label"):
        if candidate in rows[0]:
            return candidate
    raise ValueError("CSV needs a 'true_label' or 'label' column.")


def save_figure(path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        plt.savefig(
            path,
            format="tiff",
            dpi=dpi,
            bbox_inches="tight",
            pil_kwargs={"compression": "tiff_lzw"},
        )
    except TypeError:
        plt.savefig(path, format="tiff", dpi=dpi, bbox_inches="tight")
    plt.close()


def load_predictions(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = read_csv(path)
    true_column = label_column(rows)
    predicted_column = (
        "predicted_label" if "predicted_label" in rows[0] else "pred_label"
    )
    if predicted_column not in rows[0]:
        raise ValueError("Prediction CSV needs 'predicted_label' or 'pred_label'.")

    class_to_index = {name: index for index, name in enumerate(CLASS_NAMES)}
    try:
        true_labels = np.asarray(
            [class_to_index[row[true_column]] for row in rows], dtype=np.int64
        )
        predicted_labels = np.asarray(
            [class_to_index[row[predicted_column]] for row in rows], dtype=np.int64
        )
        probabilities = np.asarray(
            [
                [float(row[f"prob_{name}"]) for name in CLASS_NAMES]
                for row in rows
            ],
            dtype=np.float64,
        )
    except KeyError as exc:
        raise ValueError(f"Unknown/missing class or probability column: {exc}") from exc
    return true_labels, predicted_labels, probabilities


def plot_confusion_matrix(
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
    output: Path,
    dpi: int,
) -> None:
    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=np.arange(len(CLASS_NAMES)),
        normalize="true",
    )
    matrix = np.nan_to_num(matrix)

    plt.figure(figsize=(7, 6))
    image = plt.imshow(matrix, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(image, fraction=0.046, pad=0.04)
    ticks = np.arange(len(CLASS_NAMES))
    plt.xticks(ticks, CLASS_NAMES, rotation=30, ha="right")
    plt.yticks(ticks, CLASS_NAMES)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title("Normalized confusion matrix")

    threshold = matrix.max() / 2 if matrix.size else 0.5
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            plt.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
            )
    plt.tight_layout()
    save_figure(output, dpi)


def plot_roc_curves(
    true_labels: np.ndarray,
    probabilities: np.ndarray,
    output: Path,
    dpi: int,
) -> None:
    binary = label_binarize(true_labels, classes=np.arange(len(CLASS_NAMES)))
    plt.figure(figsize=(7, 6))
    plotted = 0
    for index, name in enumerate(CLASS_NAMES):
        if np.unique(binary[:, index]).size < 2:
            continue
        false_positive, true_positive, _ = roc_curve(
            binary[:, index], probabilities[:, index]
        )
        area = auc(false_positive, true_positive)
        plt.plot(
            false_positive,
            true_positive,
            linewidth=2,
            label=f"{name} (AUC = {area:.3f})",
        )
        plotted += 1
    if not plotted:
        raise ValueError("ROC curves require positive and negative samples.")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.xlim(0, 1)
    plt.ylim(0, 1.01)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("One-vs-rest ROC curves")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.2)
    plt.tight_layout()
    save_figure(output, dpi)


def feature_columns(row: dict[str, str]) -> list[str]:
    columns = [name for name in row if name.startswith("feature_")]

    def key(name: str):
        suffix = name.removeprefix("feature_")
        return (0, int(suffix)) if suffix.isdigit() else (1, suffix)

    return sorted(columns, key=key)


def calculate_tsne(rows: list[dict[str, str]], seed: int) -> tuple[np.ndarray, list[str]]:
    labels = [row[label_column(rows)] for row in rows]
    if {"tsne_x", "tsne_y"}.issubset(rows[0]):
        embedding = np.asarray(
            [[float(row["tsne_x"]), float(row["tsne_y"])] for row in rows]
        )
        return embedding, labels

    columns = feature_columns(rows[0])
    if not columns:
        raise ValueError(
            "t-SNE CSV needs tsne_x/tsne_y or one or more feature_* columns."
        )
    features = np.asarray(
        [[float(row[column]) for column in columns] for row in rows], dtype=np.float64
    )
    if len(features) < 2:
        raise ValueError("At least two samples are required for t-SNE.")

    pca_components = min(50, features.shape[1], len(features) - 1)
    reduced = features
    if 1 < pca_components < features.shape[1]:
        reduced = PCA(n_components=pca_components, random_state=seed).fit_transform(
            features
        )
    perplexity = min(30, max(1, (len(features) - 1) // 3), len(features) - 1)
    parameters = dict(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        random_state=seed,
        learning_rate="auto",
    )
    try:
        embedding = TSNE(**parameters, max_iter=1000).fit_transform(reduced)
    except TypeError:  # scikit-learn versions using the former argument name
        embedding = TSNE(**parameters, n_iter=1000).fit_transform(reduced)
    return embedding, labels


def plot_tsne(input_csv: Path, output: Path, dpi: int, seed: int) -> None:
    embedding, labels = calculate_tsne(read_csv(input_csv), seed)
    unknown = set(labels) - set(CLASS_NAMES)
    if unknown:
        raise ValueError(f"Unknown t-SNE labels: {sorted(unknown)}")

    plt.figure(figsize=(7, 6))
    colors = plt.get_cmap("tab10")
    labels_array = np.asarray(labels)
    for index, name in enumerate(CLASS_NAMES):
        selected = labels_array == name
        if selected.any():
            plt.scatter(
                embedding[selected, 0],
                embedding[selected, 1],
                s=30,
                alpha=0.65,
                color=colors(index),
                label=name,
            )
    plt.legend(fontsize=11, markerscale=1.5)
    plt.title("t-SNE visualization")
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    save_figure(output, dpi)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--features",
        type=Path,
        help="Optional CSV with t-SNE coordinates or feature_* columns.",
    )
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    true_labels, predicted_labels, probabilities = load_predictions(args.predictions)
    args.output.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(
        true_labels, predicted_labels, args.output / "confusion_matrix.tiff", args.dpi
    )
    plot_roc_curves(true_labels, probabilities, args.output / "roc_curve.tiff", args.dpi)
    if args.features:
        plot_tsne(args.features, args.output / "tsne.tiff", args.dpi, args.seed)

    print(f"Plots saved under: {args.output.resolve()}")


if __name__ == "__main__":
    main()

