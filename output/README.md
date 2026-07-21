# Generated result figures

This directory is the destination for figures generated locally by
`scripts/plot_results.py`.

To regenerate a confusion matrix and ROC plot from `test.py` output:

```bash
python scripts/plot_results.py \
  --predictions results/convnext/predictions.csv \
  --output output/convnext
```

This creates:

```text
output/convnext/
├── confusion_matrix.tiff
└── roc_curve.tiff
```

To also regenerate t-SNE, provide a CSV containing a `true_label` column plus
either `tsne_x` and `tsne_y`, or numeric columns named `feature_0`, `feature_1`, ...:

```bash
python scripts/plot_results.py \
  --predictions results/convnext/predictions.csv \
  --features results/convnext/features.csv \
  --output output/convnext
```

With `--features`, `output/convnext/tsne.tiff` is generated. Replace
`convnext` with `resnet50`, `swin`, or `yolo` for the other model directories.
