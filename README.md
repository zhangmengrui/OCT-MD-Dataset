# OCT-MD: Multi-Disease OCT Classification

Complete code for patient-level data partitioning, five-fold cross-validation,
training, independent testing, feature export, and result
figure generation for four-class macular OCT classification.

## Dataset

The public dataset contains 1,786 OCT images from 296 patients in four classes:

- `AMD` — age-related macular degeneration
- `CSC` — central serous chorioretinopathy
- `ME` — macular edema
- `Normal` — normal OCT scans

Download the images and review their current license and terms at the official
Figshare record:

**Dataset DOI:** <https://doi.org/10.6084/m9.figshare.30747137.v2>

Images are expected under immediate class directories. The data-preparation code
extracts the patient identifier before the first underscore in each filename:

```text
data/
├── AMD/
│   └── patient001_scan_information.jpeg
├── CSC/
├── ME/
└── Normal/
```

For `patient001_scan_information.jpeg`, the extracted patient ID is `patient001`.

## Installation

Python 3.10 or newer is recommended. Install the PyTorch build appropriate for
your CUDA version, then install the project dependencies:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first pretrained training run may download public ImageNet or Ultralytics base
weights. Set `"pretrained": false` in a config to train from random initialization.

## 1. Prepare the dataset

Create the fixed patient-level test set and five training/validation folds:

```bash
python scripts/prepare_dataset.py all \
  --source path/to/data \
  --output path/to/data_split \
  --test-ratio 0.15 \
  --n-splits 5 \
  --seed 42
```

This procedure assigns complete patients to the fixed test set (approximately 15%
of all images), then applies stratified five-fold splitting to the remaining
patients.

The resulting layout is:

```text
data_split/
├── train/<class>/...
├── test/<class>/...
└── folds/
    ├── fold0/{train,val}/<class>/...
    ├── fold1/{train,val}/<class>/...
    └── ...
```

## 2. Train the models

| Configuration | Implementation |
| --- | --- |
| `configs/convnext.json` | timm ConvNeXt-Tiny |
| `configs/resnet50.json` | torchvision ResNet-50 |
| `configs/swin.json` | torchvision Swin-T |
| `configs/yolov8.json` | Ultralytics YOLOv8n classification |

Each configuration records the architecture, image size, batch size, epochs,
AdamW learning rate, weight decay, seed, worker count, pretrained setting, and AMP
setting. Train all five folds with:

```bash
python train.py --config configs/convnext.json --fold-root path/to/data_split/folds --output runs/convnext
python train.py --config configs/resnet50.json --fold-root path/to/data_split/folds --output runs/resnet50
python train.py --config configs/swin.json --fold-root path/to/data_split/folds --output runs/swin
python train.py --config configs/yolov8.json --fold-root path/to/data_split/folds --output runs/yolo
```

Use `--folds 0` or `--folds 0,1` for selected folds. Native PyTorch checkpoints
are written to `runs/<model>/foldN/best.pth`; YOLOv8 checkpoints are written to
`runs/yolo/foldN/weights/best.pt`. Training histories and summaries are stored
beside the checkpoints.

## 3. Test one checkpoint

```bash
python test.py \
  --model convnext \
  --weights runs/convnext/fold0/best.pth \
  --data path/to/data_split/test \
  --output results/convnext/fold0 \
  --save-features
```

Use `--model resnet50`, `--model swin`, or `--model yolo` with the corresponding
checkpoint for the other models.

## 4. Evaluate all five folds

Evaluate every fold on the same fixed test set and calculate mean +/- sample
standard deviation across folds:

```bash
python test_folds.py \
  --model convnext \
  --checkpoint-root runs/convnext \
  --data path/to/data_split/test \
  --output results/convnext \
  --save-features
```

## 5. Generate result figures

Generate the normalized confusion matrix,
one-vs-rest ROC curves, and t-SNE plot from a selected fold:

```bash
python scripts/plot_results.py \
  --predictions results/convnext/fold0/predictions.csv \
  --features results/convnext/fold0/features.csv \
  --output output/convnext
```

The files are saved under the requested model directory:

```text
output/<model>/
├── confusion_matrix.tiff
├── roc_curve.tiff
└── tsne.tiff
```

## Citation and license

When using the images, cite the dataset DOI and follow the citation instructions
on Figshare.
