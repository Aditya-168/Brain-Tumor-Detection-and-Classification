# Brain Tumor Detection and Classification

A Python-based research project for classifying brain MRI images into four categories: glioma, meningioma, pituitary tumor and no tumor. It combines EfficientNet-B0 and ResNet-50 through a logistic regression stacking ensemble, with Grad-CAM++ for visual model explanations and a local FastAPI research dashboard.

## Features

- Source-aware MRI dataset preparation, byte-identical duplicate removal and seeded train/validation/test splitting.
- Image preprocessing, augmentation and weighted CNN training.
- Eight-feature probability stacking using validation data.
- Classification reports, confusion matrices, ROC/AUC, dataset-wise metrics and inference latency analysis.
- Layer-wise Grad-CAM++, attention overlays, texture measurements and exploratory occlusion analysis.
- Interactive browser dashboard with image upload, individual model predictions, ensemble scores and printable research reports.

## Architecture

```mermaid
flowchart LR
    A[MRI datasets] --> B[Preprocessing and split]
    B --> C[EfficientNet-B0]
    B --> D[ResNet-50]
    C --> E[Eight probability features]
    D --> E
    E --> F[Logistic regression]
    F --> G[Four-class prediction]
    C --> H[Grad-CAM++]
    D --> H
    G --> I[Research dashboard]
    H --> I
```

## Technologies

Python, PyTorch, torchvision, scikit-learn, NumPy, OpenCV, scikit-image, Matplotlib, Seaborn, Jupyter Notebook, FastAPI, HTML, CSS and JavaScript.

## Repository structure

| Path | Purpose |
|---|---|
| `src/prepare_data.py` | Dataset merging, deduplication and splitting |
| `src/pipeline.py` | CNN training, stacking, checkpoint loading and evaluation |
| `src/explain.py` | Grad-CAM++ and exploratory image analysis |
| `src/research.py` | ROC, source metrics, coefficients, entropy and latency |
| `app/main.py` | Local FastAPI backend |
| `app/index.html` | Interactive research dashboard |
| `notebooks/` | Training and evaluation notebook |
| `results/` | Recorded aggregate experimental results |
| `models/README.md` | Required local model artifacts |
| `docs/source_coverage.md` | Mapping between the original experiments and implementation |
| `requirements.txt` | Python dependencies |

## Datasets and preprocessing

The original experiments used the Kaggle Brain Tumor MRI Dataset (`masoudnickparvar/brain-tumor-mri-dataset`), BRISC 2025 (`briscdataset/brisc2025`) and a Mendeley Epic/CSCR Hospital dataset. Confirm the exact Mendeley record and version before attempting to reproduce the original experiments. Obtain authorized copies under their respective terms.

The training pipeline resizes images to 224 × 224, uses training-only horizontal flips and rotations, and normalizes images with the original mean and standard deviation. The dataset is split using seed 42, approximately 80:10:10. Both CNNs use weighted cross-entropy and Adam optimization; the stacking learner is fitted on validation probabilities.

## Getting started

Python 3.10–3.12 is recommended. Install PyTorch and torchvision builds appropriate for your CPU or GPU. From the repository root:

```bash
python -m venv .venv
# Activate the environment using your operating system's shell.
python -m pip install -r requirements.txt
python -m src.prepare_data --kaggle data/raw/kaggle/Training data/raw/kaggle/Testing --brisc data/raw/brisc/brisc2025/classification_task/train data/raw/brisc/brisc2025/classification_task/test --mendeley data/raw/mendeley/Train data/raw/mendeley/Test --output data/final_split
python -m src.pipeline --data data/final_split --models models --epochs 15
```

Adjust the input directories to match your downloaded datasets. Alternatively, supply an existing authorized split containing `train`, `val` and `test` directories, each with the four class folders: `glioma`, `meningioma`, `notumor` and `pituitary`. The merged dataset must contain all four classes; individual sources may contain fewer.

The training command uses pretrained ImageNet weights, which may require a download. Use `--reuse-models` only with trusted checkpoints matching the class order and preprocessing metadata. This option refits the stacking learner on validation features. See `models/README.md` for the artifact format.

For notebook-based experiments, launch Jupyter from the repository root and open `notebooks/Brain_Tumor_Classification.ipynb`. Set `MRI_DATA_DIR` if needed.

## Local dashboard

After training or installing compatible trusted model artifacts:

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765` in a browser. Upload an authorized, de-identified JPEG or PNG image (up to 8 MiB).

The dashboard displays predictions from both CNNs and the ensemble, class scores, prediction entropy, confidence gap, eight layer-wise attention maps, CLAHE and edge visualizations, GLCM texture statistics, attention coverage and exploratory occlusion results. Reports can be saved using the browser's print-to-PDF feature.

The dashboard can open without model artifacts, but inference is disabled until all three required artifacts are available.

## Recorded experimental results

| Model | Best validation accuracy | Test accuracy |
|---|---:|---:|
| EfficientNet-B0 | 99.57% | 98.80% |
| ResNet-50 | 99.22% | 98.66% |
| Stacking ensemble | — | 99.15% |

The original notebook recorded 1,413 test images and a mean sequential ensemble CPU inference latency of 299.95 ms. The `results/` directory contains historical aggregate values, including source-level performance, split counts, entropy, latency and meta-learner coefficients. These are saved experiment results, not newly reproduced measurements. The revised merge procedure may produce a different split, and some earlier notebook counts were inconsistent.

## Research limitations and responsible use

- This is a research demonstration, not a medical device or clinical diagnostic service. Model scores are not calibrated clinical probabilities, and attention maps are not validated tumor segmentations.
- Byte-identical deduplication does not ensure patient-level or near-duplicate separation. Independent clinical validation and an independent stacking split or out-of-fold training would strengthen the evaluation.
- The repository provides source code, not MRI datasets or trained model weights. Actual MRI inference requires authorized training data or compatible trusted artifacts.
- Run the dashboard locally. It is not a production service and has no application authentication or request-rate limiting. The operating system and server may use temporary upload files.
- Keep datasets, credentials, checkpoints and notebook outputs containing private information out of version control.

The original research notebook was refactored with AI assistance. Respect coauthor attribution, dataset terms and applicable publication permissions. No open-source license or third-party reuse permission is granted by this repository.
