# Brain Tumor Detection and Classification

Research-oriented Python project for four-class brain MRI image classification (glioma, meningioma, no tumor and pituitary tumor). Refactored from the original experimental Colab notebook with AI-assisted cleanup. Retains the two CNN architectures, original preprocessing, validation-based logistic-regression stacking and Grad-CAM++ explanation method. The local demo is not a medical device or diagnostic service.

## Workflow

```mermaid
flowchart LR
 A[Authorized MRI datasets] --> B[Deduplicate and split]
 B --> C[EfficientNet-B0]
 B --> D[ResNet-50]
 C --> E[8 probability features]
 D --> E
 E --> F[Logistic regression]
 F --> G[Four-class prediction]
 D --> H[Grad-CAM++ attention]
```

## Repository layout

- `notebooks/Brain_Tumor_Classification.ipynb`: clean notebook walkthrough, training, evaluation and optional explainability.
- `src/prepare_data.py`: source-aware merging, byte-identical deduplication and seeded image-level splitting.
- `src/pipeline.py`: training, checkpoint loading, stacking, evaluation and per-source accuracy.
- `src/explain.py`: both CNNs’ Grad-CAM++ layer analysis, preprocessing and exploratory image measurements.
- `src/research.py`: source metrics, ROC/confusion plots, coefficients, entropy and latency.
- `app/`: local FastAPI and HTML demonstration; no public tunnels or remote services.
- `results/recorded_metrics.csv`: historical aggregate results transcribed from saved notebook outputs, not newly reproduced results.

## Dataset and setup

The original notebook names Kaggle Brain Tumor MRI Dataset (`masoudnickparvar/brain-tumor-mri-dataset`), BRISC 2025 (`briscdataset/brisc2025`) and a Mendeley Epic/CSCR Hospital dataset. The exact Mendeley record identifier/version should be confirmed before publication. Obtain each dataset yourself under its terms. Do not commit data, personal information, credentials or checkpoints. The original data and checkpoint files are not included. The merged dataset must contain all four classes; an individual source root may contain fewer. The recognized class folders are: `glioma`, `meningioma`, `notumor`, `pituitary` (common no-tumor spellings are normalized during preparation).

Python 3.10–3.12 recommended; install compatible PyTorch/torchvision builds for your CPU or GPU. Run from the repository root:

```bash
python -m venv .venv
# Activate the environment using your operating system's shell.
python -m pip install -r requirements.txt
python -m src.prepare_data --kaggle data/raw/kaggle/Training data/raw/kaggle/Testing --brisc data/raw/brisc/brisc2025/classification_task/train data/raw/brisc/brisc2025/classification_task/test --mendeley data/raw/mendeley/Train data/raw/mendeley/Test --output data/final_split
python -m src.pipeline --data data/final_split --models models --epochs 15
```

Adapt the example directories to the downloaded layout. Alternatively, supply an existing authorized split with `train`, `val`, and `test` folders and the four class folders inside each. Use `--reuse-models` only with trusted checkpoints matching the expected metadata and class order; it refits the stacking learner on validation probabilities. Training uses pretrained ImageNet weights (download required), 224 × 224 images, original normalization, weighted cross-entropy, Adam at 1e-4, 15 epochs and seed 42. The validation split serves both checkpoint selection and meta-learner fitting; an independent stacking split or out-of-fold training is preferable for a stronger research protocol.

To open the notebook, start Jupyter from the repository root and open `notebooks/Brain_Tumor_Classification.ipynb`. Set `MRI_DATA_DIR` or edit the notebook configuration.

## Local web demo

The dashboard can start without model artifacts, but inference requires all three artifacts. After training has created them:

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765`. Only use authorized de-identified JPEG/PNG samples. The demo does not persist images in application code, but the surrounding server and OS may use temporary files. Do not expose it publicly: it is not a production service and has no authentication or request-rate limits. The local API restricts hosts and cross-origin requests and bounds upload sizes; these controls do not make it safe for public deployment. The ResNet Grad-CAM++ overlay explains the ResNet-predicted class, not the entire ensemble.

## Historical experiment results

| Model | Best validation accuracy | Test accuracy |
|---|---:|---:|
| EfficientNet-B0 | 99.57% | 98.80% |
| ResNet-50 | 99.22% | 98.66% |
| Stacking ensemble | — | 99.15% |

The original saved notebook reported 1,413 test images and an ensemble sequential CPU inference mean of 299.95 ms. These figures refer to historical runs only; the cleaned pipeline has not retrained the models. Revised merge handling and deterministic file ordering can change the split and results. Earlier notebook dataset counts were inconsistent; no claim is made that the original split has been reproduced.

## Limitations and publication

Byte-identical deduplication is not patient-level or near-duplicate separation. Dataset overlap, patient identifiers, external clinical validation and confidence calibration need further investigation. Model scores are not calibrated clinical probabilities; Grad-CAM++ is not verified segmentation. Unvalidated grade, tumor-size, location and treatment recommendations from the experimental interface were excluded. Original raw notebook outputs, personal paths and tunneling configuration are not published. Review dataset licenses, research/conference restrictions and confirm coauthor permission and attribution before publishing. No third-party code or dataset license is granted by this repository. Do not commit newly executed notebook outputs, local images, private paths or model artifacts. Clear notebook outputs and review staged changes before every push. Individual contributions should be described accurately.

## Expanded research and frontend coverage

The complete refactor adds the original ROC plots, per-source accuracy/F1/AUC, coefficient export, latency benchmarking, entropy comparison, class-distribution plot, preprocessing workflow, both CNNs' layer-by-layer Grad-CAM++ (ResNet layers 1–4 and EfficientNet blocks 1/3/6/8), activation strength, focus, threshold area and original TFS formula. Grad-CAM++ is computed in `src/explain.py` using gradient weighting; it is a refactored implementation, not byte-identical to the old library output. The application uses each CNN's own predicted class. The dashboard includes original MRI, CLAHE, Canny edges, combined enhancement, heatmap, thresholded attention mask, attention box, overlays, model comparisons, entropy, confidence gap, GLCM texture statistics, image-half intensity ratio and optional print-to-PDF through the browser. An added experimental occlusion test zeroes normalized values in the selected attention region; it is not a clinical ablation measurement. All model outputs are exploratory. No medical grade, diagnosis, anatomical location, tumor size or treatment recommendation is produced.

See `docs/source_coverage.md` for a cell-index coverage map and deliberate exclusions. Historical aggregate outputs are in `results/` and are not new execution evidence. The saved split counts and two entropy values are preserved separately in `recorded_split_counts.csv` and `recorded_entropy.csv`. The entropy comparison is based on a single non-MRI sample and is not a validated OOD detector. The original notebook contains repeated cells and conflicting counts, as well as sensitive setup material; it is not embedded in this package. New output reports are generated under `results/run/`. Full training requires authorized datasets and the original checkpoints are not bundled; generate trusted checkpoints using the documented training command.
