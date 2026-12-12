# Original notebook coverage

Indices below are zero-based in the supplied 87-cell notebook. Repeated implementations are consolidated rather than run twice.

| Original cells | Function | Refactored location |
|---|---|---|
| 0–5 | Colab setup, dependencies, Kaggle API | README, requirements; no credentials or Drive mount |
| 6–20 | Kaggle, BRISC and Mendeley acquisition and merge | README, `src/prepare_data.py`; authorized local downloads instead of credential upload |
| 21–29 | MD5 duplicates, distribution, seeded 80/10/10 split | `src/prepare_data.py`, notebook |
| 30–42 | Data loaders, preprocessing, weights, EfficientNet setup | `src/pipeline.py`, notebook |
| 43–53 | EfficientNet and ResNet training, saving, evaluation | `src/pipeline.py` |
| 54–62 | Reload, validation stacking, test probabilities | `src/pipeline.py`, notebook; numeric JSON replaces unsafe pickle |
| 63–64 | Classification report, confusion matrix, ROC | `src/pipeline.py`, `src/research.py`, notebook |
| 65–66 | Entropy comparison, regenerated test predictions | `src/research.py`, notebook |
| 67–69 | Per-source metrics, weights, latency | `src/research.py`, notebook, historical CSVs |
| 70–75 | Grad-CAM++ setup, both-model layer analyses, dataset distribution and workflow | `src/explain.py`, notebook |
| 76–77 | TFS and layer comparison | `src/explain.py`, notebook, dashboard |
| 78 | Research dashboard, preprocessing and visualization | `src/explain.py`, dashboard, notebook |
| 79–86 | Backend, frontend, PDF export, tunneling and service checks | `app/main.py`, `app/index.html`, README; local server only, browser print-to-PDF |

Deliberate exclusions: private credentials, Drive paths, raw MRI outputs, public ngrok/Cloudflare tunnels, repeated installation/download cells, external UI resources, unvalidated clinical grade/location/size and treatment recommendations. The original grade heuristic is not suitable for medical interpretation; GLCM statistics and attention geometry remain as research-only features. The refactor retains the original research purpose rather than literal duplicated or unsafe cells. Full reproducibility depends on dataset versions, split and weights; the original dataset counts are inconsistent.

Additional retained numeric evidence: original split counts (cell 29) and the saved MRI/non-MRI entropy comparison (cell 65), in separate CSVs. The source coverage table consolidates the notebook by purpose; it is not a byte-for-byte reproduction.
