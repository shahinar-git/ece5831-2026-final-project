# Unsupervised Industrial Defect Detection

Convolutional autoencoder anomaly detection for one MVTec AD category. The model learns from fault-free training images only. At test time, a global mean squared reconstruction error gives an image-level anomaly score, and a blended SSIM dissimilarity plus absolute pixel residual produces a defect heatmap.

## Project links

All project deliverables are shared in one Google Drive folder, organized into three subdirectories.

| Deliverable | Link |
| --- | --- |
| Presentation slides | [Drive: `presentation/`](https://drive.google.com/drive/folders/1ggnqa8uDXD1tX_pzzOSXws9pUj78bWug?usp=sharing) |
| Final report | [Drive: `report/`](https://drive.google.com/drive/folders/1S-JphW9bMPQ6wpsUWaQuh2GkZu07vmQb?usp=sharing) |
| Dataset (MVTec AD, bottle category) | [Drive: `dataset/`](https://drive.google.com/drive/folders/1wYjc9OiTQ8Nct_biNE6F45ABpX7jhRmK?usp=sharing) |
| Run-through notebook | [notebooks/final-project.ipynb](notebooks/final-project.ipynb) |

The dataset is not bundled in this repository. The official MVTec AD download page is <https://www.mvtec.com/company/research/datasets/mvtec-ad>, and MVTec AD's own terms apply to the data.

## Project layout

```text
pyproject.toml                         Package metadata and dependencies
README.md                              Setup, run, and submission instructions
configs/default.yaml                  Reference experiment settings
notebooks/                             Guided setup, training, evaluation notebooks, plus the Kaggle experiments notebook
notebooks/final-project.ipynb          Start-to-finish walkthrough of how to run the project
src/industrial_anomaly/data.py         MVTec AD loading and normal-only split
src/industrial_anomaly/model.py        Convolutional encoder/decoder
src/industrial_anomaly/scoring.py      MSE image scores and SSIM residual maps
src/industrial_anomaly/metrics.py      Image and pixel ROC-AUC / precision-recall
src/industrial_anomaly/visualization.py Diagnostic panels and ROC figure
src/industrial_anomaly/train.py        Training and normal-score calibration CLI
src/industrial_anomaly/evaluate.py     Test evaluation and report generation CLI
tests/                                 Unit tests for preprocessing, model, and metrics
reports/bottle/                        Example metrics, predictions, plots, and panels (128 × 128 baseline)
reports/bottle_256/                    256 × 256 run with training noise
reports/bottle_256_no_noise/           256 × 256 clean-input run (16×16 latent map)
reports/bottle_256_no_noise_latent8/   256 × 256 clean-input run with pooled 8×8 latent map
reports/README.md                      Bottle experiment comparison across the four runs
```

## Setup

Use Python 3.10 or newer. Download the MVTec AD dataset from its official project page. If you have the `bottle` category as a `.tar.xz` archive, extract it from the project root with PowerShell:

```powershell
# Inspect the first paths to see whether the archive contains a top-level bottle/ folder.
tar -tf "C:\path\to\bottle.tar.xz" | Select-Object -First 10

# If the listing starts with bottle/, extract to the dataset root:
New-Item -ItemType Directory -Force data\mvtec_anomaly_detection
tar -xf "C:\path\to\bottle.tar.xz" -C data\mvtec_anomaly_detection
```

If the archive listing starts with `train/`, `test/`, and `ground_truth/` instead, extract into the category folder:

```powershell
New-Item -ItemType Directory -Force data\mvtec_anomaly_detection\bottle
tar -xf "C:\path\to\bottle.tar.xz" -C data\mvtec_anomaly_detection\bottle
```

In either case, confirm the final layout includes `data\mvtec_anomaly_detection\bottle\train\good`, `data\mvtec_anomaly_detection\bottle\test`, and `data\mvtec_anomaly_detection\bottle\ground_truth`. Replace `C:\path\to\bottle.tar.xz` with the archive's actual path. Repeat for other categories if you plan to evaluate them. MVTec AD's own terms apply to the dataset; the download is not bundled here.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Run the reference experiment

The default category is `bottle`; choose any category directory present in your MVTec AD copy. Images are resized to 256 × 256 by default, and the size is configurable (must be divisible by 16). The threshold is calibrated at the selected upper quantile of held-out fault-free training images.

```powershell
anomaly-train --data-root data/mvtec_anomaly_detection --category bottle --epochs 100 --output checkpoints/bottle_256.pt
anomaly-evaluate --data-root data/mvtec_anomaly_detection --checkpoint checkpoints/bottle_256.pt --report-dir reports/bottle_256
```

Without installing the package, run from the repository root with `python -m` and set `PYTHONPATH=src` in PowerShell:

```powershell
$env:PYTHONPATH = "src"
python -m industrial_anomaly.train --category bottle --epochs 100 --output checkpoints/bottle_256.pt
python -m industrial_anomaly.evaluate --checkpoint checkpoints/bottle_256.pt --report-dir reports/bottle_256
```

Training adds Gaussian noise (standard deviation 0.02) to normal inputs and uses the clean images as reconstruction targets. Validation and test images are processed without added noise. Use `--noise-std 0` for a clean-input baseline at the same resolution. Training saves the best validation-MSE model and its threshold to the checkpoint. Evaluation writes `metrics.json`, `predictions.csv`, an image-level ROC curve, and input/reconstruction/residual-heatmap panels under the report directory. Image-level ROC-AUC uses the image MSE score; pixel-level ROC-AUC and average precision use the localization maps. The threshold is selected using normal validation data only, not test labels.

## Notebooks

For a single start-to-finish walkthrough (setup, data, training, evaluation, tests), open [`notebooks/final-project.ipynb`](notebooks/final-project.ipynb). The numbered notebooks below split the same steps into separate stages.

After installing the package from the project root, start Jupyter from the `notebooks` folder so the notebooks' relative data/checkpoint paths resolve correctly:

```powershell
Set-Location notebooks
jupyter lab
```

Run `00_setup_and_data.ipynb`, then `01_train_autoencoder.ipynb`, and finally `02_evaluate_and_report.ipynb`. They use the same package code as the CLI so the implementation stays in one place. Run the notebooks to generate dataset tables, reconstructions, test metrics, and per-defect results for the 256 × 256 experiment. The committed `reports/bottle/` artifacts are from the earlier 128 × 128 run. Re-run cells to refresh outputs after changing the data or experiment. The training notebook reuses an existing checkpoint by default; set `RUN_TRAINING = True` to train again. Notebooks expect dependencies installed and the dataset extracted as described above.

## Kaggle results

See the [Bottle experiment comparison](reports/README.md) for the baseline and three 256 × 256 runs, including the executed Kaggle notebook and recovered figures.

## Reproducibility and scope

To measure whether denoising helps, train another 256 × 256 checkpoint with `--noise-std 0` and distinct checkpoint and report paths. Use the same seed, split, and validation quantile for both runs. Compare image ROC-AUC, recall, false positives, and per-defect detections on the held-out test split. Keep the threshold calibration on normal validation images.

The split and initial seeds are fixed by default (`42`), and the checkpoint records experiment settings and epoch history. The proposal describes a single high-contrast category; this scaffold runs one category per checkpoint. For a fair project report, record the category, image size, training duration, device, threshold quantile, and dataset split counts alongside the generated metrics.

## Tests

From the project root, run the focused checks with:

```powershell
python -m pytest
```

## Project packaging

Include the source package, notebooks with executed outputs from your run, README, `pyproject.toml`, configuration, tests, and the generated `reports/bottle_256/` results. Do not include the `.venv/` environment or the raw `data/` folder. The trained checkpoint in `checkpoints/` is regenerable and is excluded by default; include it only if the instructor specifically requests model weights. Python cache and package build metadata are generated locally and should also be omitted.
