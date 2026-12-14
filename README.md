# Unsupervised Industrial Defect Detection with Convolutional Autoencoders

**Reconstruction-based anomaly detection and localization on MVTec AD (`bottle`), with a controlled study of latent-map size, input resolution, and denoising noise.**

A fully convolutional autoencoder (CAE) is trained **only on fault-free images**. At test time, a global mean squared reconstruction error gives the image-level anomaly score, and a blend of SSIM dissimilarity and absolute pixel residual produces a defect heatmap. The alarm threshold is calibrated on held-out *normal* validation images, so test labels are used only for final evaluation.

---

## Contents

1. [Project links](#project-links)
2. [System overview](#system-overview)
3. [Method](#method)
4. [Experimental design](#experimental-design)
5. [Summary of results](#summary-of-results)
6. [Repository layout](#repository-layout)
7. [Setup](#setup)
8. [Running the experiments](#running-the-experiments)
9. [Notebooks](#notebooks)
10. [Reproducibility and scope](#reproducibility-and-scope)
11. [Testing](#testing)
12. [Project packaging](#project-packaging)

---

## Project links

All project deliverables are shared in one Google Drive folder, organized into three subdirectories.

| Deliverable | Link |
| --- | --- |
| Presentation slides | [Drive: `presentation/`](https://drive.google.com/drive/folders/1ggnqa8uDXD1tX_pzzOSXws9pUj78bWug) |
| Final report | [Drive: `report/`](https://drive.google.com/drive/folders/1S-JphW9bMPQ6wpsUWaQuh2GkZu07vmQb) |
| Dataset (MVTec AD, bottle category) | [Drive: `dataset/`](https://drive.google.com/drive/folders/1wYjc9OiTQ8Nct_biNE6F45ABpX7jhRmK) |
| Run-through notebook | [notebooks/final-project.ipynb](notebooks/final-project.ipynb) |

The dataset is not bundled in this repository. The official MVTec AD download page is <https://www.mvtec.com/company/research/datasets/mvtec-ad>, and MVTec AD's own terms apply to the data.

---

## System overview

One reconstruction feeds two independent scoring paths: a scalar score for the image-level decision and a spatial map for localization.

```mermaid
flowchart LR
    A[Normal training images<br/>fault-free only] --> B[Split<br/>seed 42]
    B --> C[Optimization set<br/>fits weights]
    B --> D[Normal validation set<br/>checkpoint + threshold]
    C --> E[Convolutional autoencoder<br/>4x down / 4x up, sigmoid output]
    E --> F[Best checkpoint<br/>lowest validation MSE]
    D --> F
    F --> G[Threshold tau<br/>99.5th percentile of validation MSE]
    H[Held-out test images<br/>normal + defective] --> E
    E --> I[Reconstruction x_hat]
    I --> J[Global MSE<br/>image score S]
    I --> K[SSIM + residual blend<br/>pixel heatmap M]
    J --> L{S >= tau ?}
    G --> L
    L --> M[Image-level decision]
    K --> N[Localization vs. ground-truth masks]
```

---

## Method

### Convolutional autoencoder

The encoder downsamples the input four times to a latent feature map `z`; the decoder upsamples four times back to the input size and ends in a sigmoid. The base channel width is 32. The network is fully convolutional, so the latent map keeps its spatial layout instead of collapsing to a vector.

| Input size | Latent map |
| --- | --- |
| 128 × 128 | 8 × 8 |
| 256 × 256 | 16 × 16 |

The input size must be divisible by 16.

**Pooled bottleneck variant.** To shrink the latent map at 256 × 256 without changing the input size, the 16 × 16 features are average-pooled to 8 × 8 and nearest-neighbor upsampled back before decoding:

$$z' = \mathrm{Up}_{\mathrm{NN}}\big(\mathrm{AvgPool}_{2\times 2}(z)\big)$$

The same operation is used in training, calibration, and evaluation.

### Image-level score and threshold

$$S(x) = \frac{1}{N}\sum_{i=1}^{N}\left(x_i-\hat{x}_i\right)^2,\qquad N = 3HW$$

An image is flagged defective when $S(x)\ge\tau$. The threshold is calibrated on normal validation scores only:

$$\tau = Q_{0.995}\big(\{S(x_v) : x_v \in \text{validation}\}\big)$$

### Pixel-level anomaly map

$$M_p = \alpha\,\big(1-\mathrm{SSIM}_p\big) + (1-\alpha)\,E_p,\qquad \alpha = 0.5,\quad E_p = \tfrac{1}{3}\sum_{c}\left|x_{p,c}-\hat{x}_{p,c}\right|$$

`SSIM_p` is the structural similarity between local windows centered at pixel `p` in the input and the reconstruction.

### Training protocol

| Setting | Value |
| --- | --- |
| Optimizer | Adam, learning rate 1e-3 |
| Batch size / epochs | 32 / 100 |
| Seed | 42 (split and training) |
| Checkpoint rule | Lowest normal-validation MSE |
| Denoising (when enabled) | Gaussian noise σ = 0.02 added to training inputs only; target is the clean image |
| Validation / test | Processed without added noise |

### Preprocessing

Images are opened as RGB, resized bilinearly to the working resolution, and scaled to [0, 1] (no mean/std standardization, because the decoder ends in a sigmoid). Masks are resized with nearest-neighbor interpolation and binarized (pixel > 0).

### Evaluation metrics

- **Image level:** ROC-AUC and average precision (threshold-free); accuracy, precision, recall, F1, and confusion counts at the calibrated threshold.
- **Pixel level:** all test masks are flattened; pixel ROC-AUC and pixel average precision.
- **Uncertainty:** approximate 95% intervals for AUC (Hanley–McNeil) and exact Clopper–Pearson intervals for detection and false-alarm proportions.
- All metrics are computed with scikit-learn.

---

## Experimental design

Four configurations are compared under a fixed seed, optimizer, epoch budget, scoring rule, and threshold-calibration rule. Each run recalibrates its own threshold from its own validation scores, so thresholds are not comparable across runs.

| Run | Input | Latent map | Noise σ | Threshold τ (MSE) | Report directory |
| --- | --- | --- | --- | --- | --- |
| 1 Baseline | 128² | 8 × 8 | 0 | 0.00057619 | `reports/bottle/` |
| 2 256², noise | 256² | 16 × 16 | 0.02 | 0.00062597 | `reports/bottle_256/` |
| 3 256², clean | 256² | 16 × 16 | 0 | 0.00061963 | `reports/bottle_256_no_noise/` |
| 4 256², pooled | 256² | 8 × 8 (pooled) | 0 | 0.00093850 | `reports/bottle_256_no_noise_latent8/` |

**Controlled comparisons**

- **Denoising control:** run 2 vs. run 3 (differ only in training noise).
- **Bottleneck control:** run 3 vs. run 4 (differ only in the pooled 8 × 8 latent map).
- **Resolution at matched latent size:** run 1 vs. run 4.

**Data split (bottle category)**

| Subset | Images | Content | Role |
| --- | --- | --- | --- |
| Optimization train | 178 | Fault-free | Fit weights |
| Normal validation | 31 | Fault-free | Checkpoint selection and threshold |
| Held-out test | 83 | 20 normal, 63 defective | Final evaluation only |

The 63 defective test images comprise three families: 20 large breaks, 22 small breaks, and 21 contamination cases.

---

## Summary of results

Single seed, 83 test images (20 normal, 63 defective). See [`reports/README.md`](reports/README.md) for the full comparison and the final report for confidence intervals.

| Run | Image ROC-AUC | Image AP | Detected (of 63) | False alarms (of 20) | Pixel ROC-AUC | Pixel AP |
| --- | --- | --- | --- | --- | --- | --- |
| 1 Baseline (128², 8×8) | 0.9198 | 0.9753 | 50 | 2 | 0.9193 | 0.4508 |
| 2 256², noise (16×16) | 0.7198 | 0.9065 | 30 | 2 | 0.7957 | 0.1360 |
| 3 256², clean (16×16) | 0.7183 | 0.9053 | 30 | 2 | 0.8000 | 0.1395 |
| 4 256², pooled (8×8) | 0.9143 | 0.9743 | 53 | 4 | 0.8446 | 0.2482 |

**Main observations**

- **Latent-map size dominates.** Pooling the 256 × 256 latent map from 16 × 16 to 8 × 8 raises image ROC-AUC by 0.196 and detections from 30 to 53 of 63, at a cost of two additional false alarms.
- **Lower reconstruction error did not mean better detection.** The 16 × 16 models reconstruct normal images better but detect fewer defects.
- **Training noise had no measurable effect** at σ = 0.02 (ΔAUC = 0.0015, identical confusion counts).
- **Image-level and pixel-level rankings differ.** The 128 × 128 baseline and the pooled 256 × 256 model are statistically indistinguishable on image AUC (0.0055 apart, overlapping intervals), but the baseline localizes substantially better (pixel AP 0.451 vs. 0.248).

---

## Repository layout

```text
pyproject.toml                         Package metadata and dependencies
README.md                              Setup, run, and submission instructions
configs/default.yaml                   Reference experiment settings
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

**Module responsibilities**

| Module | Responsibility |
| --- | --- |
| `data` | Dataset loading, preprocessing, seeded normal-only train/validation split |
| `model` | Encoder/decoder definition (the pooled variant overrides only the forward pass) |
| `scoring` | Image-level MSE score and SSIM + residual anomaly map |
| `train` | Training loop, best-checkpoint selection, threshold calibration, checkpoint writing |
| `evaluate` | Test-set inference, metrics, predictions, ROC curve, diagnostic panels |
| `metrics` | Image- and pixel-level ROC-AUC and precision–recall |
| `visualization` | Input / reconstruction / heatmap panels and ROC figure |

---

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

---

## Running the experiments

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

Training adds Gaussian noise (standard deviation 0.02) to normal inputs and uses the clean images as reconstruction targets. Validation and test images are processed without added noise. Use `--noise-std 0` for a clean-input baseline at the same resolution. Training saves the best validation-MSE model and its threshold to the checkpoint.

**Evaluation outputs** (written under the report directory):

| Artifact | Contents |
| --- | --- |
| `metrics.json` | Image-level threshold, confusion counts, ROC-AUC, AP, and pixel-level ROC-AUC and AP |
| `predictions.csv` | Per-image scores and decisions |
| ROC curve | Image-level ROC plot |
| Diagnostic panels | Input / reconstruction / residual-heatmap panels |

Image-level ROC-AUC uses the image MSE score; pixel-level ROC-AUC and average precision use the localization maps. The threshold is selected using normal validation data only, not test labels.

---

## Notebooks

For a single start-to-finish walkthrough (setup, data, training, evaluation, tests), open [`notebooks/final-project.ipynb`](notebooks/final-project.ipynb). The numbered notebooks below split the same steps into separate stages.

After installing the package from the project root, start Jupyter from the `notebooks` folder so the notebooks' relative data/checkpoint paths resolve correctly:

```powershell
Set-Location notebooks
jupyter lab
```

Run `00_setup_and_data.ipynb`, then `01_train_autoencoder.ipynb`, and finally `02_evaluate_and_report.ipynb`. They use the same package code as the CLI so the implementation stays in one place. Run the notebooks to generate dataset tables, reconstructions, test metrics, and per-defect results for the 256 × 256 experiment. The committed `reports/bottle/` artifacts are from the earlier 128 × 128 run. Re-run cells to refresh outputs after changing the data or experiment. The training notebook reuses an existing checkpoint by default; set `RUN_TRAINING = True` to train again. Notebooks expect dependencies installed and the dataset extracted as described above.

### Kaggle results

See the [Bottle experiment comparison](reports/README.md) for the baseline and three 256 × 256 runs, including the executed Kaggle notebook and recovered figures.

---

## Reproducibility and scope

To measure whether denoising helps, train another 256 × 256 checkpoint with `--noise-std 0` and distinct checkpoint and report paths. Use the same seed, split, and validation quantile for both runs. Compare image ROC-AUC, recall, false positives, and per-defect detections on the held-out test split. Keep the threshold calibration on normal validation images.

The split and initial seeds are fixed by default (`42`), and the checkpoint records experiment settings and epoch history. The proposal describes a single high-contrast category; this scaffold runs one category per checkpoint. For a fair project report, record the category, image size, training duration, device, threshold quantile, and dataset split counts alongside the generated metrics.

**Design guarantees**

- **Leakage-free protocol:** weights, checkpoint selection, and the alarm threshold use only normal images; the labeled test split is touched only for final evaluation.
- **Fixed operating-point rule:** the threshold quantile (99.5%) is fixed in advance for all runs and is not tuned against test labels.
- **Single code path:** the pooled-bottleneck variant is a subclass overriding only the forward pass, substituted into both training and evaluation so one architecture is used for training, calibration, and testing.
- **Self-describing checkpoints:** each checkpoint records its configuration (category, image size, seed, threshold quantile, noise level, SSIM weight, threshold) and epoch history, so reported numbers can be regenerated.

**Known limitations**

- One category, one data split, and one seed; seed-to-seed variance is not measured, so very small differences (for example 0.9198 vs. 0.9143 AUC) should not be interpreted.
- Only 20 normal test images, so false-alarm rates move in steps of 0.05 and have wide confidence intervals.
- The 128 × 128 baseline differs from run 3 in both input size and latent size, so it is not a single-factor control; only runs 3 and 4 isolate one factor.
- With 31 validation scores, the 99.5th-percentile threshold is effectively the largest normal score and can vary between validation draws.
- No per-defect-family breakdown is reported in the final report, and results do not claim transfer to other MVTec AD categories.

---

## Testing

From the project root, run the focused checks with:

```powershell
python -m pytest
```

The unit tests cover preprocessing, the model, and metrics.

---

## Project packaging

Include the source package, notebooks with executed outputs from your run, README, `pyproject.toml`, configuration, tests, and the generated `reports/bottle_256/` results. Do not include the `.venv/` environment or the raw `data/` folder. The trained checkpoint in `checkpoints/` is regenerable and is excluded by default; include it only if the instructor specifically requests model weights. Python cache and package build metadata are generated locally and should also be omitted.
