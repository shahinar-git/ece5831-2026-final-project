# MVTec AD Bottle experiment results

The test split contains 63 defective and 20 normal bottles. Image decisions use global reconstruction MSE and a threshold calibrated on fault-free validation images. Pixel metrics measure localization using the SSIM and absolute residual heatmap.

| Run | Accuracy | Precision | Recall | F1 | Image ROC-AUC | Image AP | Pixel ROC-AUC | Pixel AP | Detected defects | False alarms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [128 × 128 baseline](bottle/metrics.json) | 81.93% | 96.15% | 79.37% | 0.8696 | 0.9198 | 0.9753 | 0.9193 | 0.4508 | 50/63 | 2/20 |
| [256 × 256, noise 0.02, latent 16 × 16](bottle_256/metrics.json) | 57.83% | 93.75% | 47.62% | 0.6316 | 0.7198 | 0.9065 | 0.7957 | 0.1360 | 30/63 | 2/20 |
| [256 × 256, noise off, latent 16 × 16](bottle_256_no_noise/metrics.json) | 57.83% | 93.75% | 47.62% | 0.6316 | 0.7183 | 0.9053 | 0.8000 | 0.1395 | 30/63 | 2/20 |
| [256 × 256, noise off, latent 8 × 8](bottle_256_no_noise_latent8/metrics.json) | 83.13% | 92.98% | 84.13% | 0.8833 | 0.9143 | 0.9743 | 0.8446 | 0.2482 | 53/63 | 4/20 |

The 128 × 128 baseline had the highest image ROC-AUC and pixel average precision. Among the 256 × 256 runs, the 8 × 8 bottleneck performed best on both metrics and detected 53 defects, three more than the baseline, with two additional false alarms. Turning off training noise at 256 × 256 with the 16 × 16 bottleneck left the detection and false-alarm counts unchanged.

The 8 × 8 experiment average-pools the encoder output by a factor of two and uses nearest-neighbor upsampling before decoding. Training and evaluation both apply this step. The standard model can load weights of the same shape, so the notebook’s 8 × 8 evaluation cell is needed to reproduce this run.

The three 256 × 256 metric files were recovered from saved Kaggle notebook output. The ROC curve and three example panels for the 8 × 8 run were also embedded in the notebook. Checkpoints, predictions CSVs, and the other report figures were unavailable in the export.

- [Executed Kaggle notebook](../notebooks/kaggle_bottle_experiments.ipynb)
- [8 × 8 image ROC curve](bottle_256_no_noise_latent8/image_roc.png)
- [8 × 8 defect panels](bottle_256_no_noise_latent8/figures/)
