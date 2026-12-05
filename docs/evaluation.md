# Evaluation

These figures come from the original ELE640 Part 6 notebook runs and are transcribed here after clearing the stored notebook outputs for the portfolio release.

## Dataset and splits

| Split | Subjects | Slices |
| --- | ---: | ---: |
| Train | 354 | 10,620 |
| Validation | 75 | 2,250 |
| Test | 75 | 2,250 |
| Total | 504 | 15,120 |

The dataset generation records show 516 selected source paths and 504 unique subjects in the downstream slice files. The available records do not establish a complete reconciliation of those counts. The split uses subject grouping and seed `42`. The mask generation function samples cube locations with a separate unseeded random number generator. [Preprocessing notebook](../notebooks/00_explore_and_mask.ipynb) · [Split implementation](../scripts/data.py)

## Supervised generator refinement

The initial model is the wide attention U-Net from the GAN experiment. The same validation protocol evaluates the initial and refined models. The best exponential-moving-average checkpoint was selected on validation at epoch 5, then evaluated on the held-out test split. [Refinement and evaluation code](../notebooks/04_refine_generator_for_correctness.ipynb)

| Metric | Validation before | Validation after | Test after |
| --- | ---: | ---: | ---: |
| Masked MAE ↓ | 0.042769 | 0.038817 | 0.037002 |
| Masked PSNR (dB) ↑ | 24.759091 | 25.618015 | 26.017747 |
| Local SSIM ↑ | 0.966784 | 0.971210 | 0.971037 |
| Composited full-image MAE ↓ | 0.000470 | 0.000428 | 0.000413 |
| Composited full-image PSNR (dB) ↑ | 44.738868 | 45.597791 | 45.913604 |
| Checkpoint selection score ↓ | 0.059689 | 0.053777 | 0.051609 |

Masked MAE and PSNR measure errors inside the artificial hole. The reported local SSIM is `1 − mean((1 − SSIM map) / 2)` on composited 64 × 64 crops centered around the hole. Compositing inserts predictions only inside the mask and preserves the input pixels elsewhere. The selection score adds masked, boundary, gradient and local SSIM loss terms using the weights in `evaluate_model`.

## Earlier experiments

Each row gives the reported held-out scores under that experiment's evaluation procedure. MAE is based on intensities normalized to `[0, 1]`.

| Experiment | Image evaluated | Full-image MAE | Masked MAE | Full-image PSNR (dB) | Full-image SSIM |
| --- | --- | ---: | ---: | ---: | ---: |
| [Convolutional autoencoder](../notebooks/01_train_autoencoder.ipynb) | Raw prediction | 0.023841 | 0.045420 | 27.282363 | 0.846660 |
| [Attention U-Net](../notebooks/02_train_unet.ipynb) | Raw prediction | 0.005551 | 0.037762 | 40.087629 | 0.991455 |
| [Adversarial U-Net](../notebooks/03_train_gan.ipynb) | Composited prediction | 0.000457 | 0.039682 | 46.553618 | 0.994912 |

Full-image scores for composites include exact copies of the known input pixels. The autoencoder also used a different preprocessing path for the masked input. The refinement notebook reports batch-aggregated metrics and local SSIM, while the shared utilities report per-slice averages and full-image SSIM. Use the paired validation run to assess the refinement stage. [Shared metric implementations](../scripts/metrics.py)
