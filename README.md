# MRI Slice Inpainting

**ELE640 · Part 6 · Individual university project by Mahdi (`@mahdinass`)**

How accurately can a model reconstruct a missing square in a 2D T1-weighted MRI slice? This PyTorch project builds the masked dataset, compares several model designs, and refines an attention U-Net generator to reduce reconstruction error inside the missing region.

![Synthetic illustration showing a target slice, its two-channel model input, and a completed slice](docs/inpainting-workflow.png)

*Schematic built from a synthetic phantom. The completed panel illustrates where the model's predictions are inserted.*

## Approach

1. **Generate the task.** Reorient T1 NIfTI volumes, estimate foreground with Otsu thresholding and connected components, and sample 3D cube locations inside the foreground. The intersections produce square masks in axial, coronal, and sagittal slices.
2. **Split by subject.** Keep slices from each subject within one split. The recorded dataset contained **15,120 slices from 504 subjects**, split into 354 training, 75 validation, and 75 test subjects.
3. **Compare model designs.** Train a convolutional autoencoder and an attention-gated U-Net, then train a wider U-Net generator with a patch discriminator that sees local crops around missing regions.
4. **Refine for reconstruction accuracy.** Start from the GAN generator and optimize supervised losses on the mask, its boundary, image derivatives, and local structure. The refinement pipeline constructs the masked input after resizing so the zeroed region aligns with the binary mask.

## Results

The refinement notebook evaluates the same validation split and metric implementation before and after supervised refinement. The recorded run reduced validation MAE inside the mask by **9.2%**.

| Metric | Validation before | Validation after | Held-out test after |
| --- | ---: | ---: | ---: |
| Masked MAE ↓ | 0.042769 | **0.038817** | 0.037002 |
| Masked PSNR ↑ | 24.759 dB | **25.618 dB** | 26.018 dB |
| Local SSIM ↑ | 0.966784 | **0.971210** | 0.971037 |

The test column reports the refined model only. Full-image scores from experiments that used raw predictions and those that composited predictions into the known pixels measure different outputs. See [evaluation details and baseline results](docs/evaluation.md).

## Explore the code

| Stage | Notebook |
| --- | --- |
| NIfTI preprocessing and artificial mask generation | [00 — Explore and mask](notebooks/00_explore_and_mask.ipynb) |
| Convolutional baseline | [01 — Train autoencoder](notebooks/01_train_autoencoder.ipynb) |
| Attention-gated reconstruction model | [02 — Train U-Net](notebooks/02_train_unet.ipynb) |
| Local adversarial training | [03 — Train GAN](notebooks/03_train_gan.ipynb) |
| Supervised generator refinement and evaluation | [04 — Refine generator](notebooks/04_refine_generator_for_correctness.ipynb) |

Shared Python modules cover [data loading](scripts/data.py), [model architectures](scripts/models), [losses](scripts/losses.py), and [metrics](scripts/metrics.py).

## Run with authorized data

Create a Python 3.10 virtual environment, activate it, and run the following from the repository root. Install a compatible `torch` and `torchvision` build for your CUDA environment first if you plan to train on a GPU.

```bash
python -m pip install -r requirements.txt
python scripts/test_env.py
python -m jupyterlab
```

- Set `MRI_DATA_ROOT` to your authorized ADNI-style BIDS directory, or use `data/raw/`. Notebook 00 expects T1 NIfTI files and a `participants.tsv` containing `participant_id` and `diagnosis_sc`.
- Run notebook 00 to create slice samples under `data/dataset_v3/`, or set `MRI_SAMPLES_DIR` to a directory of compatible `.npz` samples. Generated samples contain `input`, `target`, `mask`, `plane`, `cube_size`, and `subject_id`. Use a fresh output directory when generating a new dataset.
- Notebooks 01–03 train the three experiments independently from those samples and write weights to `models/` by default. Use `MRI_MODEL_DIR` to change the output directory. Use a fresh directory for a new run to preserve existing checkpoints. Notebook 03 initializes VGG16 features and may download its pretrained weights.
- Run notebook 03 before 04. The refinement stage initializes from `best_gan_generator2.pt` and writes `best_generator_correctness_refined.pt`.

The portfolio copy includes source and aggregate historical results. MRI files, participant-level records, notebook outputs, and trained weights are excluded. The dependency list describes the required packages. Exact original package versions and sampled mask locations are unavailable.

## Project scope and credit

Mahdi (`@mahdinass`) carried out the full project, from MRI preprocessing and mask generation to model training, refinement, and evaluation. The task uses simulated square occlusions on 2D slices and has no clinical validation. Please request permission before redistributing the project code or materials.
