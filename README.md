# PixelRevive: Diffusion-Based Image Restoration on DIV2K

> **Temporary README.** This page will be expanded after the project review. The full write-up is in [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md).

PixelRevive restores photos damaged by **blur, noise and JPEG compression at the same time**. The final model, **F1**, is a hybrid residual-diffusion network: a fast regression model makes a first estimate, and a small diffusion model adds the missing detail in only 4 sampling steps.

On the 100 full-resolution DIV2K test images, F1 meets every project target:

| KPI | Target | F1 result | Status |
| --- | --- | --- | --- |
| PSNR (RGB) | ≥ 28 dB | **30.05 dB** | ✅ Pass |
| SSIM (RGB) | ≥ 0.85 | **0.8514** | ✅ Pass |
| LPIPS (AlexNet) | ≤ 0.20 | **0.1445** | ✅ Pass |
| Efficiency vs diffusion baseline B0 | ≥ 10% faster or ≥ 1 dB better | **77.0% faster, +10.89 dB** | ✅ Pass |

![Damaged input, R0, F1 and the original on three test photos](docs/figures/best_results.png)

*Damaged input, regression baseline R0, final model F1 and the original, on three test photos (zoomed 2×).*

## Contents

- [The task](#the-task)
- [Models](#models)
- [Results](#results)
- [Repository layout](#repository-layout)
- [How to run](#how-to-run)
- [Interactive demo](#interactive-demo)
- [Limitations](#limitations)
- [Documentation](#documentation)
- [Acknowledgements](#acknowledgements)

## The task

Each clean image x is damaged as y = JPEG(blur(x) + noise), and the model must recover x from y alone. The damage strength is random during training and is not given to the model (blind restoration).

| Setting | Blur σ | Noise σ (0–255) | JPEG quality |
| --- | --- | --- | --- |
| Training (random per sample) | 0.2–1.6 | 1–25 | 55–95 |
| **`medium` (used for all KPIs)** | 1.0 | 12 | 75 |
| `harsh` (stress test) | 1.0 | 15 | 75 |

**Dataset:** [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) (Agustsson & Timofte, 2017), 900 high-resolution images. Split: 750 train, 50 validation, 100 test (the official validation images 0801–0900). The notebook downloads it automatically; it is not stored in this repository.

## Models

| Model | What it is | Parameters | Sampling |
| --- | --- | --- | --- |
| **R0** | Regression U-Net with an ImageNet-pretrained ResNet-18 encoder | 14.75 M | 1 pass |
| **B0** | Diffusion baseline in the style of SR3: generates the image from pure noise, guided by the damaged photo | 6.47 M | 25 DDIM steps |
| **F1** (final) | R0's estimate + a CNN/Swin-Transformer diffusion model that predicts only the missing detail (residual), with v-prediction; fine-tuned end to end through its own 4-step sampler | 24.83 M | 4 DDIM steps |

How F1 restores an image:

1. R0 (fine-tuned as F1's first stage) produces a clean but slightly smooth estimate x̂.
2. The diffusion denoiser, conditioned on the damaged image, x̂ and R0's encoder features, generates the residual detail in 4 deterministic DDIM steps.
3. Output = x̂ + residual.

Training budgets (time-boxed): R0 5 min, B0 7 min, F1 base 10 min + F1 end-to-end fine-tune 12 min, on one RTX 5060 Ti.

## Results

100 full-resolution test images at `medium`. Latency is the mean over 10 test images on the GPU after warm-up.

| Model | PSNR (dB) | SSIM | LPIPS | Latency (s / image) |
| --- | --- | --- | --- | --- |
| Damaged input | 27.11 | 0.650 | 0.433 | – |
| R0 | **30.27** | **0.8536** | 0.2035 | **0.22** |
| B0 | 19.16 | 0.6666 | 0.4131 | 11.19 |
| F1 base (before fine-tune) | 30.08 | 0.8480 | 0.2084 | – |
| **F1 (final)** | 30.05 | 0.8514 | **0.1445** | 2.58 |

![KPI dashboard](docs/figures/diag_kpi_dashboard.png)

**Key findings**

- F1 trades 0.22 dB of PSNR for a **29% lower LPIPS than R0**, and has the better LPIPS on **96 of 100** test photos (perception–distortion trade-off).
- The **end-to-end, sampler-aware fine-tune** is what passes the KPIs: LPIPS 0.208 → 0.145, SSIM 0.848 → 0.851.
- **4 sampling steps are enough.** 8, 15 or 25 steps give no improvement and cost up to 5.7× more time.
- **Residual diffusion with pretrained conditioning is essential.** Without it, the same network reaches only 20.19 dB at an equal training budget.
- On **blur-only** damage F1 beats R0 on all three metrics (32.46 dB / 0.929 / 0.078).

Full ablation studies (steps, damage type, noise level, components, temperature) are in the [technical report](docs/TECHNICAL_REPORT.md#44-ablation-studies). Raw numbers are in [`docs/results/`](docs/results/).

## Repository layout

```
.
├── i10_diffusion_image_restoration.ipynb   # the whole project: data, EDA, models, training, evaluation, ablations, demo
├── requirements.txt
├── README.md
└── docs/
    ├── TECHNICAL_REPORT.md                 # full report: one section per course deliverable
    ├── figures/                            # figures produced by the notebook
    └── results/                            # result CSVs and the run configuration
```

Not in the repository (created by the notebook, too large for GitHub): the DIV2K data, caches and checkpoints (`I10_DIV2K/`) and the demo pack with model weights (`demo_pack/`).

## How to run

The whole project is one Jupyter notebook.

**Requirements:** Python 3.10, an NVIDIA GPU with CUDA for training (developed on an RTX 5060 Ti 16 GB; budgets were planned for a Colab T4), about 10 GB of free disk space.

```bash
# 1. Install PyTorch for your CUDA version, e.g. CUDA 12.8:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# 2. Install the rest:
pip install -r requirements.txt
# 3. Open the notebook and run all cells:
jupyter notebook i10_diffusion_image_restoration.ipynb
```

- In cell **0.4**, `FAST_MODE = True` runs a smoke test in under 5 minutes (scores not meaningful); `FAST_MODE = False` runs the full pipeline (about 40 minutes of training).
- Everything is cached: re-running reloads finished work, and interrupted training resumes from its last checkpoint.
- The notebook also runs on Google Colab with a T4 GPU and stores its files on Google Drive.

| Notebook section | Content |
| --- | --- |
| 0 | Setup, configuration, experiment tracking |
| 1 | Problem statement, literature review, dataset survey |
| 2 | Data acquisition, cleaning, damage synthesis, EDA |
| 3 | Shared building blocks: metrics, tiled inference, networks, diffusion, training loop |
| 4 | Baselines R0 and B0 |
| 5 | Final model F1, KPI check, ablation studies |
| 6 | Diagnostics and plots |
| 7 | Demo pack and interactive Gradio demo |

## Interactive demo

Cell **7.1** packs the trained models, results and a gallery into a `demo_pack/` folder. Cell **7.2** launches a Gradio web app from that folder and can run on its own, also on a machine without a GPU.

The demo can:

- restore an uploaded photo or a test image with R0, B0 or F1, with a before/after slider and live scores;
- add synthetic damage first, so you can compare against the original;
- browse a gallery of 50 test images restored by every model, with their scores;
- adjust F1's sampling steps, temperature τ and detail strength γ (1 = evaluated setting).

On a CPU-only machine, uploads are limited to 768 px by default, and B0 is slow (25 steps).

## Limitations

- **Synthetic damage only.** The models restore the blur + noise + JPEG family they were trained on. Real photos that were resized and recompressed several times (for example, messaging-app images) are barely improved.
- F1's SSIM passes its target by only 0.0014, and its PSNR is 0.22 dB below R0's.
- At very heavy noise (σ = 50, twice the training maximum) F1 gives no gain over R0.
- B0 was trained for only 7 minutes and its validation score was still rising, so it is under-trained.
- One run per model with one seed; ablations use a 20-crop subset.

Planned follow-ups: training on realistic damage (Real-ESRGAN-style), a ResShift-style end-to-end diffusion model, longer training with several seeds.

## Documentation

- [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md): problem statement, literature review, dataset survey, data and EDA, baselines, final model, KPI check, ablation studies, analysis and limitations.
- [`docs/results/`](docs/results/): every result table produced by the notebook (per-image scores, KPI check, ablations, latency benchmark).
- [`docs/figures/`](docs/figures/): EDA plots, KPI dashboard, qualitative comparisons, error maps, training curves, failure cases.

## Acknowledgements

- DIV2K dataset: E. Agustsson and R. Timofte, *NTIRE 2017 Challenge on Single Image Super-Resolution: Dataset and Study*, CVPR Workshops 2017. Used for academic research only.
- Method background: DDPM (Ho et al., 2020), DDIM (Song et al., 2021), SR3 (Saharia et al., 2022), Deblurring via Stochastic Refinement (Whang et al., 2022), v-prediction (Salimans & Ho, 2022), sampler-aware training (Watson et al., 2022), ResShift (Yue et al., 2023), SwinIR (Liang et al., 2021), LPIPS (Zhang et al., 2018).
- Libraries: PyTorch, timm, lpips, albumentations, OpenCV, Gradio.
