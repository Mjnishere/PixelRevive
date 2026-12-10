# I10 Diffusion-Based Image Restoration on DIV2K: Technical Report

## Abstract

The final model F1 meets all four KPIs on the 100 full-resolution DIV2K test images. It reaches PSNR 30.05 dB, SSIM 0.8514 and LPIPS 0.1445, and takes 2.58 s per image, 77.0% less than the diffusion baseline B0.

The task is blind restoration of photos damaged by Gaussian blur, Gaussian noise and JPEG compression together. Three models are compared:

- **R0**, a regression U-Net with an ImageNet-pretrained ResNet-18 encoder.
- **B0**, a standard SR3-style conditional diffusion model.
- **F1**, a hybrid residual-diffusion model. It refines R0's estimate with a CNN + Swin denoiser in 4 DDIM steps and is fine-tuned end to end through its own sampler.

All numbers in this report come from the saved outputs of `i10_diffusion_image_restoration.ipynb` and the result files it writes (copies in [`results/`](results/)). Run of 2026-12-11, NVIDIA RTX 5060 Ti.

| KPI | Target | F1 result | Status |
| --- | --- | --- | --- |
| PSNR (RGB) | ≥ 28 dB | 30.05 dB | Pass |
| SSIM (RGB) | ≥ 0.85 | 0.8514 | Pass |
| LPIPS (AlexNet) | ≤ 0.20 | 0.1445 | Pass |
| Efficiency vs B0 | ≥ 10% faster or ≥ 1 dB better | 77.0% faster and +10.89 dB | Pass |

| Deliverable | Section of this report | Notebook section |
| --- | --- | --- |
| Problem statement, literature review, dataset survey | 1 | §1 |
| Data acquisition, cleaning and EDA | 2 | §2 |
| Baseline models with documented results | 3 | §3–§4 |
| Final model meeting the KPIs, with comparison and ablation | 4 | §5 |
| Technical report: methodology, results, analysis, limitations | 5 | §6 |

## 1. Problem statement, literature review and dataset survey

### 1.1 Problem statement

Real photos are blurred by optics, made grainy by sensors and compressed for storage. This project restores high-resolution natural images that carry all three kinds of damage at once:

```math
y = \mathrm{JPEG}_q\big(k_{\sigma_b} * x + n\big), \qquad n \sim \mathcal{N}(0, \sigma_n^2 I)
```

Here x is the clean image, k is an isotropic Gaussian blur kernel, n is Gaussian noise and q is the JPEG quality. The model sees only y. The damage parameters are not given to it, so the task is blind within the training range.

| Setting | Blur σ_b | Noise σ_n (0–255) | JPEG q |
| --- | --- | --- | --- |
| Training (random per sample; each part skipped with p = 0.1) | 0.2–1.6 | 1–25 | 55–95 |
| `moderate` (easier reference) | 0.8 | 10 | 80 |
| **`medium` (KPI evaluation)** | 1.0 | 12 | 75 |
| `harsh` (stress test) | 1.0 | 15 | 75 |

**Why `medium` for the KPIs.** On the 20-crop ablation subset, `moderate` inputs already score 27.68 dB before any restoration, close to the 28 dB target. `medium` inputs score 26.23 dB, SSIM 0.667 and LPIPS 0.404 on the same subset, below all three targets. A pass at `medium` therefore reflects real restoration.

**Goal.** Learn a restorer f(y) ≈ x that reaches PSNR ≥ 28 dB, SSIM ≥ 0.85 and LPIPS ≤ 0.20 on the 100 test images. It must also be at least 10% faster than, or at least 1 dB better than, a standard conditional diffusion baseline.

**Why diffusion.** A regression model trained with a pixel loss predicts the average of all plausible clean images. That average looks smooth and scores poorly on LPIPS. A diffusion model learns the full distribution p(x | y) and can restore realistic texture, but it needs many network passes per image. This project reduces that cost in two ways: it diffuses only the small correction on top of a fast first estimate, and it samples in only 4 DDIM steps.

**Measurement protocol.**

- **PSNR:** RGB, 8-bit range, whole image, no border cropping, averaged over images.
- **SSIM:** 11×11 Gaussian window, σ = 1.5, per RGB channel, averaged.
- **LPIPS:** AlexNet backbone (`lpips` v0.1), inputs in [−1, 1]; lower is better.
- **Latency:** seconds per full-resolution image on the GPU, after warm-up, with CUDA synchronisation and without disk I/O. Every model uses the same hardware and the same 256 px tiling with 32 px overlap.

### 1.2 Literature review

| Method | Venue | Core idea | Steps | Relevance to this project |
| --- | --- | --- | --- | --- |
| DnCNN (Zhang et al.) | TIP 2017 | Residual CNN predicts the noise | 1 | Regression baseline; over-smooths under heavy damage |
| SwinIR (Liang et al.) | ICCVW 2021 | Swin Transformer blocks for restoration | 1 | Windowed attention captures wider structure; Swin blocks are reused in F1 |
| Restormer (Zamir et al.) | CVPR 2022 | Efficient channel attention for high-resolution images | 1 | Strong regression restorer; too heavy for this budget |
| DDPM (Ho et al.) | NeurIPS 2020 | Learn to reverse a gradual noising process | ~1000 | Foundation of B0 and F1 |
| Improved DDPM (Nichol & Dhariwal) | ICML 2021 | Cosine noise schedule | 100s | Cosine schedule used here |
| DDIM (Song et al.) | ICLR 2021 | Deterministic sampler with the same training | 10–50 | Used to cut sampling steps in B0 and F1 |
| SR3 (Saharia et al.) | TPAMI 2022 | Condition a diffusion U-Net on the damaged image by concatenation | 100s | Design of baseline B0 |
| Deblurring via Stochastic Refinement (Whang et al.) | CVPR 2022 | Deterministic predictor + diffusion on its residual | few–100 | Direct inspiration for F1 |
| DDRM (Kawar et al.) | NeurIPS 2022 | Training-free restoration with a pretrained prior | ~20 | Needs a known linear degradation; JPEG and blind damage break it |
| IR-SDE (Luo et al.) | ICML 2023 | Mean-reverting SDE from damaged to clean image | ~100 | Too slow for this budget |
| ResShift (Yue et al.) | NeurIPS 2023 | Diffuse the residual between damaged and clean images | ~15 | Confirms residual diffusion works in few steps |
| DiffIR (Xia et al.) | ICCV 2023 | Small diffusion prior guides a Transformer restorer | ~4 | Diffusion prior + strong regression backbone is efficient |
| DiffBIR (Lin et al.) | ECCV 2024 | Restoration module, then refinement with a large pretrained diffusion model | ~50 | Best realism, but needs a very large model |

**Research gap.** The methods with the best perceptual quality need very large models or hundreds of sampling steps, which does not fit a single GPU and about an hour of training. This project combines three things to keep the perceptual benefit of diffusion at low cost:

1. A fast regression first estimate built on an ImageNet-pretrained encoder.
2. A compact CNN + Swin diffusion refiner that models only the residual.
3. Few-step DDIM sampling.

### 1.3 Dataset survey

| Dataset | Images | Resolution | Typical use | Suitability here |
| --- | --- | --- | --- | --- |
| **DIV2K** (Agustsson & Timofte, CVPRW 2017) | 1000 (800 train / 100 val / 100 test) | 2K | Super-resolution and restoration | **Chosen:** high resolution, diverse scenes, standard benchmark, 3.9 GB download |
| Flickr2K (Lim et al., 2017) | 2650 | 2K | Extra training data (DF2K) | Larger download; not needed for this budget |
| BSD68 / BSD500 (Martin et al., ICCV 2001) | 68 / 500 | 481 × 321 | Denoising benchmarks | Too low resolution for 2K restoration |
| Urban100 (Huang et al., CVPR 2015) | 100 | ~1024 px | Super-resolution benchmark | Narrow domain (buildings) |
| Set5 / Set14 | 5 / 14 | small | Quick super-resolution checks | Too small for reliable statistics |
| RealSR (Cai et al., ICCV 2019) | ~600 pairs | camera-captured pairs | Real-world super-resolution | Real damage, but not blur + noise + JPEG |

**How DIV2K is used.** The official DIV2K test images are not public. The 100 official validation images (0801–0900) serve as the held-out test set. The 800 training images are split into 750 for training and 50 for validation.

## 2. Data acquisition, cleaning and exploratory data analysis

All 900 DIV2K high-resolution images passed the audit, and the data pipeline delivers 1,003 training samples per second. The pipeline is automatic and cached, so a re-run reloads finished work instead of repeating it.

### 2.1 Acquisition

The two official archives, `DIV2K_train_HR` (800 images) and `DIV2K_valid_HR` (100 images), are downloaded once from the ETH Zürich server and unpacked to local disk. Every random choice uses seed 42.

### 2.2 Cleaning and split

Each image is opened, decoded, hashed and checked for size and colour mode.

| Check | Count |
| --- | --- |
| Images found | 900 |
| Unreadable or corrupt | 0 |
| Duplicates (MD5) | 0 |
| Smaller than 256 px | 0 |
| Not RGB (converted) | 0 |
| **Usable** | **900** |

The fixed split is 750 training, 50 validation and 100 test images (IDs 0801–0900).

### 2.3 Damage synthesis and caching

- **Damage order.** Blur, then noise, then JPEG. JPEG is applied in the correct BGR → YCbCr order, so its colour artefacts are realistic.
- **Training patch bank.** 12,000 patches of 192 px (16 per training image, 1.24 GB). Each yields 4,225 distinct 128 px crops × 8 flips and rotations, with fresh random damage every time it is drawn.
- **Test pairs.** 100 full-resolution images damaged once at `medium` with a fixed seed, so every model sees identical inputs.
- **Ablation set.** 20 crops of 512 × 512 px, damaged at each of 6 presets.
- **Loader.** 375 batches of 32 per epoch, 128 px crops, values in [0, 1], 1,003 samples per second. Validation uses 50 pairs of 256 px.

![Examples of the blur, noise and JPEG damage presets on DIV2K crops](figures/eda_degradations.png)

*Figure 1. Damage presets applied to DIV2K crops (notebook 2.7).*

### 2.4 Exploratory data analysis

**Resolution.** Almost every image is about 2,000 px wide (2.8 MP), so one image provides over a hundred non-overlapping 128 px patches.

| Split | Images | Mean size (px) | Mean MP | Portrait | 128 px patches |
| --- | --- | --- | --- | --- | --- |
| Train | 750 | 1969 × 1439 | 2.79 | 85 | 114,360 |
| Validation | 50 | 2013 × 1371 | 2.74 | 2 | 7,485 |
| Test | 100 | 1979 × 1451 | 2.84 | 10 | 15,585 |

**Pixels, colour and texture** (80 sampled images). Texture varies by two orders of magnitude between images, and flat regions such as sky and walls are common.

| Statistic | Mean | Std | Min | Median | Max |
| --- | --- | --- | --- | --- | --- |
| Mean red | 117.1 | 34.4 | 47.4 | 118.9 | 179.2 |
| Mean green | 113.0 | 33.4 | 33.1 | 112.3 | 192.1 |
| Mean blue | 102.9 | 41.0 | 9.7 | 106.9 | 199.9 |
| Luminance std | 56.9 | 12.5 | 24.8 | 55.6 | 83.8 |
| Colourfulness | 47.3 | 25.3 | 0.0 | 44.6 | 155.5 |
| Edge density | 0.121 | 0.079 | 0.005 | 0.115 | 0.329 |
| Laplacian variance | 2,034 | 2,476 | 61 | 1,145 | 11,974 |

**Quality of the damaged input** (20-crop ablation set). Single damage types are mild: JPEG alone leaves 33.97 dB. `medium` puts the input below all three quality targets. On the full 100-image test set the `medium` input scores 27.11 dB, SSIM 0.650 and LPIPS 0.433.

| Preset | PSNR (dB) | SSIM | LPIPS |
| --- | --- | --- | --- |
| JPEG only | 33.97 | 0.934 | 0.031 |
| Blur only | 28.84 | 0.868 | 0.240 |
| Moderate | 27.68 | 0.739 | 0.302 |
| Noise only | 26.77 | 0.632 | 0.191 |
| **Medium (KPI)** | **26.23** | **0.667** | **0.404** |
| Harsh | 25.15 | 0.584 | 0.488 |

![PSNR, SSIM and LPIPS of the damaged input for each preset](figures/eda_input_quality.png)

*Figure 2. Quality of the damaged input per preset against the KPI thresholds (red lines), and the distribution of pixel errors per preset (notebook 2.7).*

### 2.5 How the EDA shaped the design

- **High resolution** → patch training on 128 px crops (about 4× cheaper per step than 256 px), and overlapping tiled inference so full images fit in GPU memory.
- **Full 0–255 range, varied colour** → the models work directly in RGB with no dataset normalisation.
- **Texture varies widely, many flat areas** → the patch bank mixes texture-weighted and random patches, so the model learns detail without inventing texture on flat areas.
- **Natural power spectrum** → blur removes the weak high-frequency band that carries detail, while noise adds power at all frequencies. Separating them is the core difficulty, and the reason regression alone over-smooths.
- **Error shapes** → noise gives wide, symmetric errors; blur and JPEG give structured errors at edges and 8×8 block borders. This motivates a combined loss: a pixel term, plus a perceptual term and the diffusion prior for texture.

## 3. Baseline models

The regression baseline R0 reaches 30.27 dB and SSIM 0.854 but misses the LPIPS target (0.204). The diffusion baseline B0 fails all three quality targets at 19.16 dB and takes 11.19 s per image.

### 3.1 Shared setup

Both baselines, and F1 later, use the same data, crop size and training loop:

- Mixed precision (AMP), AdamW with weight decay 1e-4, gradient clipping at 1.0, and an EMA of the weights (decay 0.999) used for evaluation.
- Time-boxed training: each model trains for a fixed number of minutes, with a checkpoint every 2 minutes so an interrupted run resumes.
- Full-resolution inference in overlapping 256 px tiles (32 px overlap, blended), with an out-of-memory fallback. A self-test confirms that the tiling reproduces an identity mapping exactly.

### 3.2 Models

| | R0: regression reference | B0: diffusion baseline (SR3-style) |
| --- | --- | --- |
| Idea | Predict the clean image in one pass | Reverse a noising process, conditioned on the damaged image |
| Network | U-Net with an ImageNet-pretrained ResNet-18 encoder (timm) and a global residual connection | Time-conditioned U-Net trained from scratch (48 → 192 channels, self-attention at 1/8 resolution) |
| Parameters | 14.75 M | 6.47 M |
| Input | Damaged image | Noisy image x_t concatenated with the damaged image (6 channels) |
| Loss | Charbonnier (smooth L1) on the clean image | MSE on the added noise ε; cosine schedule, T = 1000 |
| Inference | 1 pass | 25 deterministic DDIM steps from pure noise |
| Training | 2,658 steps in 5.0 min, lr 3e-4 | 2,296 steps in 7.0 min, lr 2e-4 |

The cosine schedule gives ᾱ = 0.99996 at the first step, 0.492 at T/2 and 2.4e-9 at the last step. B0 samples at timesteps 999, 957, …, 42, 0 (25 steps).

### 3.3 Results

All scores are on the 100 full-resolution test images at `medium`. Latency is the dedicated benchmark (notebook §5.5): mean over 10 test images after warm-up.

| Model | PSNR (dB) | SSIM | LPIPS | PSNR-Y (dB) | SSIM-Y | Latency (s) |
| --- | --- | --- | --- | --- | --- | --- |
| Damaged input | 27.11 | 0.650 | 0.433 | 28.83 | 0.712 | – |
| **R0** | **30.27** | **0.854** | 0.204 | **32.24** | **0.885** | **0.22** |
| B0 | 19.16 | 0.667 | 0.413 | 21.31 | 0.750 | 11.19 |

| Per-image view | Damaged input | R0 | B0 |
| --- | --- | --- | --- |
| Images with PSNR ≥ 28 dB | 42 / 100 | 75 / 100 | 0 / 100 |
| Images with LPIPS ≤ 0.20 | 1 / 100 | 55 / 100 | 2 / 100 |
| PSNR range (dB) | 19.51–31.28 | 21.89–40.03 | 13.13–24.64 |

![Damaged input, R0 and B0 outputs and the original on a test crop](figures/baselines_visual.png)

*Figure 3. Baseline outputs on a 256 px centre crop of test image 0801: R0 33.12 dB, B0 27.51 dB on this crop (notebook 4.4).*

### 3.4 Reading the baseline results

- **R0** gains 3.16 dB over the input in a single pass, helped by the ImageNet-pretrained encoder. Its pixel loss makes it predict the average plausible image: noise and JPEG blocks go, but fine texture is smoothed. LPIPS stays just above the target.
- **B0** must generate the whole image from noise, learning image structure and restoration at once. With 7 minutes of training it scores 8 dB below the damaged input and shows colour shifts. It costs 25 network passes per tile, 51× the time of R0. This is the known cost of plain conditional diffusion (SR3, Palette). B0 was limited to a 7-minute training budget, similar to R0's 5 minutes and F1 base's 10, and its validation PSNR was still climbing (about 15.6 → 21.2 dB) when training stopped, while the residual-conditioned F1 base reached about 29.5 dB within 2–3 minutes, which shows the convergence advantage of residual conditioning.
- **What F1 must fix:** reach LPIPS ≤ 0.20 while keeping PSNR ≥ 28 dB and SSIM ≥ 0.85, and run clearly faster than B0.

## 4. Final model F1: KPIs, comparison and ablation

F1 passes every KPI. Against R0 it cuts LPIPS by 29% (0.204 → 0.145) for a 0.22 dB drop in PSNR. Against B0 it is 10.89 dB better and 77.0% faster.

### 4.1 Method

F1 keeps R0's fast first estimate x̂ and uses diffusion only for the residual detail that x̂ misses.

```math
r_0 = 2s\,(x - \hat{x}), \qquad s = 5.802 \qquad\qquad \text{output} = \hat{x} + \frac{\hat{r}_0}{2s}
```

The scale s normalises the residual to unit spread; it is estimated once from data (R0 residual std 0.0862 in [−1, 1] units).

- **Denoiser:** a time-conditioned U-Net, 10.08 M parameters, width 48, channel multipliers 1-2-4-4. CNN ResBlocks at full and 1/2 resolution, Swin (shifted-window) Transformer blocks at 1/4, 1/8 and the middle. Its 9 input channels are the noisy residual, the damaged image and x̂.
- **Transfer learning:** first-stage encoder features at 1/4 (64 ch) and 1/8 (128 ch) resolution are injected through zero-initialised 1×1 convolutions.
- **v-prediction** (Salimans & Ho, 2022): the network predicts v, and the clean residual is recovered as √ᾱ·r_t − √(1−ᾱ)·v̂.
- **Sampling:** 4 deterministic DDIM steps at timesteps 999, 666, 333, 0. A temperature τ ∈ [0, 1] scales the starting noise.

**Two training stages.**

1. **F1 base:** the denoiser is trained with R0 frozen. 2,058 steps in 10.0 min, lr 2e-4.
2. **F1 final:** the whole model (its own copy of R0 + the denoiser, 24.83 M parameters) is fine-tuned end to end through the exact 4-step sampler used at test time, from a random τ (after Watson et al., ICLR 2022). 1,136 steps in 12.0 min, batch 16, lr 1e-4, first-stage lr × 0.2.

```math
\mathcal{L}_{FT} = \mathrm{Charb}(\hat{x}_{out}, x) + 0.2\,(1 - \mathrm{SSIM}) + 0.1\,\mathrm{LPIPS} + 0.5\,\mathcal{L}_{diff} + 0.5\,\mathcal{L}_{stage1}
```

### 4.2 Choosing the temperature on the validation set

τ is chosen on the 50 validation images, never on the test set. τ = 0 gives the lowest LPIPS and was selected.

| Setting (validation, 256 px) | PSNR (dB) | SSIM | LPIPS |
| --- | --- | --- | --- |
| R0 | 29.26 | 0.8214 | 0.2061 |
| F1 base, τ = 0 | 28.99 | 0.8133 | 0.2140 |
| **F1, τ = 0 (selected)** | 29.13 | 0.8227 | **0.1405** |
| F1, τ = 0.25 | 29.13 | 0.8227 | 0.1407 |
| F1, τ = 0.5 | 29.13 | 0.8229 | 0.1417 |
| F1, τ = 0.75 | 29.12 | 0.8227 | 0.1425 |
| F1, τ = 1 | 29.04 | 0.8209 | 0.1491 |

### 4.3 Main comparison and KPI check

100 full-resolution test images at `medium`; latency from the 10-image benchmark.

| Model | Params | PSNR (dB) | SSIM | LPIPS | Latency (s) |
| --- | --- | --- | --- | --- | --- |
| Damaged input | – | 27.11 | 0.650 | 0.433 | – |
| R0 | 14.75 M | **30.27** | **0.8536** | 0.2035 | **0.22** |
| B0 | 6.47 M | 19.16 | 0.6666 | 0.4131 | 11.19 |
| F1 base (R0 frozen) | 24.83 M | 30.08 | 0.8480 | 0.2084 | – |
| **F1 final** | 24.83 M | 30.05 | 0.8514 | **0.1445** | 2.58 |

| KPI | Target | F1 result | Status |
| --- | --- | --- | --- |
| PSNR (RGB) | ≥ 28.0 dB | 30.05 dB | Pass |
| SSIM (RGB) | ≥ 0.85 | 0.8514 | Pass |
| LPIPS (AlexNet) | ≤ 0.20 | 0.1445 | Pass |
| Latency reduction vs B0 | ≥ 10% | 77.0% (11.19 s → 2.58 s) | Pass |
| PSNR gain vs B0 | ≥ 1.0 dB | +10.89 dB | Pass |

![KPI dashboard: PSNR, SSIM, LPIPS and latency for every model against the targets](figures/diag_kpi_dashboard.png)

*Figure 4. KPI dashboard on the 100 test images (notebook 6.1).*

The notebook's KPI cell prints **ALL KPIs MET**. F1's Y-channel scores are 31.98 dB and 0.882.

**Photo by photo against R0** (100 test images):

| Metric | F1 better on | Mean change |
| --- | --- | --- |
| LPIPS | 96 / 100 | −27.8% |
| SSIM | 31 / 100 | −0.0021 |
| PSNR | 18 / 100 | −0.22 dB |

F1 meets LPIPS ≤ 0.20 on 83 of 100 photos, against 55 for R0. **The fine-tune is what passes the KPIs:** from F1 base to F1 final, LPIPS falls from 0.208 to 0.145 and SSIM rises from 0.848 to 0.851.

### 4.4 Ablation studies

All ablations use the fixed 20-crop subset (512 × 512 px), so their absolute scores differ slightly from the 100-image table. Latency here is per 512 px crop.

**A. Number of sampling steps.** 4 steps is the best choice. More steps cost time and do not improve the scores.

| Setting | PSNR (dB) | SSIM | LPIPS | Latency (s) |
| --- | --- | --- | --- | --- |
| B0, 25 steps | 20.55 | 0.678 | 0.348 | 3.21 |
| **F1, 4 steps** | 28.93 | 0.8371 | **0.1274** | **0.71** |
| F1, 8 steps | 28.94 | 0.8377 | 0.1333 | 1.32 |
| F1, 15 steps | 28.94 | 0.8376 | 0.1322 | 2.43 |
| F1, 25 steps | 28.94 | 0.8376 | 0.1330 | 4.04 |

![Inference ablations: sampling steps, damage type and noise level](figures/ablation_inference.png)

*Figure 5. Inference-only ablations on the 20-crop subset: A (steps), B (damage type), C (noise level) and E (temperature, perception against accuracy) (notebook 5.6).*

**B. Damage type.** F1 has the best LPIPS in every type and beats R0 on all three scores for blur only. On JPEG only, the input's LPIPS is already better than both models.

| Damage | Input PSNR / LPIPS | R0 PSNR / SSIM / LPIPS | F1 PSNR / SSIM / LPIPS |
| --- | --- | --- | --- |
| Blur only | 28.84 / 0.240 | 32.28 / 0.923 / 0.116 | **32.46 / 0.929 / 0.078** |
| Noise only | 26.77 / 0.191 | **34.07 / 0.929** / 0.050 | 33.83 / 0.928 / **0.043** |
| JPEG only | 33.97 / **0.031** | **34.54 / 0.946** / 0.046 | 34.23 / 0.944 / 0.040 |
| Moderate | 27.68 / 0.302 | **30.17** / 0.870 / 0.138 | 30.07 / 0.870 / **0.092** |
| Medium | 26.23 / 0.404 | **29.02 / 0.838** / 0.191 | 28.93 / 0.837 / **0.127** |
| Harsh | 25.15 / 0.488 | **28.63 / 0.824** / 0.205 | 28.53 / 0.824 / **0.140** |

**C. Noise level** (blur 1.0, JPEG 75, noise σ varied). F1's LPIPS advantage shrinks as noise grows and disappears at σ = 50, which is twice the training maximum.

| Noise σ | Input PSNR / LPIPS | R0 PSNR / LPIPS | F1 PSNR / LPIPS |
| --- | --- | --- | --- |
| 5 | 27.76 / 0.247 | 30.05 / 0.148 | 29.95 / **0.099** |
| 10 | 26.86 / 0.343 | 29.30 / 0.177 | 29.20 / **0.119** |
| 15 | 25.15 / 0.488 | 28.63 / 0.205 | 28.53 / **0.140** |
| 25 | 21.86 / 0.698 | 27.43 / 0.234 | 27.35 / **0.183** |
| 35 | 19.59 / 0.856 | 26.15 / 0.270 | 26.11 / **0.247** |
| 50 | 17.21 / 1.039 | 24.07 / **0.372** | 24.07 / 0.381 |

**D. Components, retrained at an equal 3-minute budget.** The residual formulation with pretrained conditioning is essential: without it the model reaches only 20.19 dB. The Swin blocks give no measurable gain at this budget but cost 0.18 s per crop. The F1 final row is the full model, not an equal-budget run, and is shown for reference.

| Variant | Steps | PSNR (dB) | SSIM | LPIPS | Latency (s) |
| --- | --- | --- | --- | --- | --- |
| F1 final (fine-tuned, reference) | 2,058 + 1,136 | 28.93 | 0.8371 | 0.1274 | 0.73 |
| F1 base, full budget | 2,058 | 28.82 | 0.8307 | 0.1992 | 0.72 |
| F1 base, equal budget | 612 | 28.84 | 0.8312 | 0.1901 | 0.71 |
| − Swin (CNN only) | 809 | 28.83 | 0.8319 | 0.1918 | 0.53 |
| − residual − pretrained conditioning | 724 | 20.19 | 0.4329 | 0.5443 | 0.65 |

**E. Temperature, fine-tune and prediction target.** The end-to-end fine-tune drives the LPIPS gain (0.199 → 0.127). τ matters little after the fine-tune. The first version, which predicted the clean residual directly (x₀-prediction), scored below R0 and got worse with more steps.

| Setting | PSNR (dB) | SSIM | LPIPS |
| --- | --- | --- | --- |
| R0 (no diffusion) | 29.02 | 0.8376 | 0.1908 |
| F1 base (R0 frozen), τ = 0 | 28.82 | 0.8307 | 0.1992 |
| **F1 final, τ = 0** | 28.93 | 0.8371 | **0.1274** |
| F1 final, τ = 0.5 | 28.93 | 0.8373 | 0.1292 |
| F1 final, τ = 1 | 28.91 | 0.8355 | 0.1377 |
| Version 1 (x₀-prediction), τ = 1, 4 steps | 27.69 | 0.7741 | 0.1669 |
| Version 1 (x₀-prediction), τ = 1, 8 steps | 26.20 | 0.6971 | 0.2516 |

## 5. Technical report: methodology, results, analysis and limitations

F1 meets every target by trading 0.22 dB of PSNR for a 29% better LPIPS than R0, at a quarter of B0's run time. Its main limit is that it only restores the synthetic damage it was trained on.

### 5.1 Methodology

1. **Data.** 900 DIV2K images, audited and split 750 / 50 / 100 with seed 42 (section 2).
2. **Damage.** Random blur + noise + JPEG for training; fixed, seeded presets for testing, with `medium` for the KPIs.
3. **Baselines.** R0 (pretrained ResNet-18 U-Net, one pass) and B0 (SR3-style diffusion, 25 DDIM steps), trained under the same pipeline (section 3).
4. **Final model.** F1 = R0 first estimate + CNN/Swin residual diffusion with v-prediction and 4 DDIM steps. It is trained with R0 frozen, then fine-tuned end to end through its own sampler with a pixel + SSIM + LPIPS loss (section 4).
5. **Model selection.** The sampling temperature τ is picked on the 50 validation images only.
6. **Evaluation.** 100 full-resolution test images, overlapping 256 px tiles, PSNR / SSIM / LPIPS in RGB, and a dedicated latency benchmark on the same GPU for every model.
7. **Analysis.** Five ablation studies on a fixed 20-crop subset, plus diagnostics: error maps, frequency analysis, failure cases, training curves and a detail-strength study.

### 5.2 Results

| Model | PSNR (dB) | SSIM | LPIPS | Latency (s) | KPIs met |
| --- | --- | --- | --- | --- | --- |
| R0 | 30.27 | 0.8536 | 0.2035 | 0.22 | PSNR, SSIM |
| B0 | 19.16 | 0.6666 | 0.4131 | 11.19 | none |
| **F1** | 30.05 | 0.8514 | **0.1445** | 2.58 | **all** |

### 5.3 Analysis

**Perception versus accuracy.** F1 is not a uniformly better R0. PSNR and SSIM reward the average plausible image, while LPIPS rewards realistic texture, and no model can maximise both (Blau & Michaeli, CVPR 2018). F1 sits at a better balance point: it is behind R0 by 0.22 dB of PSNR on average but ahead on LPIPS on 96 of 100 photos.

**What the diffusion stage adds.** The change F1 makes to R0's image is small in pixels but large in perceived quality.

- On photos 0802 and 0804, F1 differs from R0 by a mean of 0.86 and 1.33 grey levels (of 255).
- Only 6.4% and 21.6% of pixels change by more than 2 levels.
- That small change raises the fine detail kept from the original from 31.5% (R0) to 40.0% (F1), measured as Laplacian energy on the 20-crop set.
- The eye is sensitive to these small high-frequency changes in textured areas, and LPIPS tracks this.

![Damaged input, R0, F1 and the original on test photos 0839, 0812 and 0804, zoomed 2x](figures/best_results.png)

*Figure 6. F1's strongest cases: 176 px patches of 512 px test crops, enlarged 2×. Scores are for the whole 512 px crop. F1 cuts LPIPS by 38–53% against R0 here, within 0.5 dB of R0's PSNR.*

**Detail strength.** Scaling the diffusion detail by γ at inference (output = x̂ + γ·r̂) confirms the trade-off. γ = 1.5 gives a slightly lower LPIPS, but it drops SSIM by 0.0033, more than F1's 0.0014 margin over the SSIM target. γ = 1 stays the official setting.

| Output (20 crops) | PSNR (dB) | SSIM | LPIPS | Detail kept vs original |
| --- | --- | --- | --- | --- |
| R0 | 29.02 | 0.8376 | 0.1908 | 31.5% |
| F1, γ = 0 (first stage only) | 28.94 | 0.8398 | 0.1671 | 37.6% |
| **F1, γ = 1 (official)** | 28.93 | 0.8371 | 0.1274 | 40.0% |
| F1, γ = 1.5 | 28.87 | 0.8338 | **0.1206** | 41.9% |
| F1, γ = 2 | 28.78 | 0.8294 | 0.1237 | 44.4% |
| F1, γ = 2.5 | 28.67 | 0.8238 | 0.1336 | 47.3% |

The γ = 0 row shows that the fine-tuned first stage alone already improves LPIPS (0.191 → 0.167). The diffusion detail brings it the rest of the way, to 0.127.

**Speed.** F1 costs 4 denoiser passes per tile on top of R0, so it takes 2.58 s per image against R0's 0.22 s. It is 4.3× faster than B0 because it needs 4 steps instead of 25, and ablation A shows that more steps give no gain.

![PSNR and LPIPS against latency for R0, B0 and F1, and F1 PSNR against sampling steps](figures/diag_tradeoff.png)

*Figure 7. Quality against latency (notebook 6.5). Red lines mark the KPI thresholds.*

**Training dynamics.** R0, F1 base and F1 reach a validation PSNR of about 29.5 dB within 2–3 minutes and then level off. B0's validation PSNR is still rising when its 7-minute budget ends (about 15.6 → 21.2 dB, read from the training curves), so B0 is under-trained, not capped.

![Training loss and validation PSNR over training minutes for all trained models](figures/diag_training_curves.png)

*Figure 8. Training loss and validation PSNR of all trained models (notebook 6.7).*

**Failure cases.** The three lowest-PSNR test images are 0828 (dense thin lines, F1 21.90 dB), 0807 (fine branches and water ripples, 22.19 dB) and 0895 (grass and leaf litter, 23.30 dB). In each, fine repeated structure falls below the noise and blur level and cannot be recovered from the damaged input. R0 scores within 0.2 dB of F1 on all three (21.89, 22.15 and 23.48 dB).

![The three hardest test images: damaged, R0, F1 and original](figures/diag_failure_cases.png)

*Figure 9. Failure cases: the most textured 320 px region of the three hardest test images (notebook 6.4).*

### 5.4 Limitations

**Real photos.**

The models restore only the damage family they were trained on. A real low-quality face photo (small, compressed more than once, then enlarged) was barely changed by F1, and B0 repainted it with a colour shift. The photo's damage is outside the training range: it was resized and compressed several times, and its blur is stronger than the training maximum (σ = 1.6).

![A real damaged face photo next to the F1 and B0 outputs from the demo](figures/real_photo_test.png)

*Figure 10. Real-photo test in the demo: input, F1 output and B0 output.*

**Measured weak spots.**

- F1's SSIM passes the 0.85 target by only 0.0014, and its PSNR is 0.22 dB below R0's.
- At noise σ = 50, twice the training maximum, F1 gives no gain over R0 (LPIPS 0.381 against 0.372).
- On JPEG-only damage the input's LPIPS (0.031) is already better than both models' (0.046 and 0.040).
- The Swin blocks gave no measurable gain at an equal 3-minute budget and add 0.18 s per crop.
- B0 reaches only 19.16 dB with colour shifts, because 7 minutes is too short for diffusion from pure noise.

**Limits of the experiment.**

- One training run per model with one seed (42), so run-to-run variance is not measured.
- Training was time-boxed: the F1 fine-tune stopped after 1,136 of its 3,000 allowed steps.
- Ablations use 20 crops, so very small differences between ablation rows, such as the 0.01 dB spread across step counts, may not be significant.
- All damage is synthetic and from one family.

**Why not a large pretrained model such as Stable Diffusion?**

Restorers built on Stable Diffusion (StableSR, DiffBIR, SUPIR) look better on real photos but would not meet this project's targets. The figures below are approximate, from the published papers, not measured here.

| | Stable Diffusion-based restorers | F1 |
| --- | --- | --- |
| Size | about 860 M parameters (SUPIR about 2.6 B) | 24.83 M |
| Accuracy | Work in an 8× compressed latent space and favour realism over fidelity; would likely miss PSNR ≥ 28 dB and SSIM ≥ 0.85 | Passes both |
| Speed | 20–50 steps per 512 px tile; minutes per 2K image | 4 steps; 2.58 s per image |
| Training | Days on several data-centre GPUs | 22 minutes on one RTX 5060 Ti |

### 5.5 Future work

- **Realistic damage (F1-RW).** Retrain on Real-ESRGAN-style damage (Wang et al., 2021): resize down and up, two or three JPEG passes, stronger and directional blur, and coloured noise.
- **Longer training.** Train B0 and the F1 fine-tune to convergence, and repeat runs with several seeds.
- **Perceptual sharpness.** Add an adversarial or stronger perceptual loss, at a measured cost in PSNR and SSIM.
- **Faces.** Use a face-specific prior (for example CodeFormer) for portraits.

## Reproducibility

### Where each result comes from

| Result | Notebook cell | File |
| --- | --- | --- |
| Data audit and split | 2.2 | [`results/data_audit.csv`](results/data_audit.csv) |
| EDA statistics | 2.5–2.7 | [`results/eda_image_stats.csv`](results/eda_image_stats.csv), [`results/input_quality_by_preset.csv`](results/input_quality_by_preset.csv) |
| Baseline scores | 4.4 | [`results/baseline_results.csv`](results/baseline_results.csv), [`results/eval_R0.csv`](results/eval_R0.csv), [`results/eval_B0.csv`](results/eval_B0.csv) |
| τ selection | 5.4 | [`results/F1_tau_validation.json`](results/F1_tau_validation.json) |
| F1 scores, KPI check, fine-tune effect | 5.5 | [`results/main_results.csv`](results/main_results.csv), [`results/kpi_check.csv`](results/kpi_check.csv), [`results/finetune_effect.csv`](results/finetune_effect.csv), [`results/eval_F1.csv`](results/eval_F1.csv) |
| Latency benchmark | 5.5 | [`results/latency_benchmark.csv`](results/latency_benchmark.csv) |
| Ablations A–E | 5.6–5.8 | [`results/ablation_results.csv`](results/ablation_results.csv) |
| Detail strength and F1 vs R0 difference | 6.8 | [`results/detail_strength.csv`](results/detail_strength.csv), [`results/f1_vs_r0_pixel_difference.csv`](results/f1_vs_r0_pixel_difference.csv) |
| Run configuration | 0.5 | [`results/config.json`](results/config.json) |
| Figures | 2–6 | [`figures/`](figures/) |

**Environment.** Python 3.10.11, PyTorch 2.11.0 (CUDA 12.8), timm 1.0.31, albumentations 2.0.8, OpenCV 5.1.0, NumPy 2.2.6, pandas 2.3.3; NVIDIA GeForce RTX 5060 Ti (15.9 GB). Total training budget about 40 minutes.
