# Reproducibility report, track G1: DDPM and DDIM on CIFAR-10

**Name / NIM:** Rafizan Muhammad Syawalazmi / 13523034 **Repository:** https://github.com/Rafizan46/LastProject **Notebooks:** `notebooks/G1_ddpm_ddim_colab.ipynb` (Colab), `notebooks/G1_kaggle_remaining.ipynb` and `notebooks/G1_kaggle_full.ipynb` (Kaggle)

This replication loads the authors' trained CIFAR-10 DDPM weights into an independent sampler implementation and re-runs the step-count sweep from DDIM Table 1. The shape of the paper's results holds. DDIM (η=0) loses much less quality than DDPM (η=1) as the number of sampling steps S drops, going from S=100 to S=1000 improves DDIM's FID by less than one point, and sampling time grows linearly with S at about 1.68 ms per image per step on a T4. The absolute FIDs do not match: with the sample counts that fit the compute budget, they are three to four times the paper's. Three possible causes were checked. The FID code is fine (real CIFAR-10 test images score 3.15 against the training set), fp16 makes no difference, and timestep spacing explains part of the gap at small S. Evaluating on 2k–10k samples instead of 50k inflates every FID, but even against real images scored at the same N the samples stay about 12 points worse. That remaining gap is not explained; the main untested suspect is whether the converted checkpoint holds the EMA weights. Retraining the paper-sized model was out of reach: at the measured 581 ms per step, the paper's 800k steps would take 129 hours on a T4. A smaller 8.95M-parameter U-Net trained from scratch for 100 minutes (22k steps) reproduces the same pattern on its own samples: DDIM degrades less than DDPM as S drops. Its EMA weights were unusable after so few steps, and the raw weights were used instead.

## 1. Paper claim summary

| | DDPM (Ho et al., NeurIPS 2020) | DDIM (Song et al., ICLR 2021) |
| :--- | :--- | :--- |
| Target | Table 1: unconditional CIFAR-10 FID 3.17, IS 9.46 | Table 1: CIFAR-10 FID vs. S ∈ {10, 20, 50, 100, 1000} for η ∈ {0, 0.2, 0.5, 1} and σ̂ |
| Model | U-Net, 35.7M params (ch 128, mult 1-2-2-2, 2 res-blocks per level, attention at 16×16, dropout 0.1) | The trained DDPM model, unchanged |
| Training | T=1000, linear β 1e-4 to 0.02, Adam 2e-4, batch 128, 800k steps, EMA 0.9999, TPU v3-8 (about 10.6 h) | None |
| Sampling | Ancestral, 1000 steps | Generalized sampler (Eq. 12) on a sub-sequence τ, quadratic τ for CIFAR-10 (App. D.2) |
| Evaluation | FID on 50k samples vs. the training set | Same |

The target numbers below were checked against the published paper.

| DDIM Table 1, CIFAR-10 FID | S=10 | 20 | 50 | 100 | 1000 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| η = 0 (DDIM) | 13.36 | 6.84 | 4.67 | 4.16 | 4.04 |
| η = 1 (DDPM posterior) | 41.07 | 18.36 | 8.01 | 5.78 | 4.73 |

## 2. Environment and implementation gaps

All runs used an NVIDIA Tesla T4 (15.6 GB, compute capability 7.5), first on Colab and then on Kaggle. Colab had Python 3.13, PyTorch 2.14.1+cu130, torchvision 0.29.1 and diffusers 0.43.0. Kaggle had Python 3.13, PyTorch 2.11.0+cu130, torchvision 0.26.0 and diffusers 0.42.0. Both used torch-fidelity 0.4.0 and CUDA 13.0 (`results/kaggle/env_audit_kaggle.txt`; the Colab audit is in the saved Colab notebook). The S ≤ 100 part of the sweep ran on Colab. Colab's free GPU quota then ran out ("cannot connect to GPU backend due to usage limits"), so S=1000, the training-cost probe and the three diagnostics ran on Kaggle. A final Kaggle run then repeated the whole S ≤ 100 sweep on Kaggle, trained the small surrogate and re-ran the diagnostics (`notebooks/G1_kaggle_full.ipynb`, raw results in `results/kaggle_full/`). With the same seeds it gave the same FIDs as Colab to two decimals (for example DDIM S=100 at N=10k: 15.570 on both), so the numbers below do not depend on the platform.

The code in `src/` is an independent PyTorch implementation. With the paper's settings the U-Net has 35.75M parameters, which matches the paper's 35.7M. A single sampler function covers DDIM (η=0), strided DDPM (η=1) and the σ̂ variant. `src/smoke_test.py` runs it at S=T next to a direct implementation of DDPM Algorithm 2, with the same noise, and the outputs agree to within 3·10⁻⁴. The sweep uses the official CIFAR-10 DDPM weights, converted to PyTorch as `google/ddpm-cifar10-32`, loaded into this sampler. Training is therefore not a factor in Experiment A. Any gap has to come from sampling or evaluation.

| Gap | Paper | This replication | Measured effect |
| :--- | :--- | :--- | :--- |
| Training budget | 800k steps, TPU v3-8, 10.6 h | 581 ms/step on a T4, so 129 h | Retraining not feasible (§3b) |
| FID sample count | 50k | 10k for S ≤ 100, 2k for S = 1000 | Large upward bias (§4, Fig. 2) |
| FID implementation | TF Inception | torch-fidelity (port of the TF Inception) | None found: real test vs. train is 3.15 at 10k (D1) |
| Timestep spacing τ | Quadratic (stated only in App. D.2) | Uniform in the main sweep | 6.8 (S=20) and 7.9 (S=10) FID lower with quadratic (D3) |
| Precision | fp32 | fp16 autocast | None: 29.26 vs. 29.21 (D2) |
| Checkpoint | EMA weights (Ho et al.) | HF conversion; the model card does not say EMA or raw | Not tested (§3a) |

## 3. Replication results

### 3a. Experiment A: official DDPM weights

FID against the CIFAR-10 training set, with uniform τ and fp16. N is the number of generated samples used for FID. All values are in `results/figures/all_pretrained_results.csv`.

| Sampler | N | S=10 | 20 | 50 | 100 | 1000 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| DDIM η=0 | 2k | 44.46 | 33.97 | 29.26 | 27.95 | 27.16 |
| DDIM η=0 | 10k | 32.22 | 21.75 | 16.95 | 15.57 | – |
| DDPM η=1 | 2k | 69.22 | 45.06 | 32.43 | 27.54 | 25.22 |
| DDPM η=1 | 10k | 60.20 | 34.31 | 21.14 | 16.15 | – |
| *Paper, DDIM η=0* | *50k* | *13.36* | *6.84* | *4.67* | *4.16* | *4.04* |
| *Paper, η=1* | *50k* | *41.07* | *18.36* | *8.01* | *5.78* | *4.73* |

For comparison, real CIFAR-10 test images score 14.65 at N=2k and 3.15 at N=10k (D1). Inception Score at N=2k rises from 6.78 to 7.88 for DDIM and from 5.92 to 7.99 for DDPM between S=10 and S=1000. At N=10k and S=100 both samplers reach about 8.4 (8.39 DDIM, 8.38 DDPM), below the paper's 9.46 and the 10.96 of real test images.

The ranking and the shape of the curves match the paper. DDIM beats DDPM at small S and the gap grows as S shrinks: at S=10 the two score 32.2 and 60.2 at N=10k, against 13.4 and 41.1 in the paper. From S=100 upward the two samplers are close. For DDIM, going from S=100 to S=1000 improves FID by 0.8 here (N=2k) and by 0.12 in the paper, for ten times the compute. DDPM gains more from the extra steps (2.3 here, 1.05 in the paper).

The absolute values do not match. FID is biased upward when N is small, so the fair comparison is against real images at the same N. For DDIM at S=100 the generated samples sit 13.3 points above real data at 2k and 12.4 points above at 10k. That excess barely changes with N, so small N does not explain all of it (Fig. 2). The lower Inception Score says the same thing: these samples are somewhat worse than the paper's. D1 rules out the FID code and D2 rules out fp16. Two candidates remain. One is the checkpoint itself: the Hugging Face model card does not say whether the converted weights are the EMA weights, and raw weights usually give noticeably worse samples. The other is whatever N-bias is still left between 10k and 50k samples. The checkpoint question was not tested in the available time; it would need the original TensorFlow EMA checkpoint.

### 3b. Experiment B: training cost and a small surrogate

`src/train.py --config paper` ran for 500 steps on a Kaggle T4 with fp16 and batch 128 (`results/kaggle/probe_paper_train_log.csv`).

| Quantity | Value |
| :--- | :--- |
| Median step time | 581 ms/step |
| Peak VRAM (`torch.cuda.max_memory_allocated`) | 6.55 GB of 15.6 GB |
| Time for the paper's 800k steps | 129 h, about 10.8 back-to-back 12-hour sessions or more than four weeks of Kaggle's 30 GPU-hours per week |
| Paper's training time | about 10.6 h on a TPU v3-8 |

Memory is not the problem, since the model leaves 9 GB free. Compute time is, by a factor of about twelve. The training script saves atomic checkpoints with the RNG state and resumes on restart, so a run spread over many sessions would work in principle. It would not fit the course schedule or a free quota, though.

A smaller surrogate was trained instead: `--config small` (channel width 64, 8.95M parameters, otherwise the paper's recipe) for 100 minutes on one Kaggle T4. It reached 22,200 steps at 267 ms per step and 3.16 GB, and the loss fell from 0.99 to 0.031. The first sweep used the EMA weights (decay 0.9999), as the paper does, and every sample was colored noise, with FID 186 to 355. The decay is the cause. After 22k steps, 0.9999²²²⁰⁰ ≈ 0.11, so about a tenth of the EMA model is still the random initialization, and much of the rest comes from the first few thousand steps. The paper's decay assumes 800k steps. The sweep was repeated with the raw weights from the same checkpoint (`results/kaggle_full/small_sweep_raw/`).

| Surrogate, raw weights, FID at N=2k | S=10 | 20 | 50 | 100 |
| :--- | ---: | ---: | ---: | ---: |
| DDIM η=0 | 65.22 | 57.72 | 55.06 | 53.96 |
| DDPM η=1 | 82.62 | 62.94 | 53.06 | 49.00 |

The samples are recognizable but blurry (Fig. 4), and the FIDs are about twice those of the official weights at the same N, which is expected for a model with a quarter of the parameters and 3% of the training steps. The sampler comparison comes out the same way as in Experiment A and in the paper. DDIM loses 11 FID points between S=100 and S=10, DDPM loses 34, and the curves cross between S=20 and S=50: with many steps DDPM is slightly better, with few steps DDIM is clearly better. Because the S=10 and S=100 DDIM grids share x_T, they again show the same images at different levels of detail.

![Fig. 4. Small surrogate trained from scratch: loss curve, FID vs. S with raw and EMA weights, and sample grids.](results/figures/fig4_surrogate.png)

## 4. Diagnostics and ablation

The required ablation compares DDPM and DDIM at S = 1000, 100, 50 and 20, with S=10 added. Fig. 1 shows FID at the common N=2k next to the paper's 50k values (dashed), and the sampling time.

![Fig. 1. FID and sampling time vs. the number of steps S, official DDPM weights on a T4.](results/figures/fig1_fid_time_vs_steps.png)

| ms per image (T4, fp16, batch 500) | S=10 | 20 | 50 | 100 | 1000 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| DDIM | 16.8 | 33.7 | 84.2 | 168.2 | 1605.8 |
| DDPM | 16.9 | 33.7 | 84.2 | 168.4 | 1769.4* |

Each step is one U-Net forward pass, so time is linear in S at 1.68 ms per image per step, and both samplers cost the same because they differ only in the update rule. (*The two S=1000 runs shared Kaggle's two T4s at the same time, which is probably why they differ slightly.) DDPM needs about 50 steps to match DDIM at 20 (21.14 vs. 21.75 at N=10k), so DDIM reaches the same quality about 2.5 times faster. Compared with S=1000, DDIM at S=100 is ten times faster and loses 0.8 FID; at S=20 it is fifty times faster and loses 6.8 (both at N=2k).

The difference in how the two samplers degrade follows from the update rule. With η=0 each step is deterministic: it reuses the predicted noise ε to move along one trajectory, so a large stride adds only discretization error. With η=1 every stride adds fresh noise, and the model has only the few remaining steps to remove it. At S=10 the DDPM samples come out washed-out and low in contrast (Fig. 3, bottom left).

Fig. 3 also shows a property claimed in DDIM §5.3. All settings start from the same x_T, and the DDIM grids at S=10, 100 and 1000 contain the same images, with more detail as S grows. The DDPM grids show different images at each S because of the injected noise.

![Fig. 3. First 64 samples per setting from the same seeds. Top row: DDIM at S = 10, 100, 1000. Bottom row: DDPM at the same S.](results/figures/fig3_sample_grids.png)

D1 checked the FID code on real data. CIFAR-10 test images against the training set give FID 30.45, 14.65 and 3.15 at N = 1k, 2k and 10k (IS 10.96 at 10k). Real images should land near the floor for a given N, and they do, so the evaluation is not inflating the numbers. The same run measures the sample-size bias directly: going from 1k to 10k lowers FID by 27 points for images that are real by definition (Fig. 2).

![Fig. 2. FID vs. the number of samples N, for real CIFAR-10 test images and for generated samples.](results/figures/fig2_fid_vs_sample_size.png)

D2 compared fp16 and fp32 for DDIM at S=50 and N=2k. FID was 29.26 with fp16 and 29.21 with fp32, and IS 7.82 and 7.78, so half precision costs nothing measurable. On the same Kaggle T4, fp16 was also 2.4 times faster (84.3 vs. 199.9 ms per image).

D3 switched DDIM to the quadratic timestep spacing the paper uses for CIFAR-10. At N=2k, FID dropped from 33.97 to 27.14 at S=20 and from 44.46 to 36.56 at S=10. Quadratic spacing puts more of the steps at small t, where fine detail forms. The paper mentions this choice only in its appendix, and it accounts for part of the gap at small S.

## 5. AI coding tool audit

Claude Code (Anthropic) was used as a pair programmer in the project folder. It wrote most of the first drafts: the U-Net, the generalized sampler, and the training and ablation scripts with resume support. It also built the Colab and Kaggle notebooks, including the cell that runs the two S=1000 jobs in parallel on Kaggle's two GPUs, and the scripts that merge the results into the figures and tables in this report.

The most serious bug it introduced was in the σ̂ sampler. The first version put σ̂² = 1 − ᾱₜ/ᾱₜ₋₁ into the mean from DDIM Eq. (12), `√ᾱ_prev·x̂₀ + √(1−ᾱ_prev−σ²)·ε`. That is not the DDPM posterior mean, and `1−ᾱ_prev−σ̂²` can go negative, in which case the code silently clamped it to zero. The smoke test caught it: run at S=T against DDPM Algorithm 2 with identical noise, the σ̂ sampler differed by up to 2.2·10⁻², while the η=1 sampler differed by only 1.9·10⁻⁴. The fix was to use the DDPM posterior mean for σ̂, as the official DDIM code does in `ddpm_steps`. After that the difference was 2.7·10⁻⁴.

A second error was in how results were summarized. The first version of the IS table took each setting's largest N, which mixed N=10k values (S ≤ 100) with N=2k values (S=1000). S=1000 then looked worse than S=100 (7.84 vs. 8.39), but IS also depends on N: real data scores 8.93 at 1k and 10.96 at 10k. The mistake showed up on review of the table, and the table now uses N=2k for every setting.

A third problem was a default that the tool copied from the paper without checking that it fit. The training script used EMA decay 0.9999 for every config, including the 100-minute surrogate run. With only 22k steps the EMA weights were still mostly the initialization and early training, and every sample was noise. Neither the tool nor the smoke test flagged this beforehand; the sample grids did. Sampling with the raw weights fixed it. For short runs the decay should be lower (for example 0.999) or warmed up.

The tool also wrote the DDIM Table 1 values from memory at first. It flagged them as unverified, and they matched the paper when checked.

One failure came from the environment rather than the code. After a Colab "Run all", every cell showed a checkmark, but nothing had been written to Google Drive. Listing the Drive folder and opening the saved notebook (no execution counts) showed that the work had not actually run, probably because the runtime was reset. The lesson is to check that the output files exist, not the checkmarks.

To reproduce everything, see `README.md`. `python src/make_report_figures.py` rebuilds the figures and tables from the raw results in `results/colab_slot1/`, `results/kaggle/` and `results/kaggle_full/`.
