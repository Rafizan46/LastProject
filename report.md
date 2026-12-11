# Reproducibility Report — Track G1: DDPM & DDIM on CIFAR-10

**Name / NIM:** _…_ **Repository:** _…_ **Notebooks:** `notebooks/G1_ddpm_ddim_colab.ipynb` (Colab), `notebooks/G1_kaggle_remaining.ipynb` (Kaggle)

**Summary.** Using the authors' trained CIFAR-10 DDPM weights, we reproduce the qualitative claims of DDIM Table 1: (i) DDIM (η=0) degrades far more gracefully than DDPM (η=1) as the number of sampling steps S drops, (ii) going from S=100 to S=1000 gives almost no FID gain at 10× the cost, and (iii) sampling time is exactly linear in S (≈1.68 ms per image per step on a T4). The **absolute** FIDs do not match: on the same evaluation budget our FIDs are ~3–4× the paper's. Controlled diagnostics show the gap is **not** caused by our FID pipeline (real data gives the textbook 3.15), **not** by fp16, and only partly by timestep spacing; the largest documented factor is the sample-size bias of FID (we could afford 2k–10k samples, not 50k). Re-training DDPM from scratch is infeasible on free GPUs: the paper model needs **129 h** on a T4 for 800k steps.

---

## 1. Paper Claim Summary

| | DDPM (Ho et al., NeurIPS 2020) | DDIM (Song et al., ICLR 2021) |
| :--- | :--- | :--- |
| Target | Table 1: unconditional CIFAR-10 FID **3.17**, IS **9.46** | Table 1: CIFAR-10 FID vs. S ∈ {10, 20, 50, 100, 1000} for η ∈ {0, 0.2, 0.5, 1} and σ̂ |
| Model | U-Net, 35.7M params (ch 128, mult 1-2-2-2, 2 res-blocks/level, attention at 16×16, dropout 0.1) | Re-uses the trained DDPM model (no retraining) |
| Training | T=1000, linear β 1e-4→0.02, Adam 2e-4, batch 128, 800k steps, EMA 0.9999, TPU v3-8 (~10.6 h) | — |
| Sampling | Ancestral, 1000 steps | Generalized sampler (Eq. 12) on a sub-sequence τ; **quadratic** τ for CIFAR-10 (App. D.2) |
| Evaluation | FID on 50k samples vs. train set | Same |

Paper numbers targeted (verified against the paper):

| DDIM Table 1, CIFAR-10 FID | S=10 | 20 | 50 | 100 | 1000 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| η = 0 (DDIM) | 13.36 | 6.84 | 4.67 | 4.16 | 4.04 |
| η = 1 (DDPM posterior) | 41.07 | 18.36 | 8.01 | 5.78 | 4.73 |

## 2. Environment & Implementation Gap Analysis

**Hardware/software.** Colab and Kaggle, both NVIDIA Tesla T4 (15.6 GB, sm 7.5). Colab: Python 3.13, PyTorch 2.14.1+cu130; Kaggle: PyTorch 2.11.0+cu130; diffusers 0.43.0, torch-fidelity 0.4.0 (`results/kaggle/env_audit_kaggle.txt`). Experiment A slot 1 (S ≤ 100) ran on Colab; Colab's free GPU quota then ran out ("cannot connect to GPU backend due to usage limits"), so slot 2 (S = 1000), the cost probe and diagnostics ran on Kaggle (same GPU model).

**Implementation.** Our own PyTorch code (`src/`): the DDPM U-Net (paper config reproduces **35.75M** params), the linear schedule, and one generalized sampler covering DDIM (η=0), strided DDPM (η=1) and σ̂. `src/smoke_test.py` checks that at S=T the sampler reproduces DDPM Algorithm 2 under identical noise (max |Δ| < 3·10⁻⁴). For Experiment A we load the official CIFAR-10 DDPM weights converted to PyTorch (`google/ddpm-cifar10-32`) into our sampler, so any gap is on the sampling/evaluation side, not training.

**Gaps identified.**

| Gap | Paper | Ours | Effect (measured) |
| :--- | :--- | :--- | :--- |
| Training budget | 800k steps, TPU v3-8, 10.6 h | T4: 581 ms/step → **129 h** | Retraining infeasible (§3b) |
| FID sample count | 50k | 10k (S ≤ 100), 2k (S = 1000) | Large upward bias (§4, Fig. 2) |
| FID implementation | TF Inception | torch-fidelity (TF-ported Inception) | None: real test vs. train = 3.15 @10k (D1) |
| Timestep spacing τ | Quadratic (App. D.2, not in main text) | Uniform in the main sweep | −7 to −8 FID at S ≤ 20 when switched (D3) |
| Precision | fp32 | fp16 autocast | None: 29.21 vs. 29.26 (D2); fp16 is 2.05× faster |
| Checkpoint provenance | EMA weights (Ho et al.) | HF conversion; model card does not say EMA vs. raw | Unverified — see §3a |

## 3. Replication Results

### 3a. Experiment A — official DDPM weights (`results/figures/tables.md`, `all_pretrained_results.csv`)

FID vs. CIFAR-10 train (uniform τ, fp16). N = number of generated samples.

| Sampler | N | S=10 | 20 | 50 | 100 | 1000 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| DDIM η=0 | 2k | 44.46 | 33.97 | 29.26 | 27.95 | 27.16 |
| DDIM η=0 | 10k | 32.22 | 21.75 | 16.95 | 15.57 | — |
| DDPM η=1 | 2k | 69.22 | 45.06 | 32.43 | 27.54 | 25.22 |
| DDPM η=1 | 10k | 60.20 | 34.31 | 21.14 | 16.15 | — |
| *Paper DDIM η=0* | *50k* | *13.36* | *6.84* | *4.67* | *4.16* | *4.04* |
| *Paper η=1* | *50k* | *41.07* | *18.36* | *8.01* | *5.78* | *4.73* |
| *Real CIFAR-10 test (D1)* | *2k / 10k* | | | | *14.65 / 3.15* | |

IS (N=2k): DDIM 6.78 → 7.88 and DDPM 5.92 → 7.99 from S=10 to S=1000; at N=10k, S=100: 8.39 (both) vs. paper 9.46 and real test data 10.96.

**What replicates.** The ranking and shape of every curve: DDIM ≻ DDPM at small S with the gap widening as S shrinks (S=10: 32.2 vs. 60.2 @10k; paper 13.4 vs. 41.1), and both samplers converge for S ≥ 100. S=1000 improves over S=100 by < 1 FID (paper: 0.12) at 10× the cost.

**What does not.** Absolute FID. Because FID is biased upward at small N, we compare against real data **at the same N**: generated − real = 13.3 (@2k) and 12.4 (@10k) for DDIM S=100, i.e. a stable excess of ~12–13 FID that small N alone does not explain (Fig. 2). The lower IS (8.39 vs. 9.46) points the same way: the samples themselves are somewhat weaker than the paper's. After ruling out the FID pipeline (D1) and fp16 (D2), the remaining candidates are the checkpoint (the HF model card does not state whether the converted weights are EMA; raw, non-EMA weights typically give noticeably worse samples than EMA weights) and residual N-bias at 50k. We could not test the checkpoint hypothesis in time; it would need the original TF EMA checkpoint.

### 3b. Experiment B — re-training DDPM: root-cause evidence

`src/train.py --config paper` for 500 steps on a Kaggle T4 (fp16, batch 128, `results/kaggle/probe_paper_train_log.csv`):

| Quantity | Value |
| :--- | :--- |
| Median step time | **581 ms/step** |
| Peak VRAM (`torch.cuda.max_memory_allocated`) | **6.55 GB** of 15.6 GB |
| 800k steps (paper) | **129 h** ≈ 10.8 back-to-back 12-h sessions, > 4 weeks of Kaggle's 30 GPU-h/week quota |
| Paper | ~10.6 h on TPU v3-8 |

Memory is not the blocker (the model fits with 9 GB to spare); **compute time** is, by an order of magnitude. Training is resumable (atomic checkpoints, RNG state), so a multi-session run is technically possible, but it does not fit the course timeline or a free quota. The planned scaled-down surrogate (`--config small`, 8.95M params) was not trained because the Colab quota ran out; Experiment A already isolates the sampler claims that are the core of this track.

## 4. Diagnostic & Ablation Study

**Steps × sampler (mandatory).** Fig. 1: left, FID vs. S at the common N=2k with the paper's 50k curves dashed; right, wall-clock cost.

![Fig. 1 — FID and wall-clock sampling time vs. number of steps S (official DDPM weights, T4).](results/figures/fig1_fid_time_vs_steps.png)

| ms per image (T4, fp16, batch 500) | S=10 | 20 | 50 | 100 | 1000 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| DDIM | 16.8 | 33.7 | 84.2 | 168.2 | 1605.8 |
| DDPM | 16.9 | 33.7 | 84.2 | 168.4 | 1769.4* |

Cost is linear in S (one U-Net forward per step, 1.68 ms/img/step) and identical for both samplers, since they differ only in the update rule. *The S=1000 runs ran concurrently on Kaggle's two T4s, which explains the slightly different values. DDPM needs S≈50 to match DDIM at S=20 (21.14 vs. 21.75 @10k), so DDIM is **~2.5× faster at equal quality**. DDIM at S=100 / S=20 is 10× / 50× faster than S=1000 for a FID loss of 0.8 / 6.8 (@2k).

**Why DDIM degrades gracefully.** With η=0 the update is a deterministic ODE step that re-uses the predicted ε to move along the same trajectory, so large strides only add discretization error. With η=1 each stride injects fresh noise with variance that the model must remove in the remaining few steps. At S=10 this leaves visibly washed-out, low-contrast samples (Fig. 3, bottom-left).

**Consistency of DDIM.** Fig. 3 uses the same x_T for every setting. DDIM grids at S=10/100/1000 show the *same* images with increasing detail, which is the latent-consistency property claimed in DDIM §5.3. DDPM grids are different images per S because of the injected noise.

![Fig. 3 — First 64 samples per setting, same seeds. Top: DDIM S = 10 / 100 / 1000; bottom: DDPM S = 10 / 100 / 1000.](results/figures/fig3_sample_grids.png)

**D1 — FID pipeline sanity check.** Real CIFAR-10 test images vs. train: FID 30.45 / 14.65 / **3.15** at N = 1k / 2k / 10k (IS 10.96 @10k). 3.15 matches the commonly reported test-vs-train value, so the evaluation code is correct. The same numbers quantify the N-bias: 1k → 10k lowers FID by 27 points even for *perfect* samples (Fig. 2).

![Fig. 2 — FID vs. the number of samples N, for real CIFAR-10 test images and for generated samples.](results/figures/fig2_fid_vs_sample_size.png)

**D2 — fp16 vs. fp32** (DDIM S=50, N=2k): 29.26 vs. 29.21 FID, IS 7.82 vs. 7.78. No measurable quality change, and fp16 is 2.05× faster (84 vs. 173 ms/img).

**D3 — timestep spacing** (DDIM, N=2k): quadratic vs. uniform τ: S=20: **27.14** vs. 33.97; S=10: **36.56** vs. 44.46. Quadratic spacing places more steps at small t, where fine detail is formed. This setting is only stated in the paper's appendix and closes part of the low-S gap.

## 5. AI Coding Tool Audit

**Tool.** Claude Code (Anthropic), used as a pair programmer inside the project folder.

**Tasks it accelerated.** (1) Writing the U-Net, the generalized DDIM/DDPM sampler and the resumable training/ablation scripts; (2) building the Colab and Kaggle notebooks, including running the two S=1000 jobs in parallel on Kaggle's two GPUs; (3) result aggregation, figures and tables.

**Bugs and silent failures caught.**

1. **Wrong σ̂ sampler (AI-introduced, caught by a test).** The first version plugged σ̂² = 1 − ᾱ_t/ᾱ_{t−1} into the DDIM Eq. (12) mean `√ᾱ_prev·x̂₀ + √(1−ᾱ_prev−σ²)·ε`. That is not the DDPM posterior mean, and `1−ᾱ_prev−σ̂²` can go negative (silently clamped to 0). `smoke_test.py` compares the sampler at S=T against DDPM Algorithm 2 with identical noise: max |Δ| was **2.2·10⁻²** for σ̂ vs. 1.9·10⁻⁴ for η=1. Fix: use the DDPM posterior mean for the σ̂ variant, as the official DDIM `ddpm_steps` does; afterwards max |Δ| = 2.7·10⁻⁴.
2. **Misleading IS comparison (AI-introduced, caught when reading the table).** The first summary table reported IS at the *largest N per setting*, mixing N=10k (S ≤ 100) with N=2k (S=1000). That made S=1000 look *worse* than S=100 (7.84 vs. 8.39). IS is also N-dependent (real data: 8.93 @1k vs. 10.96 @10k). Fixed by reporting IS at the common N=2k.
3. **Unverified paper numbers.** The AI initially filled in the DDIM Table 1 values from memory and flagged them as unverified. They were later checked against the paper and are correct.
4. **Silent notebook failure (environment, not code).** A Colab "Run all" showed every cell checked, but nothing was written to Drive (the runtime had been reset). Diagnosed by listing the Drive folder and inspecting the saved `.ipynb` (no execution counts). Lesson: verify artefacts on disk, not checkmarks.

---

**Reproduction.** See `README.md`. Figures and tables: `python src/make_report_figures.py`. Raw results: `results/colab_slot1/`, `results/kaggle/`.
