# Reproducibility Report — Track G1: DDPM & DDIM on CIFAR-10

**Name / NIM:** …  **Repository:** …  **Notebook:** …

## 1. Paper Claim Summary

| | DDPM (Ho et al., 2020) | DDIM (Song et al., 2021) |
| :--- | :--- | :--- |
| Target | Table 1: CIFAR-10 unconditional FID 3.17, IS 9.46 | Table 1: CIFAR-10 FID vs. S ∈ {10, 20, 50, 100, 1000} for η ∈ {0, 0.2, 0.5, 1} and σ̂ |
| Model | U-Net, 35.7M params, ch 128, mult (1,2,2,2), attn @16×16, dropout 0.1 | Same pretrained DDPM model (no retraining) |
| Training | T=1000, linear β 1e-4→0.02, Adam 2e-4, batch 128, 800k steps, EMA 0.9999, TPU v3-8 | — |
| Eval | 50k samples, TF Inception FID vs. train set | 50k samples |

Paper numbers I am comparing against (verify each against the PDF):

| S | 10 | 20 | 50 | 100 | 1000 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| DDIM η=0 | 13.36 | 6.84 | 4.67 | 4.16 | 4.04 |
| η=1 | 41.07 | 18.36 | 8.01 | 5.78 | 4.73 |
| σ̂ | 367.43 | 133.37 | 32.72 | 9.99 | 3.17 |

## 2. Environment & Implementation Gap Analysis

- Accelerator / VRAM / PyTorch / CUDA: *(paste `results/env_audit.txt`)*
- Gaps found:
  - Training budget: paper config measured at … ms/step on T4 → 800k steps ≈ … h vs. Colab session limit (~12 h, with GPU quota).
  - FID implementation (torch-fidelity vs. TF) and N samples (… vs. 50k).
  - Timestep spacing for DDIM (uniform vs. quadratic) — not stated in the paper's main text; official code uses quadratic for CIFAR-10.
  - fp16 sampling.
  - *(anything else you discover)*

## 3. Replication Results

### 3a. Experiment A — official DDPM weights

| Sampler | S | Paper FID | Our FID (N=…) | Our FID (N=1k) | IS | ms / img |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| DDIM η=0 | 1000 | 4.04 | | | | |
| … | | | | | | |

### 3b. Experiment B — scaled-down training (surrogate)

| Model | Params | Steps | GPU-hours | FID (DDIM S=100) | FID (DDPM S=1000) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Paper | 35.7M | 800k | ~10.6 h TPU v3-8 | 4.16 | 3.17 |
| Ours (small) | 8.95M | … | … | | |

Root-cause evidence: step-time log, `max_memory_allocated`, extrapolation, training curve (`results/figures/train_curve.png`).

## 4. Diagnostic & Ablation Study (S = 1000 → 100 → 50 → 20, DDPM vs. DDIM)

- Figure: `results/figures/fid_and_time_vs_steps.png`
- Sample grids per setting: `results/*/grid_<sampler>_S<steps>.png`
- FID sample-size bias: `results/figures/fid_sample_size.csv`
- Discussion: why DDIM degrades gracefully while DDPM (η=1) collapses at small S; why time scales linearly in S.

## 5. AI Coding Tool Audit

- Tools used: …
- Tasks accelerated: (1) … (2) … (3) …
- Bug caught: the first version of the σ̂ ("ddpm_hat") sampler plugged σ̂ into the DDIM Eq. (12) mean
  `sqrt(a_prev)·x0 + sqrt(1 − a_prev − σ²)·ε`. This is not the DDPM posterior mean, and
  `1 − a_prev − σ̂²` can go negative (silently clamped to 0). `src/smoke_test.py` compares the sampler at S=T with
  DDPM Algorithm 2 under identical noise: max |diff| was 2.2e-2 (vs. 1.9e-4 for η=1). Fixed by using the DDPM
  posterior mean for the σ̂ variant (as in the official DDIM `ddpm_steps`), after which max |diff| = 2.7e-4.
  *(add any further issues you hit on Colab)*
