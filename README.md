# IF5152 Reproducibility Project — Track G1: DDPM & DDIM on CIFAR-10

**Papers**
- DDPM — Ho, Jain & Abbeel, *Denoising Diffusion Probabilistic Models*, NeurIPS 2020 (Table 1: CIFAR-10 FID 3.17, IS 9.46)
- DDIM — Song, Meng & Ermon, *Denoising Diffusion Implicit Models*, ICLR 2021 (Table 1: CIFAR-10 FID vs. sampling steps S for η = 0, 0.2, 0.5, 1, σ̂)

**Mandatory ablation:** FID and wall-clock sampling time for S = 1000 → 100 → 50 → 20, DDPM vs. DDIM.

## What is in this repo

| Path | Purpose |
| :--- | :--- |
| `src/model.py` | DDPM U-Net (paper config 35.75M params; `small` 8.95M surrogate; `tiny` for tests) + wrapper for the official weights `google/ddpm-cifar10-32` |
| `src/diffusion.py` | Linear β schedule, L_simple loss, generalized DDIM/DDPM sampler (η, σ̂, uniform/quad timestep skipping), reference DDPM Algorithm 2 |
| `src/train.py` | Unconditional DDPM training with paper hyper-parameters, EMA, fp16, **auto-resume** + atomic checkpoints, step-time/VRAM log and 800k-step extrapolation |
| `src/ablation.py` | Steps × sampler sweep → samples (.npz, resumable), FID/IS (torch-fidelity vs. CIFAR-10 train), ms/img, FID at several sample sizes |
| `src/plot_results.py` | FID-vs-steps and time-vs-steps plots with the paper's numbers overlaid; FID sample-size table |
| `src/env_audit.py` | Phase-1 environment audit (GPU, VRAM, CUDA, versions, disk) |
| `src/smoke_test.py` | CPU sanity checks: param count, sampler reduces to DDPM at S=T, DDIM determinism, loss decreases |
| `notebooks/G1_ddpm_ddim_colab.ipynb` | End-to-end Colab notebook (T4) |
| `report.md` | Report skeleton (4–6 pages) |

## Two experiments

- **A. Faithful replication (sampling side).** Use the authors' trained CIFAR-10 DDPM weights and reproduce DDIM Table 1 (FID vs. S). Any gap is due to evaluation (N samples, FID implementation, fp16, timestep spacing), not training.
- **B. Training under the Colab budget (surrogate).** The paper trains 35.7M params for 800k steps at batch 128 on a TPU v3-8 (~10.6 h). We measure the real T4 step time/VRAM of the paper config, extrapolate the 800k-step cost, and train a scaled-down model (`small`) within budget, then re-run the same ablation.

## Reproduction commands

```bash
pip install -r requirements.txt

python src/env_audit.py                    # writes results/env_audit.txt
python src/smoke_test.py                   # ~1 min on CPU

# Experiment A — official weights
python src/ablation.py --model hf:google/ddpm-cifar10-32 --samplers ddim,ddpm --steps 100,50,20,10 \
    --n 10000 --fid-subsets 1000,2000 --amp --out results/pretrained
python src/ablation.py --model hf:google/ddpm-cifar10-32 --samplers ddim,ddpm --steps 1000 \
    --n 2000 --fid-subsets 1000 --amp --out results/pretrained

# Experiment B — cost probe of the paper model, then surrogate training (resumable)
python src/train.py --config paper --steps 500 --log-every 50 --amp --out runs/probe_paper
python src/train.py --config small --steps 100000 --amp --max-minutes 200 --out runs/small
python src/ablation.py --model runs/small/ckpt.pt --samplers ddim,ddpm --steps 100,50,20,10 \
    --n 10000 --fid-subsets 1000,2000 --amp --out results/small

# Diagnostics D1–D3 (real-data FID, fp32 vs fp16, quadratic spacing): see notebooks/G1_kaggle_remaining.ipynb
python src/ablation.py --model hf:google/ddpm-cifar10-32 --samplers ddim --steps 50 --n 2000 --fid-subsets 1000 --out results/diag_fp32
python src/ablation.py --model hf:google/ddpm-cifar10-32 --samplers ddim --steps 20,10 --n 2000 --fid-subsets 1000 --skip-type quad --amp --out results/diag_quad

# Figures + tables used in report.md (reads results/colab_slot1 and results/kaggle)
python src/make_report_figures.py
```

**What was actually run:** Experiment A with S ≤ 100 on Colab (`results/colab_slot1/`). After the Colab GPU quota ran out, S = 1000, the paper-model cost probe and D1–D3 ran on Kaggle (`results/kaggle/`). Both used a T4. The `small` surrogate was not trained (see `report.md` §3b).

Seeds: training `--seed 0`; sampling `--seed 1234` (each batch uses `seed + index`, so resumed runs produce identical images).

## Notes on fidelity to the papers

- Model is **unconditional** (both papers). The course demo script `generative-models/05_denoising_diffusion_model.py` is class-conditional with CFG and is *not* comparable to the papers' tables.
- FID is computed with `torch-fidelity` against CIFAR-10 train (50k). The papers used the TF Inception FID on 50k samples; we use fewer samples, which biases FID upward — quantified with `--fid-subsets`.
- DDIM timestep spacing: `--skip-type uniform` (default) or `quad` (used by the official DDIM code for CIFAR-10). Report which one you used.
- `--amp` (fp16) sampling is faster on T4; spot-check one setting without it and report the difference.

Trained weights: _(link Google Drive / Hugging Face here — do not commit `*.pt`)_
