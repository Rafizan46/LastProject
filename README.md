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
| `src/make_report_figures.py` | Builds the report's figures and tables from `results/kaggle_full/` into `results/figures/` |
| `src/build_report_pdf.py` | Builds `report.pdf` from `report.md` (needs `markdown` and Chrome or Edge) |
| `notebooks/G1_kaggle_full.ipynb` | **The notebook for this report.** One Kaggle run (T4 ×2) of everything: full sweep, cost probe, surrogate training + sweep, diagnostics D1–D3 |
| `results/kaggle_full/` | Raw CSVs, logs and sample grids from that run; `results/figures/` holds the report figures |
| `notebooks/earlier_runs/`, `results/earlier_runs/` | Earlier partial runs (Colab, then Kaggle) made before the Colab GPU quota ran out. Same seeds, same FIDs as the final run; kept only for the record |
| `report.md`, `report.pdf` | The 6-page reproducibility report |

## Two experiments

- **A. Replication on the sampling side.** The authors' trained CIFAR-10 DDPM weights are loaded into our sampler to reproduce DDIM Table 1 (FID vs. S). No training is involved, so gaps come from sampling, evaluation (N samples, FID implementation, fp16, timestep spacing) or the checkpoint itself.
- **B. Training cost (root cause).** The paper trains 35.7M params for 800k steps at batch 128 on a TPU v3-8 (~10.6 h). A 500-step probe of the paper config measures T4 step time and VRAM and extrapolates the 800k-step cost (about 140 h). A scaled-down `small` model (8.95M params) was trained for 100 min (22k steps) and swept with DDIM/DDPM. Its EMA 0.9999 weights are unusable after so few steps, so the sweep uses the raw weights (`ckpt.pt:raw`, see `report.md` §3b).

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
python src/ablation.py --model runs/small/ckpt.pt:raw --samplers ddim,ddpm --steps 100,50,20,10 \
    --n 10000 --fid-subsets 1000,2000 --amp --out results/small

# Diagnostics D1–D3 (real-data FID, fp32 vs fp16, quadratic spacing): see notebooks/G1_kaggle_full.ipynb
python src/ablation.py --model hf:google/ddpm-cifar10-32 --samplers ddim --steps 50 --n 2000 --fid-subsets 1000 --out results/diag_fp32
python src/ablation.py --model hf:google/ddpm-cifar10-32 --samplers ddim --steps 20,10 --n 2000 --fid-subsets 1000 --skip-type quad --amp --out results/diag_quad

# Figures + tables used in report.md (reads results/kaggle_full)
python src/make_report_figures.py
```

**What was actually run:** everything in the report comes from one run of `notebooks/G1_kaggle_full.ipynb` on Kaggle (2× T4), with results in `results/kaggle_full/`. The surrogate sweep with raw weights is the notebook's last cell (`small_sweep_raw/`). Earlier partial runs are in `notebooks/earlier_runs/` and `results/earlier_runs/` and give the same FIDs.

Seeds: training `--seed 0`; sampling `--seed 1234` (each batch uses `seed + index`, so resumed runs produce identical images).

## Notes on fidelity to the papers

- Model is **unconditional** (both papers). The course demo script `generative-models/05_denoising_diffusion_model.py` is class-conditional with CFG and is *not* comparable to the papers' tables.
- FID is computed with `torch-fidelity` against CIFAR-10 train (50k). The papers used the TF Inception FID on 50k samples; we use fewer samples, which biases FID upward — quantified with `--fid-subsets`.
- DDIM timestep spacing: `--skip-type uniform` (default) or `quad` (used by the official DDIM code for CIFAR-10). Report which one you used.
- `--amp` (fp16) sampling is faster on T4; spot-check one setting without it and report the difference.

Weights: no model was trained to completion. Experiment A uses the public checkpoint [`google/ddpm-cifar10-32`](https://huggingface.co/google/ddpm-cifar10-32), downloaded automatically by `src/ablation.py`.
