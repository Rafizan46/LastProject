"""Build the report figures and tables from the final Kaggle run (results/kaggle_full).

  python src/make_report_figures.py      # reads results/kaggle_full, writes results/figures
"""
import json
import os

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import pandas as pd

from plot_results import PAPER_DDIM_TABLE1

R = "results"
OUT = os.path.join(R, "figures")
os.makedirs(OUT, exist_ok=True)

main = pd.concat([pd.read_csv(f"{R}/kaggle_full/pretrained/ablation.csv"),
                  pd.read_csv(f"{R}/kaggle_full/pretrained_S1000_ddim/ablation.csv"),
                  pd.read_csv(f"{R}/kaggle_full/pretrained_S1000_ddpm/ablation.csv")])
quad = pd.read_csv(f"{R}/kaggle_full/diag_quad/ablation.csv")
fp32 = pd.read_csv(f"{R}/kaggle_full/diag_fp32/ablation.csv")
d1 = {int(k): v for k, v in json.load(open(f"{R}/kaggle_full/d1_real_test_vs_train.json")).items()}
probe = pd.read_csv(f"{R}/kaggle_full/probe_paper_train_log.csv")
main.to_csv(f"{OUT}/all_pretrained_results.csv", index=False)

COL = {"ddim": "#1f77b4", "ddpm": "#d62728"}
LBL = {"ddim": "DDIM (η=0)", "ddpm": "DDPM (η=1)"}

# ---------- Fig 1: FID vs S at the common sample size N=2000 + paper (50k) ----------
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for s in ["ddim", "ddpm"]:
    g = main[(main.sampler == s) & (main.n_fid == 2000)].sort_values("steps")
    ax[0].plot(g.steps, g.fid, "o-", color=COL[s], label=f"{LBL[s]} — ours, N=2k")
    p = PAPER_DDIM_TABLE1[s]
    ax[0].plot(list(p), list(p.values()), "s--", color=COL[s], alpha=0.45, label=f"{LBL[s]} — paper, N=50k")
q = quad[quad.n_fid == 2000].sort_values("steps")
ax[0].plot(q.steps, q.fid, "^", color="#2ca02c", ms=8, label="DDIM quad spacing — ours, N=2k")
ax[0].axhline(d1[2000]["frechet_inception_distance"], color="gray", ls=":",
              label=f"real CIFAR-10 test, N=2k ({d1[2000]['frechet_inception_distance']:.1f})")
ax[0].set(xscale="log", xlabel="sampling steps S", ylabel="FID ↓", title="FID vs. sampling steps")
ax[0].set_xticks([10, 20, 50, 100, 1000]); ax[0].set_xticklabels([10, 20, 50, 100, 1000])
ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3)

t = main.drop_duplicates(["sampler", "steps"])
for s in ["ddim", "ddpm"]:
    g = t[t.sampler == s].sort_values("steps")
    ax[1].plot(g.steps, g.ms_per_img / 1000, "o-", color=COL[s], label=LBL[s])
ax[1].set(xscale="log", yscale="log", xlabel="sampling steps S", ylabel="seconds per image (T4, fp16, batch 500)",
          title="Wall-clock sampling cost")
ax[1].set_xticks([10, 20, 50, 100, 1000]); ax[1].set_xticklabels([10, 20, 50, 100, 1000])
ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3, which="both")
fig.tight_layout(); fig.savefig(f"{OUT}/fig1_fid_time_vs_steps.png", dpi=160); plt.close(fig)

# ---------- Fig 2: FID sample-size bias ----------
fig, ax = plt.subplots(figsize=(5.5, 4))
ns = sorted(d1)
ax.plot(ns, [d1[n]["frechet_inception_distance"] for n in ns], "ko-", label="real CIFAR-10 test images")
for s, st in [("ddim", 100), ("ddpm", 100), ("ddim", 10), ("ddpm", 10)]:
    g = main[(main.sampler == s) & (main.steps == st)].sort_values("n_fid")
    ax.plot(g.n_fid, g.fid, "o-", color=COL[s], alpha=1 if st == 100 else 0.5, label=f"{LBL[s]}, S={st}")
ax.set(xscale="log", xlabel="number of samples N used for FID", ylabel="FID vs. CIFAR-10 train",
       title="FID depends strongly on N")
ax.legend(fontsize=7); ax.grid(alpha=0.3, which="both")
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_fid_vs_sample_size.png", dpi=160); plt.close(fig)

# ---------- Fig 3: sample grids ----------
grids = [("DDIM S=10", f"{R}/kaggle_full/pretrained/grid_ddim_S10.png"), ("DDIM S=100", f"{R}/kaggle_full/pretrained/grid_ddim_S100.png"),
         ("DDIM S=1000", f"{R}/kaggle_full/pretrained_S1000_ddim/grid_ddim_S1000.png"),
         ("DDPM S=10", f"{R}/kaggle_full/pretrained/grid_ddpm_S10.png"), ("DDPM S=100", f"{R}/kaggle_full/pretrained/grid_ddpm_S100.png"),
         ("DDPM S=1000", f"{R}/kaggle_full/pretrained_S1000_ddpm/grid_ddpm_S1000.png")]
fig, axes = plt.subplots(2, 3, figsize=(10, 7))
for a, (title, path) in zip(axes.flat, grids):
    a.imshow(mpimg.imread(path)); a.set_title(title); a.axis("off")
fig.suptitle("Same seeds (same x_T) across settings — first 64 samples", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_sample_grids.png", dpi=150); plt.close(fig)

# ---------- Tables ----------
lines = []
tab = main.pivot_table(index=["sampler", "n_fid"], columns="steps", values="fid")
lines += ["## FID (official DDPM weights, uniform spacing, fp16)", tab.round(2).to_markdown(), ""]
tab_is = main[main.n_fid == 2000].pivot_table(index="sampler", columns="steps", values="is_mean")
lines += ["## IS (N=2000, common to all settings)", tab_is.round(2).to_markdown(), ""]
lines += ["## Time per image (ms)", t.pivot_table(index="sampler", columns="steps", values="ms_per_img").round(1).to_markdown(), ""]
lines += ["## D1 real data", pd.DataFrame(d1).T.round(3).to_markdown(), ""]
lines += ["## D2 fp32 vs fp16 (DDIM S=50)",
          pd.concat([fp32.assign(prec="fp32"), main[(main.sampler == "ddim") & (main.steps == 50)].assign(prec="fp16")])
          [["prec", "n_fid", "fid", "is_mean", "ms_per_img"]].to_markdown(index=False), ""]
lines += ["## D3 quad vs uniform (DDIM)",
          pd.concat([quad, main[(main.sampler == "ddim") & main.steps.isin([10, 20]) & main.n_fid.isin([1000, 2000])]])
          [["skip_type", "steps", "n_fid", "fid", "is_mean"]].sort_values(["steps", "n_fid", "skip_type"]).to_markdown(index=False), ""]
ms = probe.sec_per_step.iloc[1:].median() * 1000
lines += ["## 4a probe (paper config, T4, fp16, batch 128)",
          f"median {ms:.1f} ms/step, peak VRAM {probe.max_mem_gb.max():.2f} GB, "
          f"800k steps = {ms * 800_000 / 3.6e6:.1f} h"]
open(f"{OUT}/tables.md", "w", encoding="utf-8").write("\n".join(lines))
print("\n".join(lines))


# ---------- Fig 4: small surrogate trained from scratch (Kaggle full run) ----------
K = f"{R}/kaggle_full"
if os.path.exists(f"{K}/small_train_log.csv"):
    log = pd.read_csv(f"{K}/small_train_log.csv")
    raw = pd.read_csv(f"{K}/small_sweep_raw/ablation.csv")
    ema = pd.read_csv(f"{K}/small_sweep/ablation.csv")
    fig = plt.figure(figsize=(12, 7))
    a0 = fig.add_subplot(2, 2, 1)
    a0.plot(log.step, log.loss, color="k", lw=1)
    a0.set(yscale="log", xlabel="training step", ylabel="L_simple (log)",
           title=f"small U-Net (8.95M), {int(log.step.max())} steps in 100 min")
    a0.grid(alpha=0.3, which="both")
    a1 = fig.add_subplot(2, 2, 2)
    for s in ["ddim", "ddpm"]:
        g = raw[(raw.sampler == s) & (raw.n_fid == 2000)].sort_values("steps")
        a1.plot(g.steps, g.fid, "o-", color=COL[s], label=f"{LBL[s]}, raw weights")
        g = ema[(ema.sampler == s) & (ema.n_fid == 2000)].sort_values("steps")
        a1.plot(g.steps, g.fid, "x:", color=COL[s], alpha=0.5, label=f"{LBL[s]}, EMA 0.9999 weights")
    a1.set(xscale="log", yscale="log", xlabel="sampling steps S", ylabel="FID ↓ (N=2k)", title="Surrogate: FID vs. S")
    a1.set_xticks([10, 20, 50, 100]); a1.set_xticklabels([10, 20, 50, 100])
    a1.legend(fontsize=7); a1.grid(alpha=0.3, which="both")
    for i, (title, path) in enumerate([("raw weights, DDIM S=100", f"{K}/small_sweep_raw/grid_ddim_S100.png"),
                                       ("raw weights, DDPM S=100", f"{K}/small_sweep_raw/grid_ddpm_S100.png")]):
        a = fig.add_subplot(2, 4, 5 + i); a.imshow(mpimg.imread(path)); a.set_title(title, fontsize=9); a.axis("off")
    for i, (title, path) in enumerate([("raw weights, DDIM S=10", f"{K}/small_sweep_raw/grid_ddim_S10.png"),
                                       ("EMA weights, DDIM S=100", f"{K}/small_sweep/grid_ddim_S100.png")]):
        a = fig.add_subplot(2, 4, 7 + i); a.imshow(mpimg.imread(path)); a.set_title(title, fontsize=9); a.axis("off")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig4_surrogate.png", dpi=150); plt.close(fig)
    lines = ["## Surrogate FID (N=2000)",
             pd.concat([raw.assign(weights="raw"), ema.assign(weights="ema")])
             .query("n_fid == 2000").pivot_table(index=["weights", "sampler"], columns="steps", values="fid").round(2).to_markdown(),
             f"final loss (mean of last 10 logs) {log.loss.tail(10).mean():.4f}, "
             f"median {log.sec_per_step.iloc[1:].median() * 1000:.0f} ms/step, peak VRAM {log.max_mem_gb.max():.2f} GB"]
    with open(f"{OUT}/tables.md", "a", encoding="utf-8") as f:
        f.write("\n\n" + "\n".join(lines))
    print("\n".join(lines))
