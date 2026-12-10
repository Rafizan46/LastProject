"""Plot FID vs. steps and sampling time vs. steps from ablation.csv files.

  python src/plot_results.py results/pretrained/ablation.csv results/small/ablation.csv
"""
import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd

PAPER_DDIM_TABLE1 = {  # Song et al. 2021, Table 1, CIFAR-10 FID (50k samples). Verify against the PDF.
    "ddim": {10: 13.36, 20: 6.84, 50: 4.67, 100: 4.16, 1000: 4.04},
    "ddpm": {10: 41.07, 20: 18.36, 50: 8.01, 100: 5.78, 1000: 4.73},
    "ddpm_hat": {10: 367.43, 20: 133.37, 50: 32.72, 100: 9.99, 1000: 3.17},
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csvs", nargs="+")
    p.add_argument("--out", default="results/figures")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = pd.concat([pd.read_csv(c).assign(run=os.path.basename(os.path.dirname(c))) for c in args.csvs])
    nmax = df.groupby("run")["n_fid"].transform("max")
    main_df = df[df.n_fid == nmax]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for (run, sampler), g in main_df.groupby(["run", "sampler"]):
        g = g.sort_values("steps")
        axes[0].plot(g.steps, g.fid, "o-", label=f"{run} / {sampler}")
        axes[1].plot(g.steps, g.sec_per_64_grid, "o-", label=f"{run} / {sampler}")
    for sampler, d in PAPER_DDIM_TABLE1.items():
        if sampler in set(main_df.sampler):
            axes[0].plot(list(d), list(d.values()), "k--", alpha=0.4, lw=1)
            axes[0].annotate(f"paper {sampler}", (20, d[20]), fontsize=7, alpha=0.6)
    axes[0].set(xscale="log", yscale="log", xlabel="sampling steps S", ylabel="FID (lower is better)",
                title="FID vs. steps")
    axes[1].set(xscale="log", yscale="log", xlabel="sampling steps S", ylabel="seconds per 64 images",
                title="Wall-clock sampling time")
    for a in axes:
        a.grid(alpha=0.3, which="both")
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fid_and_time_vs_steps.png"), dpi=150)

    # FID sample-size bias (1k vs N)
    if df.n_fid.nunique() > 1:
        piv = df.pivot_table(index=["run", "sampler", "steps"], columns="n_fid", values="fid")
        piv.to_csv(os.path.join(args.out, "fid_sample_size.csv"))
        print(piv)

    table = main_df.pivot_table(index=["run", "sampler"], columns="steps", values="fid")
    table.to_csv(os.path.join(args.out, "fid_table.csv"))
    try:
        table.to_markdown(os.path.join(args.out, "fid_table.md"))
    except ImportError:  # needs `tabulate`
        pass
    print(table)
    print("saved figures to", args.out)


if __name__ == "__main__":
    main()
