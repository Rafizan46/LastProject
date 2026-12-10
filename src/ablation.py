"""Mandatory G1 ablation: FID / IS / wall-clock vs. number of sampling steps, DDPM vs. DDIM.

For every (sampler, steps) pair it generates N samples (saved as a uint8 .npz so a
killed Colab session can resume), times the sampling, and computes FID/IS against
CIFAR-10 train statistics with torch-fidelity. Optionally also reports FID on
smaller subsets (e.g. 1k vs 10k) to show the sample-size bias of FID.

Samplers:
  ddim      eta = 0                 (Song et al. 2021, deterministic)
  ddpm      eta = 1                 (DDPM posterior, strided; DDIM Table 1 "eta=1" row)
  ddpm_hat  sigma_hat               (DDIM Table 1 "sigma-hat" row; = original DDPM at S=1000)

Examples:
  # official DDPM weights (faithful replication of DDIM Table 1)
  python src/ablation.py --model hf:google/ddpm-cifar10-32 --n 10000 --out results/pretrained
  # your own Colab-trained surrogate
  python src/ablation.py --model runs/small/ckpt.pt --n 10000 --out results/small
"""
import argparse
import csv
import os
import time

import numpy as np
import torch

from diffusion import GaussianDiffusion
from utils import get_device, load_model_for_sampling, save_grid, to_uint8

SAMPLERS = {
    "ddim": dict(eta=0.0, variance="eta"),
    "ddpm": dict(eta=1.0, variance="eta"),
    "ddpm_hat": dict(eta=1.0, variance="hat", clip_x0=True),  # official ddpm_steps clamps x0
}


class NpzDataset(torch.utils.data.Dataset):
    """Feeds uint8 CHW tensors to torch-fidelity."""

    def __init__(self, arr):
        self.arr = arr

    def __len__(self):
        return len(self.arr)

    def __getitem__(self, i):
        return torch.from_numpy(self.arr[i]).permute(2, 0, 1).contiguous()


def generate(model, diff, sampler, steps, n, bs, seed, device, amp, skip_type, path):
    """Generate n images; resumes from a partial .npz. Returns (images, seconds_per_image)."""
    done, imgs, secs = 0, [], 0.0
    if os.path.exists(path):
        z = np.load(path)
        imgs, secs = [z["images"]], float(z["seconds"])
        done = len(z["images"])
    while done < n:
        b = min(bs, n - done)
        g = torch.Generator(device=device).manual_seed(seed + done)  # deterministic per batch
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        x = diff.sample(model, (b, 3, 32, 32), steps=steps, skip_type=skip_type, generator=g,
                        device=device, amp=amp, **SAMPLERS[sampler])
        if device == "cuda":
            torch.cuda.synchronize()
        secs += time.time() - t0
        imgs.append(to_uint8(x))
        done += b
        all_imgs = np.concatenate(imgs)
        imgs = [all_imgs]
        np.savez(path + ".tmp.npz", images=all_imgs, seconds=secs)
        os.replace(path + ".tmp.npz", path)
        print(f"  {sampler} S={steps}: {done}/{n} images, {secs / done * 1000:.1f} ms/img")
    return np.concatenate(imgs)[:n], secs / done


def fid_is(images, device):
    import torch_fidelity
    m = torch_fidelity.calculate_metrics(input1=NpzDataset(images), input2="cifar10-train",
                                         cuda=device == "cuda", fid=True, isc=True, verbose=False)
    return m["frechet_inception_distance"], m["inception_score_mean"], m["inception_score_std"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="hf:google/ddpm-cifar10-32 or path/to/ckpt.pt")
    p.add_argument("--samplers", default="ddpm,ddim")
    p.add_argument("--steps", default="1000,100,50,20")
    p.add_argument("--n", type=int, default=10000, help="samples per setting (paper: 50000)")
    p.add_argument("--fid-subsets", default="1000", help="extra FID on first-k subsets, e.g. 1000,5000")
    p.add_argument("--batch-size", type=int, default=500)
    p.add_argument("--skip-type", default="uniform", choices=["uniform", "quad"])
    p.add_argument("--amp", action="store_true", help="fp16 sampling (faster on T4; note in report)")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--out", default="results/ablation")
    args = p.parse_args()

    device = get_device()
    os.makedirs(args.out, exist_ok=True)
    model = load_model_for_sampling(args.model, device)
    diff = GaussianDiffusion(device=device)
    subsets = [int(s) for s in args.fid_subsets.split(",") if s]

    csv_path = os.path.join(args.out, "ablation.csv")
    done_keys = set()
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            done_keys = {(r["sampler"], int(r["steps"]), int(r["n_fid"])) for r in csv.DictReader(f)}
    new = not os.path.exists(csv_path)
    f = open(csv_path, "a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(["sampler", "steps", "n_fid", "fid", "is_mean", "is_std", "ms_per_img",
                    "sec_per_64_grid", "skip_type", "amp", "model"])

    for sampler in args.samplers.split(","):
        for steps in [int(s) for s in args.steps.split(",")]:
            todo = [k for k in sorted(set(subsets + [args.n])) if k <= args.n
                    and (sampler, steps, k) not in done_keys]
            if not todo:
                print(f"skip {sampler} S={steps} (already in csv)")
                continue
            path = os.path.join(args.out, f"samples_{sampler}_S{steps}.npz")
            imgs, spi = generate(model, diff, sampler, steps, args.n, args.batch_size, args.seed,
                                 device, args.amp, args.skip_type, path)
            save_grid(torch.from_numpy(imgs[:64]).permute(0, 3, 1, 2).float() / 127.5 - 1,
                      os.path.join(args.out, f"grid_{sampler}_S{steps}.png"))
            for k in todo:
                fid, ism, iss = fid_is(imgs[:k], device)
                print(f"{sampler} S={steps} N={k}: FID {fid:.2f} IS {ism:.2f}±{iss:.2f}")
                w.writerow([sampler, steps, k, f"{fid:.3f}", f"{ism:.3f}", f"{iss:.3f}",
                            f"{spi * 1000:.2f}", f"{spi * 64:.2f}", args.skip_type, args.amp, args.model])
                f.flush()
    f.close()
    print("results in", csv_path)


if __name__ == "__main__":
    main()
