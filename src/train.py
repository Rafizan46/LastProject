"""Train an unconditional DDPM on CIFAR-10 (Ho et al., 2020).

Paper hyper-parameters: Adam lr=2e-4, batch 128, 800k steps, warmup 5000,
grad-clip 1.0, EMA 0.9999, random horizontal flip, T=1000, linear betas.

Colab sessions die, so this script checkpoints every --ckpt-every steps and
resumes automatically from <out>/ckpt.pt. Put --out on Google Drive.

Example:
  python src/train.py --config small --steps 100000 --out /content/drive/MyDrive/g1/small
"""
import argparse
import copy
import csv
import os
import time

import torch
import torchvision
import torchvision.transforms as T

from diffusion import GaussianDiffusion
from model import build_model, count_params
from utils import get_device, seed_everything, save_grid


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="small", choices=["paper", "small", "tiny"])
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=5000)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.9999)
    p.add_argument("--amp", action="store_true", help="fp16 mixed precision (T4/P100)")
    p.add_argument("--data", default="./data")
    p.add_argument("--out", default="./runs/small")
    p.add_argument("--ckpt-every", type=int, default=2000)
    p.add_argument("--sample-every", type=int, default=10000)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--max-minutes", type=float, default=0,
                   help="stop cleanly (with checkpoint) after N minutes; 0 = no limit")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=2)
    return p.parse_args()


def infinite_loader(loader):
    while True:
        for x, _ in loader:
            yield x


def main():
    args = parse_args()
    device = get_device()
    seed_everything(args.seed)
    os.makedirs(args.out, exist_ok=True)

    tf = T.Compose([T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
    ds = torchvision.datasets.CIFAR10(args.data, train=True, download=True, transform=tf)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                                         num_workers=args.workers, pin_memory=device == "cuda")
    data = infinite_loader(loader)

    model = build_model(args.config).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    print(f"config={args.config} params={count_params(model) / 1e6:.2f}M device={device}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device == "cuda")
    diff = GaussianDiffusion(device=device)

    step = 0
    ckpt_path = os.path.join(args.out, "ckpt.pt")
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"]); step = ck["step"]
        torch.set_rng_state(ck["rng_cpu"])
        if device == "cuda" and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(ck["rng_cuda"])
        print(f"resumed from step {step}")

    def save():
        torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
                        sched=sched.state_dict(), scaler=scaler.state_dict(), step=step,
                        config=args.config, args=vars(args), rng_cpu=torch.get_rng_state(),
                        rng_cuda=torch.cuda.get_rng_state() if device == "cuda" else None),
                   ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)  # atomic: a killed session never leaves a broken file

    log_path = os.path.join(args.out, "train_log.csv")
    new_log = not os.path.exists(log_path)
    logf = open(log_path, "a", newline="")
    log = csv.writer(logf)
    if new_log:
        log.writerow(["step", "loss", "lr", "sec_per_step", "max_mem_gb"])

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    t_win, loss_acc = time.time(), 0.0
    model.train()
    while step < args.steps:
        x = next(data).to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=args.amp and device == "cuda"):
            loss = diff.loss(model, x)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(opt)
        scaler.update()
        sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - args.ema_decay)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)
        step += 1
        loss_acc += loss.item()

        if step % args.log_every == 0:
            if device == "cuda":
                torch.cuda.synchronize()
            sps = (time.time() - t_win) / args.log_every
            mem = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
            log.writerow([step, loss_acc / args.log_every, sched.get_last_lr()[0], sps, mem])
            logf.flush()
            eta_h = sps * (args.steps - step) / 3600
            print(f"step {step} loss {loss_acc / args.log_every:.4f} {sps * 1000:.0f} ms/step "
                  f"mem {mem:.2f}GB | ETA {eta_h:.1f}h | 800k-step extrapolation {sps * 800_000 / 3600:.1f}h")
            t_win, loss_acc = time.time(), 0.0
        if step % args.ckpt_every == 0:
            save()
        if step % args.sample_every == 0:
            g = torch.Generator(device=device).manual_seed(0)
            imgs = diff.sample(ema, (64, 3, 32, 32), steps=100, eta=0.0, generator=g, device=device, amp=args.amp)
            save_grid(imgs, os.path.join(args.out, f"samples_{step:07d}.png"))
        if args.max_minutes and (time.time() - t_start) / 60 > args.max_minutes:
            print("time budget reached, saving and exiting")
            break
    save()
    logf.close()
    print("done at step", step)


if __name__ == "__main__":
    main()
