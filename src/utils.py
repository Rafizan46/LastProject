import os
import random

import numpy as np
import torch
import torchvision


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_uint8(x):
    """[-1, 1] float -> uint8 HWC numpy."""
    x = ((x + 1) * 127.5).round().clamp(0, 255).to(torch.uint8)
    return x.permute(0, 2, 3, 1).cpu().numpy()


def save_grid(x, path, nrow=8):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torchvision.utils.save_image((x + 1) / 2, path, nrow=nrow)


def load_model_for_sampling(spec, device):
    """spec: 'hf:google/ddpm-cifar10-32' or a path to ckpt.pt from train.py (EMA weights; add ':raw' for raw)."""
    from model import build_model
    if spec.startswith("hf:"):
        return build_model(spec).to(device).eval()
    # append ':raw' to the path to sample with the raw (non-EMA) weights, e.g. runs/small/ckpt.pt:raw
    which = "model" if spec.endswith(":raw") else "ema"
    spec = spec[:-4] if which == "model" else spec
    ck = torch.load(spec, map_location=device)
    model = build_model(ck["config"])
    model.load_state_dict(ck[which])
    print(f"loaded {which} weights from {spec} (step {ck['step']})")
    return model.to(device).eval()
