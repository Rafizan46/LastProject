"""Phase-1 environment audit: writes results/env_audit.txt (paste into the report)."""
import os
import platform
import shutil
import subprocess
import sys

import torch


def run(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"<{e}>"


def main(out="results/env_audit.txt"):
    lines = [
        f"python      : {sys.version.split()[0]}",
        f"platform    : {platform.platform()}",
        f"torch       : {torch.__version__}",
        f"cuda (torch): {torch.version.cuda}",
        f"cudnn       : {torch.backends.cudnn.version()}",
        f"gpu         : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}",
    ]
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        lines.append(f"vram        : {props.total_memory / 1e9:.1f} GB, capability {props.major}.{props.minor}")
    for pkg in ["torchvision", "diffusers", "torch_fidelity", "numpy"]:
        try:
            mod = __import__(pkg)
            lines.append(f"{pkg:12s}: {mod.__version__}")
        except Exception:  # noqa: BLE001
            lines.append(f"{pkg:12s}: not installed")
    total, used, free = shutil.disk_usage(".")
    lines.append(f"disk free   : {free / 1e9:.1f} GB")
    lines.append("nvcc        : " + (run("nvcc --version | tail -1") or "n/a"))
    lines.append("nvidia-smi  :\n" + (run("nvidia-smi") or "n/a"))
    text = "\n".join(lines)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
