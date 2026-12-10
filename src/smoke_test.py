"""Sanity checks (CPU ok, ~1 min). Run before spending GPU hours.

1. Paper U-Net has ~35.7M params (Ho et al. 2020 Table/App. B).
2. Generalized sampler with eta=1, S=T reproduces DDPM Algorithm 2 (sigma^2 = beta-tilde),
   and variance="hat", S=T reproduces DDPM with sigma^2 = beta, given identical noise.
3. DDIM (eta=0) is deterministic given x_T.
4. A few training steps reduce the loss on a fixed batch.
"""
import torch

from diffusion import GaussianDiffusion
from model import UNet, CONFIGS, count_params


def main():
    torch.manual_seed(0)
    n_paper = count_params(UNet(**CONFIGS["paper"]))
    n_small = count_params(UNet(**CONFIGS["small"]))
    print(f"[1] params: paper={n_paper / 1e6:.2f}M (expect ~35.7M), small={n_small / 1e6:.2f}M")
    assert 34e6 < n_paper < 37.5e6, "paper U-Net size mismatch"

    diff = GaussianDiffusion()
    model = UNet(**CONFIGS["tiny"]).eval()
    # give the zero-initialised output layer some weights so eps != 0
    torch.nn.init.normal_(model.conv_out.weight, std=0.02)
    shape = (2, 3, 32, 32)

    def run(fn, **kw):
        g = torch.Generator().manual_seed(42)
        return fn(model, shape, generator=g, **kw)

    a = run(diff.sample, steps=1000, eta=1.0)
    b = run(diff.sample_ddpm_ancestral, var_type="beta_tilde")
    err1 = (a - b).abs().max().item()
    c = run(diff.sample, steps=1000, variance="hat")
    d = run(diff.sample_ddpm_ancestral, var_type="beta")
    err2 = (c - d).abs().max().item()
    print(f"[2] eta=1 vs DDPM(beta_tilde) max|diff|={err1:.2e}; sigma_hat vs DDPM(beta) max|diff|={err2:.2e}")
    assert err1 < 1e-3 and err2 < 1e-3, "generalized sampler does not reduce to DDPM"

    e = run(diff.sample, steps=20, eta=0.0)
    f = run(diff.sample, steps=20, eta=0.0)
    print(f"[3] DDIM determinism max|diff|={(e - f).abs().max().item():.1e}; "
          f"timesteps(20)={diff.timesteps(20)[:5]}...{diff.timesteps(20)[-2:]}")
    assert torch.equal(e, f)

    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x0 = torch.rand(16, 3, 32, 32) * 2 - 1
    losses = []
    for _ in range(30):
        torch.manual_seed(1)  # same t / noise each step -> loss must fall
        loss = diff.loss(model, x0)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    print(f"[4] loss {losses[0]:.4f} -> {losses[-1]:.4f}")
    assert losses[-1] < losses[0]
    print("all smoke tests passed")


if __name__ == "__main__":
    main()
