"""Gaussian diffusion: DDPM training loss + DDPM / DDIM samplers.

Notation follows Song et al. (DDIM, ICLR 2021), Eq. (12):
    x_{t-1} = sqrt(a_{t-1}) * x0_pred
            + sqrt(1 - a_{t-1} - sigma_t^2) * eps_theta
            + sigma_t * z
    sigma_t(eta) = eta * sqrt((1 - a_{t-1}) / (1 - a_t)) * sqrt(1 - a_t / a_{t-1})
where a_t is alpha-bar (cumulative product).

  eta = 0         -> DDIM (deterministic)
  eta = 1         -> DDPM posterior (sigma^2 = beta-tilde), works on any sub-sequence
  variance="hat"  -> DDPM posterior mean with sigma_hat^2 = 1 - a_t / a_{t-1} (larger variance,
                     the "sigma-hat" row of DDIM Table 1; = original DDPM with sigma^2 = beta_t at S=T)
"""
import numpy as np
import torch
import torch.nn.functional as F


class GaussianDiffusion:
    def __init__(self, T=1000, beta_start=1e-4, beta_end=0.02, device="cpu"):
        self.T = T
        betas = np.linspace(beta_start, beta_end, T, dtype=np.float64)  # linear schedule (DDPM)
        alphas_cumprod = np.cumprod(1.0 - betas)
        self.betas = torch.tensor(betas, dtype=torch.float32, device=device)
        self.alphas_cumprod = torch.tensor(alphas_cumprod, dtype=torch.float32, device=device)
        self._ac64 = alphas_cumprod  # keep float64 copy for sampler coefficients

    # ---------------- training ----------------
    def q_sample(self, x0, t, noise):
        a = self.alphas_cumprod[t].view(-1, 1, 1, 1)
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    def loss(self, model, x0):
        """L_simple from DDPM Eq. (14)."""
        t = torch.randint(0, self.T, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        return F.mse_loss(model(self.q_sample(x0, t, noise), t), noise)

    # ---------------- sampling ----------------
    def timesteps(self, steps, skip_type="uniform"):
        """Sub-sequence tau of [0, T-1] (DDIM Sec. 4.2 / Appendix D.2)."""
        if steps >= self.T:
            return np.arange(self.T)
        if skip_type == "uniform":
            seq = np.arange(0, self.T, self.T // steps)[:steps]
        elif skip_type == "quad":  # used by the official DDIM code for CIFAR-10
            seq = (np.linspace(0, np.sqrt(self.T * 0.8), steps) ** 2).astype(int)
            seq = np.unique(seq)
        else:
            raise ValueError(skip_type)
        return seq

    @torch.no_grad()
    def sample(self, model, shape, steps=1000, eta=0.0, variance="eta", skip_type="uniform",
               clip_x0=False, generator=None, device="cpu", amp=False):
        """Generalized sampler. Returns images in [-1, 1].

        variance: "eta" uses sigma(eta); "hat" uses sigma_hat (ignores eta).
        """
        seq = self.timesteps(steps, skip_type)
        x = torch.randn(shape, generator=generator, device=device)
        prev_seq = np.concatenate([[-1], seq[:-1]])
        for t, t_prev in zip(reversed(seq), reversed(prev_seq)):
            a_t = self._ac64[t]
            a_prev = self._ac64[t_prev] if t_prev >= 0 else 1.0
            tt = torch.full((shape[0],), int(t), device=device, dtype=torch.long)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp and device != "cpu"):
                eps = model(x, tt)
            eps = eps.float()

            x0 = (x - np.sqrt(1 - a_t) * eps) / np.sqrt(a_t)
            if clip_x0:
                x0 = x0.clamp(-1, 1)
                # re-derive eps consistent with clipped x0
                eps = (x - np.sqrt(a_t) * x0) / np.sqrt(1 - a_t)

            if variance == "hat":
                # DDPM posterior mean over the (possibly strided) step with variance beta' = 1 - a_t/a_prev,
                # as in the official DDIM repo's `ddpm_steps`. NOTE: plugging sigma_hat into the DDIM
                # Eq. (12) mean is *wrong* (1 - a_prev - sigma^2 can go negative) -- caught by smoke_test.
                beta_s = 1 - a_t / a_prev
                sigma = np.sqrt(beta_s)
                x = (np.sqrt(a_prev) * beta_s / (1 - a_t)) * x0 \
                    + (np.sqrt(1 - beta_s) * (1 - a_prev) / (1 - a_t)) * x
            else:
                sigma = eta * np.sqrt((1 - a_prev) / (1 - a_t)) * np.sqrt(1 - a_t / a_prev)
                dir_coef = np.sqrt(max(1 - a_prev - sigma ** 2, 0.0))
                x = np.sqrt(a_prev) * x0 + dir_coef * eps
            if t_prev >= 0 and sigma > 0:
                x = x + sigma * torch.randn(shape, generator=generator, device=device)
        return x.clamp(-1, 1)

    @torch.no_grad()
    def sample_ddpm_ancestral(self, model, shape, var_type="beta", generator=None, device="cpu", amp=False):
        """Original DDPM Algorithm 2 (always T steps). var_type: 'beta' (sigma^2=beta_t)
        or 'beta_tilde' (posterior variance). Kept as a cross-check of `sample`."""
        betas = self.betas.double().cpu().numpy()
        ac = self._ac64
        x = torch.randn(shape, generator=generator, device=device)
        for t in reversed(range(self.T)):
            tt = torch.full((shape[0],), t, device=device, dtype=torch.long)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp and device != "cpu"):
                eps = model(x, tt)
            eps = eps.float()
            mean = (x - betas[t] / np.sqrt(1 - ac[t]) * eps) / np.sqrt(1 - betas[t])
            if t > 0:
                if var_type == "beta":
                    var = betas[t]
                else:
                    var = betas[t] * (1 - ac[t - 1]) / (1 - ac[t])
                x = mean + np.sqrt(var) * torch.randn(shape, generator=generator, device=device)
            else:
                x = mean
        return x.clamp(-1, 1)
