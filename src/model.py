"""DDPM U-Net for 32x32 images (Ho et al., 2020, Appendix B).

Paper CIFAR-10 config ("paper"): ch=128, ch_mult=(1,2,2,2), 2 res blocks per level,
self-attention at 16x16, dropout=0.1  -> ~35.7M parameters.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim):
    """Sinusoidal embedding, as in the official TF implementation."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / (half - 1))
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


def norm(ch):
    return nn.GroupNorm(32, ch)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, temb_ch, dropout):
        super().__init__()
        self.norm1 = norm(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.temb_proj = nn.Linear(temb_ch, out_ch)
        self.norm2 = norm(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)  # zero-init last conv (residual starts as identity)
        nn.init.zeros_(self.conv2.bias)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb_proj(F.silu(temb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return self.skip(x) + h


class AttnBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.norm = norm(ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        b, c, hh, ww = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, c, hh * ww).unbind(1)
        # (b, c, n) -> (b, n, c) for scaled_dot_product_attention with one head
        h = F.scaled_dot_product_attention(q.transpose(1, 2)[:, None], k.transpose(1, 2)[:, None],
                                           v.transpose(1, 2)[:, None])[:, 0]
        h = h.transpose(1, 2).reshape(b, c, hh, ww)
        return x + self.proj(h)


class UNet(nn.Module):
    def __init__(self, ch=128, ch_mult=(1, 2, 2, 2), num_res_blocks=2, attn_res=(16,),
                 dropout=0.1, img_res=32, in_ch=3):
        super().__init__()
        self.ch = ch
        temb_ch = ch * 4
        self.temb = nn.Sequential(nn.Linear(ch, temb_ch), nn.SiLU(), nn.Linear(temb_ch, temb_ch))
        self.conv_in = nn.Conv2d(in_ch, ch, 3, padding=1)

        # Down path
        self.down = nn.ModuleList()
        skip_chs = [ch]
        cur_ch, res = ch, img_res
        for i, mult in enumerate(ch_mult):
            out_ch = ch * mult
            for _ in range(num_res_blocks):
                blocks = [ResBlock(cur_ch, out_ch, temb_ch, dropout)]
                if res in attn_res:
                    blocks.append(AttnBlock(out_ch))
                self.down.append(nn.ModuleList(blocks))
                cur_ch = out_ch
                skip_chs.append(cur_ch)
            if i != len(ch_mult) - 1:
                self.down.append(nn.Conv2d(cur_ch, cur_ch, 3, stride=2, padding=1))
                res //= 2
                skip_chs.append(cur_ch)

        # Middle
        self.mid1 = ResBlock(cur_ch, cur_ch, temb_ch, dropout)
        self.mid_attn = AttnBlock(cur_ch)
        self.mid2 = ResBlock(cur_ch, cur_ch, temb_ch, dropout)

        # Up path
        self.up = nn.ModuleList()
        for i, mult in reversed(list(enumerate(ch_mult))):
            out_ch = ch * mult
            for _ in range(num_res_blocks + 1):
                blocks = [ResBlock(cur_ch + skip_chs.pop(), out_ch, temb_ch, dropout)]
                if res in attn_res:
                    blocks.append(AttnBlock(out_ch))
                self.up.append(nn.ModuleList(blocks))
                cur_ch = out_ch
            if i != 0:
                self.up.append(nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                                             nn.Conv2d(cur_ch, cur_ch, 3, padding=1)))
                res *= 2
        assert not skip_chs

        self.norm_out = norm(cur_ch)
        self.conv_out = nn.Conv2d(cur_ch, in_ch, 3, padding=1)
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    def forward(self, x, t):
        temb = self.temb(timestep_embedding(t, self.ch))
        h = self.conv_in(x)
        hs = [h]
        for layer in self.down:
            if isinstance(layer, nn.ModuleList):
                h = layer[0](h, temb)
                for extra in layer[1:]:
                    h = extra(h)
            else:
                h = layer(h)
            hs.append(h)
        h = self.mid2(self.mid_attn(self.mid1(h, temb)), temb)
        for layer in self.up:
            if isinstance(layer, nn.ModuleList):
                h = layer[0](torch.cat([h, hs.pop()], dim=1), temb)
                for extra in layer[1:]:
                    h = extra(h)
            else:
                h = layer(h)
        return self.conv_out(F.silu(self.norm_out(h)))


CONFIGS = {
    # Ho et al. 2020, CIFAR-10 (35.7M params)
    "paper": dict(ch=128, ch_mult=(1, 2, 2, 2), num_res_blocks=2, attn_res=(16,), dropout=0.1),
    # Scaled-down surrogate for a free Colab/Kaggle T4 budget (~9M params)
    "small": dict(ch=64, ch_mult=(1, 2, 2, 2), num_res_blocks=2, attn_res=(16,), dropout=0.1),
    # Smoke test only
    "tiny": dict(ch=32, ch_mult=(1, 2), num_res_blocks=1, attn_res=(16,), dropout=0.0),
}


class HFUNetWrapper(nn.Module):
    """Wraps the official DDPM CIFAR-10 weights (google/ddpm-cifar10-32, converted
    from Ho et al.'s TF checkpoint) so it has the same (x, t) -> eps interface."""

    def __init__(self, repo_id="google/ddpm-cifar10-32"):
        super().__init__()
        from diffusers import UNet2DModel
        self.net = UNet2DModel.from_pretrained(repo_id)

    def forward(self, x, t):
        return self.net(x, t).sample


def build_model(name):
    if name.startswith("hf:"):
        return HFUNetWrapper(name[3:])
    return UNet(**CONFIGS[name])


def count_params(model):
    return sum(p.numel() for p in model.parameters())
