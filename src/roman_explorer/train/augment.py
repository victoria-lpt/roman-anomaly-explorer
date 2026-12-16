"""Batch augmentations for contrastive training. Inputs are sigma-unit stamps (B, 1, H, W).

``physics`` augmentations only change what the instrument and survey could plausibly change
about an object: orientation (90° rotations, flips), sub-stamp position, depth (extra noise,
renormalised back to unit sigma), seeing (slight PSF blur) and overall brightness.

``standard`` augmentations follow the usual SimCLR recipe adapted to one channel (random
resized crops, intensity jitter, strong blur). They are the ablation: they can change apparent
size and structure, which for galaxies is part of what makes them unusual.

Both end with the shared asinh stretch, so the encoder always sees the same input scale.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from roman_explorer.data.transforms import ASINH_SCALE, ASINH_SOFTENING


def asinh_stretch(x: torch.Tensor) -> torch.Tensor:
    return torch.asinh(x / ASINH_SOFTENING) / ASINH_SCALE


def random_rot_flip(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    k = torch.randint(0, 4, (x.shape[0],), generator=g)
    out = x.clone()
    for r in range(1, 4):
        m = k == r
        if m.any():
            out[m] = torch.rot90(x[m], r, dims=(2, 3))
    flip = torch.rand(x.shape[0], generator=g) < 0.5
    out[flip] = out[flip].flip(3)
    return out


def random_shift(x: torch.Tensor, g: torch.Generator, max_shift: int = 2) -> torch.Tensor:
    b, _, h, w = x.shape
    p = max_shift
    padded = F.pad(x, (p, p, p, p), mode="reflect")
    dy = torch.randint(0, 2 * p + 1, (b,), generator=g)
    dx = torch.randint(0, 2 * p + 1, (b,), generator=g)
    return torch.stack([padded[i, :, dy[i] : dy[i] + h, dx[i] : dx[i] + w] for i in range(b)])


def gaussian_blur(x: torch.Tensor, sigma: torch.Tensor, size: int = 7) -> torch.Tensor:
    """Per-sample Gaussian blur (sigma in px, 0 = identity) via grouped convolution."""
    b = x.shape[0]
    r = torch.arange(size, dtype=x.dtype) - size // 2
    s = sigma.clamp(min=1e-3).to(x.dtype)[:, None]
    k1 = torch.exp(-0.5 * (r[None, :] / s) ** 2)
    k1 = k1 / k1.sum(1, keepdim=True)
    k2 = (k1[:, :, None] * k1[:, None, :])[:, None]  # (B, 1, size, size)
    out = F.conv2d(x.reshape(1, b, *x.shape[2:]), k2, padding=size // 2, groups=b)
    return out.reshape_as(x)


def physics_augment(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    b = x.shape[0]
    x = random_shift(random_rot_flip(x, g), g)
    # brightness: scales signal and noise alike
    x = x * torch.empty(b, 1, 1, 1).uniform_(0.7, 1.4, generator=g)
    # seeing: slight extra PSF blur for half the batch
    sig = torch.empty(b).uniform_(0.0, 0.8, generator=g) * (torch.rand(b, generator=g) < 0.5)
    x = gaussian_blur(x, sig)
    # depth: add noise, renormalise so the background is unit sigma again (lower SNR)
    s = torch.empty(b, 1, 1, 1).uniform_(0.0, 0.7, generator=g)
    x = (x + s * torch.randn(x.shape, generator=g)) / torch.sqrt(1 + s**2)
    return asinh_stretch(x)


def standard_augment(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    b, _, h, w = x.shape
    x = asinh_stretch(x)
    # random resized crop (scale 0.4-1.0 of area, aspect 3/4-4/3), resized back
    crops = []
    for i in range(b):
        area = float(torch.empty(1).uniform_(0.4, 1.0, generator=g)) * h * w
        ar = math.exp(float(torch.empty(1).uniform_(math.log(3 / 4), math.log(4 / 3), generator=g)))
        ch = min(h, max(8, round(math.sqrt(area / ar))))
        cw = min(w, max(8, round(math.sqrt(area * ar))))
        y0 = int(torch.randint(0, h - ch + 1, (1,), generator=g))
        x0 = int(torch.randint(0, w - cw + 1, (1,), generator=g))
        crop = x[i : i + 1, :, y0 : y0 + ch, x0 : x0 + cw]
        crops.append(F.interpolate(crop, size=(h, w), mode="bilinear", align_corners=False))
    x = torch.cat(crops)
    flip = torch.rand(b, generator=g) < 0.5
    x[flip] = x[flip].flip(3)
    # intensity jitter (brightness/contrast analogue of colour jitter)
    x = x * torch.empty(b, 1, 1, 1).uniform_(0.6, 1.4, generator=g)
    x = x + torch.empty(b, 1, 1, 1).uniform_(-0.2, 0.2, generator=g)
    sig = torch.empty(b).uniform_(0.1, 2.0, generator=g) * (torch.rand(b, generator=g) < 0.5)
    return gaussian_blur(x, sig)


AUGMENTATIONS = {"physics": physics_augment, "standard": standard_augment}
