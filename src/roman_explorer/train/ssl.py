"""SimCLR training of the cutout encoder (CPU-friendly, plain PyTorch loop)."""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from roman_explorer.models.encoder import Encoder, ProjectionHead, count_params
from roman_explorer.train.augment import AUGMENTATIONS, asinh_stretch

log = logging.getLogger(__name__)


@dataclass
class SSLConfig:
    augment: str = "physics"
    epochs: int = 30
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    temperature: float = 0.2
    warmup_epochs: int = 2
    samples_per_epoch: int | None = None  # None = full training set each epoch
    seed: int = 0
    # 8 = physical cores on the dev laptop; hyperthreads slow conv training down.
    threads: int = 8
    # bfloat16 autocast + channels_last: ~3x faster on CPUs with AVX-512 BF16.
    # The contrastive loss itself is always computed in float32.
    bf16: bool = True


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, temperature: float) -> torch.Tensor:
    """Normalised-temperature cross-entropy (SimCLR) loss over 2B views."""
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    sim = z @ z.T / temperature
    n = z1.shape[0]
    sim.fill_diagonal_(float("-inf"))
    targets = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)])
    return F.cross_entropy(sim, targets)


def lr_at(step: int, total: int, warmup: int, base: float) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def embed(encoder: Encoder, stamps: np.ndarray | torch.Tensor, batch: int = 1024) -> np.ndarray:
    """Representation vectors for sigma-unit stamps (N, H, W) -> (N, D), eval mode."""
    was_training = encoder.training
    encoder.eval()
    x = torch.as_tensor(np.asarray(stamps, dtype=np.float32))
    out = [encoder(asinh_stretch(x[s : s + batch, None])) for s in range(0, len(x), batch)]
    encoder.train(was_training)
    return torch.cat(out).numpy()


def knn_accuracy(
    train_emb: np.ndarray,
    train_y: np.ndarray,
    test_emb: np.ndarray,
    test_y: np.ndarray,
    k: int = 20,
) -> float:
    """Cosine kNN majority-vote accuracy (a label-free-training monitor for embeddings)."""
    a = F.normalize(torch.as_tensor(train_emb), dim=1)
    b = F.normalize(torch.as_tensor(test_emb), dim=1)
    idx = (b @ a.T).topk(k, dim=1).indices.numpy()
    votes = train_y[idx]
    pred = np.array([np.bincount(v).argmax() for v in votes])
    return float((pred == test_y).mean())


def train_ssl(
    stamps: np.ndarray,
    cfg: SSLConfig,
    out_dir: Path,
    monitor: dict[str, np.ndarray] | None = None,
    log_metric=None,
) -> Encoder:
    """Train encoder on sigma-unit stamps (N, H, W float16/32). Saves checkpoints to out_dir.

    ``monitor`` (optional) holds stamps/labels for a kNN accuracy check after each epoch:
    keys ``train_x``, ``train_y``, ``val_x``, ``val_y``.
    """
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(cfg.threads)
    g = torch.Generator().manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    augment = AUGMENTATIONS[cfg.augment]

    encoder = Encoder().to(memory_format=torch.channels_last)
    head = ProjectionHead(encoder.dim)
    params = list(encoder.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    log.info("encoder params: %d", count_params(encoder))

    data = torch.as_tensor(np.asarray(stamps, dtype=np.float16))
    n_epoch = min(cfg.samples_per_epoch or len(data), len(data))
    steps_per_epoch = n_epoch // cfg.batch_size
    total, warmup = steps_per_epoch * cfg.epochs, steps_per_epoch * cfg.warmup_epochs
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    step = 0
    for epoch in range(cfg.epochs):
        encoder.train()
        head.train()
        order = rng.permutation(len(data))[: steps_per_epoch * cfg.batch_size]
        t0, losses = time.perf_counter(), []
        for b in range(steps_per_epoch):
            x = data[order[b * cfg.batch_size : (b + 1) * cfg.batch_size]].float()[:, None]
            for group in opt.param_groups:
                group["lr"] = lr_at(step, total, warmup, cfg.lr)
            v1 = augment(x, g).contiguous(memory_format=torch.channels_last)
            v2 = augment(x, g).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=cfg.bf16):
                z1, z2 = head(encoder(v1)), head(encoder(v2))
            loss = nt_xent(z1.float(), z2.float(), cfg.temperature)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
            step += 1

        metrics = {"loss": float(np.mean(losses)), "epoch_seconds": time.perf_counter() - t0}
        if monitor is not None:
            metrics["knn_star_galaxy_acc"] = knn_accuracy(
                embed(encoder, monitor["train_x"]),
                monitor["train_y"],
                embed(encoder, monitor["val_x"]),
                monitor["val_y"],
            )
        log.info(
            "epoch %d/%d %s", epoch + 1, cfg.epochs, {k: round(v, 4) for k, v in metrics.items()}
        )
        if log_metric:
            for k, v in metrics.items():
                log_metric(k, v, step=epoch + 1)
        torch.save(
            {"encoder": encoder.state_dict(), "epoch": epoch + 1, "config": asdict(cfg)},
            out_dir / "encoder.pt",
        )
    return encoder


def load_encoder(path: Path) -> Encoder:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    enc = Encoder()
    enc.load_state_dict(ckpt["encoder"])
    enc.eval()
    return enc
