import numpy as np
import pytest
import torch

from roman_explorer.models.encoder import Encoder, ProjectionHead, count_params
from roman_explorer.train.artefact_head import CLASSES, predict_proba, train_head
from roman_explorer.train.augment import (
    asinh_stretch,
    gaussian_blur,
    physics_augment,
    random_rot_flip,
    standard_augment,
)
from roman_explorer.train.ssl import (
    SSLConfig,
    embed,
    knn_accuracy,
    load_encoder,
    nt_xent,
    train_ssl,
)


def _stamps(n=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 1, 64, 64, generator=g)
    x[:, :, 30:34, 30:34] += 50
    return x


def test_encoder_shapes_and_size():
    enc = Encoder()
    assert enc(torch.zeros(4, 1, 64, 64)).shape == (4, enc.dim)
    assert ProjectionHead(enc.dim)(torch.zeros(4, enc.dim)).shape == (4, 128)
    assert 0.5e6 < count_params(enc) < 3e6


@pytest.mark.parametrize("aug", [physics_augment, standard_augment])
def test_augmentations_shape_finite_and_seeded(aug):
    x = _stamps()
    a = aug(x, torch.Generator().manual_seed(1))
    b = aug(x, torch.Generator().manual_seed(1))
    assert a.shape == x.shape
    assert torch.isfinite(a).all()
    assert torch.equal(a, b)
    assert not torch.equal(a, aug(x, torch.Generator().manual_seed(2)))


def test_rot_flip_preserves_pixels():
    x = _stamps()
    y = random_rot_flip(x, torch.Generator().manual_seed(0))
    assert torch.allclose(x.flatten(1).sort(1).values, y.flatten(1).sort(1).values)


def test_blur_identity_at_zero_and_preserves_flux():
    x = _stamps()
    same = gaussian_blur(x, torch.zeros(len(x)))
    assert torch.allclose(same, x, atol=1e-4)
    point = torch.zeros(1, 1, 33, 33)
    point[0, 0, 16, 16] = 1.0
    blurred = gaussian_blur(point, torch.tensor([1.0]))
    assert blurred.sum().item() == pytest.approx(1.0, abs=1e-5)
    assert blurred.max() < 1.0


def test_physics_augment_keeps_background_unit_sigma():
    x = torch.randn(64, 1, 64, 64)
    stretched = physics_augment(x, torch.Generator().manual_seed(0))
    # invert the asinh stretch to check the noise level in sigma units
    from roman_explorer.data.transforms import ASINH_SCALE, ASINH_SOFTENING

    sigma_units = torch.sinh(stretched * ASINH_SCALE) * ASINH_SOFTENING
    assert 0.5 < sigma_units.std().item() < 1.5
    assert asinh_stretch(torch.tensor(0.0)) == 0


def test_nt_xent_prefers_matching_views():
    z = torch.randn(16, 32)
    matched = nt_xent(z, z + 0.01 * torch.randn_like(z), 0.2)
    random = nt_xent(z, torch.randn(16, 32), 0.2)
    assert matched < random


def test_knn_accuracy_on_separable_embeddings():
    rng = np.random.default_rng(0)
    a = np.r_[rng.normal([5, 0], 0.5, (50, 2)), rng.normal([0, 5], 0.5, (50, 2))]
    y = np.r_[np.zeros(50, int), np.ones(50, int)]
    assert knn_accuracy(a, y, a, y, k=5) == 1.0


def test_train_ssl_smoke_and_checkpoint_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    stamps = rng.normal(0, 1, (64, 64, 64)).astype(np.float16)
    cfg = SSLConfig(epochs=1, batch_size=32, warmup_epochs=0, threads=2)
    enc = train_ssl(stamps, cfg, tmp_path)
    assert (tmp_path / "encoder.pt").exists()
    loaded = load_encoder(tmp_path / "encoder.pt")
    e1, e2 = embed(enc, stamps[:5]), embed(loaded, stamps[:5])
    assert e1.shape == (5, enc.dim)
    np.testing.assert_allclose(e1, e2, rtol=1e-5, atol=1e-5)


def test_artefact_head_learns_separable_classes():
    rng = np.random.default_rng(0)
    centers = rng.normal(0, 5, (len(CLASSES), 16))
    y = np.repeat(np.arange(len(CLASSES)), 100)
    feats = (centers[y] + rng.normal(0, 0.5, (len(y), 16))).astype(np.float32)
    head = train_head(feats, y, epochs=30)
    assert (predict_proba(head, feats).argmax(1) == y).mean() > 0.95
