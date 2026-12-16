"""Downsampled previews of full detector images, so the app can show where objects sit.

Full images are deleted after cutting; a 2048 px JPEG (about 1 MB) is kept instead. Previews
are drawn with the origin at the bottom, like the cutouts. A sidecar JSON records the source
image shape so pixel positions can be mapped onto the preview.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from roman_explorer.api.render import _LUT, normalise

PREVIEW_PX = 2048
MAST_PREVIEW_SHAPE = (4088, 4088)  # MAST's _preview.png covers the full calibrated detector


def preview_paths(preview_dir: Path, exposure_id: str) -> tuple[Path, Path]:
    return preview_dir / f"{exposure_id}.jpg", preview_dir / f"{exposure_id}.json"


def has_preview(preview_dir: Path, exposure_id: str) -> bool:
    return all(p.exists() for p in preview_paths(preview_dir, exposure_id))


def read_preview_meta(preview_dir: Path, exposure_id: str) -> dict | None:
    _, meta = preview_paths(preview_dir, exposure_id)
    return json.loads(meta.read_text()) if meta.exists() else None


def _save(preview_dir: Path, exposure_id: str, img: Image.Image, meta: dict) -> None:
    preview_dir.mkdir(parents=True, exist_ok=True)
    jpg, js = preview_paths(preview_dir, exposure_id)
    tmp = jpg.with_suffix(".jpg.tmp")
    img.convert("RGB").save(tmp, format="JPEG", quality=85, optimize=True)
    tmp.replace(jpg)
    js.write_text(json.dumps(meta | {"width": img.width, "height": img.height}))


def write_preview(
    preview_dir: Path, exposure_id: str, sigma_image: np.ndarray, px: int = PREVIEW_PX
) -> None:
    """Render a background-subtracted image in sigma units (as cut into stamps)."""
    h, w = sigma_image.shape
    f = max(1, int(np.ceil(max(h, w) / px)))
    hh, ww = (h // f) * f, (w // f) * f
    small = sigma_image[:hh, :ww].reshape(hh // f, f, ww // f, f).mean(axis=(1, 3))
    small = small * f  # block mean shrinks noise by f; keep the stretch comparable to cutouts
    rgb = _LUT[(normalise(small, "asinh") * 255).astype(np.uint8)]
    _save(
        preview_dir,
        exposure_id,
        Image.fromarray(rgb[::-1]),
        {"src_shape": [h, w], "source": "own"},
    )


def save_mast_preview(preview_dir: Path, exposure_id: str, png_bytes: bytes) -> None:
    """Store MAST's own _preview.png (already drawn with the origin at the bottom)."""
    img = Image.open(io.BytesIO(png_bytes))
    _save(preview_dir, exposure_id, img, {"src_shape": list(MAST_PREVIEW_SHAPE), "source": "mast"})


def mast_preview_url(exposure_id: str) -> str:
    from urllib.parse import quote

    from roman_explorer.monitor.mast import MAST_RETRIEVE

    return MAST_RETRIEVE + quote(f"{exposure_id}/{exposure_id}_preview.png", safe="")
