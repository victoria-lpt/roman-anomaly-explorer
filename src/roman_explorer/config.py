"""Typed project configuration loaded from YAML."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


class SourceConfig(BaseModel):
    bucket_url: str
    prefix: str
    filter: str = "H158"


class DetectionConfig(BaseModel):
    background_box: int = 128
    threshold_sigma: float = 5.0
    min_pixels: int = 9
    edge_margin: int = 32
    truth_match_radius: float = 2.0


class CutoutConfig(BaseModel):
    size: int = 64
    dtype: str = "float16"
    max_per_exposure: int = Field(6000, gt=0)


class SplitConfig(BaseModel):
    healpix_nside: int = 32


class Config(BaseModel):
    data_dir: Path = Path("data")
    disk_cap_gb: float = 10.0
    source: SourceConfig
    detection: DetectionConfig = DetectionConfig()
    cutouts: CutoutConfig = CutoutConfig()  # type: ignore[call-arg]
    splits: SplitConfig = SplitConfig()

    @property
    def data_path(self) -> Path:
        return self.data_dir if self.data_dir.is_absolute() else REPO_ROOT / self.data_dir

    @property
    def cutout_dir(self) -> Path:
        return self.data_path / "cutouts" / self.source.filter


def load_config(path: Path | str | None = None) -> Config:
    with open(path or DEFAULT_CONFIG) as f:
        return Config.model_validate(yaml.safe_load(f))
