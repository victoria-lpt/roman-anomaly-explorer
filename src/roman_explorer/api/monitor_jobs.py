"""Check MAST and fetch new Roman images from the web app.

Checking is a small metadata query. Fetching runs the same capped download as
``roman-explorer monitor`` in a background thread, one job at a time, then rescores the catalog
and asks the app to reload it.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from roman_explorer.config import Config
from roman_explorer.monitor.mast import query_new
from roman_explorer.monitor.run import (
    FILTER,
    MonitorState,
    default_since,
    rebuild_catalog,
    run_monitor,
)

CHECK_TTL_S = 60.0  # reuse a check this recent instead of querying MAST again
MAX_IMAGES = 5


@dataclass
class MonitorSettings:
    cfg: Config
    sim_catalog: str = "final"
    max_mbps: float | None = 4.0
    artifacts_dir: Path | None = None


@dataclass
class Job:
    state: str = "idle"  # idle | running | done | error
    phase: str | None = None
    image: int = 0
    n_images: int = 0
    bytes: int = 0
    total: int | None = None
    started_at: float | None = None
    finished_at: float | None = None
    error: str | None = None
    summary: dict | None = None


@dataclass
class MonitorJobs:
    settings: MonitorSettings
    on_catalog_rebuilt: Callable[[], None]
    job: Job = field(default_factory=Job)
    _last_check: dict | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)

    # -- last download ------------------------------------------------------------------

    def last_download(self) -> dict | None:
        """The most recent run that actually downloaded images, with their names."""
        state = MonitorState.load(self.settings.cfg)
        runs = [r for r in state.runs if r.get("processed")]
        if not runs:
            return None
        r = runs[-1]
        return {
            "run_id": r["run_id"],
            "at": r["at"],
            "cutouts": r.get("cutouts", 0),
            "images": [_describe(name) for name in r["processed"]],
        }

    # -- check --------------------------------------------------------------------------

    def check(self, force: bool = False) -> dict:
        now = time.time()
        if not force and self._last_check and now - self._last_check["checked_ts"] < CHECK_TTL_S:
            return self._last_check
        state = MonitorState.load(self.settings.cfg)
        since = default_since(state)
        available = query_new(since, optical_element=FILTER)
        done = set(state.processed)
        new = [im for im in available if im.name not in done]
        self._last_check = {
            "checked_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "checked_ts": now,
            "since": since,
            "available": len(available),
            "new": len(new),
            "newest_filedate": max((im.filedate for im in available), default=None),
        }
        return self._last_check

    # -- fetch --------------------------------------------------------------------------

    def start_fetch(self, n_images: int) -> bool:
        """Start a background fetch. Returns False if one is already running."""
        with self._lock:
            if self.job.state == "running":
                return False
            self.job = Job(state="running", phase="checking", started_at=time.time())
        threading.Thread(target=self._fetch, args=(n_images,), daemon=True).start()
        return True

    def _progress(self, p: dict) -> None:
        j = self.job
        j.phase = p.get("phase", j.phase)
        j.image = p.get("image", j.image)
        j.n_images = p.get("n_images", j.n_images)
        j.bytes = p.get("bytes", j.bytes)
        j.total = p.get("total", j.total)

    def _fetch(self, n_images: int) -> None:
        s = self.settings
        try:
            summary = run_monitor(
                s.cfg, n_images=n_images, max_mbps=s.max_mbps, progress=self._progress
            )
            if summary["processed"]:
                self._progress({"phase": "scoring"})
                kwargs = {"artifacts_dir": s.artifacts_dir} if s.artifacts_dir else {}
                rebuild_catalog(s.cfg, s.sim_catalog, **kwargs)
                self.on_catalog_rebuilt()
            self.job.summary = summary
            self.job.state = "done"
            self._last_check = None
        except Exception as e:  # surfaced in the UI
            self.job.state = "error"
            self.job.error = f"{type(e).__name__}: {e}"
        finally:
            self.job.finished_at = time.time()
            self.job.phase = None


def _describe(name: str) -> dict:
    """Split a Roman file set name like r0100701001001009002_0002_wfi13_f158."""
    parts = name.split("_")
    program = parts[0][1:6].lstrip("0") if parts and len(parts[0]) > 5 else ""
    detector = next((p.upper() for p in parts if p.startswith("wfi")), "")
    return {"name": name, "program": program, "detector": detector}
