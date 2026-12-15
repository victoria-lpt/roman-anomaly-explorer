"""User feedback on objects, stored in a small SQLite file (latest label per object wins)."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

LABELS = ("interesting", "normal", "artefact", "uncertain")


class FeedbackStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with self._conn() as c:
            c.execute(
                "CREATE TABLE IF NOT EXISTS feedback ("
                " gid INTEGER PRIMARY KEY, label TEXT NOT NULL, model TEXT, updated_at REAL)"
            )

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def set(self, gid: int, label: str | None, model: str = "") -> None:
        with self._conn() as c:
            if label is None:
                c.execute("DELETE FROM feedback WHERE gid = ?", (gid,))
            else:
                if label not in LABELS:
                    raise ValueError(f"label must be one of {LABELS}")
                c.execute(
                    "INSERT INTO feedback (gid, label, model, updated_at) VALUES (?, ?, ?, ?)"
                    " ON CONFLICT(gid) DO UPDATE SET label=excluded.label,"
                    " model=excluded.model, updated_at=excluded.updated_at",
                    (gid, label, model, time.time()),
                )

    def get(self, gid: int) -> str | None:
        with self._conn() as c:
            row = c.execute("SELECT label FROM feedback WHERE gid = ?", (gid,)).fetchone()
        return row[0] if row else None

    def many(self, gids: list[int]) -> dict[int, str]:
        if not gids:
            return {}
        with self._conn() as c:
            q = f"SELECT gid, label FROM feedback WHERE gid IN ({','.join('?' * len(gids))})"
            return dict(c.execute(q, gids).fetchall())

    def counts(self) -> dict[str, int]:
        with self._conn() as c:
            rows = c.execute("SELECT label, COUNT(*) FROM feedback GROUP BY label").fetchall()
        return {label: 0 for label in LABELS} | dict(rows)

    def all(self) -> list[tuple[int, str, str, float]]:
        """Every label as ``(gid, label, model, updated_at)``, newest first."""
        with self._conn() as c:
            q = "SELECT gid, label, model, updated_at FROM feedback ORDER BY updated_at DESC"
            return c.execute(q).fetchall()
