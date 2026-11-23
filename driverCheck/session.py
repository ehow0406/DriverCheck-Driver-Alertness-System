"""Writing a monitoring session to disk as a CSV file."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

CSV_FIELDS = ["time_s", "state", "perclos", "closed_s",
              "longest_closure_s", "p_open", "face_found"]


def sessions_dir() -> Path:
    """The `sessions/` folder at the project root (created on demand)."""
    directory = Path(__file__).resolve().parent.parent / "sessions"
    directory.mkdir(exist_ok=True)
    return directory


class SessionLogger:
    """Appends one row every `interval_s` seconds and flushes it immediately,
    so a crash or Ctrl+C never loses what was already recorded."""

    def __init__(self, directory: Path | None = None, interval_s: float = 0.5) -> None:
        folder = Path(directory) if directory else sessions_dir()
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = folder / f"session_{stamp}.csv"
        self._interval = interval_s
        self._last: float | None = None
        self._file = open(self.path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(CSV_FIELDS)
        self._file.flush()

    def log(self, time_s: float, state: str, perclos: float | None, closed_s: float,
            longest_closure_s: float, p_open: float | None, face_found: bool) -> None:
        if self._last is not None and time_s - self._last < self._interval:
            return
        self._last = time_s
        self._writer.writerow([
            f"{time_s:.2f}", state,
            "" if perclos is None else f"{perclos:.3f}",
            f"{closed_s:.2f}", f"{longest_closure_s:.2f}",
            "" if p_open is None else f"{p_open:.3f}",
            int(face_found),
        ])
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "SessionLogger":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()