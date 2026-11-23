"""Reading a session CSV and turning it into a readable report."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from driverCheck.session import sessions_dir

STATE_ORDER = {"ALERT": 0, "WARNING": 1, "CRITICAL": 2}
TIMELINE_FULL_BAR = 0.5   # a full bar means PERCLOS of 50% or more
BAR_WIDTH = 20


class SessionError(RuntimeError):
    """Raised when a session file can't be found or read."""


@dataclass(frozen=True)
class Row:
    time_s: float
    state: str
    perclos: float | None
    closed_s: float
    longest_closure_s: float
    face_found: bool


def latest_session() -> Path | None:
    files = sorted(sessions_dir().glob("session_*.csv"))
    return files[-1] if files else None


def load_session(path: Path) -> list[Row]:
    try:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = []
            for rec in reader:
                try:
                    rows.append(Row(
                        time_s=float(rec["time_s"]),
                        state=rec["state"],
                        perclos=float(rec["perclos"]) if rec["perclos"] else None,
                        closed_s=float(rec["closed_s"]),
                        longest_closure_s=float(rec["longest_closure_s"]),
                        face_found=rec["face_found"] == "1",
                    ))
                except (KeyError, ValueError, TypeError):
                    continue   # skip a damaged row, such as one cut off by a crash
    except OSError as err:
        raise SessionError(f"Could not read {path}: {err}") from err
    if not rows:
        raise SessionError(f"{path} contains no usable data.")
    return rows


def _mmss(seconds: float) -> str:
    minutes, secs = divmod(int(round(seconds)), 60)
    return f"{minutes}:{secs:02d}"


def _started(path: Path) -> str:
    try:
        stamp = datetime.strptime(path.stem, "session_%Y%m%d_%H%M%S")
        return stamp.strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return "unknown"


def format_report(path: Path, rows: list[Row]) -> str:
    duration = rows[-1].time_s - rows[0].time_s

    time_in_state = {name: 0.0 for name in STATE_ORDER}
    for current, nxt in zip(rows, rows[1:]):
        time_in_state[current.state] = time_in_state.get(current.state, 0.0) + (nxt.time_s - current.time_s)

    warnings = criticals = 0
    for prev, cur in zip(rows, rows[1:]):
        if cur.state != prev.state:
            if cur.state == "CRITICAL":
                criticals += 1
            elif cur.state == "WARNING" and prev.state == "ALERT":
                warnings += 1

    perclos_values = [r.perclos for r in rows if r.perclos is not None]
    longest = max(r.longest_closure_s for r in rows)
    face_pct = sum(r.face_found for r in rows) / len(rows)

    lines = [
        f"DriverCheck session report: {path.name}",
        f"Started: {_started(path)}    Duration: {_mmss(duration)}",
        "",
        "Time in each state",
    ]
    for name in STATE_ORDER:
        share = time_in_state[name] / duration if duration > 0 else 0.0
        lines.append(f"  {name:<9}{_mmss(time_in_state[name]):>6}  ({share:>4.0%})")

    lines += ["", f"Alerts raised: {warnings} warning(s), {criticals} critical",
              f"Longest continuous eye closure: {longest:.1f} s"]
    if perclos_values:
        lines.append(f"PERCLOS: average {sum(perclos_values) / len(perclos_values):.0%}, "
                     f"peak {max(perclos_values):.0%}")
    else:
        lines.append("PERCLOS: not enough data (session shorter than the warm-up period)")
    lines.append(f"Face visible: {face_pct:.0%} of the session")

    lines += ["", f"Fatigue timeline (bar = average PERCLOS; full bar = "
                  f"{TIMELINE_FULL_BAR:.0%} or more)"]
    buckets = max(1, min(20, int(duration // 2)))
    start = rows[0].time_s
    grouped: list[list[Row]] = [[] for _ in range(buckets)]
    for r in rows:
        index = min(int((r.time_s - start) / duration * buckets), buckets - 1) if duration > 0 else 0
        grouped[index].append(r)
    for i, group in enumerate(grouped):
        if not group:
            continue
        values = [r.perclos for r in group if r.perclos is not None]
        average = sum(values) / len(values) if values else None
        filled = 0 if average is None else min(BAR_WIDTH, round(average / TIMELINE_FULL_BAR * BAR_WIDTH))
        worst = max((r.state for r in group), key=lambda s: STATE_ORDER.get(s, 0))
        span = f"{_mmss(start + duration * i / buckets - start)}-{_mmss(duration * (i + 1) / buckets)}"
        shown = "  n/a" if average is None else f"{average:>4.0%}"
        lines.append(f"  {span:<11}|{'#' * filled:<{BAR_WIDTH}}| {shown}  {worst}")
    return "\n".join(lines)


def build_report(path: Path | str | None = None) -> str:
    """Report on `path`, or on the most recent session if none is given."""
    session = Path(path) if path else latest_session()
    if session is None:
        raise SessionError("No sessions found. Run `python main.py monitor` first.")
    if not session.is_file():
        raise SessionError(f"Session file not found: {session}")
    return format_report(session, load_session(session))