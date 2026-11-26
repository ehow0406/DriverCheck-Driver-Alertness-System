"""
Fatigue metrics computed from a stream of per-frame eye readings.

Pure logic with no camera, model, or OpenCV dependency, so it is easy to test.
Times are in seconds on whatever clock the frame source provides.
"""

from __future__ import annotations

from collections import deque

class FatigueTracker:
    """
    Tracks PERCLOS and continuous eye closure from P(open) readings.

    PERCLOS is the fraction of recent time the eyes were closed. It is
    unavailable (None) until the window holds a few seconds of data, so the
    first moments of a session can't trigger a false alarm.
    """

    def __init__(self, window_s: float = 30.0, closed_threshold: float = 0.5,
                 smoothing: float = 0.5, min_span_s: float = 10.0) -> None:
        if window_s <= 0:
            raise ValueError("window_s must be positive")
        self.window_s = window_s
        self.closed_threshold = closed_threshold
        self.smoothing = smoothing                    # weight given to the newest reading
        self.min_span_s = min(min_span_s, window_s / 2)
        self._longest = 0.0
        self.reset()

    def reset(self, keep_longest: bool = True) -> None:
        self._samples: deque[tuple[float, bool]] = deque()   # (time, eyes_closed)
        self._smoothed: float | None = None
        self._closed_since: float | None = None
        self._lost_since: float | None = None
        self._now = 0.0
        if not keep_longest:
            self._longest = 0.0

    def clear_window(self) -> None:
        """Forget the PERCLOS history (e.g. after the driver has responded to an
        alarm), keeping the longest-closure record."""
        self._samples.clear()

    def update(self, t_s: float, p_open: float | None) -> None:
        """Feed one frame. `p_open` is None when no face/eyes were found."""
        self._now = t_s
        if p_open is None:
            if self._lost_since is None:
                self._lost_since = t_s
            # We can't know what the eyes did while unseen, so don't let an
            # earlier closure silently keep growing.
            self._closed_since = None
            self._smoothed = None
            return

        self._lost_since = None
        if self._smoothed is None:
            self._smoothed = p_open
        else:
            self._smoothed = self.smoothing * p_open + (1 - self.smoothing) * self._smoothed
        closed = self._smoothed < self.closed_threshold

        self._samples.append((t_s, closed))
        while self._samples and self._samples[0][0] < t_s - self.window_s:
            self._samples.popleft()

        if closed:
            if self._closed_since is None:
                self._closed_since = t_s
            self._longest = max(self._longest, t_s - self._closed_since)
        else:
            self._closed_since = None

    @property
    def perclos(self) -> float | None:
        """Fraction of the window with eyes closed (0..1), or None while warming up."""
        if len(self._samples) < 2:
            return None
        if self._samples[-1][0] - self._samples[0][0] < self.min_span_s:
            return None
        return sum(closed for _, closed in self._samples) / len(self._samples)

    @property
    def closed_s(self) -> float:
        """How long the eyes have been continuously closed right now."""
        return 0.0 if self._closed_since is None else self._now - self._closed_since

    @property
    def longest_closure_s(self) -> float:
        return self._longest

    @property
    def face_lost_s(self) -> float:
        """How long no face/eyes have been seen (0 while they are visible)."""
        return 0.0 if self._lost_since is None else self._now - self._lost_since

    @property
    def p_open(self) -> float | None:
        """The smoothed probability that the eyes are open."""
        return self._smoothed