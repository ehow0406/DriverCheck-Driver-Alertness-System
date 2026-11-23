"""The alert state machine: ALERT -> WARNING -> CRITICAL, with hysteresis.

Escalation is immediate, but the state only steps back down after conditions
have stayed better for `recover_s` seconds, so alerts don't flicker.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class AlertState(IntEnum):
    ALERT = 0      # the driver is alert (normal)
    WARNING = 1
    CRITICAL = 2


@dataclass(frozen=True)
class Thresholds:
    warn_perclos: float = 0.20        # share of the window with eyes closed
    critical_perclos: float = 0.35
    warn_closure_s: float = 1.0       # one continuous closure
    critical_closure_s: float = 2.0
    face_lost_s: float = 3.0          # driver not visible for this long -> warning
    recover_s: float = 2.0            # how long things must improve before stepping down
    critical_recover_s: float = 1.0   # eyes open this long after a closure-triggered
                                      # CRITICAL -> straight back to ALERT


@dataclass(frozen=True)
class StateChange:
    time_s: float
    old: AlertState
    new: AlertState
    reason: str
    clear_history: bool = False   # caller should clear the PERCLOS window


class AlertStateMachine:
    def __init__(self, thresholds: Thresholds | None = None) -> None:
        self.thresholds = thresholds or Thresholds()
        self.reset()

    def reset(self) -> None:
        self.state = AlertState.ALERT
        self.reason = "normal"
        self._recovering_since: float | None = None
        self._critical_from_closure = False

    def _target(self, perclos: float | None, closed_s: float,
                face_lost_s: float) -> tuple[AlertState, str]:
        th = self.thresholds
        if closed_s >= th.critical_closure_s:
            return AlertState.CRITICAL, f"eyes closed for {closed_s:.1f}s"
        if perclos is not None and perclos >= th.critical_perclos:
            return AlertState.CRITICAL, f"PERCLOS {perclos:.0%}"
        if closed_s >= th.warn_closure_s:
            return AlertState.WARNING, f"eyes closed for {closed_s:.1f}s"
        if perclos is not None and perclos >= th.warn_perclos:
            return AlertState.WARNING, f"PERCLOS {perclos:.0%}"
        if face_lost_s >= th.face_lost_s:
            return AlertState.WARNING, "driver not visible"
        return AlertState.ALERT, "normal"

    def _change(self, t_s: float, new: AlertState, reason: str,
                clear_history: bool = False) -> StateChange:
        change = StateChange(t_s, self.state, new, reason, clear_history)
        self.state, self.reason = new, reason
        if new != AlertState.CRITICAL:
            self._critical_from_closure = False
        return change

    def update(self, t_s: float, perclos: float | None, closed_s: float,
               face_lost_s: float) -> StateChange | None:
        """Advance the machine; return a StateChange if the state changed."""
        th = self.thresholds
        target, reason = self._target(perclos, closed_s, face_lost_s)

        # A driver who wakes up after a long eye closure (CRITICAL) and keeps
        # their eyes open, visibly, for a moment has responded to the alarm:
        # go straight back to ALERT and forget the old closures. This holds
        # even if PERCLOS is still high, because that PERCLOS comes mostly from
        # the very closure being acknowledged, and keeping the siren on would
        # only punish the driver for waking up.
        if (self.state == AlertState.CRITICAL and self._critical_from_closure
                and closed_s < th.warn_closure_s and face_lost_s < th.face_lost_s):
            if self._recovering_since is None:
                self._recovering_since = t_s
            if t_s - self._recovering_since >= th.critical_recover_s:
                self._recovering_since = None
                return self._change(t_s, AlertState.ALERT, "driver responded",
                                    clear_history=True)
            self.reason = "eyes open, confirming"
            return None

        if target >= self.state:
            self._recovering_since = None
            if target == AlertState.CRITICAL and closed_s >= th.critical_closure_s:
                self._critical_from_closure = True
            if target > self.state:
                if target == AlertState.CRITICAL:
                    self._critical_from_closure = closed_s >= th.critical_closure_s
                return self._change(t_s, target, reason)
            self.reason = reason
            return None

        # Conditions are better than the current state: step down one level,
        # but only after they've stayed better for recover_s.
        if self._recovering_since is None:
            self._recovering_since = t_s
            return None
        if t_s - self._recovering_since >= th.recover_s:
            self._recovering_since = t_s
            new = AlertState(self.state - 1)
            return self._change(t_s, new,
                                "back to normal" if new == AlertState.ALERT else "improving")
        return None