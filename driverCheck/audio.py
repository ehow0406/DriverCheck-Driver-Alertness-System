"""
Sound alerts: a short double beep for WARNING, a looping siren for CRITICAL.

Sound is always optional. If no audio device is available, or playback fails
at any point, the player disables itself and the monitor carries on with its
visual alerts.
"""

from __future__ import annotations

import numpy as np

from driverCheck.alerts import AlertState, StateChange

def make_tone(freq_hz: float, seconds: float, samplerate: int,
              volume: float = 0.5, fade_s: float = 0.01) -> np.ndarray:
    """A sine tone with a short fade in/out so it doesn't click."""
    n = max(int(seconds * samplerate), 1)
    wave = np.sin(2 * np.pi * freq_hz * np.arange(n) / samplerate)
    fade = min(int(fade_s * samplerate), n // 2)
    if fade > 0:
        envelope = np.ones(n)
        envelope[:fade] = np.linspace(0.0, 1.0, fade)
        envelope[-fade:] = np.linspace(1.0, 0.0, fade)
        wave = wave * envelope
    return (volume * wave).astype(np.float32)

def make_warning_sound(samplerate: int) -> np.ndarray:
    """Two short, moderate beeps."""
    beep = make_tone(880, 0.15, samplerate, volume=0.35)
    gap = np.zeros(int(0.10 * samplerate), dtype=np.float32)
    return np.concatenate([beep, gap, beep])

def make_critical_sound(samplerate: int) -> np.ndarray:
    """One cycle of a two-tone siren. It is played in a loop, and every tone
    fades in and out, so the loop seam doesn't click."""
    return np.concatenate([
        make_tone(1000, 0.25, samplerate, volume=0.7),
        make_tone(1500, 0.25, samplerate, volume=0.7),
    ])

class SoundDeviceBackend:
    """
    Plays through the system's default output device using `sounddevice`.

    A thin wrapper so the alarm logic can be tested with a fake backend.
    Raises if the library or an output device isn't available.
    """

    def __init__(self) -> None:
        import sounddevice as sd   # ImportError / OSError if PortAudio is missing
        self._sd = sd
        self.samplerate = int(sd.query_devices(kind="output")["default_samplerate"])

    def play(self, data: np.ndarray, loop: bool = False) -> None:
        self._sd.play(data, self.samplerate, loop=loop)   # returns immediately

    def stop(self) -> None:
        self._sd.stop()

class AlarmPlayer:
    """Turns alert state changes into sound."""

    def __init__(self, enabled: bool = True, backend=None) -> None:
        self._backend = None
        self.muted = False
        self.reason = ""
        if not enabled:
            self.reason = "turned off with --mute"
            return
        try:
            self._backend = backend if backend is not None else SoundDeviceBackend()
        except Exception as err:   # no library, no PortAudio, no output device...
            self.reason = str(err) or type(err).__name__
            return
        rate = self._backend.samplerate
        self._warning = make_warning_sound(rate)
        self._critical = make_critical_sound(rate)

    @property
    def available(self) -> bool:
        return self._backend is not None

    def _disable(self, reason: str) -> None:
        self._backend = None
        self.reason = reason
        print(f"Sound alerts disabled: {reason}")

    def _play(self, data: np.ndarray, loop: bool = False) -> None:
        try:
            self._backend.play(data, loop=loop)
        except Exception as err:   # an audio failure must never stop the monitor
            self._disable(f"playback failed ({err})")

    def on_change(self, change: StateChange) -> None:
        """React to an alert state change."""
        if self._backend is None or self.muted:
            return
        if change.new == AlertState.CRITICAL:
            self._play(self._critical, loop=True)
        elif change.new == AlertState.WARNING and change.old == AlertState.ALERT:
            self._play(self._warning)
        elif change.old == AlertState.CRITICAL:
            self.stop()          # the driver has responded: silence the siren

    def stop(self) -> None:
        if self._backend is not None:
            try:
                self._backend.stop()
            except Exception:    # nothing useful to do if stopping fails
                pass

    def toggle_mute(self) -> bool:
        """Mute or unmute; returns True if now muted."""
        self.muted = not self.muted
        if self.muted:
            self.stop()
        return self.muted