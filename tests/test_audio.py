import numpy as np

from driverCheck.alerts import AlertState, StateChange
from driverCheck.audio import AlarmPlayer, make_critical_sound, make_tone, make_warning_sound

RATE = 8000


class FakeBackend:
    samplerate = RATE

    def __init__(self, fail_on_play=False):
        self.calls = []
        self.fail_on_play = fail_on_play

    def play(self, data, loop=False):
        if self.fail_on_play:
            raise RuntimeError("device unplugged")
        self.calls.append(("play", loop))

    def stop(self):
        self.calls.append(("stop",))


def change(old, new):
    return StateChange(0.0, old, new, "test")


def test_tone_has_expected_length_and_is_never_louder_than_its_volume():
    tone = make_tone(440, 0.5, RATE, volume=0.4)
    assert len(tone) == int(0.5 * RATE)
    assert np.abs(tone).max() <= 0.4 + 1e-6


def test_tones_fade_in_and_out_so_they_dont_click():
    tone = make_tone(440, 0.5, RATE, volume=0.8)
    assert abs(tone[0]) < 0.01 and abs(tone[-1]) < 0.01


def test_alert_sounds_are_valid_audio():
    for sound in (make_warning_sound(RATE), make_critical_sound(RATE)):
        assert sound.dtype == np.float32
        assert np.isfinite(sound).all()
        assert np.abs(sound).max() <= 1.0


def test_warning_plays_one_beep_without_looping():
    backend = FakeBackend()
    player = AlarmPlayer(backend=backend)
    player.on_change(change(AlertState.ALERT, AlertState.WARNING))
    assert backend.calls == [("play", False)]


def test_critical_starts_a_looping_siren():
    backend = FakeBackend()
    player = AlarmPlayer(backend=backend)
    player.on_change(change(AlertState.WARNING, AlertState.CRITICAL))
    assert backend.calls == [("play", True)]


def test_siren_stops_when_the_driver_responds():
    backend = FakeBackend()
    player = AlarmPlayer(backend=backend)
    player.on_change(change(AlertState.WARNING, AlertState.CRITICAL))
    player.on_change(change(AlertState.CRITICAL, AlertState.ALERT))
    assert backend.calls[-1] == ("stop",)


def test_stepping_down_to_warning_silences_the_siren_without_a_new_beep():
    backend = FakeBackend()
    player = AlarmPlayer(backend=backend)
    player.on_change(change(AlertState.WARNING, AlertState.CRITICAL))
    player.on_change(change(AlertState.CRITICAL, AlertState.WARNING))
    assert backend.calls == [("play", True), ("stop",)]


def test_muted_player_makes_no_sound_and_muting_stops_the_siren():
    backend = FakeBackend()
    player = AlarmPlayer(backend=backend)
    player.on_change(change(AlertState.WARNING, AlertState.CRITICAL))
    assert player.toggle_mute() is True
    assert backend.calls[-1] == ("stop",)
    player.on_change(change(AlertState.ALERT, AlertState.WARNING))
    assert backend.calls.count(("play", False)) == 0


def test_disabled_player_is_silent_and_reports_why():
    player = AlarmPlayer(enabled=False)
    assert not player.available and player.reason
    player.on_change(change(AlertState.ALERT, AlertState.CRITICAL))   # must not raise


def test_playback_failure_disables_sound_but_does_not_raise():
    player = AlarmPlayer(backend=FakeBackend(fail_on_play=True))
    player.on_change(change(AlertState.ALERT, AlertState.CRITICAL))
    assert not player.available
    assert "unplugged" in player.reason