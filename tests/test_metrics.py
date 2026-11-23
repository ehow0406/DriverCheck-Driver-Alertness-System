from driverCheck.metrics import FatigueTracker

FPS = 30


def feed(tracker, start_s, seconds, p_open):
    """Feed `seconds` of constant readings at 30 FPS; return the end time."""
    for i in range(int(seconds * FPS)):
        tracker.update(start_s + i / FPS, p_open)
    return start_s + seconds


def test_perclos_unavailable_during_warmup():
    tracker = FatigueTracker(window_s=30)
    feed(tracker, 0, 2, 1.0)
    assert tracker.perclos is None


def test_steady_open_eyes_give_zero_perclos():
    tracker = FatigueTracker(window_s=30)
    feed(tracker, 0, 12, 1.0)
    assert tracker.perclos == 0.0
    assert tracker.closed_s == 0.0


def test_perclos_matches_fraction_of_time_closed():
    tracker = FatigueTracker(window_s=30)
    t = feed(tracker, 0, 10, 1.0)
    feed(tracker, t, 10, 0.0)
    assert 0.45 <= tracker.perclos <= 0.55


def test_old_samples_leave_the_window():
    tracker = FatigueTracker(window_s=10)
    t = feed(tracker, 0, 10, 0.0)     # 10 s closed
    feed(tracker, t, 15, 1.0)         # then 15 s open: closure is out of the window
    assert tracker.perclos == 0.0


def test_continuous_closure_is_timed_and_longest_is_remembered():
    tracker = FatigueTracker()
    t = feed(tracker, 0, 3, 0.0)
    assert 2.8 <= tracker.closed_s <= 3.1
    feed(tracker, t, 2, 1.0)
    assert tracker.closed_s == 0.0
    assert tracker.longest_closure_s >= 2.8


def test_losing_the_face_does_not_extend_a_closure():
    tracker = FatigueTracker()
    t = feed(tracker, 0, 1, 0.0)
    for i in range(5 * FPS):
        tracker.update(t + i / FPS, None)
    assert tracker.closed_s == 0.0
    assert tracker.face_lost_s > 4.0


def test_reset_clears_window_but_keeps_longest_closure():
    tracker = FatigueTracker()
    t = feed(tracker, 0, 3, 0.0)
    tracker.reset()
    assert tracker.perclos is None and tracker.closed_s == 0.0
    assert tracker.longest_closure_s >= 2.8


def test_clear_window_discards_history_but_keeps_longest_closure():
    tracker = FatigueTracker()
    feed(tracker, 0, 12, 0.0)
    assert tracker.perclos == 1.0
    tracker.clear_window()
    assert tracker.perclos is None
    assert tracker.longest_closure_s >= 11.5


def test_perclos_needs_ten_seconds_of_data_before_it_is_trusted():
    tracker = FatigueTracker(window_s=30)
    feed(tracker, 0, 8, 0.0)
    assert tracker.perclos is None
    feed(tracker, 8, 4, 0.0)
    assert tracker.perclos is not None