from driverCheck.alerts import AlertState, AlertStateMachine, Thresholds


def run(machine, start_s, seconds, perclos, closed_s_fn, face_lost_s=0.0, fps=30):
    changes = []
    for i in range(int(seconds * fps)):
        t = start_s + i / fps
        change = machine.update(t, perclos, closed_s_fn(i / fps), face_lost_s)
        if change:
            changes.append(change)
    return changes


def test_normal_conditions_stay_alert():
    machine = AlertStateMachine()
    assert run(machine, 0, 10, 0.05, lambda s: 0.0) == []
    assert machine.state == AlertState.ALERT


def test_a_short_blink_does_not_raise_an_alert():
    machine = AlertStateMachine()
    run(machine, 0, 0.4, 0.05, lambda s: s)       # 0.4 s closure
    assert machine.state == AlertState.ALERT


def test_long_closure_escalates_warning_then_critical():
    machine = AlertStateMachine()
    changes = run(machine, 0, 2.5, 0.05, lambda s: s)
    assert [c.new for c in changes] == [AlertState.WARNING, AlertState.CRITICAL]
    assert machine.state == AlertState.CRITICAL


def test_high_perclos_alone_raises_warning():
    machine = AlertStateMachine()
    run(machine, 0, 1, 0.25, lambda s: 0.0)
    assert machine.state == AlertState.WARNING


def test_waking_after_a_microsleep_returns_straight_to_alert():
    hold = 1.0     # the test sets its own value, so it doesn't depend on the default
    machine = AlertStateMachine(Thresholds(critical_recover_s=hold))
    run(machine, 0, 2.5, 0.30, lambda s: s)        # long closure -> CRITICAL
    assert machine.state == AlertState.CRITICAL

    # Eyes open again, but PERCLOS is still elevated from the closure.
    change, t = None, 3.0
    while change is None and t < 10:
        change = machine.update(t, 0.30, 0.0, 0.0)
        t += 1 / 30
    assert change is not None
    assert change.new == AlertState.ALERT and change.clear_history
    assert hold <= change.time_s - 3 < hold + 0.5  # after the hold time, not instant

    # The monitor clears the PERCLOS window at this point, so PERCLOS restarts
    # from "warming up" (None) and the state stays ALERT.
    assert run(machine, t, 3, None, lambda s: 0.0) == []
    assert machine.state == AlertState.ALERT


def test_waking_is_acknowledged_even_when_perclos_is_still_critical():
    hold = 1.0
    machine = AlertStateMachine(Thresholds(critical_recover_s=hold))
    run(machine, 0, 2.5, 0.40, lambda s: s)        # closure, and PERCLOS is critical too
    assert machine.state == AlertState.CRITICAL

    change, t = None, 3.0
    while change is None and t < 10:
        change = machine.update(t, 0.40, 0.0, 0.0)  # eyes open, PERCLOS still high
        t += 1 / 30
    assert change is not None
    assert change.new == AlertState.ALERT and change.clear_history
    assert hold <= change.time_s - 3 < hold + 0.5


def test_critical_from_high_perclos_recovers_step_by_step():
    machine = AlertStateMachine()
    run(machine, 0, 1, 0.40, lambda s: 0.0)        # CRITICAL purely from PERCLOS
    assert machine.state == AlertState.CRITICAL
    changes = run(machine, 1, 6, 0.05, lambda s: 0.0)
    assert [c.new for c in changes] == [AlertState.WARNING, AlertState.ALERT]
    assert not any(c.clear_history for c in changes)


def test_a_missing_face_does_not_count_as_responding():
    machine = AlertStateMachine()
    run(machine, 0, 2.5, 0.05, lambda s: s)        # CRITICAL from a long closure
    changes = run(machine, 3, 6, None, lambda s: 0.0, face_lost_s=5.0)
    assert [c.new for c in changes] == [AlertState.WARNING]
    assert not any(c.clear_history for c in changes)


def test_missing_driver_raises_warning():
    machine = AlertStateMachine()
    run(machine, 0, 1, None, lambda s: 0.0, face_lost_s=4.0)
    assert machine.state == AlertState.WARNING


def test_reset_returns_to_alert():
    machine = AlertStateMachine()
    run(machine, 0, 2.5, 0.05, lambda s: s)
    machine.reset()
    assert machine.state == AlertState.ALERT