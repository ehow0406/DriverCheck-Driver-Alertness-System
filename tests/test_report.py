import pytest

from driverCheck.report import SessionError, build_report
from driverCheck.session import SessionLogger


def make_session(tmp_path):
    with SessionLogger(tmp_path, interval_s=0.5) as log:
        for i in range(0, 240):                      # 120 s sampled at 2 Hz
            t = i * 0.5
            state = "ALERT" if t < 60 else "WARNING" if t < 80 else "CRITICAL" if t < 90 else "ALERT"
            perclos = None if t < 5 else (0.4 if 60 <= t < 90 else 0.05)
            log.log(t, state, perclos, 0.0, 2.7 if t >= 85 else 0.0, 0.9, True)
    return log.path


def test_report_summarises_a_session(tmp_path):
    text = build_report(make_session(tmp_path))
    assert "Duration: 2:00" in text
    assert "1 warning(s), 1 critical" in text
    assert "Longest continuous eye closure: 2.7 s" in text
    assert "Fatigue timeline" in text


def test_missing_session_is_a_clear_error(tmp_path):
    with pytest.raises(SessionError):
        build_report(tmp_path / "nope.csv")


def test_empty_session_is_rejected(tmp_path):
    path = tmp_path / "session_20260101_000000.csv"
    path.write_text("time_s,state,perclos,closed_s,longest_closure_s,p_open,face_found\n")
    with pytest.raises(SessionError):
        build_report(path)


def test_damaged_last_row_is_skipped(tmp_path):
    path = make_session(tmp_path)
    with open(path, "a") as f:
        f.write("119.5,ALER")                         # row cut off by a crash
    assert "Duration: 2:00" in build_report(path)