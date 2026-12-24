from hand_gesture_recogniser.app import main, run_demo
from hand_gesture_recogniser.gestures import classify_gesture
from hand_gesture_recogniser.synthetic import demo_cases


def test_demo_runs_and_reports_all_correct(capsys):
    assert run_demo() == 0
    output = capsys.readouterr().out
    assert "12 of 12 synthetic cases classified as expected." in output
    for label in ("Peace sign", "Rock on", "Open palm",
                  "Pointing", "Fist", "Call me"):
        assert label in output


def test_demo_mentions_synthetic_data(capsys):
    run_demo()
    output = capsys.readouterr().out
    assert "Synthetic landmarks only" in output


def test_main_demo_flag(capsys):
    assert main(["--demo"]) == 0
    assert "Hand gesture recogniser demo" in capsys.readouterr().out


def test_demo_cases_cover_both_hands_for_each_gesture():
    cases = demo_cases()
    assert len(cases) == 12
    pairs = {(side, label) for side, label, _landmarks in cases}
    assert len(pairs) == 12
    for side, expected, landmarks in cases:
        assert classify_gesture(landmarks, side) == expected
