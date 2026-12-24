import pytest

from hand_gesture_recogniser.gestures import (
    CALL_ME,
    FIST,
    OPEN_PALM,
    PEACE_SIGN,
    POINTING,
    ROCK_ON,
    UNKNOWN,
    Landmark,
    classify_gesture,
    classify_pattern,
    finger_pattern,
    finger_states,
    known_gestures,
    normalise_handedness,
)
from hand_gesture_recogniser.synthetic import GESTURE_PATTERNS, demo_cases, make_hand

ALL_GESTURES = [PEACE_SIGN, ROCK_ON, OPEN_PALM, POINTING, FIST, CALL_ME]


@pytest.mark.parametrize("label", ALL_GESTURES)
@pytest.mark.parametrize("side", ["Left", "Right"])
def test_every_gesture_both_hands(label, side):
    landmarks = make_hand(GESTURE_PATTERNS[label], side)
    assert classify_gesture(landmarks, side) == label


@pytest.mark.parametrize("label", ALL_GESTURES)
@pytest.mark.parametrize("side", ["Left", "Right"])
def test_finger_pattern_matches_input(label, side):
    pattern = GESTURE_PATTERNS[label]
    landmarks = make_hand(pattern, side)
    assert finger_pattern(landmarks, side) == pattern


def test_demo_cases_all_classify_as_expected():
    for side, expected, landmarks in demo_cases():
        assert classify_gesture(landmarks, side) == expected


def test_thumb_extended_right_hand():
    landmarks = make_hand((True, False, False, False, False), "Right")
    assert finger_states(landmarks, "Right")["thumb"] is True


def test_thumb_extended_left_hand():
    landmarks = make_hand((True, False, False, False, False), "Left")
    assert finger_states(landmarks, "Left")["thumb"] is True


def test_thumb_logic_flips_with_handedness():
    # Same coordinates, opposite handedness label, opposite thumb reading.
    landmarks = make_hand((True, True, True, True, True), "Right")
    assert finger_states(landmarks, "Right")["thumb"] is True
    assert finger_states(landmarks, "Left")["thumb"] is False


def test_thumb_folded_both_hands():
    for side in ("Left", "Right"):
        landmarks = make_hand((False, True, True, False, False), side)
        assert finger_states(landmarks, side)["thumb"] is False


@pytest.mark.parametrize(
    "pattern",
    [
        (True, False, False, False, False),   # thumb only
        (False, False, True, False, False),   # middle only
        (False, True, True, True, False),     # three fingers
        (True, True, False, False, False),    # thumb and index
        (False, False, False, True, True),    # ring and pinky
        (True, True, True, True, False),      # all but pinky
    ],
)
def test_unknown_patterns(pattern):
    assert classify_pattern(pattern) == UNKNOWN
    for side in ("Left", "Right"):
        assert classify_gesture(make_hand(pattern, side), side) == UNKNOWN


def test_classify_pattern_rejects_wrong_length():
    with pytest.raises(ValueError):
        classify_pattern((True, False, True))


def test_wrong_landmark_count_rejected():
    with pytest.raises(ValueError):
        classify_gesture([Landmark(0.5, 0.5)] * 20, "Right")


def test_bad_handedness_rejected():
    landmarks = make_hand(GESTURE_PATTERNS[FIST], "Right")
    with pytest.raises(ValueError):
        classify_gesture(landmarks, "middle")


def test_handedness_is_case_insensitive():
    assert normalise_handedness(" left ") == "Left"
    assert normalise_handedness("RIGHT") == "Right"


def test_landmarks_as_tuples_and_dicts():
    landmarks = make_hand(GESTURE_PATTERNS[PEACE_SIGN], "Right")
    as_tuples = [(point.x, point.y) for point in landmarks]
    as_dicts = [{"x": point.x, "y": point.y} for point in landmarks]
    assert classify_gesture(as_tuples, "Right") == PEACE_SIGN
    assert classify_gesture(as_dicts, "Right") == PEACE_SIGN


def test_finger_states_keys_in_order():
    landmarks = make_hand(GESTURE_PATTERNS[OPEN_PALM], "Left")
    states = finger_states(landmarks, "Left")
    assert list(states) == ["thumb", "index", "middle", "ring", "pinky"]
    assert all(states.values())


def test_known_gestures_lists_everything():
    assert known_gestures() == ALL_GESTURES + [UNKNOWN]


def test_synthetic_hand_has_21_landmarks_in_frame():
    for side, _label, landmarks in demo_cases():
        assert len(landmarks) == 21
        for point in landmarks:
            assert 0.0 <= point.x <= 1.0
            assert 0.0 <= point.y <= 1.0


def test_make_hand_rejects_wrong_pattern_length():
    with pytest.raises(ValueError):
        make_hand((True, False), "Right")
