import pytest

from hand_gesture_recogniser.drawing import (
    HAND_CONNECTIONS,
    bounding_box,
    colour_for,
    pixel_points,
)
from hand_gesture_recogniser.gestures import FIST, PEACE_SIGN, UNKNOWN, Landmark
from hand_gesture_recogniser.smoothing import GestureSmoother, HandSmoothers
from hand_gesture_recogniser.synthetic import GESTURE_PATTERNS, make_hand


def test_smoother_starts_unknown():
    assert GestureSmoother().current == UNKNOWN


def test_smoother_majority_wins():
    smoother = GestureSmoother(window=5)
    results = [smoother.update(label) for label in
               [PEACE_SIGN, PEACE_SIGN, FIST, PEACE_SIGN, FIST]]
    assert results[-1] == PEACE_SIGN


def test_smoother_ignores_single_frame_flicker():
    smoother = GestureSmoother(window=5)
    for _ in range(4):
        smoother.update(PEACE_SIGN)
    assert smoother.update(FIST) == PEACE_SIGN


def test_smoother_eventually_follows_a_new_pose():
    smoother = GestureSmoother(window=5)
    for _ in range(5):
        smoother.update(PEACE_SIGN)
    results = [smoother.update(FIST) for _ in range(5)]
    assert results[-1] == FIST


def test_smoother_window_of_one_is_raw():
    smoother = GestureSmoother(window=1)
    assert smoother.update(PEACE_SIGN) == PEACE_SIGN
    assert smoother.update(FIST) == FIST


def test_smoother_rejects_bad_window():
    with pytest.raises(ValueError):
        GestureSmoother(window=0)


def test_smoother_reset():
    smoother = GestureSmoother()
    smoother.update(PEACE_SIGN)
    smoother.reset()
    assert smoother.current == UNKNOWN
    assert smoother.history == []


def test_smoother_empty_label_counts_as_unknown():
    smoother = GestureSmoother(window=3)
    assert smoother.update("") == UNKNOWN
    assert smoother.update(None) == UNKNOWN


def test_hand_smoothers_keep_hands_separate():
    smoothers = HandSmoothers(window=3)
    smoothers.update("Left", PEACE_SIGN)
    smoothers.update("Left", PEACE_SIGN)
    smoothers.update("Right", FIST)
    smoothers.update("Right", FIST)
    assert smoothers.current("Left") == PEACE_SIGN
    assert smoothers.current("Right") == FIST


def test_hand_smoothers_unseen_hand_is_unknown():
    assert HandSmoothers().current("Left") == UNKNOWN


def test_hand_smoothers_reset_one_hand():
    smoothers = HandSmoothers(window=3)
    smoothers.update("Left", PEACE_SIGN)
    smoothers.update("Right", FIST)
    smoothers.reset("Left")
    assert smoothers.current("Left") == UNKNOWN
    assert smoothers.current("Right") == FIST


def test_bounding_box_covers_landmarks_with_padding():
    landmarks = [Landmark(0.25, 0.25), Landmark(0.75, 0.75)]
    assert bounding_box(landmarks, 200, 100, padding=10) == (40, 15, 160, 85)


def test_bounding_box_clamps_to_frame():
    landmarks = [Landmark(0.0, 0.0), Landmark(1.0, 1.0)]
    x_min, y_min, x_max, y_max = bounding_box(landmarks, 640, 480, padding=20)
    assert (x_min, y_min) == (0, 0)
    assert (x_max, y_max) == (639, 479)


def test_bounding_box_of_synthetic_hand():
    landmarks = make_hand(GESTURE_PATTERNS[PEACE_SIGN], "Right")
    x_min, y_min, x_max, y_max = bounding_box(landmarks, 640, 480)
    assert 0 <= x_min < x_max < 640
    assert 0 <= y_min < y_max < 480


def test_bounding_box_rejects_empty_and_bad_size():
    with pytest.raises(ValueError):
        bounding_box([], 640, 480)
    with pytest.raises(ValueError):
        bounding_box([Landmark(0.5, 0.5)], 0, 480)


def test_pixel_points_scale_correctly():
    points = pixel_points([Landmark(0.5, 0.25), Landmark(1.0, 1.0)], 640, 480)
    assert points == [(320, 120), (640, 480)]


def test_colours_differ_by_side():
    assert colour_for("Left") == (0, 200, 0)
    assert colour_for("Right") == (200, 0, 200)
    assert colour_for("Left") != colour_for("Right")


def test_hand_connections_reference_valid_landmarks():
    for start, end in HAND_CONNECTIONS:
        assert 0 <= start < 21
        assert 0 <= end < 21
        assert start != end
