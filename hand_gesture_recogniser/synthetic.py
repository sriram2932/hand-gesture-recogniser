"""Synthetic landmark sets for the demo mode and the tests.

These hands are made up. They are simple coordinate layouts that put each
finger clearly up or clearly down, so the classifier output is easy to
check by eye. They are not recorded from a real hand and they say nothing
about how well the classifier copes with a real camera feed.
"""

from __future__ import annotations

from .gestures import (
    CALL_ME,
    FIST,
    OPEN_PALM,
    PEACE_SIGN,
    POINTING,
    ROCK_ON,
    Landmark,
    normalise_handedness,
)

# Patterns in thumb, index, middle, ring, pinky order.
GESTURE_PATTERNS = {
    PEACE_SIGN: (False, True, True, False, False),
    ROCK_ON: (False, True, False, False, True),
    OPEN_PALM: (True, True, True, True, True),
    POINTING: (False, True, False, False, False),
    FIST: (False, False, False, False, False),
    CALL_ME: (True, False, False, False, True),
}


def make_hand(pattern, handedness="Right"):
    """Build 21 synthetic landmarks for a five-boolean finger pattern.

    The palm sits in the middle of the frame. Extended upright fingers get
    tips well above their PIP joints, folded fingers get tips below them.
    The thumb sticks out sideways when extended, on the side that matches
    the handedness, and tucks across the palm when folded.
    """
    side = normalise_handedness(handedness)
    pattern = tuple(bool(value) for value in pattern)
    if len(pattern) != 5:
        raise ValueError(f"expected 5 finger states, got {len(pattern)}")
    thumb_up, index_up, middle_up, ring_up, pinky_up = pattern

    # x positions for index, middle, ring, pinky knuckles.
    knuckle_x = {"index": 0.42, "middle": 0.50, "ring": 0.58, "pinky": 0.66}
    if side == "Left":
        knuckle_x = {name: 1.0 - x for name, x in knuckle_x.items()}

    points = [None] * 21
    points[0] = Landmark(0.50, 0.85)  # wrist

    # Thumb chain: CMC, MCP, IP, tip.
    if side == "Right":
        thumb_base_x, direction = 0.42, -1.0
    else:
        thumb_base_x, direction = 0.58, 1.0
    if thumb_up:
        thumb_xs = [thumb_base_x + direction * step for step in (0.02, 0.06, 0.10, 0.16)]
        thumb_ys = [0.72, 0.66, 0.60, 0.52]
    else:
        # Folded across the palm, tip back towards the middle of the hand.
        thumb_xs = [thumb_base_x + direction * step for step in (0.02, 0.04, 0.03, -0.02)]
        thumb_ys = [0.72, 0.68, 0.64, 0.62]
    for offset, (x, y) in enumerate(zip(thumb_xs, thumb_ys)):
        points[1 + offset] = Landmark(x, y)

    # Upright fingers: MCP, PIP, DIP, tip.
    fingers = [
        ("index", index_up, 5),
        ("middle", middle_up, 9),
        ("ring", ring_up, 13),
        ("pinky", pinky_up, 17),
    ]
    for name, extended, start in fingers:
        x = knuckle_x[name]
        if extended:
            ys = [0.55, 0.42, 0.32, 0.20]
        else:
            ys = [0.55, 0.48, 0.56, 0.62]
        for offset, y in enumerate(ys):
            points[start + offset] = Landmark(x, y)

    return points


def demo_cases():
    """Return (handedness, expected label, landmarks) for every gesture."""
    cases = []
    for label, pattern in GESTURE_PATTERNS.items():
        for side in ("Left", "Right"):
            cases.append((side, label, make_hand(pattern, side)))
    return cases
