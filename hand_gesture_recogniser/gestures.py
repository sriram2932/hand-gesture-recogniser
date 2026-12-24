"""Rule-based gesture classification from 21 hand landmarks.

MediaPipe Hands returns 21 landmarks per hand. This module takes those
landmarks, in normalised image coordinates where x grows to the right and
y grows downwards, and works out which fingers are extended. It then maps
the five-finger pattern to a gesture name.

Nothing here needs a camera, OpenCV or MediaPipe, so the whole classifier
can be unit tested with made-up landmark coordinates.

Landmark indices used (MediaPipe convention):
    0 wrist
    thumb:  1 CMC, 2 MCP, 3 IP, 4 tip
    index:  5 MCP, 6 PIP, 7 DIP, 8 tip
    middle: 9 MCP, 10 PIP, 11 DIP, 12 tip
    ring:   13 MCP, 14 PIP, 15 DIP, 16 tip
    pinky:  17 MCP, 18 PIP, 19 DIP, 20 tip
"""

from __future__ import annotations

from dataclasses import dataclass

# Finger order used everywhere in this project.
FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")

# (tip index, PIP index) for the four fingers that point up.
_UPRIGHT_FINGERS = {
    "index": (8, 6),
    "middle": (12, 10),
    "ring": (16, 14),
    "pinky": (20, 18),
}

THUMB_TIP = 4
THUMB_IP = 3

# Gesture labels. Kept as plain strings so they can go straight on screen.
PEACE_SIGN = "Peace sign"
ROCK_ON = "Rock on"
OPEN_PALM = "Open palm"
POINTING = "Pointing"
FIST = "Fist"
CALL_ME = "Call me"
UNKNOWN = "Unknown"

# Pattern order is thumb, index, middle, ring, pinky. True means extended.
_PATTERNS = {
    (False, True, True, False, False): PEACE_SIGN,
    (False, True, False, False, True): ROCK_ON,
    (True, True, True, True, True): OPEN_PALM,
    (False, True, False, False, False): POINTING,
    (False, False, False, False, False): FIST,
    (True, False, False, False, True): CALL_ME,
}


@dataclass(frozen=True)
class Landmark:
    """One hand landmark in normalised image coordinates."""

    x: float
    y: float
    z: float = 0.0


def _xy(point):
    """Accept a Landmark, a mapping, an object with x/y, or an (x, y) pair."""
    if isinstance(point, Landmark):
        return point.x, point.y
    if isinstance(point, dict):
        return float(point["x"]), float(point["y"])
    if hasattr(point, "x") and hasattr(point, "y"):
        return float(point.x), float(point.y)
    x, y = point[0], point[1]
    return float(x), float(y)


def normalise_handedness(handedness):
    """Return 'Left' or 'Right', raising ValueError for anything else."""
    if not isinstance(handedness, str):
        raise ValueError("handedness must be 'Left' or 'Right'")
    cleaned = handedness.strip().capitalize()
    if cleaned not in ("Left", "Right"):
        raise ValueError("handedness must be 'Left' or 'Right'")
    return cleaned


def finger_states(landmarks, handedness):
    """Return a dict of finger name to True if that finger is extended.

    The four upright fingers count as extended when the tip sits above the
    PIP joint on screen, which means a smaller y value. The thumb extends
    sideways instead. With the palm facing the camera, a right hand has its
    thumb on the left of the image, so an extended thumb tip sits further
    left than its IP joint. A left hand is the mirror image.
    """
    side = normalise_handedness(handedness)
    points = [_xy(point) for point in landmarks]
    if len(points) != 21:
        raise ValueError(f"expected 21 landmarks, got {len(points)}")

    states = {}
    thumb_tip_x = points[THUMB_TIP][0]
    thumb_ip_x = points[THUMB_IP][0]
    if side == "Right":
        states["thumb"] = thumb_tip_x < thumb_ip_x
    else:
        states["thumb"] = thumb_tip_x > thumb_ip_x

    for name, (tip, pip) in _UPRIGHT_FINGERS.items():
        states[name] = points[tip][1] < points[pip][1]

    return {name: states[name] for name in FINGER_NAMES}


def finger_pattern(landmarks, handedness):
    """Return the five finger states as a tuple in FINGER_NAMES order."""
    states = finger_states(landmarks, handedness)
    return tuple(states[name] for name in FINGER_NAMES)


def classify_pattern(pattern):
    """Map a five-boolean finger pattern to a gesture label."""
    pattern = tuple(bool(value) for value in pattern)
    if len(pattern) != 5:
        raise ValueError(f"expected 5 finger states, got {len(pattern)}")
    return _PATTERNS.get(pattern, UNKNOWN)


def classify_gesture(landmarks, handedness):
    """Classify one hand from its 21 landmarks and handedness label."""
    return classify_pattern(finger_pattern(landmarks, handedness))


def known_gestures():
    """Return the gesture labels this classifier can produce, plus Unknown."""
    return [PEACE_SIGN, ROCK_ON, OPEN_PALM, POINTING, FIST, CALL_ME, UNKNOWN]
