"""Drawing helpers: skeleton, bounding box and label.

The geometry maths here is pure Python and testable without OpenCV.
OpenCV itself is only imported inside the functions that draw, so the
rest of the package works on a machine with no camera libraries at all.
"""

from __future__ import annotations

from .gestures import _xy, normalise_handedness

# MediaPipe hand connections, as pairs of landmark indices.
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

# Colours in OpenCV BGR order. Green for the left hand, purple for the
# right, matching the look of the reel this project is based on.
HAND_COLOURS = {
    "Left": (0, 200, 0),
    "Right": (200, 0, 200),
}


def colour_for(handedness):
    return HAND_COLOURS[normalise_handedness(handedness)]


def bounding_box(landmarks, width, height, padding=12):
    """Return (x_min, y_min, x_max, y_max) in pixels, clamped to frame."""
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    points = [_xy(point) for point in landmarks]
    if not points:
        raise ValueError("no landmarks supplied")
    xs = [point[0] * width for point in points]
    ys = [point[1] * height for point in points]
    x_min = max(0, int(min(xs)) - padding)
    y_min = max(0, int(min(ys)) - padding)
    x_max = min(width - 1, int(max(xs)) + padding)
    y_max = min(height - 1, int(max(ys)) + padding)
    return x_min, y_min, x_max, y_max


def pixel_points(landmarks, width, height):
    """Convert normalised landmarks to integer pixel coordinates."""
    return [(int(x * width), int(y * height)) for x, y in map(_xy, landmarks)]


def draw_hand(frame, landmarks, handedness, label):
    """Draw skeleton, bounding box and 'Side / Label' text on a frame.

    Needs OpenCV. Raises a clear ImportError if it is not installed.
    """
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "OpenCV is needed for drawing. Install it with "
            "pip install -r requirements.txt"
        ) from exc

    side = normalise_handedness(handedness)
    colour = colour_for(side)
    height, width = frame.shape[:2]
    points = pixel_points(landmarks, width, height)

    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], colour, 2)
    for point in points:
        cv2.circle(frame, point, 4, colour, -1)

    x_min, y_min, x_max, y_max = bounding_box(landmarks, width, height)
    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), colour, 2)

    text = f"{side} / {label}"
    text_y = max(24, y_min - 10)
    cv2.putText(
        frame, text, (x_min, text_y),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2, cv2.LINE_AA,
    )
    return frame
