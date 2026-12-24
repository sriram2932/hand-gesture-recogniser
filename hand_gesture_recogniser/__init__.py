"""Hand gesture recogniser.

MediaPipe finds the hand landmarks. This package classifies the gesture
from those landmarks, smooths the label over time, and draws the result.
"""

from .gestures import classify_gesture, finger_pattern, finger_states
from .smoothing import GestureSmoother, HandSmoothers

__all__ = [
    "classify_gesture",
    "finger_pattern",
    "finger_states",
    "GestureSmoother",
    "HandSmoothers",
]

__version__ = "1.0.0"
