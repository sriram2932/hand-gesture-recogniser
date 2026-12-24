"""Run the synthetic demo without installing anything."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hand_gesture_recogniser.app import run_demo

if __name__ == "__main__":
    raise SystemExit(run_demo())
