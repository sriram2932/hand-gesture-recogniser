"""Command line entry point: live webcam mode and a no-camera demo.

Live mode needs OpenCV and MediaPipe. Demo mode needs neither. It runs
the classifier over synthetic landmark sets and prints the results, which
is also what the README example output comes from.
"""

from __future__ import annotations

import argparse
import time

from .gestures import FINGER_NAMES, classify_gesture, finger_states
from .smoothing import HandSmoothers
from .synthetic import demo_cases


def run_demo():
    """Classify synthetic hands for every gesture, both sides. No camera."""
    lines = []
    lines.append("Hand gesture recogniser demo")
    lines.append("Synthetic landmarks only. No camera, no MediaPipe.")
    lines.append("")
    header = f"{'Hand':<6} {'Expected':<12} {'Classified':<12} Fingers up"
    lines.append(header)
    lines.append("-" * len(header))
    correct = 0
    cases = demo_cases()
    for side, expected, landmarks in cases:
        label = classify_gesture(landmarks, side)
        states = finger_states(landmarks, side)
        fingers_up = ", ".join(name for name in FINGER_NAMES if states[name])
        if not fingers_up:
            fingers_up = "none"
        if label == expected:
            correct += 1
        lines.append(f"{side:<6} {expected:<12} {label:<12} {fingers_up}")
    lines.append("")
    lines.append(f"{correct} of {len(cases)} synthetic cases classified as expected.")
    text = "\n".join(lines)
    print(text)
    return 0 if correct == len(cases) else 1


def run_live(camera_index=0, window=5):
    """Run the webcam loop. Press s to save a screenshot, q to quit."""
    try:
        import cv2
        import mediapipe as mp
    except ImportError:
        print("Live mode needs OpenCV and MediaPipe.")
        print("Install them with: pip install -r requirements.txt")
        print("Or try the no-camera demo: python -m hand_gesture_recogniser --demo")
        return 2

    from .drawing import draw_hand

    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        print(f"Could not open camera {camera_index}.")
        print("Check the camera is connected and not in use by another app.")
        return 2

    smoothers = HandSmoothers(window=window)
    previous_time = time.time()
    screenshot_count = 0

    with mp.solutions.hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    ) as hands:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("Camera stopped returning frames.")
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            if result.multi_hand_landmarks:
                pairs = zip(result.multi_hand_landmarks, result.multi_handedness)
                for hand_landmarks, handedness in pairs:
                    side = handedness.classification[0].label
                    landmarks = hand_landmarks.landmark
                    raw_label = classify_gesture(landmarks, side)
                    label = smoothers.update(side, raw_label)
                    draw_hand(frame, landmarks, side, label)

            now = time.time()
            elapsed = now - previous_time
            previous_time = now
            fps = 1.0 / elapsed if elapsed > 0 else 0.0
            cv2.putText(
                frame, f"FPS: {fps:.0f}", (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA,
            )
            cv2.putText(
                frame, "s: screenshot   q: quit", (16, frame.shape[0] - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA,
            )

            cv2.imshow("Hand gesture recogniser", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                screenshot_count += 1
                filename = f"hand-gesture-screenshot-{screenshot_count}.png"
                cv2.imwrite(filename, frame)
                print(f"Saved {filename}")

    capture.release()
    cv2.destroyAllWindows()
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="hand_gesture_recogniser",
        description="Real-time hand gesture recognition with MediaPipe landmarks.",
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="run the synthetic demo, no camera needed",
    )
    parser.add_argument(
        "--camera", type=int, default=0,
        help="camera index for live mode, default 0",
    )
    parser.add_argument(
        "--window", type=int, default=5,
        help="smoothing window in frames, default 5",
    )
    args = parser.parse_args(argv)
    if args.demo:
        return run_demo()
    return run_live(camera_index=args.camera, window=args.window)


if __name__ == "__main__":
    raise SystemExit(main())
