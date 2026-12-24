"""Label smoothing so on-screen gestures do not flicker.

A rule-based classifier can wobble for a frame or two while a hand is
moving between poses. Showing every raw label makes the text jitter.
These helpers keep a short history per hand and report the majority
label, holding the last stable label while votes are tied.
"""

from __future__ import annotations

from collections import Counter, deque

from .gestures import UNKNOWN, normalise_handedness


class GestureSmoother:
    """Majority-vote smoother for one hand."""

    def __init__(self, window=5):
        if window < 1:
            raise ValueError("window must be at least 1")
        self.window = int(window)
        self._history = deque(maxlen=self.window)
        self._stable = UNKNOWN

    def update(self, label):
        """Add one raw label and return the smoothed label."""
        if not label:
            label = UNKNOWN
        self._history.append(label)
        counts = Counter(self._history)
        top_count = max(counts.values())
        leaders = [name for name, count in counts.items() if count == top_count]
        if len(leaders) == 1:
            self._stable = leaders[0]
        elif self._stable not in leaders:
            # Tie with no previous winner in it. Prefer the newest label so
            # a deliberate pose change still registers quickly.
            for recent in reversed(self._history):
                if recent in leaders:
                    self._stable = recent
                    break
        return self._stable

    @property
    def current(self):
        return self._stable

    @property
    def history(self):
        return list(self._history)

    def reset(self):
        self._history.clear()
        self._stable = UNKNOWN


class HandSmoothers:
    """One GestureSmoother per hand, keyed by handedness."""

    def __init__(self, window=5):
        self.window = window
        self._smoothers = {}

    def update(self, handedness, label):
        side = normalise_handedness(handedness)
        if side not in self._smoothers:
            self._smoothers[side] = GestureSmoother(window=self.window)
        return self._smoothers[side].update(label)

    def current(self, handedness):
        side = normalise_handedness(handedness)
        smoother = self._smoothers.get(side)
        return smoother.current if smoother else UNKNOWN

    def reset(self, handedness=None):
        if handedness is None:
            self._smoothers.clear()
        else:
            self._smoothers.pop(normalise_handedness(handedness), None)
