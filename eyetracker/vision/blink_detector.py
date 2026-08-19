from __future__ import annotations

from eyetracker.compat import StrEnum
from eyetracker.vision.models import EyeObservation


class BlinkState(StrEnum):
    OPEN = "open"
    CLOSING = "closing"
    CLOSED = "closed"
    OPENING = "opening"


class BlinkDetector:
    def __init__(self, close_threshold: float = 0.16, open_threshold: float = 0.19) -> None:
        if close_threshold >= open_threshold:
            raise ValueError("blink close threshold must be below open threshold")
        self.close_threshold = close_threshold
        self.open_threshold = open_threshold
        self.state = BlinkState.OPEN
        self.left_state = BlinkState.OPEN
        self.right_state = BlinkState.OPEN

    def _update_eye(self, state: BlinkState, eye: EyeObservation | None) -> BlinkState:
        if eye is None:
            return BlinkState.CLOSED
        ratio = eye.aspect_ratio
        if state in (BlinkState.OPEN, BlinkState.OPENING):
            if ratio < self.close_threshold:
                return BlinkState.CLOSED if state is BlinkState.CLOSING else BlinkState.CLOSING
            return BlinkState.OPEN
        if ratio >= self.open_threshold:
            return BlinkState.OPENING
        return BlinkState.CLOSED

    def update(
        self, left_eye: EyeObservation | None, right_eye: EyeObservation | None
    ) -> BlinkState:
        self.left_state = self._update_eye(self.left_state, left_eye)
        self.right_state = self._update_eye(self.right_state, right_eye)
        states = (self.left_state, self.right_state)
        if BlinkState.CLOSED in states:
            self.state = BlinkState.CLOSED
        elif BlinkState.CLOSING in states:
            self.state = BlinkState.CLOSING
        elif BlinkState.OPENING in states:
            self.state = BlinkState.OPENING
        else:
            self.state = BlinkState.OPEN
        return self.state

    @property
    def gaze_blocked(self) -> bool:
        return any(
            state in (BlinkState.CLOSING, BlinkState.CLOSED)
            for state in (self.left_state, self.right_state)
        )
