"""Webcam access with graceful errors."""
from __future__ import annotations

import time
from typing import List, Optional, Tuple

import cv2


class CameraError(RuntimeError):
    pass


class CameraStream:
    def __init__(self, index: int = 0, width: int = 640, height: int = 480, mirror: bool = True) -> None:
        self.index, self.width, self.height, self.mirror = index, width, height, mirror
        self._cap: Optional[cv2.VideoCapture] = None
        self._t0 = 0.0

    def open(self) -> None:
        cap = cv2.VideoCapture(self.index)
        if not cap.isOpened():
            cap.release()
            raise CameraError(f"Cannot open camera {self.index}. Check that it is connected, not used by another "
                              f"application, and that the OS has given this app camera permission.")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap, self._t0 = cap, time.monotonic()

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def read(self) -> Tuple[bool, Optional["cv2.Mat"], float]:
        """Returns (ok, mirrored BGR frame, seconds since open())."""
        if not self.is_open:
            return False, None, 0.0
        ok, frame = self._cap.read()
        if not ok:
            return False, None, 0.0
        if self.mirror:
            frame = cv2.flip(frame, 1)
        return True, frame, time.monotonic() - self._t0

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @staticmethod
    def list_cameras(max_index: int = 4) -> List[int]:
        found = []
        for i in range(max_index):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                found.append(i)
            cap.release()
        return found
