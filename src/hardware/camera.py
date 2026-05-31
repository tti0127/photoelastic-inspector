from __future__ import annotations
from PIL import Image
import numpy as np

try:
    from picamera2 import Picamera2
    _PICAM = True
except ImportError:
    _PICAM = False

import cv2


class Camera:
    """Wrapper that uses picamera2 on RPi and OpenCV elsewhere."""

    def __init__(self, resolution: tuple[int, int] = (1920, 1080)):
        self.resolution = resolution
        if _PICAM:
            self._cam = Picamera2()
            cfg = self._cam.create_still_configuration(
                main={"size": resolution, "format": "RGB888"}
            )
            self._cam.configure(cfg)
            self._cam.start()
        else:
            self._cam = cv2.VideoCapture(0)
            self._cam.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
            self._cam.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])

    def capture(self) -> Image.Image | None:
        if _PICAM:
            frame = self._cam.capture_array()
            return Image.fromarray(frame)
        ret, frame = self._cam.read()
        if not ret:
            return None
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    def close(self):
        if _PICAM:
            self._cam.stop()
        else:
            self._cam.release()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
