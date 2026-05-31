from __future__ import annotations
import cv2
import numpy as np
from PIL import Image


class WasherDetector:
    """Detect washer circle and split into M (measurement) and R (reference) regions."""

    def __init__(
        self,
        m_ratio: float = 0.60,       # M region: bolt hole ~ m_ratio * r
        r_inner_ratio: float = 0.75,  # R region inner boundary
        r_outer_ratio: float = 0.95,  # R region outer boundary
    ):
        self.m_ratio = m_ratio
        self.r_inner = r_inner_ratio
        self.r_outer = r_outer_ratio

    def detect(
        self, image: Image.Image
    ) -> tuple[Image.Image | None, Image.Image | None, tuple | None]:
        """
        Returns (m_region, r_region, (cx, cy, radius)).
        All None if washer not found.
        """
        img = np.array(image.convert("RGB"))
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (9, 9), 2)

        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=50,
            param1=50,
            param2=30,
            minRadius=30,
            maxRadius=400,
        )

        if circles is None:
            return None, None, None

        cx, cy, r = np.uint16(np.around(circles[0][0]))
        m = self._crop_circle(img, cx, cy, int(r * self.m_ratio))
        ref = self._crop_annulus(img, cx, cy, int(r * self.r_inner), int(r * self.r_outer))
        return m, ref, (int(cx), int(cy), int(r))

    # ------------------------------------------------------------------
    def _crop_circle(self, img: np.ndarray, cx: int, cy: int, radius: int) -> Image.Image:
        mask = np.zeros(img.shape[:2], dtype=np.uint8)
        cv2.circle(mask, (cx, cy), radius, 255, -1)
        out = cv2.bitwise_and(img, img, mask=mask)
        x1, y1 = max(0, cx - radius), max(0, cy - radius)
        x2, y2 = min(img.shape[1], cx + radius), min(img.shape[0], cy + radius)
        return Image.fromarray(out[y1:y2, x1:x2])

    def _crop_annulus(
        self, img: np.ndarray, cx: int, cy: int, r_in: int, r_out: int
    ) -> Image.Image:
        mask = np.zeros(img.shape[:2], dtype=np.uint8)
        cv2.circle(mask, (cx, cy), r_out, 255, -1)
        cv2.circle(mask, (cx, cy), r_in, 0, -1)
        out = cv2.bitwise_and(img, img, mask=mask)
        x1, y1 = max(0, cx - r_out), max(0, cy - r_out)
        x2, y2 = min(img.shape[1], cx + r_out), min(img.shape[0], cy + r_out)
        return Image.fromarray(out[y1:y2, x1:x2])
