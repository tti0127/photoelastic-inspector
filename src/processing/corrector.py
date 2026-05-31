from __future__ import annotations
import numpy as np
from PIL import Image

# Color of the reference region under zero-stress (calibrate once per washer batch)
C_REF = np.array([128.0, 128.0, 128.0], dtype=np.float32)


class EnvironmentCorrector:
    """
    Correct measurement region color using reference region as baseline.

    Formula (from report):
        C_corrected(x,y) = C_measured(x,y) - μ(C_ref_region) + C_ref
    """

    def __init__(self, c_ref: np.ndarray = C_REF):
        self.c_ref = c_ref

    def correct(self, m_region: Image.Image, r_region: Image.Image) -> Image.Image:
        m = np.array(m_region.convert("RGB")).astype(np.float32)
        r = np.array(r_region.convert("RGB")).astype(np.float32)

        # Mean color of reference region (non-zero pixels only)
        mask = r.sum(axis=2) > 0
        mu_r = r[mask].mean(axis=0) if mask.any() else self.c_ref

        corrected = np.clip(m - mu_r + self.c_ref, 0, 255).astype(np.uint8)
        return Image.fromarray(corrected)
