"""Lightweight luminance enhancement for low-light live streams."""

from functools import lru_cache

import cv2
import numpy as np


@lru_cache(maxsize=1)
def _shadow_lift():
    values = np.arange(256, dtype=np.float32)
    weight = np.clip((160 - values) / 120, 0, 1)
    lift = 255 * np.power(values / 255, 0.78) - values
    return np.rint(values + lift * weight).astype(np.uint8)


def enhance_low_light(frame, clahe):
    """Lift shadows and blend local contrast without whitening headlights."""
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    luminance = ycrcb[:, :, 0]
    denoised = cv2.medianBlur(luminance, 3)
    # Mix a small median contribution into shadows only, retaining color and
    # keeping high-contrast lights outside the gain mask.
    blended = cv2.addWeighted(luminance, 0.8, denoised, 0.2, 0)
    lifted = cv2.LUT(blended, _shadow_lift())
    local = clahe.apply(lifted)
    mixed = cv2.addWeighted(lifted, 0.78, local, 0.22, 0)
    cv2.copyTo(luminance, cv2.inRange(luminance, 150, 255), mixed)
    ycrcb[:, :, 0] = mixed
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
