"""Draw RGB overlays and keep the downloadable binary masks lossless."""

import colorsys
import random

import cv2
import numpy as np
from PIL import Image


def render(image, masks, points=()):
    overlay = np.array(image, copy=True)
    combined = np.zeros(overlay.shape[:2], dtype=np.uint8)
    thickness = max(1, round(min(image.size) / 450))
    hue = random.random()

    for mask in masks:
        # Start at a random hue and spread neighboring instances around the color wheel.
        color = tuple(round(255 * c) for c in colorsys.hsv_to_rgb(hue, 0.8, 1))
        hue = (hue + 0.618034) % 1
        overlay[mask] = 0.5 * overlay[mask] + 0.5 * np.asarray(color)
        combined[mask] = 255
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, contours, -1, color, thickness, cv2.LINE_AA)

    for x, y in points:
        center = (round(x), round(y))
        radius = max(4, 3 * thickness)
        cv2.circle(overlay, center, radius + 2, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(overlay, center, radius, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(overlay, center, radius // 2, (0, 0, 0), -1, cv2.LINE_AA)

    return Image.fromarray(overlay), Image.fromarray(combined)
