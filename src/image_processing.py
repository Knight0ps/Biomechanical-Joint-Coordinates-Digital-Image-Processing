from __future__ import annotations

"""Classical 2D color-marker segmentation and sub-pixel centroid extraction."""

from dataclasses import dataclass

import cv2
import numpy as np

MARKER_GROUPS_BGR: dict[str, tuple[int, int, int]] = {
    "right": (36, 42, 235),
    "left": (235, 195, 25),
    "center": (55, 225, 45),
}

DEFAULT_HSV_RANGES: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    "right": [
        ((0, 110, 100), (12, 255, 255)),
        ((168, 110, 100), (179, 255, 255)),
    ],
    "left": [
        ((90, 110, 100), (120, 255, 255)),
    ],
    "center": [
        ((40, 110, 100), (80, 255, 255)),
    ],
}


@dataclass
class MarkerDetectionResult:
    """Intermediate masks, annotated frame, and sub-pixel 2D marker centroids."""

    detections: list[dict]
    blurred_bgr: np.ndarray
    hsv_mask: np.ndarray
    cleaned_mask: np.ndarray
    annotated_bgr: np.ndarray


def detect_joint_markers(
    image_bgr: np.ndarray,
    gaussian_ksize: int = 5,
    morph_ksize: int = 3,
    sat_min: int = 110,
    val_min: int = 100,
    min_area: float = 10.0,
    max_area: float = 1800.0,
    min_circularity: float = 0.40,
) -> MarkerDetectionResult:
    """Segment colored joint markers via HSV thresholding, morphology, and contour moments."""
    if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3 or image_bgr.size == 0:
        raise ValueError("image_bgr must be a non-empty (H, W, 3) BGR array.")

    img_u8 = image_bgr if image_bgr.dtype == np.uint8 else np.clip(image_bgr, 0, 255).astype(np.uint8)

    k_gauss = max(1, int(gaussian_ksize))
    if k_gauss % 2 == 0:
        k_gauss += 1
    blurred_bgr = cv2.GaussianBlur(img_u8, (k_gauss, k_gauss), 0) if k_gauss > 1 else img_u8.copy()

    hsv = cv2.cvtColor(blurred_bgr, cv2.COLOR_BGR2HSV)

    k_morph = max(1, int(morph_ksize))
    if k_morph > 1 and k_morph % 2 == 0:
        k_morph += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_morph, k_morph)) if k_morph > 1 else None

    s_lo = int(np.clip(sat_min, 0, 255))
    v_lo = int(np.clip(val_min, 0, 255))

    height, width = img_u8.shape[:2]
    hsv_mask = np.zeros((height, width), dtype=np.uint8)
    cleaned_mask = np.zeros((height, width), dtype=np.uint8)
    detections: list[dict] = []

    for group, ranges in DEFAULT_HSV_RANGES.items():
        group_raw = np.zeros((height, width), dtype=np.uint8)
        for low, high in ranges:
            lower = np.array([low[0], s_lo, v_lo], dtype=np.uint8)
            upper = np.array([high[0], max(s_lo, high[1]), max(v_lo, high[2])], dtype=np.uint8)
            group_raw = cv2.bitwise_or(group_raw, cv2.inRange(hsv, lower, upper))

        hsv_mask = cv2.bitwise_or(hsv_mask, group_raw)

        if kernel is not None:
            group_clean = cv2.morphologyEx(group_raw, cv2.MORPH_OPEN, kernel)
            group_clean = cv2.morphologyEx(group_clean, cv2.MORPH_CLOSE, kernel)
        else:
            group_clean = group_raw.copy()

        cleaned_mask = cv2.bitwise_or(cleaned_mask, group_clean)

        contours, _ = cv2.findContours(group_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        group_dets: list[dict] = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area or area > max_area:
                continue
            perimeter = float(cv2.arcLength(cnt, True))
            if perimeter <= 1e-6:
                continue
            circularity = float(4.0 * np.pi * area / (perimeter * perimeter))
            if circularity < min_circularity:
                continue
            moments = cv2.moments(cnt)
            m00 = float(moments["m00"])
            if m00 <= 1e-9:
                continue
            u = float(moments["m10"] / m00)
            v = float(moments["m01"] / m00)
            group_dets.append(
                {
                    "uv": np.array([u, v], dtype=float),
                    "group": group,
                    "area": area,
                    "circularity": circularity,
                }
            )

        group_dets.sort(key=lambda d: (float(d["uv"][1]), float(d["uv"][0])))
        detections.extend(group_dets)

    annotated_bgr = img_u8.copy()
    for det in detections:
        u, v = float(det["uv"][0]), float(det["uv"][1])
        cu, cv_i = int(round(u)), int(round(v))
        ring_radius = max(10, int(round(np.sqrt(det["area"] / np.pi))) + 4)
        color = MARKER_GROUPS_BGR[det["group"]]
        cv2.circle(annotated_bgr, (cu, cv_i), ring_radius, color, 2, lineType=cv2.LINE_AA)
        cv2.line(annotated_bgr, (cu - 4, cv_i), (cu + 4, cv_i), (245, 245, 245), 1, lineType=cv2.LINE_AA)
        cv2.line(annotated_bgr, (cu, cv_i - 4), (cu, cv_i + 4), (245, 245, 245), 1, lineType=cv2.LINE_AA)

    return MarkerDetectionResult(
        detections=detections,
        blurred_bgr=blurred_bgr,
        hsv_mask=hsv_mask,
        cleaned_mask=cleaned_mask,
        annotated_bgr=annotated_bgr,
    )
