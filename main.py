import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from face_detection import FaceDetection
from makeup import (
    apply_lipstick, LIPSTICK_COLORS,
    apply_blush, BLUSH_COLORS,
    apply_eyeshadow, EYESHADOW_COLORS,
    apply_eyeliner, EYELINER_COLORS, EYELINER_STYLES
)


# ------------------------------------------------------------
# GLOW BEAUTY STUDIO
# Minimal White & Rose Gold | Professional Sidebar Layout
# ------------------------------------------------------------

BG = "#FBF9F8"
PANEL = "#FFFFFF"
SIDEBAR = "#F7F1EF"
ROSE_GOLD = "#B88978"
ROSE_DARK = "#916858"
ROSE_LIGHT = "#E9D8D1"
TEXT = "#403936"
MUTED = "#8B817D"
BORDER = "#EDE5E1"
SUCCESS = "#64836F"

APP_TITLE = "GLOW BEAUTY STUDIO"
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

# Explicit OpenCV BGR palette. This keeps the displayed swatch and applied shade
# consistent (the previous imported lipstick renderer shifted red toward purple).
LIPSTICK_COLORS = {
    "Ruby Red": (28, 32, 190),
    "Rose Pink": (145, 88, 205),
    "Nude Peach": (150, 165, 205),
    "Berry": (105, 38, 118),
    "Coral": (62, 105, 225),
    "Maroon": (48, 18, 92),
}

def apply_lipstick(frame, landmarks, color, intensity=0.45):
    """Apply a realistic, softly blended lip tint using MediaPipe lip landmarks."""
    h, w = frame.shape[:2]
    pts = landmarks.landmark if hasattr(landmarks, "landmark") else landmarks
    outer_ids = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
                 409, 270, 269, 267, 0, 37, 39, 40, 185]
    inner_ids = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308,
                 324, 318, 402, 317, 14, 87, 178, 88, 95]
    outer = np.array([[int(pts[i].x * w), int(pts[i].y * h)] for i in outer_ids], dtype=np.int32)
    inner = np.array([[int(pts[i].x * w), int(pts[i].y * h)] for i in inner_ids], dtype=np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [outer], 255)
    cv2.fillPoly(mask, [inner], 0)
    mask = cv2.GaussianBlur(mask, (7, 7), 1.8)
    # A restrained alpha preserves lip lines and natural highlights.
    strength = float(np.clip(intensity, 0.0, 1.0))
    alpha = (mask.astype(np.float32) / 255.0) * (0.62 * strength)
    alpha = alpha[:, :, None]
    tint = np.empty_like(frame)
    tint[:] = tuple(int(v) for v in color)
    result = frame.astype(np.float32) * (1.0 - alpha) + tint.astype(np.float32) * alpha
    return np.clip(result, 0, 255).astype(np.uint8)


def apply_eyeshadow(frame, landmarks, color, intensity=0.45):
    """Blend eyeshadow into the eyelid-to-brow area while preserving skin texture."""
    h, w = frame.shape[:2]
    pts = landmarks.landmark if hasattr(landmarks, "landmark") else landmarks
    strength = float(np.clip(intensity, 0.0, 1.0))
    if strength <= 0.005:
        return frame

    overlay = frame.copy()
    mask = np.zeros((h, w), dtype=np.uint8)
    eye_regions = (
        # eyebrow outer-to-inner, then upper eyelid inner-to-outer
        ([70, 63, 105, 66, 107], [133, 173, 157, 158, 160, 33]),
        ([336, 296, 334, 293, 300], [362, 398, 384, 385, 387, 263]),
    )
    for brow_ids, lid_ids in eye_regions:
        brow = np.array([[int(pts[i].x*w), int(pts[i].y*h)] for i in brow_ids], dtype=np.int32)
        lid = np.array([[int(pts[i].x*w), int(pts[i].y*h)] for i in lid_ids], dtype=np.int32)
        # Keep the shadow below the brow hairs and above the upper lash line.
        polygon = np.vstack((brow, lid))
        hull = cv2.convexHull(polygon)
        cv2.fillConvexPoly(mask, hull, 255)

    # A soft blur removes hard polygon edges. Scale blur for different frame sizes.
    blur = max(9, int(round(min(h, w) * 0.035)) | 1)
    mask = cv2.GaussianBlur(mask, (blur, blur), 0)
    # Reduce spill near the brow and blend the shade without flattening texture.
    alpha = (mask.astype(np.float32) / 255.0) * (0.38 * strength)
    alpha = alpha[:, :, None]
    shade = np.empty_like(frame)
    shade[:] = tuple(int(v) for v in color)
    result = frame.astype(np.float32) * (1.0 - alpha) + shade.astype(np.float32) * alpha
    return np.clip(result, 0, 255).astype(np.uint8)

# Lash presets are designed to remain visible after the photo is resized
# to fit the app preview.
EYELASH_STYLES = {
    "Natural":  {"count": 10, "length": 0.15, "spread": 0.07},
    "Volume":   {"count": 14, "length": 0.18, "spread": 0.10},
    "Dramatic": {"count": 18, "length": 0.21, "spread": 0.13},
}


def apply_eyelashes(frame, landmarks, intensity=0.45, style="Natural"):
    """Apply fine but visible individual lashes to both upper eyelids."""
    height, width = frame.shape[:2]
    points = landmarks.landmark if hasattr(landmarks, "landmark") else landmarks
    settings = EYELASH_STYLES.get(style, EYELASH_STYLES["Natural"])
    strength = float(np.clip(intensity, 0.0, 1.0))

    if strength <= 0.01:
        return frame

    overlay = frame.copy()
    eye_pairs = (
        ([33, 160, 158, 157, 173, 133],
         [33, 144, 145, 153, 154, 133]),
        ([263, 387, 385, 384, 398, 362],
         [263, 373, 374, 380, 381, 362]),
    )

    for upper_ids, lower_ids in eye_pairs:
        upper = np.array(
            [[points[i].x * width, points[i].y * height] for i in upper_ids],
            dtype=np.float32
        )
        lower = np.array(
            [[points[i].x * width, points[i].y * height] for i in lower_ids],
            dtype=np.float32
        )

        eye_width = float(np.linalg.norm(upper[-1] - upper[0]))
        if eye_width < 6:
            continue

        # The preview scales photos down, so a one-pixel lash can disappear.
        stroke = max(2, int(round(width / 900.0)))
        lash_count = settings["count"]

        for lash_index in range(lash_count):
            position = 0.07 + 0.86 * ((lash_index + 0.5) / lash_count)
            position += np.sin((lash_index + 1) * 2.03) * 0.010
            position = float(np.clip(position, 0.05, 0.95))

            segment = position * (len(upper) - 1)
            left = int(segment)
            right = min(left + 1, len(upper) - 1)
            fraction = segment - left

            base = upper[left] * (1.0 - fraction) + upper[right] * fraction
            lower_base = lower[left] * (1.0 - fraction) + lower[right] * fraction

            before = upper[max(0, left - 1)]
            after = upper[min(len(upper) - 1, right + 1)]
            tangent = after - before
            tangent /= np.linalg.norm(tangent) + 1e-6

            # Each eye's lash direction is calculated from its own eyelid contours.
            outward = base - lower_base
            outward /= np.linalg.norm(outward) + 1e-6

            corner_factor = abs(position - 0.5) * 2.0
            side = -1.0 if position < 0.5 else 1.0
            fan = side * settings["spread"] * corner_factor
            direction = outward + tangent * fan
            direction /= np.linalg.norm(direction) + 1e-6

            length = eye_width * settings["length"] * strength
            length *= (0.90 + 0.18 * position)
            length *= (0.92 + 0.12 * ((lash_index * 3) % 5) / 4.0)
            lash_length = max(3.0, float(length))

            tip = base + direction * lash_length
            control = base + direction * (lash_length * 0.58) + tangent * (
                lash_length * fan * 0.22
            )

            curve_points = []
            for t in np.linspace(0.0, 1.0, 7):
                point = (
                    (1.0 - t) ** 2 * base
                    + 2.0 * (1.0 - t) * t * control
                    + t ** 2 * tip
                )
                curve_points.append(np.round(point).astype(np.int32))

            curve_points = np.asarray(curve_points, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(
                overlay, [curve_points], False,
                (25, 22, 25), stroke, cv2.LINE_AA
            )

    # Strong enough to remain visible after resizing, but still blended with the photo.
    alpha = 0.86 * strength
    return cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0)


# Eyebrow shades are OpenCV BGR values. Natural Black is included explicitly.
EYEBROW_COLORS = {
    "Soft Brown": (78, 105, 145),
    "Taupe": (92, 112, 132),
    "Dark Brown": (38, 54, 78),
    "Black Brown": (22, 27, 38),
    "Natural Black": (32, 34, 38),
}

def apply_eyebrows(frame, landmarks, color, intensity=0.45):
    """Gently deepen existing eyebrow hairs without drawing solid blocks."""
    height, width = frame.shape[:2]
    points = landmarks.landmark if hasattr(landmarks, "landmark") else landmarks
    brow_groups = [
        [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
        [336, 296, 334, 293, 300, 285, 295, 282, 283, 276],
    ]

    region = np.zeros((height, width), dtype=np.uint8)
    for group in brow_groups:
        polygon = np.array(
            [[int(points[i].x * width), int(points[i].y * height)] for i in group],
            dtype=np.int32
        )
        cv2.fillPoly(region, [polygon], 255)

    # Feather the edges and keep the effect confined to the natural brow area.
    region = cv2.GaussianBlur(region, (9, 9), 2.0).astype(np.float32) / 255.0

    # Weight the tint toward already-dark pixels (eyebrow hairs). This avoids
    # painting the surrounding forehead as a flat, sharply outlined shape.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hair_weight = np.clip((175.0 - gray) / 105.0, 0.0, 1.0)
    hair_weight = np.power(hair_weight, 1.35)

    strength = float(np.clip(intensity, 0.0, 1.0))
    alpha = (region * hair_weight * strength * 0.58)[:, :, None]
    shade = np.empty_like(frame, dtype=np.float32)
    shade[:] = tuple(float(v) for v in color)

    result = frame.astype(np.float32) * (1.0 - alpha) + shade * alpha
    return np.clip(result, 0, 255).astype(np.uint8)


# Foundation shades use OpenCV BGR colour values.
FOUNDATION_COLORS = {
    "Warm Ivory": (190, 210, 232),
    "Natural Beige": (155, 185, 215),
    "Warm Honey": (112, 150, 195),
    "Caramel": (82, 120, 165),
    "Deep Mocha": (58, 88, 128),
}


def apply_foundation(frame, landmarks, shade, intensity=0.45):
    """
    Apply foundation over the full FaceMesh face oval, including the forehead.
    Protect eyes, brows, nostrils and lips; preserve luminance and skin texture.
    """
    h, w = frame.shape[:2]
    pts = landmarks.landmark if hasattr(landmarks, "landmark") else landmarks
    strength = float(np.clip(intensity, 0.0, 1.0))
    if strength <= 0.005 or shade not in FOUNDATION_COLORS:
        return frame

    def xy(i):
        return (int(np.clip(pts[i].x * w, 0, w - 1)),
                int(np.clip(pts[i].y * h, 0, h - 1)))

    # Face oval: the top boundary (landmark 10) is the forehead boundary.
    oval_ids = [
        10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
        397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
        172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
    ]
    face_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(face_mask, [np.asarray([xy(i) for i in oval_ids], np.int32)], 255)

    # Explicit upper-face polygon closes the forehead region from temple to temple.
    # The lower edge follows the brow ridge, not the hairline or eye opening.
    forehead_ids = [
        10, 338, 297, 332, 284, 251, 389, 356,
        336, 296, 334, 293, 300, 285, 295, 282, 283, 276,
        107, 66, 105, 63, 70, 109, 103, 67, 54, 21, 162, 127
    ]
    cv2.fillPoly(face_mask, [np.asarray([xy(i) for i in forehead_ids], np.int32)], 255)

    # Exclude only actual feature interiors; keep the skin immediately above brows
    # and below the eyes available for foundation.
    protect = np.zeros((h, w), dtype=np.uint8)
    protected_groups = [
        [33, 160, 158, 157, 173, 133, 153, 144, 145, 163, 7, 246],
        [362, 387, 385, 384, 398, 263, 380, 373, 374, 390, 249, 466],
        [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
        [336, 296, 334, 293, 300, 285, 295, 282, 283, 276],
        [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
         409, 270, 269, 267, 0, 37, 39, 40, 185],
        [98, 97, 2, 326, 327, 294]
    ]
    for group in protected_groups:
        cv2.fillPoly(protect, [np.asarray([xy(i) for i in group], np.int32)], 255)

    # Small dilation prevents makeup bleeding into eyes/lips without erasing forehead.
    protect = cv2.dilate(protect, np.ones((3, 3), np.uint8), iterations=1)
    skin_mask = cv2.bitwise_and(face_mask, cv2.bitwise_not(protect))

    # Feather only the outer boundary. A broad blur would erase narrow forehead coverage.
    face_width = max(30.0, float(np.linalg.norm(
        np.asarray(xy(234), np.float32) - np.asarray(xy(454), np.float32)
    )))
    sigma = max(2.0, face_width * 0.010)
    mask = cv2.GaussianBlur(skin_mask, (0, 0), sigma).astype(np.float32) / 255.0

    # Work in LAB: tint the skin tone while retaining most of its original brightness.
    base = frame.astype(np.uint8)
    lab = cv2.cvtColor(base, cv2.COLOR_BGR2LAB).astype(np.float32)
    target_bgr = np.uint8([[FOUNDATION_COLORS[shade]]])
    target_lab = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)

    # Foundation should be visible at normal slider values, but never become opaque paint.
    alpha = (mask * strength * 0.72)[:, :, None]
    lab[:, :, 0] = lab[:, :, 0] * (1.0 - alpha[:, :, 0] * 0.20) + target_lab[0] * (alpha[:, :, 0] * 0.20)
    lab[:, :, 1] = lab[:, :, 1] * (1.0 - alpha[:, :, 0]) + target_lab[1] * alpha[:, :, 0]
    lab[:, :, 2] = lab[:, :, 2] * (1.0 - alpha[:, :, 0]) + target_lab[2] * alpha[:, :, 0]
    toned = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

    # Light bilateral smoothing blends tone variation while retaining pores/details.
    smooth = cv2.bilateralFilter(toned, 7, 24, 24)
    smooth_alpha = (mask * strength * 0.12)[:, :, None]
    result = toned.astype(np.float32) * (1.0 - smooth_alpha) + smooth.astype(np.float32) * smooth_alpha
    return np.clip(result, 0, 255).astype(np.uint8)


# Concealer shades are BGR values (OpenCV order).
CONCEALER_COLORS = {
    "Light": (205, 220, 242),
    "Medium": (165, 190, 222),
    "Deep": (112, 145, 190),
}


def _landmark_xy(pts, index, width, height):
    return (int(np.clip(pts[index].x * width, 0, width - 1)),
            int(np.clip(pts[index].y * height, 0, height - 1)))


def _feather_mask(mask, sigma):
    return cv2.GaussianBlur(mask, (0, 0), max(1.0, float(sigma))).astype(np.float32) / 255.0


def apply_concealer(frame, landmarks, shade="Medium", intensity=0.45):
    """Brighten under-eyes, centre forehead, nose bridge and centre chin."""
    h, w = frame.shape[:2]
    pts = landmarks.landmark if hasattr(landmarks, "landmark") else landmarks
    if shade not in CONCEALER_COLORS:
        return frame
    strength = float(np.clip(intensity, 0.0, 1.0))
    if strength <= 0.005:
        return frame

    face_width = max(30.0, float(np.linalg.norm(
        np.array(_landmark_xy(pts, 234, w, h), np.float32) -
        np.array(_landmark_xy(pts, 454, w, h), np.float32))))
    mask = np.zeros((h, w), np.uint8)

    def ellipse_at(index, rx, ry, angle=0):
        cv2.ellipse(mask, _landmark_xy(pts, index, w, h),
                    (max(2, int(face_width * rx)), max(2, int(face_width * ry))),
                    angle, 0, 360, 255, -1, cv2.LINE_AA)

    # Under-eye skin: place below the lower lash line, not over the eye opening.
    for inner, outer, lower in ((133, 33, 145), (362, 263, 374)):
        a = np.array(_landmark_xy(pts, inner, w, h), np.float32)
        b = np.array(_landmark_xy(pts, outer, w, h), np.float32)
        c = np.array(_landmark_xy(pts, lower, w, h), np.float32)
        center = ((a + b) * 0.5 + (c - (a + b) * 0.5) * 0.85 +
                  np.array([0, face_width * 0.025], np.float32))
        cv2.ellipse(mask, tuple(center.astype(int)),
                    (int(face_width * 0.105), int(face_width * 0.043)),
                    0, 0, 360, 255, -1, cv2.LINE_AA)

    # Small, soft highlight zones in the centre of the face.
    ellipse_at(10, 0.105, 0.055)      # centre forehead
    ellipse_at(6, 0.035, 0.11)        # upper nose bridge
    ellipse_at(1, 0.045, 0.045)       # nose tip
    ellipse_at(152, 0.095, 0.045)     # centre chin

    # Keep concealer within the facial oval and away from eyes/lips/brows.
    face = np.zeros((h, w), np.uint8)
    oval_ids = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,
                378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,
                162,21,54,103,67,109]
    cv2.fillPoly(face, [np.array([_landmark_xy(pts,i,w,h) for i in oval_ids], np.int32)], 255)
    protect = np.zeros((h, w), np.uint8)
    for ids in ([33,160,158,157,173,133,153,144,145,163,7,246],
                [362,387,385,384,398,263,380,373,374,390,249,466],
                [70,63,105,66,107], [336,296,334,293,300],
                [61,146,91,181,84,17,314,405,321,375,291,409,270,269,267,0,37,39,40,185]):
        cv2.fillPoly(protect, [np.array([_landmark_xy(pts,i,w,h) for i in ids], np.int32)], 255)
    protect = cv2.dilate(protect, np.ones((5,5), np.uint8), iterations=1)
    mask = cv2.bitwise_and(mask, face)
    mask = cv2.bitwise_and(mask, cv2.bitwise_not(protect))
    feathered = _feather_mask(mask, face_width * 0.025)
    # Soft neutral brightening; restrained opacity keeps skin texture visible.
    target = np.array(CONCEALER_COLORS[shade], np.float32)
    alpha = (feathered * strength * 0.34)[:, :, None]
    out = frame.astype(np.float32) * (1.0 - alpha) + target * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_blush(frame, landmarks, color, intensity=0.45):
    """Apply blush to both apples of the cheeks, softly swept toward temples."""
    h, w = frame.shape[:2]
    pts = landmarks.landmark if hasattr(landmarks, "landmark") else landmarks
    strength = float(np.clip(intensity, 0.0, 1.0))
    if strength <= 0.005:
        return frame
    fw = max(30.0, float(np.linalg.norm(
        np.array(_landmark_xy(pts,234,w,h),np.float32) -
        np.array(_landmark_xy(pts,454,w,h),np.float32))))
    mask = np.zeros((h,w),np.uint8)
    # Cheek apples, shifted slightly outward and upward from the nose.
    for idx, angle in ((117, -18), (346, 18)):
        cx, cy = _landmark_xy(pts, idx, w, h)
        cv2.ellipse(mask, (cx, cy), (int(fw*0.105), int(fw*0.060)),
                    angle, 0, 360, 255, -1, cv2.LINE_AA)
    # A second, smaller sweep toward each temple creates a lifted blush placement.
    for idx in (50, 280):
        cx, cy = _landmark_xy(pts, idx, w, h)
        cv2.ellipse(mask, (cx, cy), (int(fw*0.055), int(fw*0.027)),
                    0, 0, 360, 110, -1, cv2.LINE_AA)
    maskf = _feather_mask(mask, fw*0.045)
    alpha = (maskf * strength * 0.34)[:,:,None]
    tint = np.empty_like(frame, dtype=np.float32)
    tint[:] = tuple(float(v) for v in color)
    out = frame.astype(np.float32)*(1-alpha)+tint*alpha
    return np.clip(out,0,255).astype(np.uint8)


CONTOUR_STYLES = {
    "Natural": (0.55, 0.55),
    "Defined": (0.85, 0.65),
    "Soft Glow": (0.35, 0.90),
}

def apply_contour_highlight(frame, landmarks, intensity=0.45, style="Natural"):
    """
    Add makeup-style shadow/highlight zones only.
    This function does not warp or slim the face geometry.
    """
    h, w = frame.shape[:2]
    pts = landmarks.landmark if hasattr(landmarks, "landmark") else landmarks
    strength = float(np.clip(intensity, 0.0, 1.0))
    if strength <= 0.005:
        return frame

    def p(i):
        return _landmark_xy(pts, i, w, h)

    fw = max(30.0, float(np.linalg.norm(
        np.asarray(p(234), np.float32) - np.asarray(p(454), np.float32)
    )))
    shadow = np.zeros((h, w), np.float32)
    highlight = np.zeros((h, w), np.float32)

    def spot(mask, index, rx, ry, angle=0, value=1.0, offset=(0.0, 0.0)):
        x, y = p(index)
        center = (int(x + offset[0] * fw), int(y + offset[1] * fw))
        axes = (max(2, int(rx * fw)), max(2, int(ry * fw)))
        cv2.ellipse(mask, center, axes, angle, 0, 360, float(value), -1, cv2.LINE_AA)

    # Temples: soft shadow just inside each side of the hairline.
    spot(shadow, 127, .075, .050, -22, offset=(.010, .025))
    spot(shadow, 356, .075, .050,  22, offset=(-.010, .025))

    # Cheek hollows: move inwards and slightly down from the cheek landmarks.
    # These are broad tapered shadows, not small dark circles.
    spot(shadow, 205, .135, .045, -18, offset=(.025, .025))
    spot(shadow, 425, .135, .045,  18, offset=(-.025, .025))

    # Jawline: follow the lower lateral jaw without changing face shape.
    spot(shadow, 172, .095, .032, -48, offset=(.012, -.005))
    spot(shadow, 397, .095, .032,  48, offset=(-.012, -.005))

    # Nose contour: two narrow, soft vertical shadows along the bridge.
    nose_center = p(168)
    for dx in (-.030, .030):
        center = (int(nose_center[0] + dx * fw), int(nose_center[1] + .055 * fw))
        cv2.ellipse(shadow, center, (max(2, int(.012 * fw)), max(3, int(.095 * fw))),
                    0, 0, 360, 0.85, -1, cv2.LINE_AA)

    # Highlights sit above cheek contour and down the centre of nose/forehead/chin.
    spot(highlight, 205, .085, .026, -18, offset=(.005, -.045))
    spot(highlight, 425, .085, .026,  18, offset=(-.005, -.045))
    spot(highlight, 168, .012, .080, 0, offset=(0.0, .045))
    spot(highlight, 10, .060, .024, 0, value=.50, offset=(0.0, .045))
    spot(highlight, 152, .055, .022, 0, value=.40, offset=(0.0, -.015))

    oval_ids = [
        10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,
        378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,
        162,21,54,103,67,109
    ]
    face = np.zeros((h, w), np.uint8)
    cv2.fillPoly(face, [np.asarray([p(i) for i in oval_ids], np.int32)], 255)

    protect = np.zeros((h, w), np.uint8)
    for group in (
        [33,160,158,157,173,133,153,144,145,163,7,246],
        [362,387,385,384,398,263,380,373,374,390,249,466],
        [70,63,105,66,107,55,65,52,53,46],
        [336,296,334,293,300,285,295,282,283,276],
        [61,146,91,181,84,17,314,405,321,375,291,409,270,269,267,0,37,39,40,185],
        [98,97,2,326,327,294]
    ):
        cv2.fillPoly(protect, [np.asarray([p(i) for i in group], np.int32)], 255)
    protect = cv2.dilate(protect, np.ones((3, 3), np.uint8), iterations=1)
    allowed = cv2.bitwise_and(face, cv2.bitwise_not(protect)).astype(np.float32) / 255.0

    sigma = max(4.0, fw * 0.035)
    shadow = cv2.GaussianBlur(shadow, (0, 0), sigma) * allowed
    highlight = cv2.GaussianBlur(highlight, (0, 0), sigma * 0.90) * allowed

    style_scale = {"Natural": 0.90, "Defined": 1.15, "Soft Glow": 0.65}.get(style, 0.90)
    out = frame.astype(np.float32)
    # Multiplicative shadow retains the original skin undertone and texture.
    shadow_alpha = np.clip(shadow * strength * style_scale * 0.24, 0.0, 0.20)[:, :, None]
    out *= (1.0 - shadow_alpha)
    highlight_alpha = np.clip(highlight * strength * 0.11, 0.0, 0.09)[:, :, None]
    highlight_color = np.array([218.0, 224.0, 232.0], np.float32)
    out = out * (1.0 - highlight_alpha) + highlight_color * highlight_alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_face_slimming(frame, landmarks, intensity=0.45, style="Natural"):
    """Apply a subtle inward cheek/jaw and nose warp with conservative feathering."""
    h, w = frame.shape[:2]
    pts = landmarks.landmark if hasattr(landmarks, "landmark") else landmarks
    strength = float(np.clip(intensity, 0.0, 1.0))
    if strength <= 0.01:
        return frame

    def point(i):
        return np.array([pts[i].x * w, pts[i].y * h], np.float32)

    left, right = point(234), point(454)
    fw = float(np.linalg.norm(right - left))
    if fw < 25:
        return frame
    center_x = float((left[0] + right[0]) * 0.5)
    top, bottom = float(point(10)[1]), float(point(152)[1])
    fh = max(1.0, bottom - top)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Only lower cheek/jaw area; taper smoothly toward the mouth and chin.
    y0 = top + fh * 0.43
    y_norm = np.clip((yy - y0) / (fh * 0.48), 0.0, 1.0)
    lower = y_norm * y_norm * (3.0 - 2.0 * y_norm)
    x_norm = np.abs(xx - center_x) / max(fw * 0.5, 1.0)
    lateral = np.clip((x_norm - 0.42) / 0.58, 0.0, 1.0)
    lateral = lateral * lateral * (3.0 - 2.0 * lateral)
    scale = {"Natural": 0.010, "Defined": 0.016, "Soft Glow": 0.007}.get(style, 0.010)
    shift = fw * scale * strength * lower * lateral
    map_x = xx + np.where(xx < center_x, -shift, shift)

    # Minimal nose narrowing, restricted to the bridge and fading before nostrils.
    bridge, tip = point(168), point(1)
    nose_cx = float((bridge[0] + tip[0]) * 0.5)
    nose_cy = float((bridge[1] + tip[1]) * 0.5)
    nx = (xx - nose_cx) / max(fw * 0.075, 4.0)
    ny = (yy - nose_cy) / max(fh * 0.14, 6.0)
    nose_zone = np.exp(-(nx ** 2) - (ny ** 2)).astype(np.float32)
    nose_shift = fw * 0.0045 * strength * nose_zone
    map_x += np.where(xx < nose_cx, -nose_shift, nose_shift)

    warped = cv2.remap(frame, map_x, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    face = np.zeros((h, w), np.uint8)
    oval = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,
            152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109]
    poly = np.array([[int(np.clip(pts[i].x*w,0,w-1)), int(np.clip(pts[i].y*h,0,h-1))] for i in oval], np.int32)
    cv2.fillPoly(face, [poly], 255)
    face_alpha = cv2.GaussianBlur(face, (0, 0), max(5.0, fw * 0.035)).astype(np.float32) / 255.0
    region = np.maximum(lower * lateral, nose_zone * 0.60)
    blend = np.clip(face_alpha * region, 0.0, 1.0)[:, :, None]
    out = frame.astype(np.float32) * (1.0 - blend) + warped.astype(np.float32) * blend
    return np.clip(out, 0, 255).astype(np.uint8)


class MakeupEditor:
    def __init__(self, root):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1440x900")
        self.root.minsize(1180, 700)
        self.root.configure(bg=BG)

        # Existing OpenCV / MediaPipe components
        self.detector = FaceDetection()
        self.camera = None
        self.camera_running = False
        self.mode = None                 # "camera" or "photo"
        self.current_frame = None
        self.original_frame = None        # Unedited frame for before/after comparison
        self.original_photo = None
        self.show_original = False
        self.display_photo = None
        self.photo_path = None
        self.active_feature = "Lip Color"
        self.selected_lipstick = None
        self.selected_blush = None
        self.selected_eyeshadow = None
        self.selected_eyeliner = None
        self.selected_eyebrows = None
        self.selected_foundation = None
        self.selected_concealer = None
        self.eyelashes_enabled = False
        self.contour_enabled = False
        self.contour_style = tk.StringVar(value="Natural")
        self.eyeliner_style = tk.StringVar(value="Thin")
        self.eyelash_style = tk.StringVar(value="Natural")
        self.feature_intensities = {
            "Lip Color": 0.48, "Blush": 0.42, "Eyeshadow": 0.38,
            "Eyeliner": 0.48, "Eyelashes": 0.45, "Eyebrows": 0.32,
            "Foundation": 0.72, "Concealer": 0.42, "Contour & Highlight": 0.62,
        }
        self.intensity = tk.DoubleVar(value=self.feature_intensities["Lip Color"])

        self._configure_styles()
        self._build_page_shell()
        self._build_layout()
        self.show_page("Home")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ----------------------- Multi-page application shell -----------------------

    def _build_page_shell(self):
        """Create app-level navigation and independent pages."""
        self.app_shell = tk.Frame(self.root, bg=BG)
        self.app_shell.pack(fill=tk.BOTH, expand=True)

        self.app_nav = tk.Frame(
            self.app_shell, bg="#F5EFEC", width=205,
            highlightbackground=BORDER, highlightthickness=1
        )
        self.app_nav.pack(side=tk.LEFT, fill=tk.Y)
        self.app_nav.pack_propagate(False)

        tk.Label(self.app_nav, text="GLOW", bg="#F5EFEC", fg=ROSE_DARK,
                 font=("Georgia", 25, "bold")).pack(anchor="w", padx=22, pady=(26, 0))
        tk.Label(self.app_nav, text="BEAUTY STUDIO", bg="#F5EFEC", fg=MUTED,
                 font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=24, pady=(0, 28))
        tk.Frame(self.app_nav, bg=BORDER, height=1).pack(fill=tk.X, padx=18, pady=(0, 14))

        self.page_buttons = {}
        for page, symbol in (("Home", "⌂"), ("Makeup Studio", "✧"),
                             ("My Looks", "▧"), ("Settings", "⚙")):
            btn = tk.Button(
                self.app_nav, text=f"  {symbol}    {page}", anchor="w",
                command=lambda name=page: self.show_page(name),
                bg="#F5EFEC", fg=TEXT, activebackground=ROSE_LIGHT,
                activeforeground=ROSE_DARK, relief=tk.FLAT, bd=0,
                cursor="hand2", font=("Segoe UI", 10), padx=14, pady=13
            )
            btn.pack(fill=tk.X, padx=10, pady=3)
            self.page_buttons[page] = btn

        self.page_host = tk.Frame(self.app_shell, bg=BG)
        self.page_host.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.home_page = tk.Frame(self.page_host, bg=BG)
        self.makeup_page = tk.Frame(self.page_host, bg=BG)
        self.looks_page = tk.Frame(self.page_host, bg=BG)
        self.settings_page = tk.Frame(self.page_host, bg=BG)
        self.pages = {
            "Home": self.home_page,
            "Makeup Studio": self.makeup_page,
            "My Looks": self.looks_page,
            "Settings": self.settings_page,
        }
        self._build_home_page()
        self._build_looks_page()
        self._build_settings_page()

    def _page_heading(self, parent, title, subtitle):
        tk.Label(parent, text=title, bg=BG, fg=TEXT,
                 font=("Georgia", 27, "bold")).pack(anchor="w", padx=42, pady=(42, 6))
        tk.Label(parent, text=subtitle, bg=BG, fg=MUTED,
                 font=("Segoe UI", 10)).pack(anchor="w", padx=44, pady=(0, 24))

    def _build_home_page(self):
        self._page_heading(self.home_page, "Welcome to your beauty space",
                           "Explore virtual makeup and create a look that feels like you.")
        hero = tk.Frame(self.home_page, bg="#F2E6E1", padx=34, pady=34)
        hero.pack(fill=tk.X, padx=42, pady=(12, 22))
        tk.Label(hero, text="YOUR LOOK. YOUR STYLE.", bg="#F2E6E1", fg=ROSE_DARK,
                 font=("Segoe UI", 9, "bold")).pack(anchor="w")
        tk.Label(hero, text="A little glow goes a long way.", bg="#F2E6E1", fg=TEXT,
                 font=("Georgia", 24, "bold")).pack(anchor="w", pady=(12, 8))
        tk.Label(hero, text="Try shades, experiment with makeup, and preview your beauty look in real time.",
                 bg="#F2E6E1", fg=MUTED, font=("Segoe UI", 10), wraplength=650,
                 justify=tk.LEFT).pack(anchor="w", pady=(0, 20))
        self._button(hero, "Open Makeup Studio", lambda: self.show_page("Makeup Studio"),
                     primary=True).pack(anchor="w")

        tk.Label(self.home_page, text="GET STARTED", bg=BG, fg=MUTED,
                 font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=44, pady=(8, 12))
        cards = tk.Frame(self.home_page, bg=BG)
        cards.pack(fill=tk.X, padx=42)
        for title, desc, page in (
            ("Makeup Studio", "Use your camera or upload a photo.", "Makeup Studio"),
            ("My Looks", "Find the beauty photos you have saved.", "My Looks"),
            ("Settings", "View camera and app information.", "Settings"),
        ):
            card = tk.Frame(cards, bg=PANEL, highlightbackground=BORDER, highlightthickness=1,
                            padx=18, pady=18)
            card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 12))
            tk.Label(card, text=title, bg=PANEL, fg=TEXT,
                     font=("Segoe UI", 12, "bold")).pack(anchor="w")
            tk.Label(card, text=desc, bg=PANEL, fg=MUTED, wraplength=180,
                     justify=tk.LEFT, font=("Segoe UI", 9)).pack(anchor="w", pady=(8, 14))
            self._button(card, "Open", lambda p=page: self.show_page(p),
                         primary=False).pack(anchor="w")

    def _build_looks_page(self):
        self._page_heading(self.looks_page, "My Looks",
                           "Your saved beauty photos from the Glow Beauty Studio output folder.")
        self.looks_list = tk.Frame(self.looks_page, bg=BG)
        self.looks_list.pack(fill=tk.BOTH, expand=True, padx=42, pady=(0, 20))
        self._button(self.looks_page, "Refresh My Looks", self.refresh_looks,
                     primary=False).pack(anchor="w", padx=42, pady=(0, 24))
        self.refresh_looks()

    def refresh_looks(self):
        if not hasattr(self, "looks_list"):
            return
        for child in self.looks_list.winfo_children():
            child.destroy()
        output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output_images")
        os.makedirs(output_dir, exist_ok=True)
        files = [name for name in os.listdir(output_dir)
                 if name.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
        files.sort(key=lambda name: os.path.getmtime(os.path.join(output_dir, name)), reverse=True)
        if not files:
            tk.Label(self.looks_list, text="No saved looks yet. Open Makeup Studio and save your first photo.",
                     bg=BG, fg=MUTED, font=("Segoe UI", 11)).pack(anchor="w", pady=18)
            return
        for name in files:
            row = tk.Frame(self.looks_list, bg=PANEL, highlightbackground=BORDER,
                           highlightthickness=1, padx=14, pady=12)
            row.pack(fill=tk.X, pady=5)
            tk.Label(row, text="▧", bg=PANEL, fg=ROSE_GOLD,
                     font=("Segoe UI", 18)).pack(side=tk.LEFT, padx=(0, 12))
            tk.Label(row, text=name, bg=PANEL, fg=TEXT,
                     font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT)
            tk.Button(row, text="Open folder", command=lambda: os.startfile(output_dir),
                      bg="#F5EFEC", fg=ROSE_DARK, relief=tk.FLAT,
                      cursor="hand2", padx=10, pady=6).pack(side=tk.RIGHT)

    def _build_settings_page(self):
        self._page_heading(self.settings_page, "Settings",
                           "Basic application information and preferences.")
        panel = tk.Frame(self.settings_page, bg=PANEL, highlightbackground=BORDER,
                         highlightthickness=1, padx=24, pady=22)
        panel.pack(fill=tk.X, padx=42, pady=8)
        for title, detail in (
            ("Camera", "Use Open Camera inside Makeup Studio to start your webcam preview."),
            ("Photo storage", "Saved photos are stored in the output_images folder when you choose that folder."),
            ("Face tracking", "Face landmarks are detected locally using MediaPipe and OpenCV."),
            ("Application", "Glow Beauty Studio — Virtual Makeup Preview."),
        ):
            tk.Label(panel, text=title, bg=PANEL, fg=TEXT,
                     font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(8, 2))
            tk.Label(panel, text=detail, bg=PANEL, fg=MUTED,
                     font=("Segoe UI", 9), wraplength=700,
                     justify=tk.LEFT).pack(anchor="w", pady=(0, 8))

    def show_page(self, page_name):
        if page_name not in self.pages:
            return
        # Stop the webcam when leaving the live editor to avoid running it in the background.
        if page_name != "Makeup Studio" and self.camera_running:
            self.stop_camera()
        for page in self.pages.values():
            page.pack_forget()
        self.pages[page_name].pack(fill=tk.BOTH, expand=True)
        for name, button in self.page_buttons.items():
            button.configure(bg=ROSE_LIGHT if name == page_name else "#F5EFEC",
                             fg=ROSE_DARK if name == page_name else TEXT)
        if page_name == "My Looks":
            self.refresh_looks()

    # ----------------------- UI styling -----------------------

    def _configure_styles(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(
            "Rose.Horizontal.TScale",
            background=PANEL,
            troughcolor=ROSE_LIGHT,
            sliderthickness=18,
        )
        style.configure(
            "Beauty.Horizontal.TProgressbar",
            troughcolor=ROSE_LIGHT,
            background=ROSE_GOLD,
            bordercolor=PANEL,
            lightcolor=ROSE_GOLD,
            darkcolor=ROSE_GOLD,
        )

    def _build_layout(self):
        parent = self.makeup_page
        # Header
        header = tk.Frame(parent, bg=PANEL, height=82,
                          highlightbackground=BORDER, highlightthickness=1)
        header.pack(side=tk.TOP, fill=tk.X)
        header.pack_propagate(False)

        brand = tk.Frame(header, bg=PANEL)
        brand.pack(side=tk.LEFT, padx=28, pady=13)

        tk.Label(
            brand, text="GLOW", bg=PANEL, fg=ROSE_DARK,
            font=("Georgia", 24, "bold")
        ).pack(anchor="w")

        tk.Label(
            brand, text="BEAUTY STUDIO  •  VIRTUAL MAKEUP",
            bg=PANEL, fg=MUTED, font=("Segoe UI", 8, "bold")
        ).pack(anchor="w", pady=(0, 1))

        self.mode_status = tk.Label(
            header, text="●  READY TO CREATE",
            bg=PANEL, fg=SUCCESS, font=("Segoe UI", 9, "bold")
        )
        self.mode_status.pack(side=tk.RIGHT, padx=30)

        # Main content area
        body = tk.Frame(parent, bg=BG)
        body.pack(fill=tk.BOTH, expand=True, padx=20, pady=18)

        # Left sidebar: scrollable so every makeup feature remains reachable
        self.sidebar_outer = tk.Frame(
            body, bg=SIDEBAR, width=225,
            highlightbackground=BORDER, highlightthickness=1
        )
        self.sidebar_outer.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 16))
        self.sidebar_outer.pack_propagate(False)

        self.sidebar_canvas = tk.Canvas(
            self.sidebar_outer, bg=SIDEBAR, highlightthickness=0,
            borderwidth=0, width=223
        )
        self.sidebar_scrollbar = ttk.Scrollbar(
            self.sidebar_outer, orient="vertical",
            command=self.sidebar_canvas.yview
        )
        self.sidebar_canvas.configure(yscrollcommand=self.sidebar_scrollbar.set)
        self.sidebar_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.sidebar_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.sidebar = tk.Frame(self.sidebar_canvas, bg=SIDEBAR, width=223)
        self.sidebar_window = self.sidebar_canvas.create_window(
            (0, 0), window=self.sidebar, anchor="nw", width=223
        )
        self.sidebar.bind(
            "<Configure>",
            lambda event: self.sidebar_canvas.configure(
                scrollregion=self.sidebar_canvas.bbox("all")
            )
        )
        self.sidebar_canvas.bind(
            "<Configure>",
            lambda event: self.sidebar_canvas.itemconfigure(
                self.sidebar_window, width=event.width
            )
        )
        self.sidebar_canvas.bind_all(
            "<MouseWheel>", self._on_sidebar_mousewheel
        )

        self._build_sidebar()

        # Reserve the settings panel width before packing the expandable preview.
        # Packing the expandable center first can consume the space needed by the
        # right panel, causing its controls and labels to be clipped.
        self.right_panel = tk.Frame(
            body, bg=PANEL, width=318,
            highlightbackground=BORDER, highlightthickness=1
        )
        self.right_panel.pack(side=tk.RIGHT, fill=tk.Y, padx=(14, 0))
        self.right_panel.pack_propagate(False)

        settings_shell = tk.Frame(self.right_panel, bg=PANEL)
        settings_shell.pack(fill=tk.BOTH, expand=True)
        self.settings_canvas = tk.Canvas(
            settings_shell, bg=PANEL, highlightthickness=0,
            borderwidth=0, width=296
        )
        self.settings_scrollbar = ttk.Scrollbar(
            settings_shell, orient="vertical",
            command=self.settings_canvas.yview
        )
        self.settings_canvas.configure(yscrollcommand=self.settings_scrollbar.set)
        self.settings_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.settings_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.settings_content = tk.Frame(self.settings_canvas, bg=PANEL)
        self.settings_window = self.settings_canvas.create_window(
            (0, 0), window=self.settings_content, anchor="nw", width=296
        )
        self.settings_content.bind(
            "<Configure>",
            lambda _event: self.settings_canvas.configure(
                scrollregion=self.settings_canvas.bbox("all")
            )
        )
        self.settings_canvas.bind(
            "<Configure>",
            lambda event: self.settings_canvas.itemconfigure(
                self.settings_window, width=event.width
            )
        )
        self._build_adjustments()

        # Center preview receives only the width left after both side panels.
        center = tk.Frame(body, bg=BG)
        center.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        preview_heading = tk.Frame(center, bg=BG)
        preview_heading.pack(fill=tk.X, pady=(0, 10))

        tk.Label(
            preview_heading, text="Your beauty preview",
            bg=BG, fg=TEXT, font=("Segoe UI", 16, "bold")
        ).pack(side=tk.LEFT)

        self.preview_hint = tk.Label(
            preview_heading, text="Choose a mode to get started",
            bg=BG, fg=MUTED, font=("Segoe UI", 9)
        )
        self.preview_hint.pack(side=tk.RIGHT, pady=(5, 0))

        self.preview_card = tk.Frame(
            center, bg=PANEL, highlightbackground=BORDER, highlightthickness=1
        )
        self.preview_card.pack(fill=tk.BOTH, expand=True)

        self.empty_state = tk.Frame(self.preview_card, bg="#F7F1EE")
        self.empty_state.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)
        empty_content = tk.Frame(self.empty_state, bg="#F7F1EE")
        empty_content.place(relx=0.5, rely=0.48, anchor="center")

        tk.Label(
            empty_content, text="GLOW", bg="#F7F1EE", fg=ROSE_DARK,
            font=("Georgia", 34, "bold")
        ).pack()
        tk.Label(
            empty_content, text="YOUR VIRTUAL BEAUTY STUDIO",
            bg="#F7F1EE", fg=MUTED,
            font=("Segoe UI", 9, "bold")
        ).pack(pady=(0, 18))
        tk.Label(
            empty_content, text="Try a new look, your way.",
            bg="#F7F1EE", fg=TEXT,
            font=("Segoe UI", 17, "bold")
        ).pack()
        tk.Label(
            empty_content,
            text="Start with a live camera preview or choose a photo\nto explore shades and makeup styles.",
            bg="#F7F1EE", fg=MUTED, justify=tk.CENTER,
            font=("Segoe UI", 10)
        ).pack(pady=(8, 18))
        empty_actions = tk.Frame(empty_content, bg="#F7F1EE")
        empty_actions.pack()
        self._button(
            empty_actions, "Open Camera", self.start_camera, primary=True
        ).pack(side=tk.LEFT, padx=6)
        self._button(
            empty_actions, "Upload Photo", self.upload_photo, primary=False
        ).pack(side=tk.LEFT, padx=6)

        self.preview_label = tk.Label(self.preview_card, bg="#F5F0ED")

        # Center bottom actions
        actions = tk.Frame(center, bg=BG)
        actions.pack(fill=tk.X, pady=(14, 0))

        self._button(actions, "Open Camera", self.start_camera,
                     primary=True).pack(side=tk.LEFT, padx=(0, 8))
        self._button(actions, "Upload Photo", self.upload_photo,
                     primary=False).pack(side=tk.LEFT, padx=8)
        self._button(actions, "Reset", self.reset_makeup,
                     primary=False).pack(side=tk.LEFT, padx=8)

        compare = tk.Frame(actions, bg=BG)
        compare.pack(side=tk.LEFT, padx=(18, 0))
        tk.Label(compare, text="COMPARE", bg=BG, fg=MUTED,
                 font=("Segoe UI", 8, "bold")).pack(side=tk.LEFT, padx=(0, 6))
        self.before_button = self._button(
            compare, "Before", lambda: self.set_preview_comparison(True),
            primary=False
        )
        self.before_button.pack(side=tk.LEFT, padx=3)
        self.after_button = self._button(
            compare, "After", lambda: self.set_preview_comparison(False),
            primary=True
        )
        self.after_button.pack(side=tk.LEFT, padx=3)

        self._button(actions, "Save Image", self.save_image,
                     primary=True).pack(side=tk.RIGHT)

        # Footer/status bar
        footer = tk.Frame(parent, bg=PANEL, height=30,
                          highlightbackground=BORDER, highlightthickness=1)
        footer.pack(side=tk.BOTTOM, fill=tk.X)
        footer.pack_propagate(False)

        self.status = tk.Label(
            footer, text="Welcome — your virtual beauty studio is ready.",
            bg=PANEL, fg=MUTED, font=("Segoe UI", 8)
        )
        self.status.pack(side=tk.LEFT, padx=20, pady=6)

    def _on_sidebar_mousewheel(self, event):
        # Scroll the feature list with the mouse wheel when the pointer is over it.
        widget = self.root.winfo_containing(event.x_root, event.y_root)
        if widget is None:
            return
        current = widget
        inside_sidebar = False
        inside_settings = False
        while current is not None:
            if current == self.sidebar_outer:
                inside_sidebar = True
                break
            if current == self.right_panel:
                inside_settings = True
                break
            current = getattr(current, "master", None)
        if inside_sidebar:
            self.sidebar_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        elif inside_settings:
            self.settings_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _build_sidebar(self):
        tk.Label(
            self.sidebar, text="WORKSPACE", bg=SIDEBAR, fg=MUTED,
            font=("Segoe UI", 8, "bold")
        ).pack(anchor="w", padx=18, pady=(22, 12))

        self._sidebar_button("Live Beauty Cam", self.start_camera, "◉")
        self._sidebar_button("Photo Studio", self.upload_photo, "▧")

        tk.Frame(self.sidebar, bg=BORDER, height=1).pack(
            fill=tk.X, padx=16, pady=18
        )

        tk.Label(
            self.sidebar, text="MAKEUP COLLECTION", bg=SIDEBAR, fg=MUTED,
            font=("Segoe UI", 8, "bold")
        ).pack(anchor="w", padx=18, pady=(0, 10))

        self.feature_buttons = {}
        features = [
            ("Lip Color", "◒"),
            ("Blush", "✿"),
            ("Eyeliner", "◉"),
            ("Eyelashes", "⌁"),
            ("Eyebrows", "〰"),
            ("Eyeshadow", "✧"),
            ("Foundation", "○"),
            ("Concealer", "◌"),
            ("Contour & Highlight", "✧"),
        ]
        for name, symbol in features:
            self._sidebar_button(
                name, lambda feature=name: self.select_feature(feature),
                symbol, feature=name
            )

        tk.Frame(self.sidebar, bg=BORDER, height=1).pack(
            fill=tk.X, padx=16, pady=18
        )

        tk.Label(
            self.sidebar, text="QUICK TIP", bg=SIDEBAR, fg=ROSE_DARK,
            font=("Segoe UI", 9, "bold")
        ).pack(anchor="w", padx=18)

        tk.Label(
            self.sidebar,
            text="Use a clear, front-facing photo with good lighting for the best face tracking.",
            bg=SIDEBAR, fg=MUTED, font=("Segoe UI", 8),
            wraplength=180, justify=tk.LEFT
        ).pack(anchor="w", padx=18, pady=(6, 18))

    def _sidebar_button(self, text, command, symbol, feature=None):
        button = tk.Button(
            self.sidebar,
            text=f"  {symbol}     {text}",
            command=command,
            anchor="w",
            bg=SIDEBAR,
            fg=TEXT,
            activebackground=ROSE_LIGHT,
            activeforeground=ROSE_DARK,
            relief=tk.FLAT,
            bd=0,
            cursor="hand2",
            font=("Segoe UI", 10),
            padx=12,
            pady=10,
        )
        button.pack(fill=tk.X, padx=10, pady=2)
        if feature:
            self.feature_buttons[feature] = button
        return button

    def _build_adjustments(self):
        panel = self.settings_content

        tk.Label(
            panel, text="MAKEUP SETTINGS", bg=PANEL, fg=MUTED,
            font=("Segoe UI", 8, "bold")
        ).pack(anchor="w", padx=18, pady=(22, 8))

        self.feature_title = tk.Label(
            panel, text="Lip Color", bg=PANEL, fg=TEXT,
            font=("Segoe UI", 16, "bold")
        )
        self.feature_title.pack(anchor="w", padx=18)

        tk.Label(
            panel, text="Choose your shade", bg=PANEL, fg=MUTED,
            font=("Segoe UI", 9)
        ).pack(anchor="w", padx=18, pady=(18, 10))

        self.palette_frame = tk.Frame(panel, bg=PANEL)
        self.palette_frame.pack(fill=tk.X, padx=16)

        self.style_frame = tk.Frame(panel, bg=PANEL)
        self.style_frame.pack(fill=tk.X, padx=18, pady=(8, 0))
        self._show_lipstick_palette()

        tk.Frame(panel, bg=BORDER, height=1).pack(
            fill=tk.X, padx=18, pady=20
        )

        tk.Label(
            panel, text="INTENSITY", bg=PANEL, fg=MUTED,
            font=("Segoe UI", 8, "bold")
        ).pack(anchor="w", padx=18)

        self.intensity_value = tk.Label(
            panel, text="70%", bg=PANEL, fg=ROSE_DARK,
            font=("Segoe UI", 10, "bold")
        )
        self.intensity_value.pack(anchor="e", padx=20, pady=(2, 0))

        self.intensity_scale = ttk.Scale(
            panel, from_=0.0, to=1.0, variable=self.intensity,
            orient=tk.HORIZONTAL, style="Rose.Horizontal.TScale",
            command=self.on_intensity_change
        )
        self.intensity_scale.pack(fill=tk.X, padx=20, pady=(5, 12))

        tk.Label(
            panel,
            text="Adjust the strength of your selected makeup effect.",
            bg=PANEL, fg=MUTED, font=("Segoe UI", 8),
            wraplength=205, justify=tk.LEFT
        ).pack(anchor="w", padx=18)

        tk.Frame(panel, bg=BORDER, height=1).pack(
            fill=tk.X, padx=18, pady=20
        )

        self.selected_label = tk.Label(
            panel, text="No shade selected", bg=PANEL, fg=MUTED,
            font=("Segoe UI", 9), wraplength=205
        )
        self.selected_label.pack(anchor="w", padx=18)

        self._button(
            panel, "Apply Makeup", self.apply_current_makeup, primary=True
        ).pack(fill=tk.X, padx=18, pady=(18, 8))

    def _button(self, parent, text, command, primary=False):
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=ROSE_GOLD if primary else PANEL,
            fg="#FFFFFF" if primary else ROSE_DARK,
            activebackground=ROSE_DARK if primary else ROSE_LIGHT,
            activeforeground="#FFFFFF" if primary else ROSE_DARK,
            relief=tk.FLAT,
            bd=0,
            cursor="hand2",
            font=("Segoe UI", 9, "bold"),
            padx=17,
            pady=11,
            highlightthickness=1,
            highlightbackground=ROSE_GOLD if primary else BORDER,
        )

    # ----------------------- Makeup palette -----------------------

    def _show_lipstick_palette(self):
        for widget in self.palette_frame.winfo_children():
            widget.destroy()

        self.shade_buttons = {}
        colors = list(LIPSTICK_COLORS.items())

        for index, (name, bgr) in enumerate(colors):
            row, col = divmod(index, 3)
            hex_color = "#{:02X}{:02X}{:02X}".format(
                int(bgr[2]), int(bgr[1]), int(bgr[0])
            )

            shade = tk.Button(
                self.palette_frame,
                text="",
                bg=hex_color,
                activebackground=hex_color,
                relief=tk.FLAT,
                bd=0,
                width=5,
                height=2,
                cursor="hand2",
                command=lambda shade_name=name: self.select_lipstick(shade_name),
                highlightthickness=2,
                highlightbackground=BORDER,
            )
            shade.grid(row=row * 2, column=col, padx=5, pady=(5, 1), sticky="ew")

            label = tk.Label(
                self.palette_frame, text=name, bg=PANEL, fg=MUTED,
                font=("Segoe UI", 7), wraplength=65
            )
            label.grid(row=row * 2 + 1, column=col, padx=2, pady=(0, 7))
            self.shade_buttons[name] = shade

        for col in range(3):
            self.palette_frame.grid_columnconfigure(col, weight=1)

    def _show_blush_palette(self):
        for widget in self.palette_frame.winfo_children():
            widget.destroy()

        self.shade_buttons = {}
        for index, (name, bgr) in enumerate(BLUSH_COLORS.items()):
            row, col = divmod(index, 3)
            hex_color = "#{:02X}{:02X}{:02X}".format(
                int(bgr[2]), int(bgr[1]), int(bgr[0])
            )
            shade = tk.Button(
                self.palette_frame, text="", bg=hex_color,
                activebackground=hex_color, relief=tk.FLAT, bd=0,
                width=5, height=2, cursor="hand2",
                command=lambda shade_name=name: self.select_blush(shade_name),
                highlightthickness=2, highlightbackground=BORDER
            )
            shade.grid(row=row * 2, column=col, padx=5, pady=(5, 1), sticky="ew")
            tk.Label(
                self.palette_frame, text=name, bg=PANEL, fg=MUTED,
                font=("Segoe UI", 7), wraplength=65
            ).grid(row=row * 2 + 1, column=col, padx=2, pady=(0, 7))
            self.shade_buttons[name] = shade

        for col in range(3):
            self.palette_frame.grid_columnconfigure(col, weight=1)

    def select_blush(self, shade_name):
        self.active_feature = "Blush"
        self.selected_blush = shade_name
        self.selected_label.config(text=f"Selected blush: {shade_name}")
        self.status.config(text=f"{shade_name} blush selected.")

        for name, button in self.shade_buttons.items():
            button.config(
                highlightbackground=ROSE_DARK if name == shade_name else BORDER,
                highlightthickness=3 if name == shade_name else 2
            )
        self.apply_current_makeup()

    def _show_eyeshadow_palette(self):
        for widget in self.palette_frame.winfo_children():
            widget.destroy()

        self.shade_buttons = {}
        for index, (name, bgr) in enumerate(EYESHADOW_COLORS.items()):
            row, col = divmod(index, 3)
            hex_color = "#{:02X}{:02X}{:02X}".format(
                int(bgr[2]), int(bgr[1]), int(bgr[0])
            )
            shade = tk.Button(
                self.palette_frame, text="", bg=hex_color,
                activebackground=hex_color, relief=tk.FLAT, bd=0,
                width=5, height=2, cursor="hand2",
                command=lambda shade_name=name: self.select_eyeshadow(shade_name),
                highlightthickness=2, highlightbackground=BORDER
            )
            shade.grid(row=row * 2, column=col, padx=5, pady=(5, 1), sticky="ew")
            tk.Label(
                self.palette_frame, text=name, bg=PANEL, fg=MUTED,
                font=("Segoe UI", 7), wraplength=65
            ).grid(row=row * 2 + 1, column=col, padx=2, pady=(0, 7))
            self.shade_buttons[name] = shade

        for col in range(3):
            self.palette_frame.grid_columnconfigure(col, weight=1)

    def select_eyeshadow(self, shade_name):
        self.active_feature = "Eyeshadow"
        self.selected_eyeshadow = shade_name
        self.selected_label.config(text=f"Selected eyeshadow: {shade_name}")
        self.status.config(text=f"{shade_name} eyeshadow selected.")

        for name, button in self.shade_buttons.items():
            button.config(
                highlightbackground=ROSE_DARK if name == shade_name else BORDER,
                highlightthickness=3 if name == shade_name else 2
            )
        self.apply_current_makeup()

    def _show_eyeliner_palette(self):
        for widget in self.palette_frame.winfo_children():
            widget.destroy()

        self.shade_buttons = {}
        for index, (name, bgr) in enumerate(EYELINER_COLORS.items()):
            row, col = divmod(index, 3)
            hex_color = "#{:02X}{:02X}{:02X}".format(
                int(bgr[2]), int(bgr[1]), int(bgr[0])
            )
            shade = tk.Button(
                self.palette_frame, text="", bg=hex_color,
                activebackground=hex_color, relief=tk.FLAT, bd=0,
                width=5, height=2, cursor="hand2",
                command=lambda shade_name=name: self.select_eyeliner(shade_name),
                highlightthickness=2, highlightbackground=BORDER
            )
            shade.grid(row=row * 2, column=col, padx=5, pady=(5, 1), sticky="ew")
            tk.Label(
                self.palette_frame, text=name, bg=PANEL, fg=MUTED,
                font=("Segoe UI", 7), wraplength=65
            ).grid(row=row * 2 + 1, column=col, padx=2, pady=(0, 7))
            self.shade_buttons[name] = shade

        for col in range(3):
            self.palette_frame.grid_columnconfigure(col, weight=1)

        # Eyeliner style selector
        for widget in self.style_frame.winfo_children():
            widget.destroy()

        tk.Label(
            self.style_frame, text="Eyeliner style", bg=PANEL, fg=MUTED,
            font=("Segoe UI", 8, "bold")
        ).pack(anchor="w", pady=(4, 3))

        style_picker = ttk.Combobox(
            self.style_frame,
            textvariable=self.eyeliner_style,
            values=list(EYELINER_STYLES.keys()),
            state="readonly"
        )
        style_picker.pack(fill=tk.X)
        style_picker.bind(
            "<<ComboboxSelected>>",
            lambda _event: self.apply_current_makeup()
        )

    def _show_eyelash_options(self):
        for widget in self.palette_frame.winfo_children():
            widget.destroy()
        for widget in self.style_frame.winfo_children():
            widget.destroy()

        tk.Label(
            self.palette_frame,
            text="Eyelash collection",
            bg=PANEL, fg=MUTED, font=("Segoe UI", 9)
        ).pack(anchor="w", pady=(8, 5))

        tk.Label(
            self.style_frame, text="Eyelash style", bg=PANEL, fg=MUTED,
            font=("Segoe UI", 8, "bold")
        ).pack(anchor="w", pady=(4, 3))

        style_picker = ttk.Combobox(
            self.style_frame,
            textvariable=self.eyelash_style,
            values=list(EYELASH_STYLES.keys()),
            state="readonly"
        )
        style_picker.pack(fill=tk.X)
        def on_eyelash_style_change(_event=None):
            selected_style = self.eyelash_style.get()
            self.selected_label.config(
                text=f"Selected eyelashes: {selected_style}"
            )
            self.status.config(text=f"{selected_style} eyelashes selected.")
            self.apply_current_makeup()

        style_picker.bind("<<ComboboxSelected>>", on_eyelash_style_change)

        self.selected_label.config(
            text=f"Selected eyelashes: {self.eyelash_style.get()}"
        )

    def select_eyeliner(self, shade_name):
        self.active_feature = "Eyeliner"
        self.selected_eyeliner = shade_name
        self.selected_label.config(text=f"Selected eyeliner: {shade_name}")
        self.status.config(text=f"{shade_name} eyeliner selected.")

        for name, button in self.shade_buttons.items():
            button.config(
                highlightbackground=ROSE_DARK if name == shade_name else BORDER,
                highlightthickness=3 if name == shade_name else 2
            )
        self.apply_current_makeup()

    def _show_eyebrow_palette(self):
        for widget in self.palette_frame.winfo_children():
            widget.destroy()
        for widget in self.style_frame.winfo_children():
            widget.destroy()

        self.shade_buttons = {}
        for index, (name, bgr) in enumerate(EYEBROW_COLORS.items()):
            row, col = divmod(index, 2)
            hex_color = "#{:02X}{:02X}{:02X}".format(int(bgr[2]), int(bgr[1]), int(bgr[0]))
            shade = tk.Button(
                self.palette_frame, text="", bg=hex_color, activebackground=hex_color,
                relief=tk.FLAT, bd=0, width=7, height=2, cursor="hand2",
                command=lambda shade_name=name: self.select_eyebrows(shade_name),
                highlightthickness=2, highlightbackground=BORDER
            )
            shade.grid(row=row * 2, column=col, padx=5, pady=(5, 1), sticky="ew")
            tk.Label(
                self.palette_frame, text=name, bg=PANEL, fg=MUTED,
                font=("Segoe UI", 8), wraplength=85
            ).grid(row=row * 2 + 1, column=col, padx=2, pady=(0, 7))
            self.shade_buttons[name] = shade

        for col in range(2):
            self.palette_frame.grid_columnconfigure(col, weight=1)

    def select_eyebrows(self, shade_name):
        self.active_feature = "Eyebrows"
        self.selected_eyebrows = shade_name
        self.selected_label.config(text=f"Selected eyebrow shade: {shade_name}")
        self.status.config(text=f"{shade_name} eyebrow shade selected.")
        for name, button in self.shade_buttons.items():
            button.config(
                highlightbackground=ROSE_DARK if name == shade_name else BORDER,
                highlightthickness=3 if name == shade_name else 2
            )
        self.apply_current_makeup()

    def _show_foundation_palette(self):
        for widget in self.palette_frame.winfo_children():
            widget.destroy()
        for widget in self.style_frame.winfo_children():
            widget.destroy()

        self.shade_buttons = {}
        for index, (name, bgr) in enumerate(FOUNDATION_COLORS.items()):
            row, col = divmod(index, 2)
            hex_color = "#{:02X}{:02X}{:02X}".format(int(bgr[2]), int(bgr[1]), int(bgr[0]))
            shade = tk.Button(
                self.palette_frame, text="", bg=hex_color, activebackground=hex_color,
                relief=tk.FLAT, bd=0, width=7, height=2, cursor="hand2",
                command=lambda shade_name=name: self.select_foundation(shade_name),
                highlightthickness=2, highlightbackground=BORDER
            )
            shade.grid(row=row * 2, column=col, padx=5, pady=(5, 1), sticky="ew")
            tk.Label(
                self.palette_frame, text=name, bg=PANEL, fg=MUTED,
                font=("Segoe UI", 8), wraplength=85
            ).grid(row=row * 2 + 1, column=col, padx=2, pady=(0, 7))
            self.shade_buttons[name] = shade

        for col in range(2):
            self.palette_frame.grid_columnconfigure(col, weight=1)

    def select_foundation(self, shade_name):
        self.active_feature = "Foundation"
        self.selected_foundation = shade_name
        self.selected_label.config(text=f"Selected foundation: {shade_name}")
        self.status.config(text=f"{shade_name} foundation selected.")
        for name, button in self.shade_buttons.items():
            button.config(
                highlightbackground=ROSE_DARK if name == shade_name else BORDER,
                highlightthickness=3 if name == shade_name else 2
            )
        self.apply_current_makeup()

    def _show_concealer_palette(self):
        for widget in self.palette_frame.winfo_children():
            widget.destroy()
        for widget in self.style_frame.winfo_children():
            widget.destroy()
        self.shade_buttons = {}
        for index, (name, bgr) in enumerate(CONCEALER_COLORS.items()):
            row, col = divmod(index, 3)
            hex_color = "#{:02X}{:02X}{:02X}".format(int(bgr[2]),int(bgr[1]),int(bgr[0]))
            button=tk.Button(self.palette_frame,text="",bg=hex_color,activebackground=hex_color,
                relief=tk.FLAT,bd=0,width=6,height=2,cursor="hand2",
                command=lambda shade=name:self.select_concealer(shade),
                highlightthickness=2,highlightbackground=BORDER)
            button.grid(row=row*2,column=col,padx=4,pady=(5,1),sticky="ew")
            tk.Label(self.palette_frame,text=name,bg=PANEL,fg=MUTED,font=("Segoe UI",8)).grid(
                row=row*2+1,column=col,padx=2,pady=(0,7))
            self.shade_buttons[name]=button
        for col in range(3): self.palette_frame.grid_columnconfigure(col,weight=1)

    def select_concealer(self, shade_name):
        self.active_feature="Concealer"
        self.selected_concealer=shade_name
        self.selected_label.config(text=f"Selected concealer: {shade_name}")
        self.status.config(text=f"{shade_name} concealer selected for under-eyes and centre-face zones.")
        for name,button in self.shade_buttons.items():
            button.config(highlightbackground=ROSE_DARK if name==shade_name else BORDER,
                          highlightthickness=3 if name==shade_name else 2)
        self.apply_current_makeup()

    def select_feature(self, feature):
        # Save the previous tool's slider value and restore this tool's own value.
        self.feature_intensities[self.active_feature] = float(self.intensity.get())
        self.active_feature = feature
        self.intensity.set(self.feature_intensities.get(feature, 0.45))
        self.intensity_value.config(text=f"{int(self.intensity.get() * 100)}%")
        if feature == "Eyelashes":
            self.eyelashes_enabled = True
        elif feature == "Contour & Highlight":
            self.contour_enabled = True
        self.feature_title.config(text=feature)

        for name, button in self.feature_buttons.items():
            button.config(
                bg=ROSE_LIGHT if name == feature else SIDEBAR,
                fg=ROSE_DARK if name == feature else TEXT,
                font=("Segoe UI", 10, "bold" if name == feature else "normal")
            )

        for widget in self.style_frame.winfo_children():
            widget.destroy()

        if feature == "Lip Color":
            self._show_lipstick_palette()
            self.status.config(text="Select a lipstick shade, then adjust intensity.")
        elif feature == "Blush":
            self._show_blush_palette()
            self.status.config(text="Select a blush shade, then adjust intensity.")
        elif feature == "Eyeshadow":
            self._show_eyeshadow_palette()
            self.status.config(text="Select an eyeshadow shade, then adjust intensity.")
        elif feature == "Eyeliner":
            self._show_eyeliner_palette()
            self.status.config(text="Choose an eyeliner shade and style.")
        elif feature == "Eyelashes":
            self._show_eyelash_options()
            self.status.config(text="Choose Natural, Volume, or Dramatic eyelashes.")
        elif feature == "Eyebrows":
            self._show_eyebrow_palette()
            self.status.config(text="Choose an eyebrow shade and adjust intensity.")
            self.selected_label.config(text="Choose an eyebrow shade.")
        elif feature == "Foundation":
            self._show_foundation_palette()
            self.status.config(text="Choose a foundation shade and adjust coverage.")
            self.selected_label.config(text="Choose a foundation shade.")
        elif feature == "Concealer":
            self._show_concealer_palette()
            self.status.config(text="Brighten under-eyes, forehead centre, nose bridge and chin.")
            self.selected_label.config(text="Choose a concealer shade.")
        elif feature == "Contour & Highlight":
            for widget in self.palette_frame.winfo_children():
                widget.destroy()
            tk.Label(self.palette_frame, text="Contour at temples, cheek hollows, jaw and nose; highlight forehead, cheekbones and nose",
                     bg=PANEL, fg=MUTED, font=("Segoe UI", 9), wraplength=205,
                     justify=tk.LEFT).pack(anchor="w", pady=8)
            tk.Label(self.style_frame, text="Finish", bg=PANEL, fg=MUTED,
                     font=("Segoe UI", 8, "bold")).pack(anchor="w", pady=(4, 3))
            picker = ttk.Combobox(self.style_frame, textvariable=self.contour_style,
                                  values=list(CONTOUR_STYLES.keys()), state="readonly")
            picker.pack(fill=tk.X)
            picker.bind("<<ComboboxSelected>>", self.on_contour_style_change)
            self.selected_label.config(text=f"Selected finish: {self.contour_style.get()}")
            self.status.config(text="Choose a contour and highlight finish.")
        else:
            for widget in self.palette_frame.winfo_children():
                widget.destroy()
            tk.Label(
                self.palette_frame,
                text=f"{feature} will be added in the next development step.",
                bg=PANEL, fg=MUTED, font=("Segoe UI", 9),
                wraplength=205, justify=tk.LEFT
            ).pack(anchor="w", pady=8)
            self.selected_label.config(text=f"{feature} is not implemented yet.")
            self.status.config(text=f"{feature} is currently a UI placeholder.")

        # Render immediately when switching to a feature. In particular, selecting
        # Contour & Highlight now visibly applies the effect without requiring an
        # extra click on the Apply Makeup button.
        self.apply_current_makeup()

    def select_lipstick(self, shade_name):
        self.active_feature = "Lip Color"
        self.selected_lipstick = shade_name
        self.selected_label.config(text=f"Selected shade: {shade_name}")
        self.status.config(text=f"{shade_name} selected. Makeup preview updated.")

        for name, button in self.shade_buttons.items():
            button.config(
                highlightbackground=ROSE_DARK if name == shade_name else BORDER,
                highlightthickness=3 if name == shade_name else 2
            )

        self.apply_current_makeup()

    # ----------------------- Camera mode -----------------------

    def start_camera(self):
        self.stop_camera()
        self.original_photo = None
        self.photo_path = None
        self.mode = "camera"

        # DirectShow is suitable for many Windows webcams; fallback if needed.
        self.camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.camera.isOpened():
            self.camera.release()
            self.camera = cv2.VideoCapture(0)

        if not self.camera.isOpened():
            self.camera = None
            messagebox.showerror(
                "Camera unavailable",
                "Could not open the webcam. Close other apps using the camera and try again."
            )
            self.status.config(text="Camera could not be opened.")
            return

        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

        self.camera_running = True
        self.mode_status.config(text="●  LIVE CAMERA", fg=SUCCESS)
        self.preview_hint.config(text="Live camera preview")
        self.status.config(text="Camera started. Select a makeup feature to try it live.")
        self._camera_loop()

    def _camera_loop(self):
        if not self.camera_running or self.camera is None:
            return

        ok, frame = self.camera.read()
        if ok:
            frame = cv2.flip(frame, 1)
            self.original_frame = frame.copy()
            try:
                landmarks = self.detector.detect_landmarks(frame)
                if landmarks:
                    frame = self._apply_all_selected_makeup(frame, landmarks)
            except Exception as exc:
                self.status.config(text=f"Makeup processing issue: {exc}")

            self.current_frame = frame.copy()
            self._display_frame(
                self.original_frame if self.show_original else self.current_frame
            )

        if self.camera_running:
            self.root.after(25, self._camera_loop)

    def stop_camera(self):
        self.camera_running = False
        if self.camera is not None:
            try:
                self.camera.release()
            except Exception:
                pass
            self.camera = None

    # ----------------------- Photo mode -----------------------

    def upload_photo(self):
        self.stop_camera()
        path = filedialog.askopenfilename(
            title="Choose a photo",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return

        image = cv2.imread(path)
        if image is None:
            messagebox.showerror("Invalid image", "The selected image could not be opened.")
            return

        self.mode = "photo"
        self.photo_path = path
        self.original_photo = self._resize_image(image)
        self.original_frame = self.original_photo.copy()
        self.show_original = False
        self.current_frame = self.original_photo.copy()
        self.mode_status.config(text="●  PHOTO STUDIO", fg=ROSE_DARK)
        self.preview_hint.config(text=os.path.basename(path))
        self.status.config(text="Photo loaded. Applying all selected makeup effects...")
        self._display_frame(self.current_frame)
        self.set_preview_comparison(False)
        # Immediately render every makeup effect already selected in the studio
        # onto the newly uploaded photo, using the original photo as the base.
        self.apply_current_makeup()

    @staticmethod
    def _resize_image(image, max_width=1500, max_height=1000):
        height, width = image.shape[:2]
        scale = min(max_width / width, max_height / height, 1.0)
        if scale < 1.0:
            image = cv2.resize(
                image, (int(width * scale), int(height * scale)),
                interpolation=cv2.INTER_AREA
            )
        return image

    # ----------------------- Apply / reset / save -----------------------

    def _apply_all_selected_makeup(self, frame, landmarks):
        """Apply every selected makeup effect in a consistent order."""
        strengths = self.feature_intensities

        if self.selected_foundation:
            frame = apply_foundation(
                frame, landmarks, self.selected_foundation, intensity=strengths["Foundation"]
            )
        if self.selected_concealer:
            frame = apply_concealer(frame, landmarks, self.selected_concealer,
                                    intensity=strengths["Concealer"])
        if self.selected_contour_enabled():
            frame = apply_contour_highlight(
                frame, landmarks, intensity=strengths["Contour & Highlight"], style=self.contour_style.get()
            )
        if self.selected_eyeshadow:
            frame = apply_eyeshadow(
                frame, landmarks, EYESHADOW_COLORS[self.selected_eyeshadow],
                intensity=strengths["Eyeshadow"]
            )
        if self.selected_eyeliner:
            frame = apply_eyeliner(
                frame, landmarks, EYELINER_COLORS[self.selected_eyeliner],
                intensity=strengths["Eyeliner"], style=self.eyeliner_style.get()
            )
        if self.eyelashes_enabled:
            frame = apply_eyelashes(
                frame, landmarks, intensity=strengths["Eyelashes"], style=self.eyelash_style.get()
            )
        if self.selected_eyebrows:
            frame = apply_eyebrows(
                frame, landmarks, EYEBROW_COLORS[self.selected_eyebrows],
                intensity=strengths["Eyebrows"]
            )
        if self.selected_blush:
            frame = apply_blush(
                frame, landmarks, BLUSH_COLORS[self.selected_blush],
                intensity=strengths["Blush"]
            )
        if self.selected_lipstick:
            frame = apply_lipstick(
                frame, landmarks, LIPSTICK_COLORS[self.selected_lipstick],
                intensity=strengths["Lip Color"]
            )
        # Contour is pigment/shading only. Do not warp the face when contour is selected.
        return frame

    def on_contour_style_change(self, _event=None):
        """Keep the finish label synchronized with the selected contour finish."""
        finish = self.contour_style.get()
        self.selected_label.config(text=f"Selected finish: {finish}")
        self.status.config(text=f"{finish} contour and highlight finish selected.")
        self.apply_current_makeup()

    def selected_contour_enabled(self):
        return self.contour_enabled

    def apply_current_makeup(self):
        """Refresh the preview with all currently selected makeup effects."""
        if self.mode == "photo" and self.original_photo is not None:
            frame = self.original_photo.copy()
            try:
                landmarks = self.detector.detect_landmarks(frame)
                if landmarks:
                    frame = self._apply_all_selected_makeup(frame, landmarks)
                    active = self.active_feature
                    self.status.config(text=f"Preview updated with all selected makeup. Current tool: {active}.")
                else:
                    self.status.config(text="No face detected. Try a clear, front-facing photo.")
            except Exception as exc:
                messagebox.showerror("Makeup error", str(exc))
                return
            self.current_frame = frame.copy()
            self._display_frame(
                self.original_photo if self.show_original else self.current_frame
            )
        elif self.mode == "camera":
            self.status.config(text="All selected makeup effects are previewing together live.")
        else:
            self.status.config(text="Start the camera or upload a photo first.")

    def set_preview_comparison(self, show_original):
        """Switch the preview between the untouched frame and applied makeup."""
        self.show_original = bool(show_original)
        if self.mode == "photo" and self.original_photo is not None:
            frame = self.original_photo if self.show_original else self.current_frame
            if frame is not None:
                self._display_frame(frame)
        elif self.mode == "camera" and self.original_frame is not None:
            frame = self.original_frame if self.show_original else self.current_frame
            if frame is not None:
                self._display_frame(frame)

        self.before_button.config(
            bg=ROSE_GOLD if self.show_original else PANEL,
            fg="#FFFFFF" if self.show_original else ROSE_DARK
        )
        self.after_button.config(
            bg=ROSE_GOLD if not self.show_original else PANEL,
            fg="#FFFFFF" if not self.show_original else ROSE_DARK
        )
        self.preview_hint.config(
            text=("Original photo • Before" if self.show_original
                  else ("Makeup preview • After" if self.mode == "photo"
                        else "Live camera preview • After"))
        )

    def on_intensity_change(self, _value=None):
        current = float(np.clip(self.intensity.get(), 0.0, 1.0))
        self.feature_intensities[self.active_feature] = current
        value = int(current * 100)
        self.intensity_value.config(text=f"{value}%")
        if self.mode == "photo" and self.original_photo is not None:
            self.apply_current_makeup()

    def reset_makeup(self):
        self.selected_lipstick = None
        self.selected_blush = None
        self.selected_eyeshadow = None
        self.selected_eyeliner = None
        self.selected_eyebrows = None
        self.selected_foundation = None
        self.selected_concealer = None
        self.eyelashes_enabled = False
        self.contour_enabled = False
        self.feature_intensities = {
            "Lip Color": 0.48, "Blush": 0.42, "Eyeshadow": 0.38,
            "Eyeliner": 0.48, "Eyelashes": 0.45, "Eyebrows": 0.32,
            "Foundation": 0.72, "Concealer": 0.42, "Contour & Highlight": 0.62,
        }
        self.intensity.set(self.feature_intensities.get(self.active_feature, 0.45))
        self.intensity_value.config(text=f"{int(self.intensity.get() * 100)}%")
        self.selected_label.config(text="No shade selected")
        self.show_original = False
        if hasattr(self, "before_button"):
            self.set_preview_comparison(False)
        if hasattr(self, "shade_buttons"):
            for button in self.shade_buttons.values():
                button.config(highlightbackground=BORDER, highlightthickness=2)

        if self.mode == "photo" and self.original_photo is not None:
            self.current_frame = self.original_photo.copy()
            self._display_frame(self.current_frame)
            self.status.config(text="Photo reset to original.")
        elif self.mode == "camera":
            self.status.config(text="Makeup preview reset.")
        else:
            self.status.config(text="Nothing to reset yet.")

    def save_image(self):
        if self.current_frame is None:
            messagebox.showinfo("Nothing to save", "Start the camera or upload a photo first.")
            return

        # Save the current processed frame. In camera mode this saves the latest frame.
        output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output_images")
        os.makedirs(output_dir, exist_ok=True)

        path = filedialog.asksaveasfilename(
            title="Save your beauty photo",
            initialdir=output_dir,
            defaultextension=".jpg",
            filetypes=[("JPEG image", "*.jpg"), ("PNG image", "*.png")],
            initialfile="glow_beauty_photo.jpg",
        )
        if not path:
            return

        try:
            if path.lower().endswith(".png"):
                success = cv2.imwrite(path, self.current_frame)
            else:
                success = cv2.imwrite(path, self.current_frame,
                                      [cv2.IMWRITE_JPEG_QUALITY, 95])
            if success:
                messagebox.showinfo("Saved", f"Your image was saved to:\n{path}")
                self.status.config(text=f"Saved: {os.path.basename(path)}")
            else:
                messagebox.showerror("Save failed", "OpenCV could not save this image.")
        except Exception as exc:
            messagebox.showerror("Save failed", str(exc))

    # ----------------------- Preview rendering -----------------------

    def _display_frame(self, frame):
        if frame is None:
            return

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)

        available_width = max(self.preview_card.winfo_width() - 30, 500)
        available_height = max(self.preview_card.winfo_height() - 30, 400)
        image.thumbnail((available_width, available_height), Image.Resampling.LANCZOS)

        self.display_photo = ImageTk.PhotoImage(image)
        if self.empty_state.winfo_manager():
            self.empty_state.pack_forget()
        if not self.preview_label.winfo_manager():
            self.preview_label.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)
        self.preview_label.config(image=self.display_photo, text="")
        self.preview_label.image = self.display_photo

    def on_close(self):
        self.stop_camera()
        try:
            self.detector.close()
        except Exception:
            pass
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = MakeupEditor(root)
    root.mainloop()
