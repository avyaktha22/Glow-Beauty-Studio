
import cv2
import numpy as np

from makeup_utils import create_mask


# Outer lip landmarks
OUTER_LIPS = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    291, 375, 321, 405, 314, 17, 84, 181, 91, 146
]

# Inner lip landmarks
INNER_LIPS = [
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
    308, 324, 318, 402, 317, 14, 87, 178, 88, 95
]


LIPSTICK_COLORS = {
    "Ruby Red": (35, 35, 205),
    "Rose Pink": (145, 105, 220),
    "Nude Peach": (135, 155, 205),
    "Berry": (105, 35, 125),
    "Coral": (70, 115, 225),
    "Maroon": (55, 25, 105)
}


def apply_lipstick(frame, landmarks, color, intensity=0.7):

    # Get image dimensions
    height, width = frame.shape[:2]

    # Create outer lip mask
    outer_mask = create_mask(
        frame,
        landmarks,
        OUTER_LIPS
    )

    # Create inner mouth mask
    inner_mask = create_mask(
        frame,
        landmarks,
        INNER_LIPS
    )

    # Remove mouth opening
    lip_mask = cv2.subtract(
        outer_mask,
        inner_mask
    )

    # Smooth mask boundary
    lip_mask = cv2.GaussianBlur(
        lip_mask,
        (9, 9),
        0
    )

    # Normalize mask
    alpha = lip_mask.astype(
        np.float32
    ) / 255.0

    # Reduce opacity for natural appearance
    alpha = alpha * intensity * 0.65

    # Convert original image to HSV
    hsv = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2HSV
    ).astype(np.float32)

    # Convert selected lipstick color to HSV
    color_pixel = np.uint8([[color]])

    target_hsv = cv2.cvtColor(
        color_pixel,
        cv2.COLOR_BGR2HSV
    )[0, 0]

    target_hue = float(target_hsv[0])
    target_saturation = float(target_hsv[1])

    # Preserve original lip brightness and texture
    original_hue = hsv[:, :, 0]
    original_saturation = hsv[:, :, 1]

    # Handle circular hue values correctly
    hue_difference = (
        (target_hue - original_hue + 90) % 180
    ) - 90

    # Apply lipstick hue
    hsv[:, :, 0] = (
        original_hue + alpha * hue_difference
    ) % 180

    # Apply lipstick saturation
    hsv[:, :, 1] = (
        original_saturation * (1 - alpha)
        + target_saturation * alpha
    )

    # Keep original brightness unchanged
    result = cv2.cvtColor(
        np.clip(hsv, 0, 255).astype(np.uint8),
        cv2.COLOR_HSV2BGR
    )

    return result


# ------------------------------------------------------------
# BLUSH MAKEUP
# ------------------------------------------------------------

BLUSH_COLORS = {
    "Soft Pink": (180, 125, 220),
    "Peach": (120, 165, 245),
    "Rose": (145, 95, 205),
}


def apply_blush(frame, landmarks, color, intensity=0.45):
    """
    Apply soft blush to both cheeks using MediaPipe Face Mesh landmarks.
    color uses OpenCV BGR format.
    """

    import cv2
    import numpy as np

    height, width = frame.shape[:2]

    # Support MediaPipe NormalizedLandmarkList and landmark sequences.
    points = landmarks.landmark if hasattr(landmarks, "landmark") else landmarks

    # MediaPipe cheek landmark positions.
    cheek_indices = [205, 425]

    mask = np.zeros((height, width), dtype=np.float32)

    for index in cheek_indices:
        point = points[index]

        cx = int(point.x * width)
        cy = int(point.y * height)

        # Soft elliptical blush region.
        radius_x = max(1, int(width * 0.075))
        radius_y = max(1, int(height * 0.045))

        yy, xx = np.ogrid[:height, :width]

        distance = (
            ((xx - cx) / radius_x) ** 2
            + ((yy - cy) / radius_y) ** 2
        )

        cheek_mask = np.exp(-distance * 2.0)
        mask = np.maximum(mask, cheek_mask.astype(np.float32))

    # Smooth the edges for a natural finish.
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=width * 0.012)

    # Keep blush subtle and preserve skin texture.
    alpha = np.clip(mask * float(intensity) * 0.48, 0, 0.35)
    alpha = alpha[:, :, np.newaxis]

    overlay = np.full_like(frame, color, dtype=np.uint8)

    result = (
        frame.astype(np.float32) * (1 - alpha)
        + overlay.astype(np.float32) * alpha
    )

    return np.clip(result, 0, 255).astype(np.uint8)



# ------------------------------------------------------------
# EYESHADOW MAKEUP
# ------------------------------------------------------------


EYESHADOW_COLORS = {
    "Dusty Rose": (164, 160, 216),
    "Champagne": (101, 139, 193),
    "Mauve": (145, 121, 167),
    "Warm Bronze": (77, 101, 139),
    "Plum": (159, 120, 141),
    "Copper": (114, 141, 183),
    "Peach Pink": (145, 143, 197),
    "Smokey Purple": (111, 86, 101),
    "Olive Gold": (120, 160, 169),
}







def apply_eyeshadow(frame, landmarks, color, intensity=0.45):
    import cv2
    import numpy as np

    height, width = frame.shape[:2]
    points = landmarks.landmark if hasattr(landmarks, "landmark") else landmarks

    # Upper eyelid landmarks
    eyes = [
        {
            "corners": (33, 133),
            "lid": [160, 158, 157],
            "brow": [107, 66, 105, 63, 70],
            "protect": [33, 160, 158, 133, 153, 144, 163]
        },
        {
            "corners": (362, 263),
            "lid": [385, 387, 386],
            "brow": [336, 296, 334, 293, 300],
            "protect": [362, 385, 387, 263, 373, 374, 380]
        }
    ]

    yy, xx = np.mgrid[0:height, 0:width]
    mask = np.zeros((height, width), dtype=np.float32)

    for eye in eyes:
        # Eye width
        p1 = points[eye["corners"][0]]
        p2 = points[eye["corners"][1]]

        x1, y1 = int(p1.x * width), int(p1.y * height)
        x2, y2 = int(p2.x * width), int(p2.y * height)

        center_x = (x1 + x2) // 2
        eye_width = max(8, abs(x2 - x1))

        # Average upper eyelid height
        lid_y = np.mean([
            points[i].y * height for i in eye["lid"]
        ])

        # Average eyebrow height
        brow_y = np.mean([
            points[i].y * height for i in eye["brow"]
        ])

        brow_gap = max(5, lid_y - brow_y)

        # Position shadow between eyelid and eyebrow.
        center_y = lid_y - (brow_gap * 0.30)

        # Soft elliptical gradient
        radius_x = eye_width * 0.62
        radius_y = max(3, brow_gap * 0.42)

        distance = (
            ((xx - center_x) / radius_x) ** 2
            + ((yy - center_y) / radius_y) ** 2
        )

        gradient = np.exp(-distance * 2.0)

        mask = np.maximum(mask, gradient)

    # Protect actual eye regions.
    eye_protection = np.zeros((height, width), dtype=np.uint8)

    for eye in eyes:
        polygon = np.array([
            [
                int(points[i].x * width),
                int(points[i].y * height)
            ]
            for i in eye["protect"]
        ], dtype=np.int32)

        cv2.fillPoly(eye_protection, [polygon], 255)

    eye_protection = cv2.dilate(
        eye_protection,
        np.ones((3, 3), np.uint8),
        iterations=1
    )

    mask[eye_protection > 0] = 0

    # Soft gradient blending
    mask = cv2.GaussianBlur(mask, (0, 0), 1.5)

    alpha = (
        mask * float(intensity) * 0.55
    )[:, :, None]

    overlay = np.full_like(frame, color, dtype=np.uint8)

    result = (
        frame.astype(np.float32) * (1 - alpha)
        + overlay.astype(np.float32) * alpha
    )

    return np.clip(result, 0, 255).astype(np.uint8)



# ------------------------------------------------------------
# EYELINER MAKEUP
# ------------------------------------------------------------

EYELINER_COLORS = {
    "Jet Black": (15, 12, 12),
    "Dark Brown": (35, 45, 75),
}

EYELINER_STYLES = {
    "Thin": 0.025,
    "Classic": 0.045,
    "Winged": 0.055,
}





def apply_eyeliner(frame, landmarks, color,
                   intensity=0.65, style="Thin"):

    import cv2
    import numpy as np

    height, width = frame.shape[:2]
    points = landmarks.landmark if hasattr(landmarks, "landmark") else landmarks

    eyes = [
        {
            "curve": [33, 160, 158, 157, 173, 133],
            "outer": 33,
            "inner": 133
        },
        {
            "curve": [263, 387, 385, 384, 398, 362],
            "outer": 263,
            "inner": 362
        }
    ]

    overlay = frame.copy()

    thickness_map = {
        "Thin": 0.025,
        "Classic": 0.035,
        "Winged": 0.032
    }

    strength = float(np.clip(intensity, 0, 1))

    for eye in eyes:

        curve = np.array([
            [int(points[i].x * width), int(points[i].y * height)]
            for i in eye["curve"]
        ], dtype=np.int32)

        outer = np.array([
            int(points[eye["outer"]].x * width),
            int(points[eye["outer"]].y * height)
        ])

        inner = np.array([
            int(points[eye["inner"]].x * width),
            int(points[eye["inner"]].y * height)
        ])

        eye_width = np.linalg.norm(inner - outer)

        # Ensure the line remains visible in uploaded photos.
        thickness = max(
            2,
            int(eye_width * thickness_map.get(style, 0.025))
        )

        # Upper lash line only.
        cv2.polylines(
            overlay,
            [curve.reshape((-1, 1, 2))],
            False,
            color,
            thickness,
            cv2.LINE_AA
        )

        if style == "Winged":
            direction = outer.astype(float) - inner.astype(float)
            direction /= np.linalg.norm(direction) + 1e-6

            wing_length = max(3, int(eye_width * 0.14))

            wing_tip = (
                int(outer[0] + direction[0] * wing_length),
                int(outer[1] - eye_width * 0.07)
            )

            cv2.line(
                overlay,
                tuple(outer),
                wing_tip,
                color,
                thickness,
                cv2.LINE_AA
            )

    # Strong enough to remain visible in photo previews.
    alpha = strength * 0.95

    return cv2.addWeighted(
        overlay, alpha,
        frame, 1.0 - alpha,
        0
    )



# ------------------------------------------------------------
# EYELASH MAKEUP
# ------------------------------------------------------------

EYELASH_STYLES = {
    "Natural": {
        "length": 0.035,
        "thickness": 1,
        "count": 9
    },
    "Volume": {
        "length": 0.055,
        "thickness": 2,
        "count": 13
    },
    "Dramatic": {
        "length": 0.075,
        "thickness": 2,
        "count": 17
    }
}


def apply_eyelashes(frame, landmarks, intensity=0.75,
                    style="Natural"):

    import cv2
    import numpy as np

    height, width = frame.shape[:2]
    points = landmarks.landmark if hasattr(landmarks, "landmark") else landmarks

    eye_curves = [
        [33, 160, 158, 157, 173, 133],
        [263, 387, 385, 384, 398, 362]
    ]

    settings = EYELASH_STYLES.get(
        style, EYELASH_STYLES["Natural"]
    )

    overlay = frame.copy()
    strength = float(np.clip(intensity, 0, 1))

    for curve_indices in eye_curves:

        curve = np.array([
            [int(points[i].x * width), int(points[i].y * height)]
            for i in curve_indices
        ], dtype=np.float32)

        # Draw lashes from points along the upper eyelid.
        for index in range(settings["count"]):

            position = (
                index / max(1, settings["count"] - 1)
            )

            segment = position * (len(curve) - 1)
            left = int(segment)
            right = min(left + 1, len(curve) - 1)
            fraction = segment - left

            base = (
                curve[left] * (1 - fraction)
                + curve[right] * fraction
            )

            # Estimate local eyelid direction.
            before = curve[max(0, left - 1)]
            after = curve[min(len(curve) - 1, right + 1)]

            tangent = after - before
            tangent /= np.linalg.norm(tangent) + 1e-6

            # Perpendicular direction, oriented upwards.
            normal = np.array([-tangent[1], tangent[0]])

            if normal[1] > 0:
                normal = -normal

            # Slight outward sweep for a natural lash effect.
            sweep = (position - 0.5) * 0.35

            direction = normal + tangent * sweep
            direction /= np.linalg.norm(direction) + 1e-6

            lash_length = max(
                2, int(width * settings["length"] * strength)
            )

            tip = base + direction * lash_length

            cv2.line(
                overlay,
                tuple(np.round(base).astype(int)),
                tuple(np.round(tip).astype(int)),
                (20, 18, 22),
                settings["thickness"],
                cv2.LINE_AA
            )

    return overlay






