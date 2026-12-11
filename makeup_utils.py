
import cv2
import numpy as np


def create_mask(frame, landmarks, landmark_indices):

    height, width = frame.shape[:2]

    points = []

    for index in landmark_indices:

        landmark = landmarks.landmark[index]

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        # Keep coordinates within image boundaries
        x = max(0, min(x, width - 1))
        y = max(0, min(y, height - 1))

        points.append([x, y])

    points = np.array(points, dtype=np.int32)

    mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    cv2.fillPoly(mask, [points], 255)

    return mask


def blend_makeup(frame, color, mask, intensity):

    # Smooth mask edges
    mask = cv2.GaussianBlur(
        mask,
        (7, 7),
        0
    )

    # Normalize mask
    alpha = mask.astype(
        np.float32
    ) / 255.0

    alpha = alpha * intensity

    alpha = alpha[:, :, np.newaxis]

    # Create makeup color layer
    color_layer = np.zeros_like(frame)

    color_layer[:] = color

    # Alpha blending using NumPy
    result = (
        frame.astype(np.float32) * (1 - alpha)
        + color_layer.astype(np.float32) * alpha
    )

    return np.clip(
        result,
        0,
        255
    ).astype(np.uint8)
