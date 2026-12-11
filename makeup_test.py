
import cv2

from face_detection import FaceDetection
from makeup import apply_lipstick, LIPSTICK_COLORS


# Initialize webcam
camera = cv2.VideoCapture(0)

# Initialize face detector
detector = FaceDetection()

# Default lipstick
selected_color = "Ruby Red"

# Makeup intensity
intensity = 0.7


if not camera.isOpened():

    print("Camera not detected!")

    detector.close()

    exit()


print("AI Makeup Editor Started!")
print("Press 1-6 to change lipstick color")
print("Press + or - to change intensity")
print("Press Q to close camera")


while True:

    success, frame = camera.read()

    if not success:
        print("Unable to read camera frame")
        break

    # Mirror camera
    frame = cv2.flip(frame, 1)

    # Detect facial landmarks
    landmarks = detector.detect_landmarks(frame)

    if landmarks is not None:

        # Get selected lipstick color
        color = LIPSTICK_COLORS[selected_color]

        # Apply lipstick
        frame = apply_lipstick(
            frame,
            landmarks,
            color,
            intensity
        )

        cv2.putText(
            frame,
            "Face Detected",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    else:

        cv2.putText(
            frame,
            "No Face Detected",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    # Display selected makeup
    cv2.putText(
        frame,
        f"Lipstick: {selected_color}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Intensity: {int(intensity * 100)}%",
        (20, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.imshow(
        "AI Virtual Makeup Editor",
        frame
    )

    key = cv2.waitKey(1) & 0xFF

    # Change lipstick colors
    if key == ord('1'):
        selected_color = "Ruby Red"

    elif key == ord('2'):
        selected_color = "Rose Pink"

    elif key == ord('3'):
        selected_color = "Nude Peach"

    elif key == ord('4'):
        selected_color = "Berry"

    elif key == ord('5'):
        selected_color = "Coral"

    elif key == ord('6'):
        selected_color = "Maroon"

    # Increase intensity
    elif key in (ord('+'), ord('=')):
        intensity = min(1.0, intensity + 0.1)

    # Decrease intensity
    elif key in (ord('-'), ord('_')):
        intensity = max(0.1, intensity - 0.1)

    # Exit
    elif key == ord('q'):
        break


# Release resources
camera.release()

detector.close()

cv2.destroyAllWindows()

print("Makeup Editor Closed")
