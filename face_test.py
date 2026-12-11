
import cv2

from face_detection import FaceDetection


camera = cv2.VideoCapture(0)

detector = FaceDetection()

if not camera.isOpened():
    print("Camera not detected!")
    exit()

print("Face detection started!")

while True:

    success, frame = camera.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    landmarks = detector.detect_landmarks(frame)

    if landmarks:

        frame = detector.draw_landmarks(
            frame,
            landmarks
        )

        cv2.putText(
            frame,
            "Face Detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    else:

        cv2.putText(
            frame,
            "No Face Detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    cv2.imshow(
        "AI Makeup Editor - Face Detection",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
detector.close()
cv2.destroyAllWindows()
