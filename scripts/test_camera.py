
import sys
import time
import cv2

backends = [
    ("MSMF", cv2.CAP_MSMF),
    ("DSHOW", cv2.CAP_DSHOW),
    ("AUTO", cv2.CAP_ANY),
]

for camera_index in range(5):
    for backend_name, backend in backends:
        print(
            f"Trying camera {camera_index} "
            f"with {backend_name}..."
        )

        camera = cv2.VideoCapture(camera_index, backend)

        if not camera.isOpened():
            camera.release()
            continue

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        frame = None
        success = False

        for _ in range(5):
            success, frame = camera.read()

            if success and frame is not None:
                break

            time.sleep(0.3)

        if success and frame is not None:
            print(
                f"SUCCESS: camera {camera_index}, "
                f"backend {backend_name}"
            )
            print("Press Q in the preview window to exit.")

            while True:
                success, frame = camera.read()

                if not success:
                    print("Camera stopped returning frames.")
                    break

                cv2.imshow(
                    "Campus Sentinel - Camera Test",
                    frame,
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            camera.release()
            cv2.destroyAllWindows()
            sys.exit(0)

        camera.release()

cv2.destroyAllWindows()

print(
    "No working camera found. Check Windows camera permissions, "
    "other apps using the camera, and camera drivers."
)
