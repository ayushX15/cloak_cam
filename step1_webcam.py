# step1_webcam.py
"""
Step 1 - CLOAK CAM
Open webcam, request 1440x1280 resolution and display live video with minimal delay.
Press 'q' to quit the window, or Ctrl+C in the terminal.
"""

import cv2
import sys
import time

def friendly_backend():
    """Choose a backend that reduces webcam lag on Windows; otherwise use default."""
    if sys.platform.startswith("win"):
        return cv2.CAP_DSHOW  # often reduces lag on Windows
    return cv2.CAP_ANY

def main():
    backend = friendly_backend()
    cam_index = 0  # try 0 first; if your camera is not index 0, change to 1,2,...
    cap = cv2.VideoCapture(cam_index, backend)

    if not cap.isOpened():
        print("ERROR: Could not open webcam (camera index {}).".format(cam_index))
        print(" - If you have multiple cameras, try changing cam_index to 1 or 2 in the script.")
        print(" - Ensure the camera is not used by another app and OS privacy permissions allow camera access.")
        return

    # Desired settings (we request them, but camera might not support exact values)
    DESIRED_WIDTH = 1440
    DESIRED_HEIGHT = 1280
    DESIRED_FPS = 30

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, DESIRED_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, DESIRED_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, DESIRED_FPS)

    # Warm up the camera for a second
    time.sleep(1.0)

    # Read one frame to check actual resolution
    ret, frame = cap.read()
    if not ret or frame is None:
        print("ERROR: Could not read frame from webcam after opening it.")
        cap.release()
        return

    actual_h, actual_w = frame.shape[:2]
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Camera opened. Requested {DESIRED_WIDTH}x{DESIRED_HEIGHT}@{DESIRED_FPS}fps.")
    print(f"Camera reports actual resolution: {actual_w}x{actual_h}, FPS (reported): {actual_fps:.2f}")
    print("If resolution differs from requested, your webcam doesn't support that exact mode — that's normal.")

    frame_count = 0
    fps = 0.0
    t0 = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("WARNING: Frame not received. Exiting.")
                break

            frame_count += 1
            elapsed = time.time() - t0
            if elapsed >= 1.0:
                fps = frame_count / elapsed
                frame_count = 0
                t0 = time.time()

            # Overlay helpful text on the frame
            overlay_text = f"Press 'q' to quit | Res: {frame.shape[1]}x{frame.shape[0]} | FPS: {fps:.1f}"
            cv2.putText(frame, overlay_text, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

            # Show the frame
            cv2.imshow("CLOAK CAM — Step 1: Webcam Test", frame)

            # waitKey(1) gives minimal delay; check for 'q' key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("Exiting by user request ('q' pressed).")
                break

    except KeyboardInterrupt:
        print("\nKeyboardInterrupt detected — exiting gracefully...")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Resources released. Goodbye!")

if __name__ == "__main__":
    main()
