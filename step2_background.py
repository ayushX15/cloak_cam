import cv2
import time
import numpy as np

def main():
    # Open webcam
    cap = cv2.VideoCapture(0)

    # Set resolution (same as Step 1 for consistency)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("⏳ Capturing background for 3 seconds. Please stay out of the frame...")

    # Allow camera to warm up
    time.sleep(2)

    background_frames = []
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to capture frame from webcam")
            break

        # Flip the frame horizontally (like a mirror)
        frame = cv2.flip(frame, 1)

        # Collect background frames for 3 seconds
        if time.time() - start_time < 3:
            background_frames.append(frame)
            cv2.putText(frame, "Capturing Background... Please stay out!",
                        (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        else:
            cv2.putText(frame, "Background Captured!",
                        (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Step 2 - Background Capture", frame)

        # Exit manually if needed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        # Stop capturing after 3 seconds
        if time.time() - start_time >= 3:
            break

    # Take average of collected frames to handle small lighting changes
    if background_frames:
        background = np.mean(background_frames, axis=0).astype(np.uint8)
        cv2.imwrite("background.jpg", background)  # Save background
        print("✅ Background captured and saved as background.jpg")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
