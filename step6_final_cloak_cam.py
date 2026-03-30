import cv2
import numpy as np
import time

def main():
    # Open webcam
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # CAP_DSHOW avoids warning in Windows
    
    if not cap.isOpened():
        print("❌ Error: Cannot access webcam.")
        return
    
    # Warm up camera
    time.sleep(2)
    
    # Capture background (freeze frame)
    ret, background = cap.read()
    if not ret:
        print("❌ Error: Cannot capture background.")
        return
    background = np.flip(background, axis=1)  # Flip horizontally

    print("✅ Background captured. Start cloaking...")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Frame not received. Exiting...")
            break

        frame = np.flip(frame, axis=1)  # Mirror for natural view

        # Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Red color range (cloak detection)
        lower_red1 = np.array([0, 120, 70])
        upper_red1 = np.array([10, 255, 255])
        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)

        lower_red2 = np.array([170, 120, 70])
        upper_red2 = np.array([180, 255, 255])
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

        mask = mask1 + mask2

        # Morphological transformations for smoothness
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, np.ones((3, 3), np.uint8))

        # Create inverse mask
        mask_inv = cv2.bitwise_not(mask)

        # Extract background where cloak is detected
        cloak_area = cv2.bitwise_and(background, background, mask=mask)

        # Extract current frame where cloak is not detected
        normal_area = cv2.bitwise_and(frame, frame, mask=mask_inv)

        # Combine both
        final_output = cv2.addWeighted(cloak_area, 1, normal_area, 1, 0)

        # Show result
        cv2.imshow("🧥 CLOAK CAM", final_output)

        # Exit with ESC key
        if cv2.waitKey(1) == 27:  # 27 = ESC
            print("👋 Exiting Cloak Cam...")
            break

    # Release resources
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
