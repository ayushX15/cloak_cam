import cv2
import numpy as np
import time

# Initialize webcam
cap = cv2.VideoCapture(0)
time.sleep(2)

print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Flip for natural view
    frame = cv2.flip(frame, 1)

    # Convert BGR to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Define cloak color range (example: red cloak)
    lower_red1 = np.array([0, 120, 70])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 120, 70])
    upper_red2 = np.array([180, 255, 255])

    # Two masks for red hue ranges
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask = mask1 + mask2

    # -----------------------------
    # Step 4: Morphological Refinement (Smoothed)
    # -----------------------------
    kernel = np.ones((5, 5), np.uint8)   # bigger kernel = smoother

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)   # remove noise
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)  # close small holes
    mask = cv2.dilate(mask, kernel, iterations=1)                         # expand edges slightly

    # Apply Gaussian Blur to smooth jagged edges
    mask = cv2.GaussianBlur(mask, (7, 7), 0)

    # Show original and refined mask
    cv2.imshow("Original Frame", frame)
    cv2.imshow("Smooth Cloak Mask", mask)

    # Quit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
