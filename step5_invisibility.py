import cv2
import numpy as np

# Load saved background (empty room from step2)
background = cv2.imread("background.jpg")
if background is None:
    print("❌ background.jpg not found. Run step2_background.py first!")
    exit()

cap = cv2.VideoCapture(0)

# 🎥 Set camera resolution to 1920x1280
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1280)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    background = cv2.resize(background, (frame.shape[1], frame.shape[0]))

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # 🎨 Red cloak range
    lower_red1 = np.array([0, 120, 70])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 120, 70])
    upper_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask = mask1 + mask2

    # Refine mask
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, np.ones((3,3), np.uint8))
    mask = cv2.GaussianBlur(mask, (7,7), 0)

    mask_inv = cv2.bitwise_not(mask)

    # 🪄 Show background ONLY inside red area
    cloak_area = cv2.bitwise_and(background, background, mask=mask)

    # Show normal webcam feed outside red area
    non_cloak_area = cv2.bitwise_and(frame, frame, mask=mask_inv)

    # Merge them
    final_output = cv2.addWeighted(cloak_area, 1, non_cloak_area, 1, 0)

    cv2.imshow("Magic Window Cloak", final_output)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
