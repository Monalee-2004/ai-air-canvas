import cv2
import numpy as np
import mediapipe as mp
import time
import math

# ---------------- Camera Setup ----------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(3, 1280)
cap.set(4, 720)

if not cap.isOpened():
    print("❌ Camera not opened")
    exit()
else:
    print("✅ Camera opened successfully")

# ---------------- Mediapipe Setup ----------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ---------------- Canvas ----------------
canvas = np.zeros((720, 1280, 3), np.uint8)

# ---------------- Variables ----------------
draw_color = (255, 0, 0)
xp, yp = 0, 0

min_brush = 3
max_brush = 60
thickness = 10
eraser_thickness = 40

# ---------------- Finger Counter ----------------
def fingers_up(hand):
    tips = [8, 12, 16, 20]
    fingers = []

    # Thumb
    if hand.landmark[4].x < hand.landmark[2].x:
        fingers.append(1)
    else:
        fingers.append(0)

    # Other fingers
    for tip in tips:
        if hand.landmark[tip].y < hand.landmark[tip - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers.count(1)

# ---------------- Main Loop ----------------
while True:
    success, frame = cap.read()
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:
            lm = handLms.landmark
            h, w, _ = frame.shape

            # Index & Thumb
            x1, y1 = int(lm[8].x * w), int(lm[8].y * h)
            x2, y2 = int(lm[4].x * w), int(lm[4].y * h)

            # ---------------- Brush Size Control ----------------
            distance = math.hypot(x2 - x1, y2 - y1)

            thickness = int(np.interp(distance, [30, 150], [min_brush, max_brush]))
            thickness = max(min_brush, min(thickness, max_brush))
            eraser_thickness = thickness + 20

            finger_count = fingers_up(handLms)

            # ---------------- Color Selection ----------------
            if finger_count == 2:
                draw_color = (0, 255, 0)
                xp, yp = 0, 0
            elif finger_count == 3:
                draw_color = (0, 0, 255)
                xp, yp = 0, 0
            elif finger_count == 4:
                draw_color = (0, 255, 255)
                xp, yp = 0, 0

            # ---------------- Drawing ----------------
            elif finger_count == 1:
                if xp == 0 and yp == 0:
                    xp, yp = x1, y1
                cv2.line(canvas, (xp, yp), (x1, y1), draw_color, thickness)
                xp, yp = x1, y1

            # ---------------- Eraser ----------------
            elif finger_count == 0:
                cv2.circle(canvas, (x1, y1), eraser_thickness, (0, 0, 0), -1)
                xp, yp = 0, 0

            # ---------------- Brush Preview ----------------
            cv2.circle(frame, (x1, y1), thickness, (255, 255, 255), 2)
            cv2.putText(frame, f"Brush: {thickness}",
                        (x1 + 15, y1 - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 255), 2)

            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

    # ---------------- Merge Canvas ----------------
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, inv = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)
    inv = cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)
    frame = cv2.bitwise_and(frame, inv)
    frame = cv2.bitwise_or(frame, canvas)

    # ---------------- Brush Size Bar ----------------
    cv2.rectangle(frame, (1150, 100), (1180, 400), (255, 255, 255), 2)
    bar_y = int(np.interp(thickness, [min_brush, max_brush], [400, 100]))
    cv2.rectangle(frame, (1150, bar_y), (1180, 400), (0, 255, 255), -1)

    # ---------------- UI Text ----------------
    cv2.putText(frame, "1 Finger: Draw", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    cv2.putText(frame, "2: Green | 3: Red | 4: Yellow", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    cv2.putText(frame, "Thumb Distance = Brush Size", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
    cv2.putText(frame, "Fist: Erase | S: Save | C: Clear | Q: Quit",
                (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    cv2.imshow("AI Air Canvas", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        canvas = np.zeros((720, 1280, 3), np.uint8)
    elif key == ord('s'):
        cv2.imwrite(f"air_canvas_{int(time.time())}.png", canvas)
        print("🎨 Drawing saved")

cap.release()
cv2.destroyAllWindows()

