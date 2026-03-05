import cv2
import os
import math
import numpy as np
import mediapipe as mp

# ================== LOAD WORLDS ==================
WORLD_DIR = "worlds"
world_files = sorted(os.listdir(WORLD_DIR))
worlds = [cv2.imread(os.path.join(WORLD_DIR, f)) for f in world_files]

# ================== MEDIAPIPE HANDS ==================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
draw = mp.solutions.drawing_utils

# ================== VARIABLES ==================
current_world = 0
portal_radius = 130
rotation_angle = 0

# ================== HELPERS ==================
def distance(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def draw_portal(frame, world, center, radius, angle):
    portal = cv2.resize(world, (radius*2, radius*2))
    mask = np.zeros((radius*2, radius*2), dtype=np.uint8)
    cv2.circle(mask, (radius, radius), radius, 255, -1)

    M = cv2.getRotationMatrix2D((radius, radius), angle, 1)
    portal = cv2.warpAffine(portal, M, (radius*2, radius*2))

    y1, y2 = center[1]-radius, center[1]+radius
    x1, x2 = center[0]-radius, center[0]+radius

    if y1 < 0 or x1 < 0 or y2 > frame.shape[0] or x2 > frame.shape[1]:
        return

    roi = frame[y1:y2, x1:x2]
    fg = cv2.bitwise_and(portal, portal, mask=mask)
    bg = cv2.bitwise_and(roi, roi, mask=cv2.bitwise_not(mask))
    frame[y1:y2, x1:x2] = cv2.add(fg, bg)

# ================== WEBCAM ==================
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    center = (w//2, h//2)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    hand_centers = []

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            xs = [lm.x for lm in hand.landmark]
            ys = [lm.y for lm in hand.landmark]
            cx, cy = int(np.mean(xs)*w), int(np.mean(ys)*h)
            hand_centers.append((cx, cy))
            draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

    # ================== ONE HAND ==================
    if len(hand_centers) == 1:
        x = hand_centers[0][0]
        if x < w * 0.25:
            current_world = (current_world - 1) % len(worlds)
        elif x > w * 0.75:
            current_world = (current_world + 1) % len(worlds)

    # ================== TWO HANDS ==================
    split = False
    if len(hand_centers) == 2:
        d = distance(hand_centers[0], hand_centers[1])
        portal_radius = int(np.clip(d // 2, 90, 220))

        if abs(hand_centers[0][0] - hand_centers[1][0]) > 260:
            split = True

        if hand_centers[0][1] < hand_centers[1][1]:
            rotation_angle += 3
        else:
            rotation_angle -= 3

    # ================== DRAW PORTAL ==================
    if split:
        draw_portal(frame, worlds[current_world],
                    (center[0]-170, center[1]),
                    portal_radius, rotation_angle)

        draw_portal(frame, worlds[(current_world+1) % len(worlds)],
                    (center[0]+170, center[1]),
                    portal_radius, -rotation_angle)
    else:
        draw_portal(frame, worlds[current_world],
                    center, portal_radius, rotation_angle)

    cv2.putText(frame,
                f"WORLD: {world_files[current_world].upper()}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 255),
                2)

    cv2.imshow("Gesture Multiverse Portal", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
