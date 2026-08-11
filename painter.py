import cv2
import numpy as np
import HandTracking as htm

cap = cv2.VideoCapture(0)
detector = htm.HandDetector()

canvas = np.zeros((480, 640, 3), dtype=np.uint8)

drawColor = (0, 0, 255)  # Red default
xp, yp = 0, 0

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)
    img = cv2.resize(img, (640, 480))

    img = detector.findHands(img)
    lmList = detector.findPosition(img)

    # ===== TOP BAR =====
    cv2.rectangle(img, (0, 0), (640, 60), (50, 50, 50), -1)

    cv2.putText(img, "RED", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
    cv2.putText(img, "GREEN", (120, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
    cv2.putText(img, "BLUE", (250, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,0,0), 2)
    cv2.putText(img, "ERASER", (360, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
    cv2.putText(img, "CLEAR", (500, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    if len(lmList) != 0:
        x1, y1 = lmList[8][1], lmList[8][2]

        # ===== BUTTON AREA =====
        if y1 < 60:
            if 0 < x1 < 100:
                drawColor = (0, 0, 255)  # RED
            elif 100 < x1 < 220:
                drawColor = (0, 255, 0)  # GREEN
            elif 220 < x1 < 340:
                drawColor = (255, 0, 0)  # BLUE
            elif 340 < x1 < 460:
                drawColor = (0, 0, 0)    # ERASER
            elif 460 < x1 < 640:
                canvas = np.zeros((480, 640, 3), dtype=np.uint8)

        # ===== DRAW MODE =====
        if y1 > 60:
            if xp == 0 and yp == 0:
                xp, yp = x1, y1

            if drawColor == (0, 0, 0):
                cv2.line(canvas, (xp, yp), (x1, y1), (0, 0, 0), 20)
            else:
                cv2.line(canvas, (xp, yp), (x1, y1), drawColor, 5)

            xp, yp = x1, y1

    # merge canvas
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, inv = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)
    inv = cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)

    img = cv2.bitwise_and(img, inv)
    img = cv2.bitwise_or(img, canvas)

    cv2.imshow("Virtual Painter", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break