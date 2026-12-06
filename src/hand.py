"""Segmentasi kulit (OpenCV) dan landmark tangan (MediaPipe Hands)."""
import cv2
import numpy as np
import mediapipe as mp

_hands = None


def _get_hands():
    global _hands
    if _hands is None:
        _hands = mp.solutions.hands.Hands(
            static_image_mode=True, max_num_hands=1,
            model_complexity=1, min_detection_confidence=0.1)
    return _hands


def skin_mask(bgr: np.ndarray) -> np.ndarray:
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(ycc, (0, 135, 85), (255, 180, 135))
    m2 = cv2.inRange(hsv, (0, 20, 50), (25, 190, 255))
    m = cv2.bitwise_and(m1, m2)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    # simpan komponen yang menyentuh tepi frame dan cukup besar (tangan masuk dari tepi)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    h, w = m.shape
    out = np.zeros_like(m)
    min_area = 0.01 * h * w
    for i in range(1, n):
        x, y, bw, bh, a = stats[i]
        touches = x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1
        if a >= min_area and touches:
            out[lab == i] = 255
    return out


def mediapipe_landmarks(bgr: np.ndarray):
    """Coba deteksi landmark: asli dan dengan padding (tangan sering terpotong di foto ukuran)."""
    h, w = bgr.shape[:2]
    hands = _get_hands()
    for pad in (0.0, 0.25):
        p = int(max(h, w) * pad)
        im = cv2.copyMakeBorder(bgr, p, p, p, p, cv2.BORDER_REFLECT) if p else bgr
        r = hands.process(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        if r.multi_hand_landmarks:
            lm = r.multi_hand_landmarks[0].landmark
            pts = np.array([[l.x * im.shape[1] - p, l.y * im.shape[0] - p] for l in lm])
            return pts  # koordinat piksel pada bgr
    return None
