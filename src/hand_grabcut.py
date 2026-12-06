"""Segmentasi tangan: sampel warna meja di sekitar koin + GrabCut (OpenCV)."""
import cv2
import numpy as np
from .checks import find_reference_coin

WORK = 512


def _bg_model(lab, coin):
    h, w = lab.shape[:2]
    (cx, cy, r), _ = coin
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.hypot(xx - cx, yy - cy)
    ring = (d > 1.25 * r) & (d < 2.2 * r)
    pts = lab[ring].reshape(-1, 3).astype(np.float32)
    if len(pts) < 200:
        return None
    # k-means 2 klaster: klaster terbesar = meja (jari yang ikut ke cincin jadi klaster kecil)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, lbl, cen = cv2.kmeans(pts, 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    lbl = lbl.ravel()
    big = np.argmax(np.bincount(lbl))
    bg = pts[lbl == big]
    mu = bg.mean(0)
    cov = np.cov(bg.T) + np.eye(3) * 4.0
    return mu, np.linalg.inv(cov)


def hand_mask(bgr: np.ndarray, coin=None):
    """Kembalikan mask tangan (uint8 0/255, ukuran sama dengan bgr) atau None jika gagal."""
    H, W = bgr.shape[:2]
    s = WORK / max(H, W)
    small = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else bgr.copy()
    sg = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    if coin is None:
        coin = find_reference_coin(sg)
    elif s < 1:
        (cx, cy, r), sc = coin
        coin = ((cx * s, cy * s, r * s), sc)
    if coin is None:
        return None
    blur = cv2.GaussianBlur(small, (0, 0), 2.0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    model = _bg_model(lab, coin)
    if model is None:
        return None
    mu, icov = model
    diff = lab - mu
    d2 = np.einsum('hwi,ij,hwj->hw', diff, icov, diff)
    dist = np.sqrt(np.maximum(d2, 0))
    h, w = dist.shape
    mask = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    mask[dist < 2.0] = cv2.GC_BGD
    mask[dist > 4.5] = cv2.GC_PR_FGD
    # koin bukan tangan
    (cx, cy, r), _ = coin
    cv2.circle(mask, (int(cx), int(cy)), int(r * 1.1), cv2.GC_BGD, -1)
    if (mask == cv2.GC_PR_FGD).sum() < 0.01 * h * w:
        return np.zeros((H, W), np.uint8)
    bgd = np.zeros((1, 65), np.float64); fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small, mask, None, bgd, fgd, 4, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None
    fg = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    # irisan dengan warna kulit longgar: membuang lap/baju gelap, laptop, bayangan
    ycc = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
    skin = cv2.inRange(ycc, (0, 133, 70), (255, 188, 140))
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    fg = cv2.bitwise_and(fg, skin)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    n, lab_cc, stats, _ = cv2.connectedComponentsWithStats(fg)
    out = np.zeros_like(fg)
    for i in range(1, n):
        x, y, bw, bh, a = stats[i]
        touches = x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1
        if a >= 0.01 * h * w and touches:
            out[lab_cc == i] = 255
    if s < 1:
        out = cv2.resize(out, (W, H), interpolation=cv2.INTER_NEAREST)
    return out
