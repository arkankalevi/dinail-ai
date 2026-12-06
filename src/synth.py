"""Generator foto sintetis (hanya OpenCV/NumPy) dari foto layak."""
import cv2
import numpy as np
from .preprocessing import preprocess
from .checks import find_reference_coin
from .hand_grabcut import hand_mask
from .nails import detect_nails


def blur_gauss(bgr, rng):
    return cv2.GaussianBlur(bgr, (0, 0), float(rng.uniform(1.5, 6.0)))


def blur_motion(bgr, rng):
    k = int(rng.integers(9, 31)) | 1
    ker = np.zeros((k, k), np.float32); ker[k // 2, :] = 1.0 / k
    M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), float(rng.uniform(0, 180)), 1)
    ker = cv2.warpAffine(ker, M, (k, k)); ker /= max(ker.sum(), 1e-6)
    return cv2.filter2D(bgr, -1, ker)


def blur_lowres(bgr, rng):
    f = int(rng.integers(3, 5)); h, w = bgr.shape[:2]
    return cv2.resize(cv2.resize(bgr, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA), (w, h))


def tilt(bgr, rng):
    a = float(rng.uniform(20, 45)) * rng.choice([-1, 1])
    h, w = bgr.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
    return cv2.warpAffine(bgr, M, (w, h), borderMode=cv2.BORDER_REFLECT)


def remove_coin(bgr, coin):
    (cx, cy, r), _ = coin
    m = np.zeros(bgr.shape[:2], np.uint8)
    cv2.circle(m, (int(cx), int(cy)), int(r * 1.4), 255, -1)
    out = cv2.inpaint(bgr, m, 12, cv2.INPAINT_TELEA)
    # haluskan bagian hasil inpaint lalu tambahkan butiran seperti foto asli (tanpa tepi lingkaran tajam)
    soft = cv2.GaussianBlur(out, (0, 0), 3)
    rng = np.random.default_rng(int(cx * 7 + cy))
    noise = rng.normal(0, 4, out.shape).astype(np.float32)
    filled = np.clip(soft.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    feather = cv2.GaussianBlur(m, (0, 0), 6).astype(np.float32)[..., None] / 255.0
    return (out * (1 - feather) + filled * feather).astype(np.uint8)


def remove_hand(bgr, mask):
    m = cv2.dilate(mask, np.ones((21, 21), np.uint8))
    return cv2.inpaint(bgr, m, 9, cv2.INPAINT_TELEA)


def cut_nail(bgr, mask, coin):
    """Potong frame tepat di ujung jari sehingga kuku terpotong tepi foto."""
    h, w = mask.shape
    b = mask > 0
    fr = {"bottom": b[h - 1].mean(), "top": b[0].mean(), "left": b[:, 0].mean(), "right": b[:, w - 1].mean()}
    entry = max(fr, key=fr.get)
    k = {"bottom": 0, "right": 1, "top": 2, "left": 3}[entry]   # putar agar tangan masuk dari bawah
    im = np.rot90(bgr, k).copy(); mk = np.rot90(mask, k).copy()
    ys = np.where(mk.any(axis=1))[0]
    L = max(h, w)
    ycut = int(ys.min() + 0.045 * L)
    if ycut >= im.shape[0] - 10:
        return None
    out = im[ycut:]
    # koin harus tetap utuh di dalam frame
    cc = coin[0]
    cx, cy, r = cc
    pos = np.array([[cx, cy]], np.float32)
    # transformasi posisi koin mengikuti rotasi
    H, W = bgr.shape[:2]
    for _ in range(k):
        pos = np.array([[pos[0, 1], (W if _ % 2 == 0 else H) - 1 - pos[0, 0]]], np.float32)
        H, W = W, H
    if pos[0, 1] - r < ycut:
        return None
    return np.rot90(out, -k).copy()


def make_synthetic(raw_bgr, rng):
    """Kembalikan dict {kategori: gambar} dari satu foto layak."""
    bgr, gray = preprocess(raw_bgr)
    r = rng.random()
    out = {"blur": blur_gauss(bgr, rng) if r < 0.4 else blur_motion(bgr, rng) if r < 0.75 else blur_lowres(bgr, rng),
           "tilt": tilt(bgr, rng)}
    coin = find_reference_coin(gray)
    if coin is not None:
        nc = remove_coin(bgr, coin)
        # sesi dengan 2 koin: hapus koin kedua (radius mirip, dukungan tepi tinggi)
        c2 = find_reference_coin(cv2.cvtColor(nc, cv2.COLOR_BGR2GRAY))
        if c2 is not None and c2[1] >= 0.75 and abs(c2[0][2] - coin[0][2]) / coin[0][2] < 0.2:
            nc = remove_coin(nc, c2)
        out["no_coin"] = nc
        # kuku terpotong: frame dipotong tepat di tengah kuku teratas (kuku pasti terpotong tepi foto)
        nd = detect_nails(bgr, gray)
        if nd["nails"]:
            ty = int(min(n["center"][1] for n in nd["nails"]))
            (cx, cy, r), _ = coin
            if cy - r > ty + 5 and ty > 10 and bgr.shape[0] - ty > 40:
                out["nail_cut"] = bgr[ty:].copy()
        m = hand_mask(bgr, coin)
        if m is not None and 0.02 <= (m > 0).mean() <= 0.55:
            out["not_hand"] = remove_hand(bgr, m)
    return out
