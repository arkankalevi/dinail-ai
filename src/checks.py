"""Pemeriksaan kualitas foto berbasis OpenCV."""
import cv2
import numpy as np


def blur_score(gray: np.ndarray, cell: int = 48) -> float:
    """Ketajaman lokal: persentil ke-90 varians Laplacian per sel.
    Lebih tahan terhadap latar polos daripada varians Laplacian global."""
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    h, w = gray.shape
    vals = []
    for y in range(0, h - cell + 1, cell):
        for x in range(0, w - cell + 1, cell):
            vals.append(lap[y:y + cell, x:x + cell].var())
    return float(np.percentile(vals, 90)) if vals else 0.0


def blur_score_tenengrad(gray: np.ndarray) -> float:
    """Konfigurasi pembanding: Tenengrad (rata-rata kuadrat gradien Sobel)."""
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    g = gx ** 2 + gy ** 2
    return float(np.percentile(g, 95))


def _axis_sharp(g0, g1, axis, pct=97, minv=6.0):
    k = (1, 0) if axis == 0 else (0, 1)
    d0 = np.abs(cv2.Sobel(g0, cv2.CV_32F, k[0], k[1], ksize=3))
    d1 = np.abs(cv2.Sobel(g1, cv2.CV_32F, k[0], k[1], ksize=3))
    m = d0 >= max(float(np.percentile(d0, pct)), minv)
    if m.sum() < 200:
        return None
    return float(1.0 - d1[m].sum() / d0[m].sum())


def sharpness_reblur(gray: np.ndarray, sigma: float = 2.0) -> float:
    """Ketajaman tanpa-referensi: seberapa banyak tepi kuat 'hilang' bila gambar di-blur lagi.
    Foto tajam kehilangan banyak energi tepi (skor tinggi), foto buram hampir tidak berubah (skor rendah).
    Dihitung per sumbu (horizontal/vertikal) dan diambil yang terkecil agar blur gerak ikut terdeteksi."""
    g0 = gray.astype(np.float32)
    g1 = cv2.GaussianBlur(g0, (0, 0), sigma)
    v = [x for x in (_axis_sharp(g0, g1, 0), _axis_sharp(g0, g1, 1)) if x is not None]
    return min(v) if v else 0.0


def tilt_angle(gray: np.ndarray):
    """Sudut dominan struktur gambar terhadap sumbu horizontal/vertikal (derajat, -45..45).
    Orientasi gradien dilipat modulo 90 derajat (pakai 4*theta)."""
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    thr = np.percentile(mag, 85)
    m = mag > thr
    th = np.arctan2(gy[m], gx[m])
    wgt = mag[m]
    z = (wgt * np.exp(1j * 4 * th)).sum()
    strength = float(abs(z) / wgt.sum())
    ang = float(np.degrees(np.angle(z) / 4.0))
    return ang, strength


def find_reference_coin(gray: np.ndarray, exclude_pts=None, min_frac: float = 0.025, max_frac: float = 0.10, exclude_mask=None):
    """Pengecekan koin sederhana (khusus validasi 'tanpa patokan').
    Bukan pengukur skala; deteksi koin lengkap adalah modul terpisah."""
    h, w = gray.shape
    m = max(h, w)
    g = cv2.medianBlur(gray, 5)
    circles = cv2.HoughCircles(
        g, cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=m / 10,
        param1=200, param2=0.8, minRadius=int(min_frac * m), maxRadius=int(max_frac * m))
    if circles is None:
        return None
    edges = cv2.Canny(g, 60, 150)
    best, best_s = None, 0.0
    for cx, cy, r in circles[0]:
        if exclude_mask is not None:
            # lingkaran yang sebagian besar menimpa kuku bukan koin
            disk = np.zeros_like(exclude_mask)
            cv2.circle(disk, (int(cx), int(cy)), max(int(r * 0.9), 1), 255, -1)
            if (exclude_mask[disk > 0] > 0).mean() > 0.2:
                continue
        if exclude_pts is not None and len(exclude_pts):
            # lingkaran tepat di ujung jari (kuku) bukan koin
            if np.min(np.hypot(exclude_pts[:, 0] - cx, exclude_pts[:, 1] - cy)) < 1.3 * r:
                continue
        n = 120
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        hit = 0
        for dr in (-2, -1, 0, 1, 2):
            xs = np.clip((cx + (r + dr) * np.cos(t)).astype(int), 0, w - 1)
            ys = np.clip((cy + (r + dr) * np.sin(t)).astype(int), 0, h - 1)
            hit = max(hit, 0)
        xs = np.clip((cx + r * np.cos(t)).astype(int), 0, w - 1)
        ys = np.clip((cy + r * np.sin(t)).astype(int), 0, h - 1)
        # dukungan tepi: ada piksel tepi dalam radius 3 px dari tiap titik keliling
        ed = cv2.dilate(edges, np.ones((5, 5), np.uint8))
        s = float((ed[ys, xs] > 0).mean())
        inside = cx - r >= 0 and cy - r >= 0 and cx + r <= w and cy + r <= h
        if s > best_s and inside:
            best, best_s = (float(cx), float(cy), float(r)), s
    return (best, best_s) if best else None


def find_circles(gray: np.ndarray, min_frac: float = 0.02, max_frac: float = 0.16, param1: float = 150, param2: float = 0.8):
    """Semua lingkaran kandidat (cx, cy, r, dukungan tepi), tanpa pemilihan koin."""
    h, w = gray.shape
    m = max(h, w)
    g = cv2.medianBlur(gray, 5)
    circles = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=m / 12, param1=param1, param2=param2,
                               minRadius=int(min_frac * m), maxRadius=int(max_frac * m))
    if circles is None:
        return []
    ed = cv2.dilate(cv2.Canny(g, 60, 150), np.ones((5, 5), np.uint8))
    out = []
    t = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    for cx, cy, r in circles[0]:
        xs = np.clip((cx + r * np.cos(t)).astype(int), 0, w - 1)
        ys = np.clip((cy + r * np.sin(t)).astype(int), 0, h - 1)
        out.append((float(cx), float(cy), float(r), float((ed[ys, xs] > 0).mean())))
    return out


COIN_LAP = 2.7   # rata-rata |Laplacian| di dalam koin (koin 2,8 sampai 9,3; kuku median 2,2)
COIN_SAT = 55    # rata-rata saturasi HSV (koin median 25; kuku median 76)


def _coin_like(gray, hsv_s, lap, cx, cy, r):
    d = np.zeros(gray.shape, np.uint8)
    cv2.circle(d, (int(cx), int(cy)), max(int(r * 0.7), 1), 255, -1)
    mk = d > 0
    return float(lap[mk].mean()) >= COIN_LAP and float(hsv_s[mk].mean()) <= COIN_SAT


def pick_coin(bgr: np.ndarray, gray: np.ndarray, circles, tips=None, min_support: float = 0.45):
    """Pilih koin patokan dari lingkaran kandidat berdasarkan tampilannya: utuh di dalam frame, relief tinggi dan
    keabu-abuan (bukan kulit/kuku), tidak tepat di ujung jari. Bila tidak ada, coba Hough yang lebih longgar.
    Kembalikan (cx, cy, r, support) atau None."""
    h, w = gray.shape
    lap = np.abs(cv2.Laplacian(cv2.GaussianBlur(gray, (0, 0), 1.0), cv2.CV_32F))
    hsv_s = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 1]

    def best(cs):
        out = []
        for cx, cy, r, sup in cs:
            if not (cx - r >= 0 and cy - r >= 0 and cx + r <= w and cy + r <= h):
                continue
            if tips is not None and len(tips) and np.min(np.hypot(tips[:, 0] - cx, tips[:, 1] - cy)) < 1.0 * r:
                continue
            if not _coin_like(gray, hsv_s, lap, cx, cy, r):
                continue
            out.append((cx, cy, r, sup))
        return max(out, key=lambda c: c[3]) if out else None

    b = best(circles)
    if b is None or b[3] < min_support:
        b2 = best(find_circles(gray, param1=100, param2=0.6))
        if b2 is not None and (b is None or b2[3] > b[3]):
            b = b2
    return b


def _best_free_circle(gray, circles, nail_mask, tips):
    h, w = gray.shape
    out = []
    for cx, cy, r, sup in circles:
        if not (cx - r >= 0 and cy - r >= 0 and cx + r <= w and cy + r <= h):
            continue
        if nail_mask is not None:
            disk = np.zeros_like(nail_mask)
            cv2.circle(disk, (int(cx), int(cy)), max(int(r * 0.9), 1), 255, -1)
            if (nail_mask[disk > 0] > 0).mean() > 0.2:
                continue
        if tips is not None and len(tips) and np.min(np.hypot(tips[:, 0] - cx, tips[:, 1] - cy)) < 1.3 * r:
            continue
        out.append((cx, cy, r, sup))
    return max(out, key=lambda c: c[3]) if out else None


def pick_coin_by_mask(gray: np.ndarray, circles, nail_mask=None, tips=None, min_support: float = 0.45):
    """Pilihan utama: lingkaran terbaik yang utuh di frame, tidak menimpa kuku, dan tidak tepat di ujung jari.
    Bila belum ada yang cukup kuat, coba Hough yang lebih longgar."""
    b = _best_free_circle(gray, circles, nail_mask, tips)
    if b is None or b[3] < min_support:
        b2 = _best_free_circle(gray, find_circles(gray, param1=100, param2=0.6), nail_mask, tips)
        if b2 is not None and (b is None or b2[3] > b[3]):
            b = b2
    return b


MAIN_COIN_LAP = 2.0   # koin asli: rata-rata |Laplacian| >= 2,0 pada hampir semua foto; lingkaran palsu (kulit, kain) biasanya lebih rendah
MAIN_COIN_SAT = 70    # koin keabu-abuan (saturasi maks 67 pada foto tim); kulit/kuku jauh lebih jenuh


def coin_appearance_ok(bgr, gray, coin):
    """Lingkaran terpilih harus berpenampilan koin (relief cukup dan tidak sejenuh kulit)."""
    if coin is None:
        return None
    lap = np.abs(cv2.Laplacian(cv2.GaussianBlur(gray, (0, 0), 1.0), cv2.CV_32F))
    sat = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 1]
    d = np.zeros(gray.shape, np.uint8)
    cv2.circle(d, (int(coin[0]), int(coin[1])), max(int(coin[2] * 0.7), 1), 255, -1)
    mk = d > 0
    return coin if (float(lap[mk].mean()) >= MAIN_COIN_LAP and float(sat[mk].mean()) <= MAIN_COIN_SAT) else None


def pick_coin_ranked(bgr, gray, circles, nail_mask=None, tips=None, min_support: float = 0.45):
    """Pilih koin patokan. Kandidat harus utuh di frame, tidak tepat di ujung jari, dan berpenampilan koin
    (longgar: relief >= 2,0 dan saturasi <= 70). Kandidat yang menimpa komponen kuku hanya boleh bila berpenampilan koin KETAT
    (relief >= 2,7, saturasi <= 55). Urutan: penampilan ketat dulu, lalu dukungan tepi tertinggi.
    Bila belum ada yang cukup kuat, coba Hough yang lebih longgar. Kembalikan (cx, cy, r, support) atau None."""
    h, w = gray.shape
    lap = np.abs(cv2.Laplacian(cv2.GaussianBlur(gray, (0, 0), 1.0), cv2.CV_32F))
    sat = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 1]

    def best(cs):
        out = []
        for cx, cy, r, sup in cs:
            if not (cx - r >= 0 and cy - r >= 0 and cx + r <= w and cy + r <= h):
                continue
            if tips is not None and len(tips) and np.min(np.hypot(tips[:, 0] - cx, tips[:, 1] - cy)) < 1.3 * r:
                continue
            d = np.zeros(gray.shape, np.uint8)
            cv2.circle(d, (int(cx), int(cy)), max(int(r * 0.7), 1), 255, -1)
            mk = d > 0
            lv, sv = float(lap[mk].mean()), float(sat[mk].mean())
            strict = lv >= COIN_LAP and sv <= COIN_SAT
            loose = lv >= MAIN_COIN_LAP and sv <= MAIN_COIN_SAT
            if not loose:
                continue
            if nail_mask is not None:
                disk = np.zeros_like(nail_mask)
                cv2.circle(disk, (int(cx), int(cy)), max(int(r * 0.9), 1), 255, -1)
                if (nail_mask[disk > 0] > 0).mean() > 0.2 and not strict:
                    continue
            out.append((int(strict), sup, (cx, cy, r, sup)))
        return max(out, key=lambda t: (t[0], t[1]))[2] if out else None

    b = best(circles)
    if b is None or b[3] < min_support:
        b2 = best(find_circles(gray, param1=100, param2=0.6))
        if b2 is not None and (b is None or b2[3] > b[3]):
            b = b2
    return b
