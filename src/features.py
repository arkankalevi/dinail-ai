"""Ekstraksi fitur satu foto dan aturan keputusan (per jenis foto)."""
import re
import time
import cv2
import numpy as np
from .preprocessing import preprocess
from .checks import blur_score, blur_score_tenengrad, tilt_angle, find_circles, pick_coin_ranked, sharpness_reblur
from .hand import mediapipe_landmarks
from .nails import detect_nails
from .handcls import hand_probability

TIPS = (4, 8, 12, 16, 20)
PHOTO_TYPES = ("thumb", "four_fingers")


def photo_type_from_name(name: str):
    """Foto tim: nomor ganjil = jempol, genap = empat jari (FOTO_001 = jempol, FOTO_002 = empat jari)."""
    m = re.search(r"FOTO_(\d+)", name)
    return None if not m else ("thumb" if int(m.group(1)) % 2 else "four_fingers")


_DEFAULTS = dict(nail_gap=99.0, n_tips_ok=0, tilt=0.0, tilt_strength=0.0, n_nails=0, n_all=0, n_cut=0, n_complete=0, nail_conf=0.0, sharp_nail=-1.0,
                 mp_found=False, coin_found=False, coin_support=0.0, coin_cx=-1.0, coin_cy=-1.0, coin_r=-1.0)


def nail_gap(nails) -> float:
    """Jarak terdekat antar-kandidat kuku, dalam satuan radius kuku. Jari bersebelahan: kecil (kira-kira < 4);
    bercak kulit atau kain yang jauh dari jari: besar."""
    if len(nails) < 2:
        return 99.0
    best = 99.0
    for i in range(len(nails)):
        for j in range(i + 1, len(nails)):
            (x1, y1), (x2, y2) = nails[i]["center"], nails[j]["center"]
            r = np.sqrt(max(nails[i]["area"], nails[j]["area"]) / np.pi)
            best = min(best, float(np.hypot(x1 - x2, y1 - y2) / max(r, 1.0)))
    return best


def tip_nail_count(prob, pts, shape, ev_thr: float = 0.5):
    """Jumlah ujung jari telunjuk-kelingking (landmark MediaPipe) yang berada di dalam frame dan punya bukti kuku
    (peluang kuku maksimum di sekitar ujung jari >= ev_thr). Membantu bila kuku berdekatan sehingga komponennya menyatu."""
    if pts is None:
        return 0
    H, W = shape
    yy, xx = np.ogrid[:H, :W]
    n = 0
    for t, d in zip((8, 12, 16, 20), (7, 11, 15, 19)):
        x, y = pts[t]
        if not (0.03 * W <= x <= 0.97 * W and 0.03 * H <= y <= 0.97 * H):
            continue
        c = (pts[t] + pts[d]) / 2.0
        r = max(8.0, 0.6 * float(np.hypot(*(pts[t] - pts[d]))))
        disk = ((xx - c[0]) ** 2 + (yy - c[1]) ** 2) <= r * r
        n += int(float(prob[disk].max()) >= ev_thr)
    return n


def extract_features(bgr_in: np.ndarray, T: dict = None, early_exit: bool = False) -> dict:
    """Fitur satu foto. Dengan early_exit=True pemeriksaan berhenti di tahap pertama yang gagal:
    1) ketajaman, 2) foto tangan (pengklasifikasi), lalu sisanya (miring, kuku, koin) tidak dijalankan."""
    T = T or DEFAULT_T
    t0 = time.time()
    bgr, gray = preprocess(bgr_in)
    f = dict(_DEFAULTS, work_h=int(gray.shape[0]), work_w=int(gray.shape[1]), stopped="")
    f["sharp_axis"] = sharpness_reblur(gray)
    if early_exit and f[T.get("blur_key", "sharp_axis")] < T["blur"]:
        f["stopped"] = "blur"; f["hand_prob"] = -1.0; f["time_s"] = time.time() - t0
        return f
    f["hand_prob"] = hand_probability(bgr)
    if early_exit and f["hand_prob"] < T.get("hand_thr", 0.7):
        f["stopped"] = "hand"; f["time_s"] = time.time() - t0
        return f
    f["blur"] = blur_score(gray)
    f["tenengrad"] = blur_score_tenengrad(gray)
    f["lapvar_global"] = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    f["tilt"], f["tilt_strength"] = tilt_angle(gray)
    circles = find_circles(gray)
    pts = mediapipe_landmarks(bgr)
    tips = pts[list(TIPS)] if pts is not None else None
    nd = detect_nails(bgr, gray, circles)
    coin = pick_coin_ranked(bgr, gray, circles, nd["mask"], tips)       # koin dipilih dari penampilan dan dukungan tepi
    if coin is not None:                                                 # kuku tidak boleh berada di atas koin patokan
        nd = detect_nails(bgr, gray, circles, coin, prob=nd["prob"])
    f["n_nails"], f["n_all"], f["n_cut"], f["n_complete"] = nd["n_nails"], nd["n_all"], nd["n_cut"], nd["n_complete"]
    f["nail_gap"] = nail_gap(nd["nails"])
    f["nail_conf"] = float(np.mean([x["conf"] for x in nd["nails"]])) if nd["nails"] else 0.0
    if nd["n_nails"]:
        roi = cv2.dilate(nd["mask"], np.ones((15, 15), np.uint8))
        x, y, w, h = cv2.boundingRect(roi)
        if w >= 24 and h >= 24:
            f["sharp_nail"] = sharpness_reblur(gray[y:y + h, x:x + w])
    f["mp_found"] = pts is not None
    f["n_tips_ok"] = tip_nail_count(nd["prob"], pts, gray.shape)
    f["coin_found"] = coin is not None
    f["coin_support"] = coin[3] if coin else 0.0
    f["coin_cx"], f["coin_cy"], f["coin_r"] = (coin[0], coin[1], coin[2]) if coin else (-1.0, -1.0, -1.0)
    f["time_s"] = time.time() - t0
    return f


DEFAULT_T = dict(blur=0.35, blur_key="sharp_axis", sharp_nail=0.30, tilt=15.0, tilt_min_strength=0.10, coin=0.45, hand_thr=0.7)

MESSAGES = {
    "BLURRY": ("Foto buram.", "Tahan HP dengan stabil dan pastikan fokus sebelum memotret."),
    "TILTED": ("Foto miring.", "Posisikan HP sejajar dengan meja dan ambil foto dari atas."),
    "NO_REFERENCE": ("Koin patokan tidak terlihat di dalam foto.", "Letakkan koin utuh di samping tangan dan pastikan seluruh koin terlihat."),
    "NOT_A_HAND": ("Foto ini bukan foto tangan (tangan, jari, dan kuku tidak terdeteksi).", "Foto harus memperlihatkan tangan dengan jari dan kuku yang jelas, bukan benda lain."),
    "NAILS_NOT_VISIBLE": ("Kuku tidak terlihat.", "Hadapkan kuku ke kamera sehingga seluruh kuku terlihat jelas."),
    "NAIL_CUT_OFF": ("Jari atau kuku terpotong tepi foto.", "Mundurkan kamera agar seluruh jari dan kuku terlihat utuh di dalam foto."),
    "THUMB_NOT_VISIBLE": ("Jempol atau kuku jempol tidak terlihat jelas.", "Perlihatkan jempol dengan kukunya menghadap kamera."),
    "THUMB_TOO_MANY": ("Foto jempol memperlihatkan lebih dari satu jari.", "Untuk foto jempol, perlihatkan hanya jempol; gunakan jenis foto empat jari untuk keempat jari."),
    "FOUR_FINGERS_INCOMPLETE": ("Keempat jari atau kukunya tidak terlihat lengkap.", "Perlihatkan keempat jari dengan seluruh kuku terlihat jelas dan tidak terpotong."),
}


def effective_nails(f: dict, photo_type=None) -> int:
    """Jumlah kuku yang dilaporkan: komponen U-Net, ditambah penegasan ujung jari MediaPipe (hanya bila 4 jari terbukti)."""
    n = int(f["n_nails"])
    if f.get("n_tips_ok", 0) >= 4 and f["n_cut"] == 0:
        n = max(n, 4)
    return n


def decide(f: dict, T: dict = DEFAULT_T, photo_type=None):
    """Daftar kode alasan penolakan (kosong = lulus). Pemeriksaan berhenti di tahap pertama yang gagal:
    buram -> bukan tangan -> (miring, koin, kuku). Semua pemeriksaan tangan/kuku butuh bukti positif."""
    if f[T.get("blur_key", "blur")] < T["blur"]:
        return ["BLURRY"]
    if f.get("hand_prob", 1.0) < T.get("hand_thr", 0.7):
        return ["NOT_A_HAND"]
    r = []
    if f["n_nails"] > 0 and 0 <= f["sharp_nail"] < T.get("sharp_nail", 0.0):
        r.append("BLURRY")
    if abs(f["tilt"]) > T["tilt"] and f["tilt_strength"] >= T["tilt_min_strength"]:
        r.append("TILTED")
    if (not f["coin_found"]) or f["coin_support"] < T["coin"]:
        r.append("NO_REFERENCE")
    n = effective_nails(f, photo_type)
    if n == 0:
        r.append("NAILS_NOT_VISIBLE")
    elif f["n_cut"] > 0:
        r.append("NAIL_CUT_OFF")
    else:
        t = photo_type or ("thumb" if n == 1 else "four_fingers")
        if t == "thumb":
            if n >= 3:
                r.append("THUMB_TOO_MANY")
            elif n == 2 and f.get("nail_gap", 0.0) >= T.get("thumb_gap", 5.0):
                pass            # dua kandidat berjauhan: satu kuku jempol + bercak kulit/kain, bukan dua jari bersebelahan
            elif n != 1:
                r.append("THUMB_NOT_VISIBLE")
        elif n < 4:
            r.append("FOUR_FINGERS_INCOMPLETE")
    return r
