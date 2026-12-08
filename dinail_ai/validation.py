"""Validasi foto tangan untuk jenis foto `thumb` (jempol) dan `four_fingers` (empat jari).

Melengkapi gerbang kualitas di `quality.py` dan deteksi koin di `detect.py`:
  - ketajaman tanpa-referensi per sumbu (menangkap blur gerak),
  - kemiringan foto,
  - pengklasifikasi foto tangan vs benda (`handcls.py`),
  - deteksi kuku utuh/terpotong dan jumlahnya sesuai jenis foto (`nails.py`).

Semua analisis di modul ini berjalan pada salinan foto dengan sisi terpanjang <= 1024 px.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .nails import detect_nails, nail_gap

WORK_SIDE = 1024
PHOTO_TYPES = {
    "thumb": "thumb", "jempol": "thumb",
    "four_fingers": "four_fingers", "four-fingers": "four_fingers",
    "empat_jari": "four_fingers", "empat jari": "four_fingers",
}

VALID = {
    "sharpness_min": 0.35,       # skor re-blur per sumbu; foto asli tim median 0,64, blur sigma>=2,5 < 0,35
    "nail_sharpness_min": 0.30,  # skor yang sama, dihitung hanya di sekitar kuku
    "tilt_max_deg": 15.0,
    "tilt_min_strength": 0.10,   # struktur garis harus cukup kuat supaya sudutnya bermakna
    "hand_prob_min": 0.70,
    "thumb_gap": 5.0,            # 2 kandidat berjarak >= 5 radius kuku: 1 kuku jempol + bercak, bukan 2 jari
}

RETRY = ("Silakan upload foto ulang. Foto berikutnya tidak boleh miring, blur, atau buram; kuku harus terlihat "
         "dan tidak terpotong; dan harus ada koin patokan.")

MESSAGES = {
    "BLURRY": "Foto buram, sehingga pemeriksaan tidak dilanjutkan. " + RETRY,
    "NOT_A_HAND": ("Foto ini bukan foto tangan (tangan, jari, dan kuku tidak terdeteksi), sehingga pemeriksaan "
                   "tidak dilanjutkan. Foto harus memperlihatkan tangan dengan jari dan kuku yang jelas. " + RETRY),
    "NAIL_BLURRY": "Kuku tampak buram. Tahan HP dengan stabil dan fokuskan kamera ke kuku.",
    "TILTED": "Foto miring ({angle:.0f} derajat). Posisikan HP sejajar dengan meja dan ambil foto dari atas.",
    "NAILS_NOT_VISIBLE": "Kuku tidak terlihat. Hadapkan kuku ke kamera sehingga seluruh kuku terlihat jelas.",
    "NAIL_CUT_OFF": "Jari atau kuku terpotong tepi foto. Mundurkan kamera agar seluruh jari dan kuku terlihat utuh.",
    "THUMB_NOT_VISIBLE": ("Terdeteksi {n} kuku. Jempol atau kuku jempol tidak terlihat jelas. "
                          "Perlihatkan jempol dengan kukunya menghadap kamera."),
    "THUMB_TOO_MANY": ("Terdeteksi {n} kuku, bukan 1 kuku jempol. Untuk foto jempol, perlihatkan hanya jempol; "
                       "pilih jenis foto empat jari untuk keempat jari."),
    "FOUR_FINGERS_INCOMPLETE": ("Terdeteksi {n} kuku. Keempat jari atau kukunya tidak terlihat lengkap. "
                                "Perlihatkan keempat jari dengan seluruh kuku terlihat jelas dan tidak terpotong."),
}


def photo_type(value: str | None) -> str | None:
    """Normalisasi jenis foto. None/kosong = tidak dikirim (validasi tangan dan kuku tidak dijalankan)."""
    if value is None or not str(value).strip():
        return None
    key = str(value).strip().lower()
    if key not in PHOTO_TYPES:
        raise ValueError(
            f"photo_type '{value}' tidak dikenal; pakai 'thumb' (jempol) atau 'four_fingers' (empat jari)."
        )
    return PHOTO_TYPES[key]


def work_image(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Salinan foto dengan sisi terpanjang <= 1024 px, versi abu, dan faktor skalanya."""
    h, w = img.shape[:2]
    f = min(1.0, WORK_SIDE / max(h, w))
    bgr = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA) if f < 1.0 else img
    return bgr, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), f


def _axis_sharp(g0: np.ndarray, g1: np.ndarray, axis: int, pct: float = 97, minv: float = 6.0) -> float | None:
    dx, dy = (1, 0) if axis == 0 else (0, 1)
    d0 = np.abs(cv2.Sobel(g0, cv2.CV_32F, dx, dy, ksize=3))
    d1 = np.abs(cv2.Sobel(g1, cv2.CV_32F, dx, dy, ksize=3))
    m = d0 >= max(float(np.percentile(d0, pct)), minv)
    if m.sum() < 200:
        return None
    return float(1.0 - d1[m].sum() / d0[m].sum())


def sharpness_reblur(gray: np.ndarray, sigma: float = 2.0) -> float:
    """Ketajaman tanpa-referensi 0..1: seberapa banyak tepi kuat hilang bila foto di-blur lagi.

    Foto tajam kehilangan banyak energi tepi (skor tinggi); foto buram hampir tidak berubah (skor rendah).
    Dihitung per sumbu dan diambil yang terkecil, supaya blur gerak satu arah ikut tertangkap.
    """
    g0 = gray.astype(np.float32)
    g1 = cv2.GaussianBlur(g0, (0, 0), sigma)
    vals = [v for v in (_axis_sharp(g0, g1, 0), _axis_sharp(g0, g1, 1)) if v is not None]
    return min(vals) if vals else 0.0


def tilt_angle(gray: np.ndarray) -> tuple[float, float]:
    """Sudut dominan struktur foto terhadap sumbu horizontal/vertikal (-45..45 derajat) dan kekuatannya (0..1).

    Orientasi gradien dilipat modulo 90 derajat (4*theta), jadi meja/tepi foto yang lurus memberi ~0 derajat.
    """
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    sel = mag > np.percentile(mag, 85)
    if not sel.any():
        return 0.0, 0.0
    th = np.arctan2(gy[sel], gx[sel])
    wgt = mag[sel]
    z = (wgt * np.exp(1j * 4 * th)).sum()
    return float(np.degrees(np.angle(z) / 4.0)), float(abs(z) / wgt.sum())


def is_tilted(angle: float, strength: float) -> bool:
    return abs(angle) > VALID["tilt_max_deg"] and strength >= VALID["tilt_min_strength"]


def is_hand(prob: float) -> bool:
    return prob >= VALID["hand_prob_min"]


def coin_overlaps_nails(cx: float, cy: float, r: float, nail_mask: np.ndarray) -> bool:
    disk = np.zeros_like(nail_mask)
    cv2.circle(disk, (round(cx), round(cy)), max(1, round(0.9 * r)), 255, -1)
    sel = disk > 0
    return bool(sel.any() and (nail_mask[sel] > 0).mean() > 0.2)


def nail_check(bgr: np.ndarray, gray: np.ndarray, kind: str,
               coin_circles: list[tuple[float, float, float]]) -> tuple[list[str], dict[str, Any]]:
    """Kode alasan kuku untuk jenis foto `kind`, dan rinciannya. Koordinat koin di salinan kerja."""
    nd = detect_nails(bgr, coin_circles)
    n, cut = nd["count"], nd["cut"]
    info: dict[str, Any] = {"detected": n, "cut": cut, "mask": nd["mask"], "prob": nd["prob"], "sharpness": None}
    codes: list[str] = []
    if n:
        x, y, w, h = cv2.boundingRect(cv2.dilate(nd["mask"], np.ones((15, 15), np.uint8)))
        if w >= 24 and h >= 24:
            info["sharpness"] = round(sharpness_reblur(gray[y:y + h, x:x + w]), 3)
            if info["sharpness"] < VALID["nail_sharpness_min"]:
                codes.append("NAIL_BLURRY")
    if n == 0:
        codes.append("NAILS_NOT_VISIBLE")
    elif cut:
        codes.append("NAIL_CUT_OFF")
    elif kind == "thumb":
        if n >= 3:
            codes.append("THUMB_TOO_MANY")
        elif n == 2 and nail_gap(nd["nails"]) < VALID["thumb_gap"]:
            codes.append("THUMB_NOT_VISIBLE")  # dua jari bersebelahan, bukan satu jempol
    elif n < 4:
        codes.append("FOUR_FINGERS_INCOMPLETE")
    return codes, info


def message(code: str, **kw: Any) -> str:
    return MESSAGES[code].format(**kw)
