"""Detektor kuku: segmentasi U-Net kecil (ONNX, dijalankan lewat OpenCV DNN) lalu hitung kuku utuh/terpotong.

Model dilatih dari dataset nails_segmentation (Roboflow Universe, CC BY 4.0) dan disesuaikan dengan label semu
foto tim (lihat experiments/nail_detector).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

MODEL_PATH = os.environ.get("DINAIL_NAIL_MODEL", str(Path(__file__).with_name("models") / "nail_unet.onnx"))
SIZE = 256
_net = None

NAILS = {
    "prob_thr": 0.7,          # piksel kuku bila peluang >= ini
    "min_area_frac": 0.0006,  # komponen lebih kecil dari ini (fraksi luas foto) = bintik
    "max_area_frac": 0.03,    # lebih besar dari ini = bukan satu kuku
    "rel_area": 0.5,          # kuku harus >= 0,5x komponen terbesar (buang bercak kecil)
    "conf_min": 0.85,         # rerata peluang komponen
    "border_frac": 0.012,     # komponen yang menyentuh margin ini = kuku terpotong tepi foto
    # Komponen di dalam lingkaran kandidat koin yang tampilannya seperti logam (relief tinggi, nyaris tanpa warna)
    # adalah koin, bukan kuku. Diukur pada foto tim: koin |Laplacian| 2,8-9,3 dan saturasi median 25;
    # kuku |Laplacian| median 2,2 dan saturasi median 76.
    "coin_lap_min": 2.7,
    "coin_sat_max": 55.0,
}


def _get_net():
    global _net
    if _net is None:
        if not Path(MODEL_PATH).exists():
            raise FileNotFoundError(f"Model kuku tidak ditemukan: {MODEL_PATH}")
        _net = cv2.dnn.readNetFromONNX(MODEL_PATH)
    return _net


def nail_probability(bgr: np.ndarray, tta: bool = True) -> np.ndarray:
    """Peta peluang kuku (float32, ukuran sama dengan `bgr`). TTA: rata-rata 4 orientasi cermin."""
    h, w = bgr.shape[:2]
    s = SIZE / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
    canvas[:nh, :nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    flips = [(False, False)] + ([(True, False), (False, True), (True, True)] if tta else [])
    net = _get_net()
    acc = np.zeros((SIZE, SIZE), np.float32)
    for fx, fy in flips:
        inp = canvas[:, ::-1] if fx else canvas
        inp = inp[::-1] if fy else inp
        net.setInput(cv2.dnn.blobFromImage(np.ascontiguousarray(inp), 1 / 255.0, (SIZE, SIZE), swapRB=True))
        out = 1.0 / (1.0 + np.exp(-net.forward()[0, 0]))
        out = out[::-1] if fy else out
        acc += (out[:, ::-1] if fx else out).astype(np.float32)
    prob = (acc / len(flips))[:nh, :nw]
    return cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)


def detect_nails(
    bgr: np.ndarray,
    coin_circles: list[tuple[float, float, float]] | None = None,
    prob: np.ndarray | None = None,
) -> dict[str, Any]:
    """Kuku yang terlihat pada `bgr`.

    `coin_circles` (cx, cy, r) di koordinat `bgr`: komponen yang berada di atas lingkaran koin dibuang,
    supaya koin tidak terhitung sebagai kuku.
    """
    h, w = bgr.shape[:2]
    if prob is None:
        prob = nail_probability(bgr)
    m = (prob >= NAILS["prob_thr"]).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
    margin = max(2, int(NAILS["border_frac"] * max(h, w)))
    circles = coin_circles or []
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lap = np.abs(cv2.Laplacian(cv2.GaussianBlur(gray, (0, 0), 1.0), cv2.CV_32F))
    sat = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 1]
    cand = []
    for i in range(1, n):
        x, y, bw, bh, a = (int(v) for v in stats[i])
        if a < NAILS["min_area_frac"] * h * w or a > NAILS["max_area_frac"] * h * w:
            continue
        cx, cy = float(cent[i][0]), float(cent[i][1])
        req = float(np.sqrt(a / np.pi))
        if any(r > 1.25 * req and np.hypot(cx - ccx, cy - ccy) < 0.6 * r for ccx, ccy, r in circles):
            continue  # komponen kecil di dalam lingkaran koin: motif koin
        sel = lab == i
        on_coin = any(req < 1.3 * r and np.hypot(cx - ccx, cy - ccy) < 0.9 * r for ccx, ccy, r in circles)
        if (on_coin and float(lap[sel].mean()) >= NAILS["coin_lap_min"]
                and float(sat[sel].mean()) <= NAILS["coin_sat_max"]):
            continue  # seluruh koin terbaca sebagai kuku: relief tinggi dan keabu-abuan = logam
        cut = x <= margin or y <= margin or x + bw >= w - margin or y + bh >= h - margin
        cand.append({"idx": i, "bbox": (x, y, bw, bh), "area": a, "center": (cx, cy), "cut": bool(cut),
                     "conf": float(prob[sel].mean())})
    if cand:
        biggest = max(c["area"] for c in cand)
        cand = [c for c in cand if c["area"] >= NAILS["rel_area"] * biggest and c["conf"] >= NAILS["conf_min"]]
    mask = np.zeros((h, w), np.uint8)
    for c in cand:
        mask[lab == c.pop("idx")] = 255
    return {
        "count": len(cand),
        "cut": sum(c["cut"] for c in cand),
        "nails": cand,
        "mask": mask,
        "prob": prob,
    }


def nail_gap(nails: list[dict[str, Any]]) -> float:
    """Jarak terdekat antar-kandidat kuku dalam satuan radius kuku.

    Jari bersebelahan: kecil (kurang dari ~4). Bercak kulit atau kain jauh dari jari: besar.
    """
    best = 99.0
    for i in range(len(nails)):
        for j in range(i + 1, len(nails)):
            (x1, y1), (x2, y2) = nails[i]["center"], nails[j]["center"]
            r = np.sqrt(max(nails[i]["area"], nails[j]["area"]) / np.pi)
            best = min(best, float(np.hypot(x1 - x2, y1 - y2) / max(r, 1.0)))
    return best
