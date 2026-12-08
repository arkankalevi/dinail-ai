"""Orkestrasi satu foto: kualitas -> (tangan) -> deteksi koin -> (kuku) -> skala px/mm -> saran nomor ukuran.

Tanpa `photo_type` alurnya sama seperti sebelumnya, ditambah pemeriksaan ketajaman per sumbu dan kemiringan.
Dengan `photo_type` (`thumb` / `four_fingers`) ikut diperiksa: foto tangan atau bukan, dan kuku utuh sesuai
jenis foto. Pemeriksaan berhenti lebih awal bila foto buram, atau (dengan `photo_type`) bila bukan foto tangan.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from . import quality, validation
from .coins import AMBIGUOUS_PAIRS, COINS
from .detect import MIN_SCORE, detect_coin, resize_for_detection
from .handcls import hand_probability
from .sizes import read_table, suggest_size

NAIL_CODES = {"NAIL_BLURRY", "NAILS_NOT_VISIBLE", "NAIL_CUT_OFF", "THUMB_NOT_VISIBLE", "THUMB_TOO_MANY",
              "FOUR_FINGERS_INCOMPLETE"}


@dataclass
class Result:
    ok: bool
    quality: dict[str, Any] = field(default_factory=dict)
    coin: dict[str, Any] | None = None
    scale_px_per_mm: float | None = None
    nail: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)
    photo_type: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "quality": self.quality,
            "coin": self.coin,
            "scale_px_per_mm": None if self.scale_px_per_mm is None else round(self.scale_px_per_mm, 4),
            "nail": self.nail,
            "warnings": self.warnings,
            "photo_type": self.photo_type,
        }


def decode_image(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("File bukan gambar yang bisa dibaca (JPEG/PNG/WebP).")
    return img


def coin_type(declared: str | None) -> dict[str, Any]:
    """Jenis koin datang dari form, bukan ditebak dari ukuran (Rp200 vs Rp1000 beda 1 mm)."""
    if not declared:
        return {"type": None, "confidence": 0.0, "reason": "jenis koin belum dipilih"}
    key = str(declared).strip().lower().replace("rp", "").replace(".", "")
    if key not in COINS:
        return {"type": None, "confidence": 0.0, "reason": f"jenis koin '{declared}' tidak dikenal"}
    return {"type": key, "confidence": 1.0, "reason": "dipilih di form pemesanan"}


SKIPPED = {"pass": None, "skipped": True}


def _stopped(m: dict[str, Any], extra: dict[str, Any], kind: str | None, code: str, checks: dict[str, Any],
             why: str) -> Result:
    """Hasil saat pemeriksaan dihentikan lebih awal (foto buram / bukan foto tangan)."""
    for k in ("image", "blur", "tilt", "coin", "hand", "nails"):
        checks.setdefault(k, dict(SKIPPED))
    return Result(
        ok=False,
        quality={"pass": False, "reasons": [validation.message(code)], **m, **extra, "codes": [code],
                 "checks": checks},
        warnings=[f"Pemeriksaan tidak dilanjutkan karena {why}."],
        photo_type=kind,
    )


def analyze(
    data: bytes,
    coin: str | None = None,
    nail_width_px: float | None = None,
    coin_diameter_px: float | None = None,
    size_table_path: str | None = None,
    photo_type: str | None = None,
) -> Result:
    img = decode_image(data)
    kind = validation.photo_type(photo_type)
    m = quality.metrics(img)
    wbgr, wgray, _ = validation.work_image(img)

    sharp2 = validation.sharpness_reblur(wgray)
    angle, strength = validation.tilt_angle(wgray)
    extra: dict[str, Any] = {"sharpness_reblur": round(sharp2, 3), "tilt_deg": round(angle, 1)}
    checks: dict[str, Any] = {}

    # Tahap 1: foto buram -> berhenti, minta upload ulang.
    if m["sharpness"] < quality.QUALITY["sharpness_min"] or sharp2 < validation.VALID["sharpness_min"]:
        checks["blur"] = {"pass": False, "sharpness": m["sharpness"], "sharpness_reblur": extra["sharpness_reblur"]}
        return _stopped(m, extra, kind, "BLURRY", checks, "foto buram")

    # Tahap 2 (hanya dengan photo_type): bukan foto tangan -> berhenti.
    hand_prob = None
    if kind:
        hand_prob = hand_probability(wbgr)
        extra["hand_prob"] = round(hand_prob, 3)
        if not validation.is_hand(hand_prob):
            checks["blur"] = {"pass": True, "sharpness": m["sharpness"], "sharpness_reblur": extra["sharpness_reblur"]}
            checks["hand"] = {"pass": False, "prob": extra["hand_prob"]}
            return _stopped(m, extra, kind, "NOT_A_HAND", checks, "foto bukan foto tangan")

    # Tahap 3: koin patokan (Hough + refine sub-piksel), kuku, dan gerbang kualitas.
    best, cands = detect_coin(img)
    nail_codes: list[str] = []
    nail_info: dict[str, Any] | None = None
    if kind:
        k = wbgr.shape[1] / resize_for_detection(img).shape[1]  # koordinat deteksi koin -> salinan kerja
        circles = [(c.cx * k, c.cy * k, c.r * k) for c in cands if c.score >= MIN_SCORE]
        nail_codes, nail_info = validation.nail_check(wbgr, wgray, kind, circles)
        extra["nails_detected"] = nail_info["detected"]
        extra["nails_cut"] = nail_info["cut"]
        extra["nail_sharpness_reblur"] = nail_info["sharpness"]
        # Lingkaran yang menimpa kuku bukan koin patokan.
        free = [c for c in cands if c.score >= MIN_SCORE
                and not validation.coin_overlaps_nails(c.cx * k, c.cy * k, c.r * k, nail_info["mask"])]
        best = free[0] if free else None

    diameter_px = coin_diameter_px
    coin_info: dict[str, Any] | None = None
    if diameter_px is None:
        if best is not None:
            diameter_px = 2 * best.r
            coin_info = {
                "found": True,
                "center_px": [round(best.cx, 1), round(best.cy, 1)],
                "radius_px": round(best.r, 1),
                "diameter_px": round(diameter_px, 1),
                "score": round(best.score, 3),
                "alternatives": [
                    {
                        "center_px": [round(c.cx, 1), round(c.cy, 1)],
                        "radius_px": round(c.r, 1),
                        "score": round(c.score, 3),
                    }
                    for c in [c for c in cands if c is not best][:3]
                ],
            }
    else:
        coin_info = {"found": True, "source": "manual", "diameter_px": round(float(diameter_px), 1)}

    items = quality.gate_items(m, (diameter_px / 2) if diameter_px is not None else None)
    if validation.is_tilted(angle, strength):
        items.append(("TILTED", validation.message("TILTED", angle=abs(angle))))

    warnings: list[str] = []
    scale = None
    kind_coin = coin_type(coin)
    if diameter_px is not None:
        if kind_coin["type"]:
            d_mm = COINS[kind_coin["type"]]["diameter_mm"]
            scale = diameter_px / d_mm
            coin_info = {**(coin_info or {}), "type": kind_coin["type"], "diameter_mm": d_mm}
            for a, b in AMBIGUOUS_PAIRS:
                if kind_coin["type"] in (a, b):
                    other = b if kind_coin["type"] == a else a
                    warnings.append(
                        f"Koin {kind_coin['type']} dan {other} hanya berbeda "
                        f"{abs(COINS[a]['diameter_mm'] - COINS[b]['diameter_mm']):.0f} mm; "
                        "hasil sebaiknya dicek admin."
                    )
        elif coin:
            items.append((
                "COIN_TYPE_UNKNOWN",
                f"Jenis koin tidak dikenal: '{coin}'. Pilih Rp50, Rp100, Rp200, Rp500, atau Rp1000.",
            ))
        else:
            items.append((
                "COIN_TYPE_MISSING",
                "Jenis koin belum dipilih (koin 24 mm vs 25 mm tidak bisa dibedakan dari ukuran saja).",
            ))

    n_nails = nail_info["detected"] if nail_info else 0
    for code in nail_codes:
        items.append((code, validation.message(code, n=n_nails)))

    nail = None
    if nail_width_px is not None and scale:
        width_mm = float(nail_width_px) / scale
        nail = {
            "width_px": round(float(nail_width_px), 1),
            "width_mm": round(width_mm, 2),
            "suggestion": suggest_size(width_mm, read_table(size_table_path)),
        }
    elif nail_width_px is not None:
        items.append(("NO_SCALE", "Lebar kuku tidak bisa dikonversi ke mm tanpa skala koin."))

    codes = [c for c, _ in items]
    reasons = [t for _, t in items]
    checks = {
        "image": {"pass": not ({"LOW_RESOLUTION", "BAD_LIGHTING"} & set(codes)), "min_side": m["min_side"],
                  "brightness": m["brightness"]},
        "blur": {"pass": not ({"BLURRY", "NAIL_BLURRY"} & set(codes)), "sharpness": m["sharpness"],
                 "sharpness_reblur": extra["sharpness_reblur"]},
        "tilt": {"pass": "TILTED" not in codes, "angle_deg": extra["tilt_deg"]},
        "coin": {"pass": not ({"NO_REFERENCE", "COIN_TOO_SMALL"} & set(codes))},
        "hand": {"pass": True, "prob": extra["hand_prob"]} if kind else dict(SKIPPED),
        "nails": ({"pass": not (NAIL_CODES & set(codes)), "detected": n_nails, "cut": nail_info["cut"]}
                  if nail_info else dict(SKIPPED, detected=0, cut=0)),
    }
    if not kind:
        warnings.append("photo_type tidak dikirim: pemeriksaan foto tangan dan kuku tidak dijalankan.")

    return Result(
        ok=not reasons,
        quality={"pass": not reasons, "reasons": reasons, **m, **extra, "codes": codes, "checks": checks},
        coin=coin_info,
        scale_px_per_mm=scale,
        nail=nail,
        warnings=warnings,
        photo_type=kind,
    )
