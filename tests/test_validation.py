"""Kontrak validasi foto tangan (photo_type): buram, bukan tangan, miring, kuku terpotong, jumlah kuku per jenis foto.

Bahan uji: foto asli pemilik di samples/asli (jempol + empat jari, koin Rp500) dan variasinya.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from dinail_ai import validation
from dinail_ai.analyze import analyze
from dinail_ai.app import app
from dinail_ai.nails import detect_nails

ROOT = Path(__file__).resolve().parents[1]
THUMB = ROOT / "samples" / "asli" / "jempol-koin-500.jpg"
FOUR = ROOT / "samples" / "asli" / "empat-jari-koin-500.jpg"
COIN_ONLY = ROOT / "samples" / "koin" / "koin-500.jpg"
LEGACY_QUALITY_KEYS = {"pass", "reasons", "width", "height", "min_side", "sharpness", "sharpness_global", "brightness"}


def enc(img: np.ndarray) -> bytes:
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()


def run(img_or_path, photo_type, **kw):
    data = img_or_path.read_bytes() if isinstance(img_or_path, Path) else enc(img_or_path)
    res = analyze(data, coin=kw.pop("coin", "500"), photo_type=photo_type, **kw)
    assert res.ok is res.quality["pass"]           # ok selalu mengikuti quality.pass
    assert LEGACY_QUALITY_KEYS <= set(res.quality)  # metrik lama tetap ada
    return res


def object_photo() -> np.ndarray:
    """Foto benda tanpa tangan: meja bertekstur + kotak + koin abu-abu."""
    rng = np.random.default_rng(7)
    img = np.full((1200, 1600, 3), (70, 110, 150), np.uint8) + rng.integers(0, 25, (1200, 1600, 3), dtype=np.uint8)
    cv2.rectangle(img, (250, 300), (800, 800), (90, 90, 95), -1)
    cv2.circle(img, (1150, 520), 170, (200, 200, 205), -1)
    return img


# ---------- foto layak
def test_four_finger_photo_passes_every_check():
    res = run(FOUR, "four_fingers")
    assert res.ok, res.quality["reasons"]
    assert all(c["pass"] is True for c in res.quality["checks"].values())
    assert res.quality["nails_detected"] == 4 and res.quality["checks"]["nails"]["detected"] == 4
    assert res.photo_type == "four_fingers"
    assert res.coin["found"] is True and res.coin["diameter_mm"] == 27.10


def test_thumb_photo_passes():
    res = run(THUMB, "thumb")
    assert res.ok, res.quality["reasons"]
    assert res.quality["checks"]["nails"]["detected"] == 1


@pytest.mark.parametrize("alias, expected", [("jempol", "thumb"), ("empat_jari", "four_fingers"), (" THUMB ", "thumb")])
def test_photo_type_aliases(alias, expected):
    assert validation.photo_type(alias) == expected


# ---------- jenis foto salah
def test_four_fingers_sent_as_thumb_reports_four_nails():
    res = run(FOUR, "thumb")
    assert not res.ok and "THUMB_TOO_MANY" in res.quality["codes"]
    assert res.quality["checks"]["nails"]["detected"] == 4
    assert any("4 kuku" in r for r in res.quality["reasons"])


def test_thumb_sent_as_four_fingers_is_rejected():
    res = run(THUMB, "four_fingers")
    assert not res.ok and "FOUR_FINGERS_INCOMPLETE" in res.quality["codes"]


# ---------- buram: berhenti dan minta upload ulang
@pytest.mark.parametrize("blur", ["gauss", "motion"])
def test_blurry_photo_stops_early(blur):
    img = cv2.imread(str(FOUR))
    if blur == "gauss":
        img = cv2.GaussianBlur(img, (0, 0), 3)
    else:
        k = np.zeros((25, 25), np.float32)
        k[12, :] = 1 / 25
        img = cv2.filter2D(img, -1, k)
    res = run(img, "four_fingers", nail_width_px=80)
    assert not res.ok and res.quality["codes"] == ["BLURRY"]
    assert res.coin is None and res.nail is None and res.scale_px_per_mm is None
    checks = res.quality["checks"]
    assert checks["blur"]["pass"] is False
    assert all(checks[k] == {"pass": None, "skipped": True} for k in ("tilt", "coin", "hand", "nails"))
    assert "upload foto ulang" in res.quality["reasons"][0].lower()


# ---------- bukan foto tangan
@pytest.mark.parametrize("src", ["object", "coin_only"])
def test_not_a_hand_is_rejected_and_hand_check_fails(src):
    img = object_photo() if src == "object" else cv2.imread(str(COIN_ONLY))
    res = run(img, "thumb")
    assert not res.ok and res.quality["codes"] == ["NOT_A_HAND"]
    assert res.quality["checks"]["hand"]["pass"] is False
    assert res.quality["checks"]["nails"] == {"pass": None, "skipped": True}
    assert res.coin is None


# ---------- miring
@pytest.mark.parametrize("angle", [25, -35, 45])
def test_tilted_photo_rejected(angle):
    img = cv2.imread(str(FOUR))
    h, w = img.shape[:2]
    rmat = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rot = cv2.warpAffine(img, rmat, (w, h), borderMode=cv2.BORDER_REFLECT)
    res = run(rot, "four_fingers")
    assert not res.ok and "TILTED" in res.quality["codes"]
    assert res.quality["checks"]["tilt"]["pass"] is False


# ---------- kuku terpotong / kurang lengkap
def test_nail_cut_off_rejected():
    img = cv2.imread(str(FOUR))
    bgr, _, f = validation.work_image(img)
    top = min(n["center"][1] for n in detect_nails(bgr)["nails"])
    res = run(img[int(top / f):], "four_fingers")
    assert not res.ok and "NAIL_CUT_OFF" in res.quality["codes"]
    assert res.quality["checks"]["nails"]["pass"] is False


def test_hidden_nail_on_four_finger_photo_rejected():
    img = cv2.imread(str(FOUR))
    bgr, _, f = validation.work_image(img)
    x, y, w, h = detect_nails(bgr)["nails"][0]["bbox"]
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.rectangle(mask, (int((x - 12) / f), int((y - 12) / f)), (int((x + w + 12) / f), int((y + h + 12) / f)), 255, -1)
    res = run(cv2.inpaint(img, mask, 9, cv2.INPAINT_TELEA), "four_fingers")
    assert not res.ok and "FOUR_FINGERS_INCOMPLETE" in res.quality["codes"]


# ---------- kontrak lama (tanpa photo_type)
def test_without_photo_type_hand_and_nail_checks_are_skipped():
    res = run(THUMB, None)
    assert res.ok and res.photo_type is None
    assert res.quality["checks"]["hand"] == {"pass": None, "skipped": True}
    assert any("photo_type tidak dikirim" in w for w in res.warnings)


# ---------- HTTP
def test_api_photo_type_field_and_ok_false_on_failure():
    c = TestClient(app)
    good = c.post("/v1/analyze", files={"image": ("f.jpg", FOUR.read_bytes(), "image/jpeg")},
                  data={"coin": "500", "photo_type": "four_fingers"}).json()
    assert good["ok"] is True and good["photo_type"] == "four_fingers" and good["quality"]["codes"] == []
    bad = c.post("/v1/analyze", files={"image": ("f.jpg", FOUR.read_bytes(), "image/jpeg")},
                 data={"coin": "500", "photo_type": "thumb"}).json()
    assert bad["ok"] is False and bad["quality"]["pass"] is False and bad["quality"]["reasons"]


def test_api_rejects_unknown_photo_type():
    r = TestClient(app).post("/v1/analyze", files={"image": ("f.jpg", THUMB.read_bytes(), "image/jpeg")},
                             data={"photo_type": "kaki"})
    assert r.status_code == 422
