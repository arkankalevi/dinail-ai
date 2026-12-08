"""Pengklasifikasi 'foto tangan' vs 'foto benda'.

MobileNetV3-small pralatih ImageNet (timm, Apache-2.0) + kepala regresi logistik yang dilatih dengan dataset
open source (lihat experiments/hand_classifier). Model diekspor ke ONNX dan dijalankan lewat OpenCV DNN,
jadi layanan tidak butuh PyTorch.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

MODEL_PATH = os.environ.get("DINAIL_HAND_MODEL", str(Path(__file__).with_name("models") / "hand_cls.onnx"))
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
SIZE = 224
_net = None


def _get_net():
    global _net
    if _net is None:
        if not Path(MODEL_PATH).exists():
            raise FileNotFoundError(f"Model tangan tidak ditemukan: {MODEL_PATH}")
        _net = cv2.dnn.readNetFromONNX(MODEL_PATH)
    return _net


def hand_probability(bgr: np.ndarray) -> float:
    """Peluang bahwa foto memperlihatkan tangan/jari/kuku (0..1).

    Seluruh gambar diubah ke 224x224 tanpa crop, supaya tangan di tepi foto tidak terpotong.
    """
    rgb = cv2.cvtColor(cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    x = ((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
    net = _get_net()
    net.setInput(np.ascontiguousarray(x))
    return float(net.forward().ravel()[0])
