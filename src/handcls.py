"""Pengklasifikasi 'foto tangan' vs 'foto benda': MobileNetV3-small pralatih ImageNet + kepala logistik yang dilatih
dengan dataset open source (lihat experiments/hand_classifier). Dijalankan lewat OpenCV DNN."""
import os
import cv2
import numpy as np

MODEL_PATH = os.getenv("HAND_MODEL", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "hand_cls.onnx"))
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
SIZE = 224
_net = None


def hand_probability(bgr: np.ndarray) -> float:
    """Peluang bahwa foto memperlihatkan tangan/jari/kuku (0..1)."""
    global _net
    if _net is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model tangan tidak ditemukan: {MODEL_PATH}")
        _net = cv2.dnn.readNetFromONNX(MODEL_PATH)
    rgb = cv2.cvtColor(cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = ((rgb - MEAN) / STD).transpose(2, 0, 1)[None]
    _net.setInput(np.ascontiguousarray(x))
    return float(_net.forward().ravel()[0])
