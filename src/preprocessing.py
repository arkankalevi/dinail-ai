"""Preprocessing: decode, normalisasi ukuran, grayscale."""
import cv2
import numpy as np

MAX_SIDE = 1024


class InvalidImageError(ValueError):
    pass


def decode_image(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)  # menerapkan orientasi EXIF
    if img is None or img.size == 0:
        raise InvalidImageError("File bukan gambar yang valid.")
    return img


def resize_max_side(img: np.ndarray, max_side: int = MAX_SIDE) -> np.ndarray:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1.0:
        return img
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def preprocess(img: np.ndarray):
    """Kembalikan (bgr, gray) yang sudah dinormalisasi ukurannya."""
    bgr = resize_max_side(img)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return bgr, gray
