"""Konteks build Docker harus membawa semua yang dibaca layanan saat runtime."""

from __future__ import annotations

import fnmatch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _ignored(path: str) -> bool:
    """Pencocokan sederhana pola .dockerignore (cukup untuk pola di repo ini, termasuk `!` dan `**/`)."""
    ignored = False
    for raw in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        neg = line.startswith("!")
        pat = line[1:] if neg else line
        pats = {pat, pat.removeprefix("**/")}
        parts = path.split("/")
        prefixes = ["/".join(parts[: i + 1]) for i in range(len(parts))]
        if any(fnmatch.fnmatchcase(p, q) for p in prefixes for q in pats):
            ignored = not neg
    return ignored


def test_runtime_files_are_in_build_context():
    for path in (
        "requirements.txt",
        "dinail_ai/app.py",
        "dinail_ai/index.html",
        "dinail_ai/models/hand_cls.onnx",
        "dinail_ai/models/nail_unet.onnx",
        "dinail_ai/size_table.json",  # tabel pemilik, dibaca lewat DINAIL_SIZE_TABLE
    ):
        assert not _ignored(path), f"{path} dikecualikan .dockerignore"


def test_non_runtime_files_stay_out_of_build_context():
    for path in ("tests/test_api.py", "samples/asli/jempol-koin-500.jpg", "experiments/nail_detector/README.md",
                 ".git/HEAD", "dinail_ai/__pycache__/app.cpython-312.pyc"):
        assert _ignored(path), f"{path} seharusnya tidak masuk image"


def test_dockerfile_points_size_table_into_copied_package():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY dinail_ai ./dinail_ai" in text
    assert "DINAIL_SIZE_TABLE=/app/dinail_ai/size_table.json" in text
