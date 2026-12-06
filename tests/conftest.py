import glob
import pytest

RAW = glob.glob("data/raw/*.jpg")


def pytest_collection_modifyitems(config, items):
    if RAW:
        return
    skip = pytest.mark.skip(reason="Foto uji tidak ada di data/raw/ (data mentah tidak disertakan).")
    for item in items:
        if "needs_photos" in item.keywords:
            item.add_marker(skip)
