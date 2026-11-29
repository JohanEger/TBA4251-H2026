import numpy as np
import pandas as pd
import pytest
import requests
from PIL import Image

from facade.imagery.orientation import (
    apply_orientation,
    dataset_image_path,
    fetch_orientations,
    load_dataset_image,
    open_upright,
)


def marker_image():
    """3 x 2 image (w x h) with a white pixel in the top-left corner."""
    arr = np.zeros((2, 3, 3), np.uint8)
    arr[0, 0] = 255
    return Image.fromarray(arr)


def white_at(img):
    a = np.asarray(img)[:, :, 0]
    return tuple(int(v) for v in np.argwhere(a == 255)[0])  # (row, col)


@pytest.mark.parametrize("code, size, pos", [
    (1, (3, 2), (0, 0)),      # unchanged
    (3, (3, 2), (1, 2)),      # 180 deg: top-left -> bottom-right
    (6, (2, 3), (0, 1)),      # camera rotated, image turned 90 deg clockwise
    (8, (2, 3), (2, 0)),      # turned 90 deg anticlockwise
    (None, (3, 2), (0, 0)),   # missing -> unchanged
    ("x", (3, 2), (0, 0)),
])
def test_apply_orientation(code, size, pos):
    out = apply_orientation(marker_image(), code)
    assert out.size == size
    assert white_at(out) == pos


def test_open_upright_returns_rgb(tmp_path):
    marker_image().convert("L").save(tmp_path / "a.png")
    img = open_upright(tmp_path / "a.png", 3)
    assert img.mode == "RGB" and white_at(img) == (1, 2)


class FakeClient:
    def __init__(self, values):
        self.values, self.calls = values, []

    def image_field(self, image_id, field):
        self.calls.append(image_id)
        v = self.values[image_id]
        if isinstance(v, Exception):
            raise v
        return v


def test_fetch_orientations_caches_and_retries_failures(tmp_path):
    cache = tmp_path / "orient.csv"
    client = FakeClient({"a": 3, "b": None, "c": requests.ConnectionError("down"), "d": 1})
    out = fetch_orientations(client, ["a", "b", "c", "d", "a"], cache, save_every=2)
    assert out.set_index("image_id")["exif_orientation"].to_dict() == {"a": 3, "b": 1, "d": 1}
    assert client.calls == ["a", "b", "c", "d"]  # duplicate 'a' asked once

    client2 = FakeClient({"c": 6})
    out2 = fetch_orientations(client2, ["a", "b", "c", "d"], cache)
    assert client2.calls == ["c"]  # only the failed one is fetched again
    assert out2.set_index("image_id")["exif_orientation"].to_dict() == {"a": 3, "b": 1, "c": 6, "d": 1}

def test_load_upside_down(tmp_path):
    from facade.imagery.orientation import load_upside_down
    assert load_upside_down(tmp_path / "missing.csv") == set()
    f = tmp_path / "flags.csv"
    pd.DataFrame({"image_id": ["1", "2", "3"], "upside_down": [True, False, True]}).to_csv(f, index=False)
    assert load_upside_down(f) == {"1", "3"}

class FakeConfig(dict):
    def __init__(self, images):
        super().__init__({"embeddings": {"image_file": "{image_id}.png"}})
        self.images = images

    def path(self, key):
        assert key == "images"
        return self.images

def test_load_dataset_image_rotates_upside_down(tmp_path):
    a = np.zeros((2, 4, 3), dtype=np.uint8)
    a[0, 0] = [255, 0, 0]                                   # red top-left pixel
    Image.fromarray(a).save(tmp_path / "123.png")
    cfg = FakeConfig(tmp_path)

    assert dataset_image_path(cfg, "123") == tmp_path / "123.png"
    upright = np.asarray(load_dataset_image(cfg, "123"))
    flipped = np.asarray(load_dataset_image(cfg, "123", upside_down=True))
    np.testing.assert_array_equal(upright, a)
    np.testing.assert_array_equal(flipped, np.rot90(a, 2))  # red pixel now bottom-right
