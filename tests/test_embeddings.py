import numpy as np
import pytest
from PIL import Image

from facade.config import load_config
from facade.model.embeddings import embedding_meta, finetune_run_name, load_embeddings, run_name, update_embeddings

META = {"arch": "fake"}
VALUES = {"a": 10, "b": 20, "c": 30}


def image(value):
    """4x2 image, left half black, right half `value`."""
    im = Image.new("L", (4, 2), 0)
    im.paste(value, (2, 0, 4, 2))
    return im.convert("RGB")


def load(i):
    return image(VALUES[i])


class FakeModel:
    """Embeds an image as (mean of left half, mean of right half) and counts calls."""

    def __init__(self):
        self.calls, self.seen = 0, 0

    def __call__(self, images):
        self.calls += 1
        self.seen += len(images)
        a = [np.asarray(im, dtype=np.float32)[..., 0] for im in images]
        return np.array([[x[:, :2].mean(), x[:, 2:].mean()] for x in a])


def test_first_run_computes_all_in_requested_order(tmp_path):
    fake = FakeModel()
    out = update_embeddings(tmp_path / "e.npz", ["c", "a"], load, fake, META, batch_size=1, log=None)
    assert out["computed"] == 2 and fake.calls == 2
    assert out["image_id"].tolist() == ["c", "a"]
    assert out["features"].tolist() == [[0, 30], [0, 10]]
    assert out["features"].dtype == np.float32


def test_second_run_computes_nothing(tmp_path):
    path = tmp_path / "e.npz"
    first = update_embeddings(path, ["a", "b"], load, FakeModel(), META)
    fake = FakeModel()
    second = update_embeddings(path, ["a", "b"], load, fake, META)
    assert second["computed"] == 0 and fake.calls == 0
    np.testing.assert_array_equal(first["features"], second["features"])


def test_only_new_images_are_embedded(tmp_path):
    path = tmp_path / "e.npz"
    update_embeddings(path, ["a"], load, FakeModel(), META)
    fake = FakeModel()
    out = update_embeddings(path, ["a", "b"], load, fake, META)
    assert fake.seen == 1 and out["computed"] == 1


def test_flip_embeds_mirrored_image(tmp_path):
    out = update_embeddings(tmp_path / "e.npz", ["a"], load, FakeModel(), META, flip=True)
    assert out["features"].tolist() == [[0, 10]]
    assert out["features_flip"].tolist() == [[10, 0]]


@pytest.mark.parametrize("meta, flip", [({"arch": "other"}, False), (META, True)])
def test_other_settings_recompute_all(tmp_path, meta, flip):
    path = tmp_path / "e.npz"
    update_embeddings(path, ["a", "b"], load, FakeModel(), META)
    out = update_embeddings(path, ["a", "b"], load, FakeModel(), meta, flip=flip, log=lambda m: None)
    assert out["computed"] == 2


def test_progress_saved_before_failure(tmp_path):
    path = tmp_path / "e.npz"

    def load_failing(i):
        if i == "c":
            raise OSError("broken image")
        return load(i)

    with pytest.raises(OSError):
        update_embeddings(path, ["a", "b", "c"], load_failing, FakeModel(), META,
                          batch_size=1, save_every=1)
    fake = FakeModel()
    update_embeddings(path, ["a", "b", "c"], load, fake, META, batch_size=1)
    assert fake.seen == 1


def test_load_embeddings_aligns_and_checks(tmp_path):
    path = tmp_path / "e.npz"
    update_embeddings(path, ["a", "b", "c"], load, FakeModel(), META)
    out = load_embeddings(path, ["b", "a"])
    assert out["features"].tolist() == [[0, 20], [0, 10]]
    assert out["meta"] == META
    with pytest.raises(KeyError, match="no embedding"):
        load_embeddings(path, ["a", "x"])

def test_project_config_has_embedding_runs():
    e = load_config()["embeddings"]
    names = [run_name(r) for r in e["runs"]]
    assert len(names) == len(set(names))
    assert e["main"] in names
    assert e["batch_size"] >= 1 and "{image_id}" in e["image_file"]

def test_embedding_meta_is_json_normalised():
    meta = embedding_meta("a", "W", {"crop": 224, "mean": (0.5, 0.5, 0.5)})
    assert meta == {"arch": "a", "weights": "W", "crop": 224, "mean": [0.5, 0.5, 0.5]}

def test_preprocessing_from_weights():
    pytest.importorskip("torchvision")
    from facade.model.embeddings import preprocessing
    p = preprocessing("efficientnet_b0")                       # no download, only metadata
    assert (p["resize"], p["crop"], p["interpolation"]) == (256, 224, "bicubic")
    assert preprocessing("efficientnet_b0", crop=448)["resize"] == 512
    assert preprocessing("resnet50")["interpolation"] == "bilinear"

def test_backbone_returns_feature_vectors():
    pytest.importorskip("torchvision")
    from facade.model.embeddings import build_backbone, make_transform, torch_embedder
    model = build_backbone("efficientnet_b0", weights=None)   # no download
    embed = torch_embedder(model, make_transform(256, 224, [0.5] * 3, [0.5] * 3, "bicubic"))
    out = embed([Image.new("RGB", (1024, 768)), Image.new("RGB", (1024, 576))])
    assert out.shape == (2, 1280)


def test_finetune_run_name():
    assert finetune_run_name("efficientnet_b0", 224) == "ft_efficientnet_b0_224"
