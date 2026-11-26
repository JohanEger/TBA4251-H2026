import numpy as np
import pytest

from facade.config import load_config
from facade.imagery.scene import (category_indices, clean_state_dict, decide,
                                  read_categories, summarise)


def test_read_categories_orders_by_index(tmp_path):
    f = tmp_path / "cats.txt"
    f.write_text("/s/street 2\n/a/alley 0\n/b/building_facade 1\n\n", encoding="utf-8")
    assert read_categories(f) == ["alley", "building_facade", "street"]


def test_category_indices_and_unknown_names():
    cats = ["alley", "building_facade", "forest_path", "street"]
    assert category_indices(cats, ["street", "alley"]).tolist() == [3, 0]
    with pytest.raises(ValueError, match="castle"):
        category_indices(cats, ["street", "castle"])


def test_summarise_building_score_and_top_categories():
    cats = ["alley", "building_facade", "forest_path", "street"]
    probs = np.array([[0.1, 0.6, 0.2, 0.1],
                      [0.05, 0.05, 0.8, 0.1]])
    out = summarise(probs, cats, category_indices(cats, ["building_facade", "street", "alley"]), top_k=2)
    assert out["building_score"].tolist() == pytest.approx([0.8, 0.2])
    assert out["top1"].tolist() == ["building_facade", "forest_path"]
    assert out["top1_p"].tolist() == pytest.approx([0.6, 0.8])
    assert out["top2"].tolist() == ["forest_path", "street"]


def test_decide_threshold_is_inclusive():
    assert decide([0.49, 0.5, 0.9], 0.5).tolist() == [False, True, True]


def test_clean_state_dict_strips_dataparallel_prefix():
    ckpt = {"epoch": 90, "state_dict": {"module.conv1.weight": 1, "module.fc.bias": 2}}
    assert clean_state_dict(ckpt) == {"conv1.weight": 1, "fc.bias": 2}
    assert clean_state_dict({"fc.bias": 2}) == {"fc.bias": 2}


def test_project_config_scene_filter():
    cfg = load_config()
    sf = cfg["scene_filter"]
    cats = read_categories(cfg.path("places365_categories"))
    assert len(cats) == 365
    category_indices(cats, sf["building_categories"])  # raises on typos
    assert len(set(sf["building_categories"])) == len(sf["building_categories"])
    assert 0 < sf["threshold"] < 1