import numpy as np
import pandas as pd
import pytest

from facade.evaluate.errors import (add_image_metadata, confident, error_rates, error_source,
                                    label_check_table, prob_of_pred, to_binary, wilson)

B = "bygningsnummer"


def test_to_binary():
    out = to_binary(pd.Series(["timber", "render", "masonry", "cannot_tell"]))
    assert out.tolist()[:3] == ["timber", "non-timber", "non-timber"] and pd.isna(out.iloc[3])


def test_wilson():
    lo, hi = wilson([0, 5], [10, 10])
    assert lo[0] == pytest.approx(0) and 0 < hi[0] < 0.35
    assert lo[1] < 0.5 < hi[1] and lo[1] == pytest.approx(1 - hi[1])


def test_error_rates():
    df = pd.DataFrame({"g": ["a", "a", "b", "b", "b"], "wrong": [True, False, False, False, True]})
    out = error_rates(df, "g")
    assert out["n"].tolist() == [2, 3] and out["errors"].tolist() == [1, 1]
    assert out.loc["a", "rate"] == 0.5
    assert (out["low"] <= out["rate"]).all() and (out["rate"] <= out["high"]).all()


def test_add_image_metadata():
    images = pd.DataFrame({"image_id": ["1", "2"], "pred": ["timber", "timber"]})
    meta = pd.DataFrame({"image_id": [2, 1], "camera_type": ["fisheye", "perspective"],
                         "distance_m": [10.0, 20.0], "angle_deg": [5.0, 30.0],
                         "captured": ["2006-06-17 12:19:24.000", "2021-07-23 15:21:20.625"],
                         "username": ["a", "b"], "image_url": ["u2", "u1"]})
    out = add_image_metadata(images, meta)
    assert out["year"].tolist() == [2021, 2006]
    assert out["camera_type"].tolist() == ["perspective", "fisheye"]


def buildings():
    return pd.DataFrame({B: ["1", "2", "3", "4", "5"],
                         "true": ["timber", "timber", "non-timber", "non-timber", "timber"],
                         "pred": ["timber", "non-timber", "timber", "timber", "non-timber"],
                         "p_non-timber": [0.1, 0.9, 0.2, 0.4, 0.6],
                         "p_timber": [0.9, 0.1, 0.8, 0.6, 0.4]})


def test_label_check_and_error_source():
    check = pd.DataFrame({B: [1, 2, 3, 4], "visible": ["timber", "render", "masonry", "cannot_tell"],
                          "note": [None, "mixed, rendered ground floor", None, None]})
    t = label_check_table(buildings(), check, B).set_index(B)
    assert len(t) == 4                                            # building 5 not checked
    assert t.loc["2", "visible"] == "non-timber" and t.loc["2", "mixed"]
    assert t.loc["1", "label_agrees"] and not t.loc["2", "label_agrees"]
    assert pd.isna(t.loc["4", "model_vs_visible"])
    assert t["label_agrees"].sum() == 2 and t["model_vs_visible"].sum() == 2   # missing is skipped
    assert error_source(t).to_dict() == {"2": "label error", "3": "model error", "4": "cannot tell"}


def test_confident_and_prob_of_pred():
    b = buildings()
    assert prob_of_pred(b).tolist() == [0.9, 0.9, 0.8, 0.6, 0.6]
    wrong = confident(b, n=1)
    assert wrong[B].tolist() == ["3", "2"]                       # per SEFRAK class, most confident
    assert confident(b, n=2, correct=True)[B].tolist() == ["1"]