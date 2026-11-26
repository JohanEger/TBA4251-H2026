import pandas as pd
import pytest

from facade.imagery.review import (agreement, append_rows, load_review, page_rows,
                                   parse_rejects, remove_rows, review_queue)


@pytest.mark.parametrize("text, expected", [
    ("0", set()), ("ok", set()), (" OK ", set()), ("3", {3}), ("3 7 12", {3, 7, 12}), ("3,7; 12", {3, 7, 12}),
    ("all", {1, 2, 3, 4, 5}), ("q", "quit"), ("U", "undo"),
])
def test_parse_rejects(text, expected):
    assert parse_rejects(text, 5 if text == "all" else 20) == expected


@pytest.mark.parametrize("text", ["", "  ", "21", "3 x", "-1"])
def test_parse_rejects_invalid(text):
    with pytest.raises(ValueError):
        parse_rejects(text, 20)


def test_review_round_trip_and_undo(tmp_path):
    path = tmp_path / "review.csv"
    images = pd.DataFrame({"image_id": ["a", "b", "c", "d"], "bnr": [2, 1, 1, 2], "rank": [1, 2, 1, 2]})

    queue = review_queue(images, load_review(path), "bnr")
    assert queue["image_id"].tolist() == ["c", "b", "a", "d"]  # grouped by building, rank order

    append_rows(path, page_rows(["c", "b"], {2}))
    review = load_review(path)
    assert review.set_index("image_id")["shows_facade"].to_dict() == {"c": True, "b": False}
    assert review_queue(images, review, "bnr")["image_id"].tolist() == ["a", "d"]

    append_rows(path, page_rows(["a", "d"], set()))
    remove_rows(path, ["a", "d"])
    assert sorted(load_review(path)["image_id"]) == ["b", "c"]


def test_agreement():
    out = agreement([True, True, False, False], [True, False, True, False])
    assert out["kept"] == 2
    assert out["kept that show facade (precision)"] == pytest.approx(0.5)
    assert out["facade images kept (recall)"] == pytest.approx(0.5)
    assert out["accuracy"] == pytest.approx(0.5)

def test_duplicate_judgements_keep_the_last(tmp_path):
    path = tmp_path / "review.csv"
    append_rows(path, page_rows(["a", "a", "b"], {2}))  # same image shown twice on a page
    review = load_review(path)
    assert review.set_index("image_id")["shows_facade"].to_dict() == {"a": False, "b": True}


def test_queue_shows_each_image_once(tmp_path):
    images = pd.DataFrame({"image_id": ["a", "a", "b"], "bnr": [1, 2, 1], "rank": [1, 1, 2]})
    assert review_queue(images, load_review(tmp_path / "none.csv"), "bnr")["image_id"].tolist() == ["a", "b"]


def test_one_building_per_image():
    from facade.imagery.review import one_building_per_image
    images = pd.DataFrame({
        "image_id": ["a", "a", "b", "b", "c"],
        "bnr": [1, 2, 1, 3, 4],
        "label": ["timber", "timber", "timber", "render", "masonry"],
        "angle_deg": [20, 5, 1, 2, 3],
        "distance_m": [10, 10, 10, 10, 10],
    })
    out, merged, dropped = one_building_per_image(images, "bnr")
    assert out.set_index("image_id")["bnr"].to_dict() == {"a": 2, "c": 4}  # a -> smaller angle, b dropped
    assert (merged, dropped) == (1, 1)