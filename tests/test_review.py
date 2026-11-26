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