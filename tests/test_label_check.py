import pandas as pd
import pytest

from facade.evaluate.label_check import (clear, disagreement, draw_sample, load_check,
                                         parse_material, record, wilson)


def buildings():
    return pd.DataFrame({
        "bygningsnummer": [str(i) for i in range(30)],
        "label": ["timber"] * 20 + ["render"] * 7 + ["masonry"] * 3,
    })


def test_draw_sample_is_stratified_and_reproducible():
    a = draw_sample(buildings(), {"timber": 5, "render": 4, "masonry": 10}, seed=1)
    b = draw_sample(buildings(), {"timber": 5, "render": 4, "masonry": 10}, seed=1)
    assert a["label"].value_counts().to_dict() == {"timber": 5, "render": 4, "masonry": 3}  # masonry taken whole
    assert a["bygningsnummer"].tolist() == b["bygningsnummer"].tolist()
    assert (a["visible"] == "").all()


@pytest.mark.parametrize("text, expected", [
    ("t", ("timber", "")), (" R ", ("render", "")), ("m", ("masonry", "")),
    ("o eternit plates", ("other", "eternit plates")), ("c too far", ("cannot_tell", "too far")),
    ("q", "quit"), ("U", "undo"),
])
def test_parse_material(text, expected):
    assert parse_material(text) == expected


@pytest.mark.parametrize("text", ["", "  ", "x", "timber"])
def test_parse_material_invalid(text):
    with pytest.raises(ValueError):
        parse_material(text)


def test_record_and_clear(tmp_path):
    path = tmp_path / "check.csv"
    draw_sample(buildings(), {"timber": 2, "render": 1, "masonry": 1}, seed=0).to_csv(path, index=False)
    first = load_check(path)["bygningsnummer"].iloc[0]
    record(path, first, "other", "metal sheets")
    row = load_check(path).set_index("bygningsnummer").loc[first]
    assert (row["visible"], row["note"]) == ("other", "metal sheets") and row["reviewed_at"]
    clear(path, first)
    row = load_check(path).set_index("bygningsnummer").loc[first]
    assert row["visible"] == "" and row["reviewed_at"] == ""


def test_wilson():
    p, lo, hi = wilson(5, 50)
    assert p == pytest.approx(0.1)
    assert lo == pytest.approx(0.0435, abs=1e-3) and hi == pytest.approx(0.2136, abs=1e-3)


def test_disagreement_per_class_and_weighted():
    check = pd.DataFrame({
        "label": ["timber"] * 4 + ["render"] * 4,
        "visible": ["timber", "timber", "render", "cannot_tell", "render", "timber", "timber", "other"],
    })
    out = disagreement(check, population=pd.Series({"timber": 300, "render": 100}))
    assert out.loc["timber", "judged"] == 3 and out.loc["timber", "disagree"] == 1
    assert out.loc["timber", "cannot tell"] == 1
    assert out.loc["render", "rate"] == pytest.approx(0.75)
    # weighted: timber rate 1/3 with weight 0.75, render rate 0.75 with weight 0.25
    assert out.loc["overall (weighted)", "rate"] == pytest.approx(0.75 * (1 / 3) + 0.25 * 0.75)