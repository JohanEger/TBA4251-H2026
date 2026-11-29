import pandas as pd
import pytest

from facade.evaluate.attrition import attrition_table, last_step

B = "bygningsnummer"


def steps():
    labelled = pd.DataFrame({B: ["1", "2", "3", "4"], "label": ["timber", "timber", "render", "masonry"]})
    candidates = pd.DataFrame({B: ["1", "1", "2", "3"], "label": ["timber", "timber", "timber", "render"],
                               "image_id": ["a", "b", "c", "d"]})
    kept = pd.DataFrame({B: ["1", "3"], "label": ["timber", "render"], "image_id": ["a", "d"]})
    return {"labelled": labelled, "candidates": candidates, "kept": kept}


def test_attrition_table_counts_and_shares():
    t = attrition_table(steps())
    assert t.loc["labelled", "buildings"] == 4
    assert t.loc["candidates", "timber buildings"] == 2 and t.loc["candidates", "timber images"] == 3
    assert t.loc["kept", "buildings"] == 2 and t.loc["kept", "images"] == 2
    assert t.loc["kept", "timber kept"] == pytest.approx(0.5)
    assert t.loc["kept", "masonry kept"] == pytest.approx(0.0)
    assert t.loc["kept", "kept"] == pytest.approx(0.5)
    assert pd.isna(t.loc["labelled", "images"])  # no images counted for the first step


def test_last_step():
    reached = last_step(steps())
    assert reached.to_dict() == {"1": "kept", "2": "candidates", "3": "kept", "4": "labelled"}


def test_last_step_ignores_buildings_that_skip_a_step():
    s = steps()
    s["kept"] = pd.concat([s["kept"], pd.DataFrame({B: ["4"], "label": ["masonry"], "image_id": ["z"]})])
    assert last_step(s)["4"] == "labelled"  # not in candidates, so it cannot reach kept
