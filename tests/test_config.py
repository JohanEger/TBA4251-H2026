import pytest

from facade.config import PROJECT_ROOT, building_id_field, get_secret, load_config


def test_paths_resolve_from_project_root(tmp_path, monkeypatch):
    # Run the test in a temporary directory to ensure that paths are resolved from the project root
    monkeypatch.chdir(tmp_path)
    cfg = load_config()
    assert cfg.path("sefrak") == PROJECT_ROOT /  "data" / "raw" / "sefrak.geojson"
    assert cfg.path("aoi").is_absolute()

def test_unknown_path_key_gives_clear_error():
    with pytest.raises(KeyError, match="No path named"):
        load_config().path("does_not_exist")


def test_get_secret_reads_environment(monkeypatch):
    monkeypatch.setenv("FACADE_TEST_TOKEN", "abc123")
    assert get_secret("FACADE_TEST_TOKEN") == "abc123"


def test_missing_secret_explains_fix(monkeypatch):
    monkeypatch.delenv("FACADE_TEST_MISSING", raising=False)
    with pytest.raises(RuntimeError, match=r"\.env\.example"):
        get_secret("FACADE_TEST_MISSING")


def test_building_id_field_from_config():
    assert building_id_field() == load_config()["sefrak"]["building_id_field"]
