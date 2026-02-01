import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import Config


@pytest.fixture
def tmp_dir(tmp_path):
    return tmp_path


def test_defaults():
    c = Config()
    assert c.hidden_dim == 12
    assert c.n_layers == 1
    assert c.bias is False
    assert c.n_features == 8  # new vol features
    assert c.seq_len == 10
    assert c.task == "volatility"


def test_n_features_matches_feature_list():
    c = Config(features=["ret_1", "ret_5"])
    assert c.n_features == 2


def test_run_dir():
    c = Config(run_name="test_run", runs_dir="my_runs")
    assert c.run_dir == Path("my_runs/test_run")


def test_save_and_load(tmp_dir):
    c = Config(hidden_dim=24, n_layers=2, bias=True, run_name="roundtrip")
    path = tmp_dir / "config.json"
    c.save(path)

    loaded = Config.load(path)
    assert loaded.hidden_dim == 24
    assert loaded.n_layers == 2
    assert loaded.bias is True
    assert loaded.run_name == "roundtrip"


def test_save_creates_parent_dirs(tmp_dir):
    c = Config(run_name="nested")
    path = tmp_dir / "a" / "b" / "config.json"
    c.save(path)
    assert path.exists()


def test_to_dict():
    c = Config(hidden_dim=8)
    d = c.to_dict()
    assert isinstance(d, dict)
    assert d["hidden_dim"] == 8
    assert "features" in d


def test_serialization_roundtrip_json(tmp_dir):
    c = Config(features=["ret_1", "spread"], lr=0.01, seed=123)
    path = tmp_dir / "config.json"
    c.save(path)
    with open(path) as f:
        raw = json.load(f)
    assert raw["features"] == ["ret_1", "spread"]
    assert raw["lr"] == 0.01
    assert raw["seed"] == 123
