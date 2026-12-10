import pytest

from labmind.config import (
    ConfigError,
    apply_overrides,
    config_hash,
    diff_configs,
    dump_yaml,
    flatten,
    load_config,
    loads_yaml,
)


def write(path, text):
    path.write_text(text)
    return path


def test_scientific_notation_loads_as_float():
    assert loads_yaml("lr: 1e-3")["lr"] == pytest.approx(1e-3)
    assert isinstance(loads_yaml("lr: 1e-3")["lr"], float)
    assert isinstance(loads_yaml("x: 5e2")["x"], float)


def test_extends_chain_and_list_replacement(tmp_path):
    write(tmp_path / "a.yaml", "model: {widths: [300, 300], act: tanh}\noptim: {lr: 0.05}\n")
    write(tmp_path / "b.yaml", "extends: a.yaml\nmodel: {widths: [512]}\n")
    write(tmp_path / "c.yaml", "extends: b.yaml\noptim: {lr: 1e-3}\n")
    cfg = load_config(tmp_path / "c.yaml")
    assert cfg["model"] == {"widths": [512], "act": "tanh"}
    assert cfg["optim"]["lr"] == pytest.approx(1e-3)


def test_circular_extends(tmp_path):
    write(tmp_path / "a.yaml", "extends: b.yaml\n")
    write(tmp_path / "b.yaml", "extends: a.yaml\n")
    with pytest.raises(ConfigError, match="circular"):
        load_config(tmp_path / "a.yaml")


def test_overrides_set_add_delete_and_suggest():
    cfg = {"optim": {"lr": 0.1, "momentum": 0.9}, "model": {"widths": [4]}}
    out = apply_overrides(cfg, ["optim.lr=1e-3", "+optim.nesterov=true", "~optim.momentum", "model.widths=[8,8]"])
    assert out == {"optim": {"lr": 1e-3, "nesterov": True}, "model": {"widths": [8, 8]}}
    assert cfg["optim"]["lr"] == 0.1  # input untouched
    with pytest.raises(ConfigError, match="Did you mean: optim.lr"):
        apply_overrides(cfg, ["optim.lrr=0.2"])
    with pytest.raises(ConfigError, match="key=value"):
        apply_overrides(cfg, ["optim.lr"])


def test_hash_ignores_non_semantic_keys():
    base = {"experiment": {"name": "a"}, "seed": 1, "model": {"w": 4}, "runtime": {"device": "mps"}}
    other = {"experiment": {"name": "b"}, "seed": 2, "model": {"w": 4}, "runtime": {"device": "cpu"},
             "benchmark": "x:y"}
    assert config_hash(base) == config_hash(other)
    assert config_hash(base) != config_hash({**base, "model": {"w": 5}})
    # key order does not matter
    assert config_hash({"model": {"a": 1, "b": 2}}) == config_hash({"model": {"b": 2, "a": 1}})


def test_flatten_and_diff():
    a = {"model": {"w": 4, "act": "tanh"}, "seed": 1}
    b = {"model": {"w": 8, "act": "tanh"}, "seed": 2}
    assert flatten(a) == {"model.w": 4, "model.act": "tanh", "seed": 1}
    assert diff_configs([a, b]) == {"model.w": [4, 8]}


def test_dump_roundtrip():
    cfg = {"model": {"widths": [300, 300, 300], "lr": 1e-05}, "name": "x"}
    assert loads_yaml(dump_yaml(cfg)) == cfg
