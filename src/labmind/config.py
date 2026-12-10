"""Config files: YAML with ``extends``, dotted overrides, hashing and diffs.

A config is a plain nested dict. labmind relies on four conventions:

``experiment.name``
    Names the experiment; runs live in ``<runs>/<experiment.name>/``.
``seed``
    The random seed. Part of the run id, not of the config hash.
``runtime.*``
    Settings that do not change results (device, logging and checkpoint
    cadence, wall-clock budget). Excluded from the hash, so a run can be
    resumed on another device or with another log interval.
``benchmark``
    Which published result the run is compared against. Excluded from the hash.

Everything else is semantic: changing it changes the hash, so a different
configuration never resumes, overwrites or is mistaken for another run.

Overrides follow a small grammar (``key=value`` must name an existing key, so
a typo such as ``optim.learnig_rate=1e-3`` fails loudly instead of silently
adding an unused key)::

    optim.lr=1e-3            set an existing key (value parsed as YAML)
    +model.residual=true     add a key that the config does not have yet
    ~data.train_limit        delete a key
"""

from __future__ import annotations

import copy
import difflib
import re
from pathlib import Path
from typing import Any, Iterable

import yaml

from labmind.util import canonical_json, short_hash

NON_SEMANTIC_KEYS = ("experiment", "seed", "runtime", "benchmark")


class ConfigError(ValueError):
    """A config file or override could not be applied."""


class _Loader(yaml.SafeLoader):
    """SafeLoader without two YAML 1.1 traps.

    * ``1e-3`` is a float. PyYAML follows YAML 1.1, where a float needs a dot
      (``1.0e-3``); ``1e-3`` silently loads as the *string* "1e-3", which then
      breaks an optimizer far from the config file.
    * ``24:00:00`` stays a string. YAML 1.1 reads colon-separated digits as a
      base-60 number (86400), which turns a Slurm time limit of one day into
      sixty (Slurm reads a bare number as minutes). YAML 1.2 dropped base 60.
    """


_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(
        r"""^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
        |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
        |\.[0-9_]+(?:[eE][-+]?[0-9]+)?
        |[-+]?\.(?:inf|Inf|INF)
        |\.(?:nan|NaN|NAN))$""",
        re.X,
    ),
    list("-+0123456789."),
)


# Drop the base-60 int and float forms; re-add ints in their other notations.
_Loader.yaml_implicit_resolvers = {
    first: [(tag, rx) for tag, rx in items
            if not (tag in ("tag:yaml.org,2002:int", "tag:yaml.org,2002:float") and "(?::" in rx.pattern)]
    for first, items in _Loader.yaml_implicit_resolvers.items()
}
_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:int",
    re.compile(
        r"""^(?:[-+]?0b[0-1_]+
        |[-+]?0[0-7_]+
        |[-+]?(?:0|[1-9][0-9_]*)
        |[-+]?0x[0-9a-fA-F_]+)$""",
        re.X,
    ),
    list("-+0123456789"),
)


class _Dumper(yaml.SafeDumper):
    pass


def _represent_list(dumper: yaml.SafeDumper, data: list) -> yaml.Node:
    # Short lists of scalars read best inline: widths: [300, 300, 300]
    flow = len(data) <= 12 and all(isinstance(x, (int, float, str, bool)) or x is None for x in data)
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=flow)


_Dumper.add_representer(list, _represent_list)


def load_yaml(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as fh:
        return yaml.load(fh, Loader=_Loader)


def loads_yaml(text: str) -> Any:
    return yaml.load(text, Loader=_Loader)


def dump_yaml(obj: Any, path: str | Path | None = None) -> str:
    text = yaml.dump(obj, Dumper=_Dumper, sort_keys=False, default_flow_style=False, allow_unicode=True)
    if path is not None:
        from labmind.util import atomic_write_text

        atomic_write_text(path, text)
    return text


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base``.

    Dicts merge key by key; any other value (lists included) replaces.
    """
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _load_with_extends(path: Path, stack: tuple[Path, ...]) -> dict:
    path = path.resolve()
    if path in stack:
        chain = " -> ".join(str(p) for p in stack + (path,))
        raise ConfigError(f"circular 'extends': {chain}")
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    data = load_yaml(path)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping, got {type(data).__name__}")
    parents = data.pop("extends", None)
    if parents is None:
        return data
    if isinstance(parents, str):
        parents = [parents]
    merged: dict = {}
    for parent in parents:
        merged = deep_merge(merged, _load_with_extends(path.parent / parent, stack + (path,)))
    return deep_merge(merged, data)


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> dict:
    """Load a YAML config, resolve ``extends`` chains, then apply overrides."""
    cfg = _load_with_extends(Path(path), ())
    return apply_overrides(cfg, overrides)


def parse_value(text: str) -> Any:
    """Parse an override value as YAML (``1e-3`` -> float, ``[1,2]`` -> list)."""
    try:
        return loads_yaml(text)
    except yaml.YAMLError:
        return text


def get_path(cfg: dict, dotted: str, default: Any = None) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def has_path(cfg: dict, dotted: str) -> bool:
    sentinel = object()
    return get_path(cfg, dotted, sentinel) is not sentinel


def set_path(cfg: dict, dotted: str, value: Any, create: bool = True) -> None:
    parts = dotted.split(".")
    node = cfg
    for part in parts[:-1]:
        if part not in node or not isinstance(node[part], dict):
            if not create:
                raise ConfigError(f"no such key: {dotted}")
            node[part] = {}
        node = node[part]
    node[parts[-1]] = value


def del_path(cfg: dict, dotted: str) -> None:
    parts = dotted.split(".")
    node = cfg
    for part in parts[:-1]:
        node = node.get(part) if isinstance(node, dict) else None
        if node is None:
            raise ConfigError(f"no such key to delete: {dotted}")
    if not isinstance(node, dict) or parts[-1] not in node:
        raise ConfigError(f"no such key to delete: {dotted}")
    del node[parts[-1]]


def _suggest(cfg: dict, dotted: str) -> str:
    keys = list(flatten(cfg, leaves_only=False).keys())
    close = difflib.get_close_matches(dotted, keys, n=3, cutoff=0.6)
    return f" Did you mean: {', '.join(close)}?" if close else ""


def apply_overrides(cfg: dict, overrides: Iterable[str]) -> dict:
    """Apply ``key=value`` / ``+key=value`` / ``~key`` overrides to a copy of ``cfg``."""
    out = copy.deepcopy(cfg)
    for raw in overrides:
        item = raw.strip()
        if not item:
            continue
        if item.startswith("~"):
            del_path(out, item[1:])
            continue
        if "=" not in item:
            raise ConfigError(f"override {raw!r} must look like key=value, +key=value or ~key")
        key, value = item.split("=", 1)
        key = key.strip()
        add = key.startswith("+")
        key = key.lstrip("+")
        if not key or any(not p for p in key.split(".")):
            raise ConfigError(f"bad key in override {raw!r}")
        if not add and not has_path(out, key):
            raise ConfigError(
                f"override {raw!r}: key '{key}' is not in the config (use +{key}=... to add it)."
                + _suggest(out, key)
            )
        set_path(out, key, parse_value(value))
    return out


def flatten(cfg: dict, prefix: str = "", leaves_only: bool = True) -> dict[str, Any]:
    """Flatten nested dicts to dotted keys; lists are kept as leaf values."""
    out: dict[str, Any] = {}
    for key, value in cfg.items():
        dotted = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict) and value:
            if not leaves_only:
                out[dotted] = value
            out.update(flatten(value, dotted, leaves_only))
        else:
            out[dotted] = value
    return out


def semantic_part(cfg: dict) -> dict:
    return {k: v for k, v in cfg.items() if k not in NON_SEMANTIC_KEYS}


def config_hash(cfg: dict, n: int = 10) -> str:
    """Hash of the semantic part of a config (see module docstring)."""
    return short_hash(semantic_part(cfg), n)


def diff_configs(cfgs: list[dict], include_non_semantic: bool = False) -> dict[str, list[Any]]:
    """Dotted keys whose values differ across ``cfgs``, with each config's value."""
    flats = [flatten(c if include_non_semantic else semantic_part(c)) for c in cfgs]
    keys: list[str] = []
    for flat in flats:
        for k in flat:
            if k not in keys:
                keys.append(k)
    missing = object()
    diffs: dict[str, list[Any]] = {}
    for key in keys:
        values = [flat.get(key, missing) for flat in flats]
        canon = {canonical_json(v) if v is not missing else "<missing>" for v in values}
        if len(canon) > 1:
            diffs[key] = [None if v is missing else v for v in values]
    return diffs


def format_value(value: Any, max_len: int = 40) -> str:
    if isinstance(value, float):
        text = f"{value:g}"
    elif isinstance(value, (list, dict)):
        text = canonical_json(value).replace(",", ", ")
    else:
        text = str(value)
    return text if len(text) <= max_len else text[: max_len - 1] + "…"
