"""設定ファイル（TOML）の読み込み."""

from __future__ import annotations

import os.path
import tomllib
from pathlib import Path

DEFAULT_PATH = Path("policy_tree.toml")

_NUMBER = (int, float)
_KEYS: dict[str, dict[str, type | tuple[type, ...]]] = {
    "tree": {"depth": int, "width": (int, list), "min_prob": _NUMBER, "top": int},
    "engine": {
        "path": str,
        "args": list,
        "options": dict,
        "time": _NUMBER,
        "nodes": int,
        "depth": int,
        "scale": _NUMBER,
    },
    "policy": {
        "path": str,
        "kind": str,
        "name": str,
        "temperature": _NUMBER,
        # 技巧
        "progress": str,
        "params": str,
        "helper": str,
        # dlshogi、人間方策
        "device": str,
        # 人間方策
        "black_rating": _NUMBER,
        "white_rating": _NUMBER,
        "black_time": _NUMBER,
        "white_time": _NUMBER,
    },
}
_PATH_KEYS = ("path", "progress", "params", "helper")


class ConfigError(ValueError):
    """設定の内容が正しくないときのエラー."""


def load_config(path: str | Path) -> dict:
    """設定を読み、{"tree": {...}, "engine": {...}, "policy": [{...}, ...]} の形で返す.

    ファイルの場所（path など）は、設定ファイルのあるフォルダを基準にした相対パスで書ける。
    """
    path = Path(path)
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except OSError as error:
        raise ConfigError(f"設定ファイルを読み込めません: {path}（{error.strerror}）") from error
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise ConfigError(f"設定ファイルの書式が正しくありません: {path}（{error}）") from error

    config = {
        "tree": data.pop("tree", {}),
        "engine": data.pop("engine", {}),
        "policy": data.pop("policy", []),
    }
    if data:
        raise ConfigError(f"{path}: 知らない項目です: {', '.join(data)}（使える項目: {', '.join(_KEYS)}）")
    if not isinstance(config["policy"], list):
        raise ConfigError(f"{path}: 方策は [policy] ではなく [[policy]] と書いてください")
    _check(path, "tree", config["tree"])
    _check(path, "engine", config["engine"])
    for table in config["policy"]:
        _check(path, "policy", table)
        if "path" not in table:
            raise ConfigError(f"{path}: policy には path（モデルの場所）が必要です")
    return config


def _check(path: Path, section: str, table: dict) -> None:
    """項目名と値の型を検査し、ファイルの場所を設定ファイル基準のパスに直す."""
    if not isinstance(table, dict):
        raise ConfigError(f"{path}: {section} は [{section}] の表として書いてください")
    allowed = _KEYS[section]
    for key, value in table.items():
        if key not in allowed:
            raise ConfigError(
                f"{path}: {section} に知らない項目があります: {key}（使える項目: {', '.join(allowed)}）"
            )
        if not isinstance(value, allowed[key]) or isinstance(value, bool):
            raise ConfigError(f"{path}: {section} の {key} の値が正しくありません: {value!r}")
        if key in _PATH_KEYS:
            table[key] = os.path.normpath(path.parent / Path(value).expanduser())
