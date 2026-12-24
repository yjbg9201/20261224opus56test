"""方策モデルの読み込み（種別はファイルから自動判別する）."""

from __future__ import annotations

from pathlib import Path

from .base import Policy, PolicyError
from .dlshogi import DlshogiPolicy
from .gikou import WEIGHT_NAMES, GikouPolicy
from .human import HumanPolicy

KINDS: dict[str, type[Policy]] = {c.kind: c for c in (GikouPolicy, DlshogiPolicy, HumanPolicy)}

__all__ = ["KINDS", "Policy", "PolicyError", "detect_kind", "load_policy"]


def detect_kind(path: str | Path) -> str:
    """モデルのファイルまたはフォルダから、gikou / dlshogi / human を見分ける."""
    path = Path(path)
    if path.is_dir():
        if (path / "manifest.json").is_file() or (path / "policy.safetensors").is_file():
            return "human"
        if any((path / name).is_file() for name in WEIGHT_NAMES):
            return "gikou"
        if (path / "model.onnx").is_file():
            return "dlshogi"
    elif path.is_file():
        by_suffix = {".onnx": "dlshogi", ".bin": "gikou", ".safetensors": "human", ".json": "human"}
        if kind := by_suffix.get(path.suffix.lower()):
            return kind
    else:
        raise PolicyError(f"モデルがありません: {path}")
    raise PolicyError(
        f"モデルの種別を判別できません: {path}\n"
        f"技巧は {' / '.join(WEIGHT_NAMES)}、dlshogi は .onnx ファイル（フォルダなら model.onnx）、"
        "人間方策は manifest.json と policy.safetensors のあるフォルダを指定してください"
    )


def load_policy(
    path: str | Path, *, kind: str | None = None, name: str | None = None, temperature: float = 1.0, **options
) -> Policy:
    """モデルを読み込む。options は種別ごとの追加設定（各クラスの引数を参照）."""
    kind = kind or detect_kind(path)
    if kind not in KINDS:
        raise PolicyError(f"kind は {' / '.join(KINDS)} のどれかにしてください: {kind}")
    if unknown := options.keys() - KINDS[kind].options:
        raise PolicyError(
            f"{kind} では使えない設定です: {', '.join(sorted(unknown))}"
            f"（使える設定: {', '.join(sorted(KINDS[kind].options))}）"
        )
    return KINDS[kind](path, name=name, temperature=temperature, **options)
