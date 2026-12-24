"""方策バックエンドの共通部分."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from importlib import import_module
from typing import ClassVar

from ..game import Game


class PolicyError(RuntimeError):
    """モデルを読み込めない、または推論できないときのエラー."""


class Policy(ABC):
    """局面を与えると、指し手ごとの選択率を返すモデル."""

    kind: ClassVar[str]
    default_name: ClassVar[str]
    # 種別ごとの追加設定（load_policy() に渡せるキーワード）
    options: ClassVar[frozenset[str]] = frozenset()

    def __init__(self, *, name: str | None = None, temperature: float = 1.0):
        if not (math.isfinite(temperature) and temperature > 0):
            raise PolicyError(f"temperature は正の数で指定してください: {temperature}")
        self.name = name or self.default_name
        self.temperature = temperature
        self.source = ""  # 読み込んだモデルの説明（レポート表示用）
        self.notes: list[str] = []  # 利用者に伝えるべき注意
        self._cache: dict[Game, dict[str, float]] = {}

    @abstractmethod
    def _infer(self, games: Sequence[Game]) -> list[dict[str, float]]:
        """各局面について、USI の指し手 → 温度1の選択率を返す."""

    def predict(self, games: Sequence[Game]) -> list[dict[str, float]]:
        """各局面の選択率を、高い順に並べて返す（合計は1。モデルが対象としない合法手は含まない）."""
        pending = [g for g in dict.fromkeys(games) if g not in self._cache]
        targets = [g for g in pending if g.legal_moves]
        self._cache.update((g, {}) for g in pending if not g.legal_moves)
        for game, raw in zip(targets, self._infer(targets) if targets else [], strict=True):
            self._cache[game] = self._normalize(game, raw)
        return [self._cache[g] for g in games]

    def _normalize(self, game: Game, raw: dict[str, float]) -> dict[str, float]:
        total = sum(raw.values())
        if not raw or not math.isfinite(total) or abs(total - 1) > 1e-3 or min(raw.values()) < 0:
            raise PolicyError(f"{self.name}: 選択率が確率になっていません（合計 {total}、局面 {game.sfen}）")
        if unknown := raw.keys() - set(game.legal_moves):
            raise PolicyError(f"{self.name}: 合法手でない手が返されました: {sorted(unknown)}")
        # softmax(z / T) は p^(1/T) を正規化したものに等しい
        powered = {usi: p ** (1 / self.temperature) for usi, p in raw.items()}
        total = sum(powered.values())
        return dict(sorted(((u, p / total) for u, p in powered.items()), key=lambda item: -item[1]))

    def close(self) -> None:  # noqa: B027 - 後始末が必要なモデルだけが実装する
        """外部プロセスなどを終了する."""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def require(module: str, install: str):
    """任意依存のモジュールを読み込む。無ければ導入方法を示す."""
    try:
        return import_module(module)
    except ImportError as error:
        raise PolicyError(f"{module} を読み込めません（{error}）。導入方法: {install}") from error
