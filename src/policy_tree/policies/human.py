"""shogi-human-policy の人間方策（manifest.json と policy.safetensors）."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ..game import Game
from .base import Policy, PolicyError, require

_INSTALL = "pip install git+https://github.com/yjbg9201/shogi-human-policy"


class HumanPolicy(Policy):
    kind = "human"
    default_name = "人間"
    options = frozenset({"device", "black_rating", "white_rating", "black_time", "white_time"})

    def __init__(
        self,
        path: str | Path,
        *,
        name: str | None = None,
        temperature: float = 1.0,
        device: str = "cpu",
        black_rating: float | None = None,
        white_rating: float | None = None,
        black_time: float | None = None,
        white_time: float | None = None,
    ):
        ratings = _pair("レーティング", black_rating, white_rating)
        if name is None and ratings:
            name = f"{self.default_name}R" + "/".join(dict.fromkeys(f"{r:g}" for r in ratings))
        super().__init__(name=name, temperature=temperature)
        package = require("shogi_human_policy", _INSTALL)
        path = Path(path)
        directory = path if path.is_dir() else path.parent
        for file in ("manifest.json", "policy.safetensors"):
            if not (directory / file).is_file():
                raise PolicyError(f"{file} がありません: {directory}")
        try:
            self._model = package.PolicyModel.from_directory(directory, device=device)
            times = _pair("残り時間", black_time, white_time)
            # 条件は (手番側, 相手側) の順で渡す
            self._conditions = {
                True: package.Conditions(ratings=ratings, clocks=times),
                False: package.Conditions(ratings=ratings and ratings[::-1], clocks=times and times[::-1]),
            }
        except (ValueError, OSError, KeyError, RuntimeError) as error:
            raise PolicyError(f"人間方策を読み込めません: {directory}（{error}）") from error
        self._position = package.Position
        self.source = str(directory)

    def _infer(self, games: Sequence[Game]) -> list[dict[str, float]]:
        predictions = self._model.predict_batch(
            [self._position(game.initial_sfen, game.moves) for game in games],
            [self._conditions[game.black_to_move] for game in games],
        )
        return [{move.usi: move.probability for move in p.moves} for p in predictions]


def _pair(label: str, black: float | None, white: float | None) -> tuple[float, float] | None:
    if (black is None) != (white is None):
        raise PolicyError(f"{label}は先手・後手の両方を指定するか、両方とも省略してください")
    return None if black is None else (black, white)
