"""技巧（Gikou）の実現確率モデル（probability.bin）.

選択率の計算には、実現確率の重みのほかに次の2つが必要になる。
  - progress.bin: 進行度。重みは序盤・中盤・終盤の内分で持っている
  - params.bin  : 駒の価値。駒交換の損得（SEE）を特徴に使う
どちらも技巧の配布物では probability.bin と同じフォルダにあるので、既定ではそこから読む。
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from pathlib import Path

from ..build_gikou import HELPER
from ..game import Game
from .base import Policy, PolicyError

# 技巧の配布物とソースコードでの名前は probability.bin
WEIGHT_NAMES = ("probability.bin", "move_probability.bin")


class GikouPolicy(Policy):
    kind = "gikou"
    default_name = "技巧"
    options = frozenset({"progress", "params", "helper"})

    def __init__(
        self,
        path: str | Path,
        *,
        name: str | None = None,
        temperature: float = 1.0,
        progress: str | Path | None = None,
        params: str | Path | None = None,
        helper: str | Path | None = None,
    ):
        super().__init__(name=name, temperature=temperature)
        self._process: subprocess.Popen | None = None
        path = Path(path)
        weights = next((path / n for n in WEIGHT_NAMES if (path / n).is_file()), path)
        if not weights.is_file():
            raise PolicyError(
                f"技巧の実現確率ファイル（{' または '.join(WEIGHT_NAMES)}）がありません: {path}"
            )
        files = {"probability": weights, "progress": Path(progress or weights.with_name("progress.bin"))}
        if not files["progress"].is_file():
            raise PolicyError(
                f"技巧の進行度ファイルがありません: {files['progress']}\n"
                "実現確率の重みは進行度で内分されるため、progress.bin も必要です。"
                f"{weights.name} と同じフォルダに置くか、設定の progress で場所を指定してください"
            )
        if params or weights.with_name("params.bin").is_file():
            files["params"] = Path(params or weights.with_name("params.bin"))
        else:
            self.notes.append("params.bin が無いため、駒の価値は技巧2（v2.0.2）配布版の値を使用")
        self._files = files
        self.source = str(weights)

        helper = Path(helper or HELPER)
        if not helper.is_file():
            raise PolicyError(
                f"技巧の補助プログラムがありません: {helper}\n"
                "先に policy-tree build-gikou --source <技巧のリポジトリ> を実行してください"
            )
        self._process = subprocess.Popen(
            [str(helper.resolve()), *(str(f.resolve()) for f in files.values())],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            encoding="utf-8",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._receive()

    def _infer(self, games: Sequence[Game]) -> list[dict[str, float]]:
        return [_without_pawn_drop_mates(game, self._request(game)["moves"]) for game in games]

    def _request(self, game: Game) -> dict:
        if self._process is None:
            raise PolicyError(f"{self.name}: すでに終了しています")
        try:
            self._process.stdin.write(game.usi_position() + "\n")
            self._process.stdin.flush()
        except OSError as error:
            self.close()
            raise PolicyError(f"{self.name}: 補助プログラムに接続できません（{error}）") from error
        return self._receive()

    def _receive(self) -> dict:
        line = self._process.stdout.readline()
        if not line:
            code = self._process.wait()
            self.close()
            raise PolicyError(f"{self.name}: 補助プログラムが異常終了しました（終了コード {code}）")
        reply = json.loads(line)
        error = reply.get("error")
        if error in ("open", "read", "size"):
            self.close()
            path = self._files[reply["file"]]
            detail = (
                f"サイズが合いません（{reply['actual']:,} バイト。このソースコードの技巧では "
                f"{reply['expected']:,} バイト）"
                if error == "size"
                else "読み込めません"
            )
            raise PolicyError(f"{path}: {detail}")
        if error:
            raise PolicyError(f"{self.name}: 補助プログラムのエラー: {error}")
        return reply

    def close(self) -> None:
        if self._process is not None:
            process, self._process = self._process, None
            try:
                process.stdin.close()
            except OSError:
                pass  # すでに終了している
            process.wait()
            process.stdout.close()


def _without_pawn_drop_mates(game: Game, probabilities: dict[str, float]) -> dict[str, float]:
    """打ち歩詰めの手を除く（技巧は指し手の生成では除かず、探索の中で反則負けとして扱っている）."""
    legal = {u: p for u, p in probabilities.items() if not u.startswith("P*") or u in game.legal_moves}
    if len(legal) == len(probabilities):
        return probabilities
    total = sum(legal.values())
    return {usi: p / total for usi, p in legal.items()}
