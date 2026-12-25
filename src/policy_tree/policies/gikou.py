"""技巧（Gikou）の実現確率モデル（probability.bin）.

必要なファイルは probability.bin だけ。重みは序盤・中盤・終盤の内分で持っているので進行度も必要になるが、
技巧の進行度ファイル（progress.bin）がなければ近似式で求める。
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
    options = frozenset({"progress", "helper"})

    def __init__(
        self,
        path: str | Path,
        *,
        name: str | None = None,
        temperature: float = 1.0,
        progress: str | Path | None = None,
        helper: str | Path | None = None,
    ):
        """progress: 進行度ファイル。省略すると path と同じフォルダの progress.bin を探す."""
        super().__init__(name=name, temperature=temperature)
        self._process: subprocess.Popen | None = None
        path = Path(path)
        weights = next((path / n for n in WEIGHT_NAMES if (path / n).is_file()), path)
        if not weights.is_file():
            raise PolicyError(
                f"技巧の実現確率ファイル（{' または '.join(WEIGHT_NAMES)}）がありません: {path}"
            )
        files = {"probability": weights}
        if progress or weights.with_name("progress.bin").is_file():
            files["progress"] = Path(progress or weights.with_name("progress.bin"))
        else:
            self.notes.append("進行度は近似値（同じフォルダに progress.bin を置くと、技巧と同じ値になる）")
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
            raise PolicyError(
                f"{self.name}: 補助プログラムが異常終了しました（終了コード {code}）\n"
                "本ツールや技巧を更新した後なら、policy-tree build-gikou をやり直してください"
            )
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
