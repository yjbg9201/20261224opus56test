"""USI プロトコルの思考エンジンによる局面の評価."""

from __future__ import annotations

import math
import queue
import re
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import IO

from .game import Game

# 定跡にヒットすると、探索せずに評価値 0 などを返すエンジンがある。評価が目的なので定跡は使わない。
_BOOK_OPTIONS = ("OwnBook", "USI_OwnBook")
_OPTION_LINE = re.compile(r"option name (.+?) type (\w+)")
_STARTUP_TIMEOUT = 120.0  # 評価関数や推論エンジンの初期化に時間がかかることがある
_STOP_TIMEOUT = 15.0


class EngineError(RuntimeError):
    """エンジンを起動・操作できないときのエラー."""


class _Closed(Exception):
    """エンジンのプロセスが終了した."""


class _TimedOut(Exception):
    """エンジンの応答が時間内に来なかった."""


@dataclass(frozen=True)
class Evaluation:
    """局面の評価。符号と勝敗は、すべて先手から見た値.

    kind:
      "cp"         評価値（cp）
      "mate"       詰みを読み切り（winner が mate_in 手で詰ます。手数不明なら None）
      "mated"      詰み上がり（手番側に合法手がない）
      "repetition" 千日手
      "foul"       連続王手の千日手（winner は王手をかけられていた側）
      "declared"   入玉宣言勝ち
      "failed"     評価できなかった
    """

    kind: str
    cp: int | None = None
    winner: str | None = None  # "black" / "white"
    mate_in: int | None = None
    bound: str | None = None  # "lower" / "upper"（先手から見た下限・上限。確定値なら None）
    depth: int | None = None
    nodes: int | None = None
    pv: tuple[str, ...] = ()
    detail: str | None = None  # 評価が不完全な場合の説明

    def win_rate(self, scale: float) -> float | None:
        """先手の期待勝率（0〜1）。評価できなかった局面は None."""
        if self.kind == "failed":
            return None
        if self.cp is not None:
            return 1 / (1 + math.exp(-max(-700.0, min(700.0, self.cp / scale))))
        return {"black": 1.0, "white": 0.0, None: 0.5}[self.winner]

    @property
    def text(self) -> str:
        """「+2387」「-5手詰」などの短い表記（+ は先手良し、- は後手良し）."""
        if self.cp is not None:
            return f"{self.cp:+d}" if self.cp else "0"
        if self.kind == "failed":
            return "評価不能"
        if self.kind == "repetition":
            return "千日手"
        sign = "+" if self.winner == "black" else "-"
        if self.kind == "mate":
            return sign + (f"{self.mate_in}手詰" if self.mate_in else "詰")
        return sign + {"mated": "詰み", "foul": "反則", "declared": "宣言"}[self.kind]


@dataclass(frozen=True)
class Limit:
    """1局面あたりの探索量。どれか1つだけを指定する."""

    seconds: float | None = None
    nodes: int | None = None
    depth: int | None = None

    def __post_init__(self):
        given = [v for v in (self.seconds, self.nodes, self.depth) if v is not None]
        if len(given) != 1 or not given[0] > 0:
            raise EngineError("探索量は time（秒）/ nodes / depth のどれか1つを正の数で指定してください")

    @property
    def command(self) -> str:
        if self.nodes is not None:
            return f"go nodes {self.nodes}"
        if self.depth is not None:
            return f"go depth {self.depth}"
        # byoyomi は安全マージンを引くエンジンが多く、movetime は未対応のエンジンがある。
        # 検討モードと同じ「go infinite → 指定時間で stop」なら、どのエンジンでも同じ時間だけ読ませられる。
        return "go infinite"

    @property
    def text(self) -> str:
        if self.seconds is not None:
            return f"{self.seconds:g}秒"
        return f"{self.nodes:,}ノード" if self.nodes is not None else f"深さ{self.depth}"


def finished_evaluation(game: Game) -> Evaluation | None:
    """対局が終わっている局面なら、エンジンを使わずにその結果を返す."""
    mover, opponent = ("black", "white") if game.black_to_move else ("white", "black")
    match game.outcome:
        case "mated":
            return Evaluation("mated", winner=opponent)
        case "draw":
            return Evaluation("repetition")
        case "win":
            return Evaluation("foul", winner=mover)
        case "lose":
            return Evaluation("foul", winner=opponent)
    return None


class UsiEngine:
    """USI エンジンのプロセス。異常終了しても、再起動して評価を続ける."""

    def __init__(
        self,
        path: str | Path,
        *,
        args: Sequence[str] = (),
        options: Mapping[str, object] | None = None,
        log: IO[str] | None = None,
        hang_timeout: float = 600.0,
    ):
        """hang_timeout: nodes / depth 指定の探索を打ち切るまでの秒数（応答しないエンジンへの備え）."""
        path = Path(path).expanduser()
        if not path.is_file():
            raise EngineError(f"エンジンがありません: {path}")
        path = path.resolve()
        self._command = [str(path), *args]
        self._cwd = path.parent  # 評価関数などを実行ファイルのあるフォルダから読むエンジンが多い
        self._options = {name: _option_value(value) for name, value in (options or {}).items()}
        self._log = log
        self._hang_timeout = hang_timeout
        self._process: subprocess.Popen | None = None
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._reader: threading.Thread | None = None
        self.name = path.name
        self.warnings: list[str] = []
        self._start()

    # ---- 評価 ----

    def evaluate(self, game: Game, limit: Limit) -> Evaluation:
        """局面を探索し、先手から見た評価を返す."""
        finished = finished_evaluation(game)
        if finished is not None:
            return finished
        reason, partial = "", None
        for _ in range(2):
            search = _Search(game.black_to_move)
            try:
                if self._process is None:
                    self._start()
                self._send(f"position {game.usi_position()}")
                self._send(limit.command)
                self._collect(search, limit)
                if search.result is not None:
                    return search.result
                return Evaluation("failed", detail="エンジンが評価値を出力しなかった")
            except _TimedOut:
                reason = "エンジンが応答しなくなった"
            except _Closed:
                reason = "エンジンが異常終了した"
            self._kill()
            if search.result is not None and search.result.kind == "mate":
                return search.result  # 詰みを読み切った後なら、結果は確定している
            partial = max(filter(None, (partial, search.result)), key=lambda r: r.depth or 0, default=None)
        if partial is not None:
            return replace(partial, detail=f"{reason}ため、途中までの探索による評価")
        return Evaluation("failed", detail=reason)

    def _collect(self, search: _Search, limit: Limit) -> None:
        budget = limit.seconds if limit.seconds is not None else self._hang_timeout
        try:
            self._wait(search.feed, budget)
        except _TimedOut:
            self._send("stop")
            self._wait(search.feed, _STOP_TIMEOUT)

    # ---- プロセスの管理 ----

    def _start(self) -> None:
        try:
            self._process = subprocess.Popen(
                self._command,
                cwd=self._cwd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as error:
            raise EngineError(f"エンジンを起動できません: {self._command[0]}（{error}）") from error
        # 前のプロセスの出力と混ざらないよう、キューはプロセスごとに作り直す
        self._lines = queue.Queue()
        self._reader = threading.Thread(target=self._read, args=(self._process, self._lines), daemon=True)
        self._reader.start()

        available: dict[str, str] = {}

        def on_usi(line: str) -> bool:
            if line.startswith("id name "):
                self.name = line.removeprefix("id name ").strip()
            elif match := _OPTION_LINE.match(line):
                available[match[1]] = match[2]
            return line == "usiok"

        try:
            self._send("usi")
            self._wait(on_usi, _STARTUP_TIMEOUT)
            options = {name: "false" for name in _BOOK_OPTIONS if available.get(name) == "check"}
            for name, value in {**options, **self._options}.items():
                self._send(f"setoption name {name} value {value}")
            self._send("isready")
            self._wait(lambda line: line == "readyok", _STARTUP_TIMEOUT)
            self._send("usinewgame")
        except (_Closed, _TimedOut) as error:
            self._kill()
            state = "終了しました" if isinstance(error, _Closed) else "応答しません"
            raise EngineError(
                f"エンジンが起動中に{state}: {self._command[0]}"
                "（USI エンジンか、評価関数などのファイルが揃っているかを確認してください）"
            ) from None
        # USI_Hash と USI_Ponder は、エンジンが option として宣言しなくても送ってよい決まりになっている
        unknown = [n for n in self._options if n not in available and n not in ("USI_Hash", "USI_Ponder")]
        self.warnings = [f"エンジンにないオプションです: {name}" for name in unknown]

    def _read(self, process: subprocess.Popen, lines: queue.Queue[str | None]) -> None:
        for raw in process.stdout:
            line = raw.decode("utf-8", "replace").strip()
            self._write_log("<", line)
            lines.put(line)
        lines.put(None)

    def _send(self, line: str) -> None:
        self._write_log(">", line)
        try:
            self._process.stdin.write(line.encode("utf-8") + b"\n")
            self._process.stdin.flush()
        except OSError:
            raise _Closed from None

    def _wait(self, done: Callable[[str], bool], timeout: float) -> None:
        """done(行) が真になるまで出力を読む."""
        deadline = time.monotonic() + timeout
        while True:
            try:
                line = self._lines.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                raise _TimedOut from None
            if line is None:
                raise _Closed
            if done(line):
                return

    def _write_log(self, mark: str, line: str) -> None:
        if self._log is not None:
            self._log.write(f"{mark} {line}\n")
            self._log.flush()

    def _kill(self) -> None:
        if self._process is not None:
            self._process.kill()
            self._process.wait()
            self._reader.join(
                timeout=5
            )  # 残りの出力を記録し終えてから、呼び出し元がログを閉じられるようにする
            self._process = None

    def close(self) -> None:
        if self._process is not None:
            try:
                self._send("quit")
                self._process.wait(timeout=5)
            except (_Closed, subprocess.TimeoutExpired):
                pass
            self._kill()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class _Search:
    """1回の探索の info / bestmove を読み取り、最後に得られた評価を保持する."""

    def __init__(self, black_to_move: bool):
        self._sign = 1 if black_to_move else -1
        self._mover = "black" if black_to_move else "white"
        self._opponent = "white" if black_to_move else "black"
        self.result: Evaluation | None = None

    def feed(self, line: str) -> bool:
        """1行を読み、探索が終わった（bestmove を受け取った）ら真を返す."""
        tokens = line.split()
        if tokens[:1] == ["info"]:
            self._feed_info(tokens[1:])
        elif tokens[:1] == ["bestmove"]:
            if tokens[1:2] == ["win"]:
                self.result = Evaluation("declared", winner=self._mover)
            return True
        return False

    def _feed_info(self, tokens: list[str]) -> None:
        # string 以降は自由記述、pv 以降は読み筋なので、先に切り離す
        if "string" in tokens:
            tokens = tokens[: tokens.index("string")]
        pv: tuple[str, ...] = ()
        if "pv" in tokens:
            index = tokens.index("pv")
            tokens, pv = tokens[:index], tuple(tokens[index + 1 :])
        if "score" not in tokens or _number_after(tokens, "multipv", 1) != 1:
            return
        index = tokens.index("score")
        score = self._parse_score(tokens[index + 1 : index + 3])
        if score is None:
            return
        bounds = {"lowerbound": "lower", "upperbound": "upper"}
        bound = next((bounds[t] for t in tokens if t in bounds), None)
        if bound and self._sign < 0:
            bound = {"lower": "upper", "upper": "lower"}[bound]
        self.result = replace(
            score,
            bound=bound,
            depth=_number_after(tokens, "depth"),
            nodes=_number_after(tokens, "nodes"),
            pv=pv,
        )

    def _parse_score(self, tokens: list[str]) -> Evaluation | None:
        match tokens:
            case ["cp", value] if _is_integer(value):
                return Evaluation("cp", cp=self._sign * int(value))
            case ["mate", "+" | "+0"]:
                return Evaluation("mate", winner=self._mover)
            case ["mate", "-" | "-0"]:
                return Evaluation("mate", winner=self._opponent)
            case ["mate", value] if _is_integer(value):
                plies = int(value)
                return Evaluation(
                    "mate", winner=self._mover if plies > 0 else self._opponent, mate_in=abs(plies) or None
                )
        return None


def _is_integer(text: str) -> bool:
    return re.fullmatch(r"[+-]?\d+", text) is not None


def _number_after(tokens: list[str], key: str, default: int | None = None) -> int | None:
    if key in tokens:
        value = tokens[tokens.index(key) + 1 :][:1]
        if value and _is_integer(value[0]):
            return int(value[0])
    return default


def _option_value(value: object) -> str:
    return str(value).lower() if isinstance(value, bool) else str(value)
