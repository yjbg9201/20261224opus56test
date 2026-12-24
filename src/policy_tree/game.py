"""局面（開始局面＋着手列）の表現と、SFEN / USI / 棋譜ファイルの読み込み.

技巧は直近4手、shogi-human-policy は最大8局面の履歴を方策の入力に使うため、
局面は盤面だけでなく、必ず「開始局面＋着手列」の形で持ち回る。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from rsshogi.core import Board, Move
from rsshogi.record import Record

START_SFEN = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1"

_RECORD_READERS = {
    ".kif": Record.from_kif_str,
    ".kifu": Record.from_kif_str,
    ".ki2": Record.from_ki2_str,
    ".ki2u": Record.from_ki2_str,
    ".csa": Record.from_csa_str,
}
_POSITION_SUFFIXES = (".sfen", ".usi", ".txt")

# 本譜の「   1 ７六歩(77)」の行。数字だけの行（消費時間など）は含めない。
_KIF_MOVE_ROW = re.compile(r"(?m)^\s*(\d+)[ \t　]+(?=\S)(?![\d\s:/()]*$)")
_KIF_VARIATION = re.compile(r"(?m)^\s*変化[：:]")
_RECORD_MARKS = {
    ".kif": re.compile(
        r"(?m)^\s*(?:手合割[：:]|手数-|[先後上下]手[：:]|[先後上下]手の持駒[：:]|\d+[ \t　]+\S)"
    ),
    ".ki2": re.compile(r"[▲△☗☖]|(?m:^\s*手合割[：:])"),
    ".csa": re.compile(r"(?m)^(?:V\d|PI|P[1-9+-]|[+-]\d{4}|[+-]\s*$|N[+-])"),
}


class GameError(ValueError):
    """局面・棋譜を読み込めないときのエラー."""


@dataclass(frozen=True)
class Game:
    """開始局面の SFEN と、そこからの USI 着手列."""

    initial_sfen: str = START_SFEN
    moves: tuple[str, ...] = ()

    # ---- 読み込み ----

    @classmethod
    def from_usi(cls, text: str) -> Game:
        """USI の position コマンド、または SFEN（どちらも moves 付き可）を読む."""
        tokens = text.split()
        if tokens[:1] == ["position"]:
            tokens = tokens[1:]
        split = tokens.index("moves") if "moves" in tokens else len(tokens)
        head, moves = tokens[:split], tokens[split + 1 :]
        if head[:1] == ["sfen"]:
            head = head[1:]
        if head == ["startpos"]:
            return cls(START_SFEN, tuple(moves)).checked()
        if len(head) == 3:  # 手数を省略した SFEN
            head = [*head, "1"]
        if len(head) != 4 or not re.fullmatch(r"\d+", head[3]):
            raise GameError(
                f"局面を読み取れません（startpos または SFEN を指定してください）: {text.strip()!r}"
            )
        head[3] = str(max(1, int(head[3])))
        return cls(" ".join(head), tuple(moves)).checked()

    @classmethod
    def from_file(cls, path: str | Path, *, encoding: str | None = None) -> Game:
        """棋譜（KIF / KIFU / KI2 / CSA）の本譜、または SFEN / USI を1局面書いたテキストを読む."""
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix not in _RECORD_READERS and suffix not in _POSITION_SUFFIXES:
            supported = " ".join([*_RECORD_READERS, *_POSITION_SUFFIXES])
            raise GameError(f"対応していない拡張子です: {path.name}（対応: {supported}）")
        text = _decode(path.read_bytes(), encoding, path)
        if suffix in _POSITION_SUFFIXES:
            lines = [line for line in text.splitlines() if line.strip()]
            if len(lines) != 1:
                raise GameError(f"{path.name} には局面を1行だけ書いてください（{len(lines)}行あります）")
            return cls.from_usi(lines[0])
        return cls._from_record(text, suffix, path.name)

    @classmethod
    def _from_record(cls, text: str, suffix: str, name: str) -> Game:
        # rsshogi は読めない行があると、そこで黙って打ち切る。別の局面を解析してしまわないよう検査する。
        mark = _RECORD_MARKS[{".kifu": ".kif", ".ki2u": ".ki2"}.get(suffix, suffix)]
        if not mark.search(text):
            raise GameError(f"{name} は {suffix[1:].upper()} 形式の棋譜として読み取れません")
        try:
            record = _RECORD_READERS[suffix](text)
        except ValueError as error:
            raise GameError(f"{name} を読み取れません: {error}") from error
        terminal = record.main_terminal
        moves = tuple(entry.move.to_usi() for entry in record.moves)
        if terminal is not None and terminal.kind == "UNKNOWN":
            raise GameError(f"{name} の{len(moves) + 1}手目を読み取れません")
        if suffix in (".kif", ".kifu"):
            main_line = _KIF_VARIATION.split(text, maxsplit=1)[0]
            rows = sum(int(m[1]) > 0 for m in _KIF_MOVE_ROW.finditer(main_line))
            if rows - len(moves) not in ((0, 1) if terminal is not None else (0,)):
                raise GameError(f"{name} の{len(moves) + 1}手目を読み取れません")
        return cls(record.init_position_sfen, moves).checked()

    def checked(self) -> Game:
        """盤面と着手列を検査し、問題がなければ自分自身を返す."""
        try:
            start = Board(sfen=self.initial_sfen)
        except ValueError as error:
            raise GameError(f"SFEN を読み取れません: {self.initial_sfen}（{error}）") from error
        issues = [issue.message for issue in start.validate_all().issues]
        if issues:
            raise GameError(f"正しい局面ではありません: {self.initial_sfen}（{'; '.join(issues)}）")
        _ = self.board
        return self

    # ---- 局面の情報 ----

    @cached_property
    def board(self) -> Board:
        """着手列を進めた盤面（読み取り専用として扱うこと）."""
        board = Board(sfen=self.initial_sfen)
        for index, usi in enumerate(self.moves, 1):
            try:
                move = Move.from_usi(usi)
            except ValueError as error:
                raise GameError(f"{index}手目の {usi} は USI 形式の指し手ではありません") from error
            if not board.is_legal_move(move):
                raise GameError(f"{index}手目の {usi} は指せません（局面: {board.to_sfen()}）")
            board.apply_move(move)
        return board

    @cached_property
    def legal_moves(self) -> tuple[str, ...]:
        return tuple(move.to_usi() for move in self.board.legal_moves())

    @property
    def black_to_move(self) -> bool:
        return self.board.turn.is_black()

    @property
    def ply(self) -> int:
        """現局面までに指された手数（「114手目」の 114）."""
        return int(self.initial_sfen.split()[3]) - 1 + len(self.moves)

    @property
    def sfen(self) -> str:
        return self.board.to_sfen()

    @property
    def key(self) -> str:
        """手数を除いた局面の SFEN（同じ局面かどうかの判定用）."""
        return " ".join(self.sfen.split()[:3])

    @cached_property
    def outcome(self) -> str | None:
        """対局が終わっている局面なら、手番側から見た結果を返す.

        "mated"（詰まされている）/ "draw"（千日手）/ "win"・"lose"（連続王手の千日手）/ None（続行中）
        """
        if not self.legal_moves:
            return "mated"
        return {"rep_draw": "draw", "rep_win": "win", "rep_lose": "lose"}.get(
            self.board.repetition_state().to_usi()
        )

    # ---- 操作 ----

    def child(self, usi: str) -> Game:
        return Game(self.initial_sfen, (*self.moves, usi))

    def at_ply(self, count: int | None) -> Game:
        """開始局面から count 手だけ進めた局面（None なら末尾）."""
        if count is None:
            return self
        if not 0 <= count <= len(self.moves):
            raise GameError(f"手数は 0〜{len(self.moves)} で指定してください（指定: {count}）")
        return Game(self.initial_sfen, self.moves[:count])

    def label(self, usi: str) -> str:
        """この局面で指す手の日本語表記（▲７六歩、△同銀 など）."""
        return (Move.from_usi(usi).to_ki2(self.board) or usi).replace("　", "")

    def usi_position(self) -> str:
        """USI の position コマンドに渡す文字列（先頭の "position " は含まない）."""
        head = "startpos" if self.initial_sfen == START_SFEN else "sfen " + self.initial_sfen
        return head + (" moves " + " ".join(self.moves) if self.moves else "")


def _decode(data: bytes, encoding: str | None, path: Path) -> str:
    candidates = [encoding] if encoding else ["utf-8-sig", "cp932"]
    for candidate in candidates:
        try:
            return data.decode(candidate)
        except UnicodeDecodeError:
            continue
        except LookupError as error:
            raise GameError(f"文字コード名が正しくありません: {encoding}") from error
    raise GameError(f"{path.name} の文字コードを判別できません（{' / '.join(candidates)} 以外）")
