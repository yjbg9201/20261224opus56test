"""dlshogi（DeepLearningShogi）の model.onnx に含まれる方策.

入力特徴量は dlshogi の cppshogi/cppshogi.cpp の make_input_features() と同じものを作る。
cshogi.dlshogi にも同じ機能があるが、cshogi が要求する numpy の版が Python 3.12 では
shogi-human-policy と両立せず、同じ環境で3種類のモデルを比べられなくなるため、使わない。
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from rsshogi.core import Board
from rsshogi.policy import move_label
from rsshogi.types import PieceType, Square

from ..game import Game
from .base import Policy, PolicyError, require

_INSTALL = "pip install numpy onnxruntime"
_PROVIDERS = {"cpu": None, "cuda": "CUDAExecutionProvider", "directml": "DmlExecutionProvider"}
_BATCH_SIZE = 64

_SQUARES = [Square(index) for index in range(81)]  # 1一, 1二, …, 9九
_PIECE_TYPES = [PieceType(value) for value in range(1, 15)]  # 歩香桂銀角飛金玉と杏圭全馬龍
_BIG_PIECES = [index for index, t in enumerate(_PIECE_TYPES) if t.to_usi().strip("+") in ("B", "R")]
_KING = _PIECE_TYPES.index(PieceType.KING)
_HAND_LIMITS = (
    (PieceType.PAWN, 8),
    (PieceType.LANCE, 4),
    (PieceType.KNIGHT, 4),
    (PieceType.SILVER, 4),
    (PieceType.GOLD, 4),
    (PieceType.BISHOP, 2),
    (PieceType.ROOK, 2),
)
_CHANNELS = 57
_CHANNELS_WITH_NYUGYOKU = 57 + 2 * 31  # NYUGYOKU_FEATURES を有効にして学習したモデル


class DlshogiPolicy(Policy):
    kind = "dlshogi"
    default_name = "dlshogi"
    options = frozenset({"device"})

    def __init__(
        self, path: str | Path, *, name: str | None = None, temperature: float = 1.0, device: str = "cpu"
    ):
        super().__init__(name=name, temperature=temperature)
        self._np = require("numpy", _INSTALL)
        ort = require("onnxruntime", _INSTALL)
        path = Path(path)
        if path.is_dir():
            path = path / "model.onnx"
        if not path.is_file():
            raise PolicyError(f"ONNX モデルがありません: {path}")
        if device not in _PROVIDERS:
            raise PolicyError(f"device は {' / '.join(_PROVIDERS)} のどれかにしてください: {device}")
        provider = _PROVIDERS[device]
        if provider and provider not in ort.get_available_providers():
            raise PolicyError(
                f"この環境の onnxruntime は {device} に対応していません（{provider} がありません）"
            )
        try:
            self._session = ort.InferenceSession(
                str(path), providers=[*([provider] if provider else []), "CPUExecutionProvider"]
            )
        except Exception as error:  # onnxruntime の例外は共通の基底クラスを持たない
            raise PolicyError(f"ONNX モデルを読み込めません: {path}（{error}）") from error
        self.source = str(path)

        inputs = {i.name: i for i in self._session.get_inputs()}
        outputs = {o.name for o in self._session.get_outputs()}
        if set(inputs) != {"input1", "input2"} or "output_policy" not in outputs:
            raise PolicyError(
                f"dlshogi 形式のモデルではありません: {path}（入力 {sorted(inputs)}、出力 {sorted(outputs)}）"
            )
        self._channels = inputs["input2"].shape[1]
        if self._channels not in (_CHANNELS, _CHANNELS_WITH_NYUGYOKU):
            raise PolicyError(f"input2 の面数 {self._channels} に対応していません: {path}")
        self._dtype = self._np.float16 if inputs["input1"].type == "tensor(float16)" else self._np.float32
        batch = inputs["input1"].shape[0]
        self._fixed_batch = batch if isinstance(batch, int) else None

    def _infer(self, games: Sequence[Game]) -> list[dict[str, float]]:
        size = self._fixed_batch or _BATCH_SIZE
        chunks = [games[i : i + size] for i in range(0, len(games), size)]
        return [result for chunk in chunks for result in self._infer_batch(chunk)]

    def _infer_batch(self, games: Sequence[Game]) -> list[dict[str, float]]:
        np = self._np
        size = self._fixed_batch or len(games)
        input1 = np.zeros((size, 62, 9, 9), self._dtype)
        input2 = np.zeros((size, self._channels, 9, 9), self._dtype)
        for index, game in enumerate(games):
            input1[index], input2[index] = input_features(
                game.board, nyugyoku=self._channels == _CHANNELS_WITH_NYUGYOKU
            )
        logits = self._session.run(["output_policy"], {"input1": input1, "input2": input2})[0]
        return [self._softmax(game.board, row) for game, row in zip(games, logits, strict=False)]

    def _softmax(self, board: Board, logits) -> dict[str, float]:
        np = self._np
        moves = board.legal_moves()
        selected = logits[[move_label(move, board.turn) for move in moves]].astype(np.float64)
        weights = np.exp(selected - selected.max())
        weights /= weights.sum()
        return {move.to_usi(): float(p) for move, p in zip(moves, weights, strict=True)}


def input_features(board: Board, *, nyugyoku: bool = False):
    """1局面の入力特徴量 (input1[62, 9, 9], input2[57 または 119, 9, 9]) を、手番側から見た盤で作る."""
    import numpy as np

    def plane(bitboard):
        data = np.frombuffer(bitboard.packed.to_bytes(11, "little"), np.uint8)
        return np.unpackbits(data, count=81, bitorder="little")

    own = board.turn
    input1 = np.zeros((2, 31, 81), np.float32)  # [手番側, 相手側] × [駒の配置14, 駒の利き14, 利き数3]
    input2 = np.zeros((_CHANNELS_WITH_NYUGYOKU if nyugyoku else _CHANNELS, 81), np.float32)
    for side, color in enumerate((own, own.opponent())):
        planes = input1[side]
        for index, piece_type in enumerate(_PIECE_TYPES):
            planes[index] = plane(board.pieces_for(piece_type, color))
            planes[14 + index] = plane(board.attacks_by(color, piece_type))
        attackers = np.array([board.attackers_to_color_current(color, s).count() for s in _SQUARES])
        planes[28:] = [attackers >= count for count in (1, 2, 3)]

        hand = board.hand(color)
        offset = 28 * side
        for piece_type, limit in _HAND_LIMITS:
            input2[offset : offset + min(hand.count(piece_type), limit)] = 1
            offset += limit
        if nyugyoku:
            _add_nyugyoku_features(input2[_CHANNELS + 31 * side :], planes[:14], hand, color.is_black())
    input2[56] = board.is_in_check()

    if own.is_white():  # 盤を180度回して、手番側が手前になるようにする
        input1 = input1[..., ::-1]
    return input1.reshape(62, 9, 9), input2.reshape(-1, 9, 9)


def _add_nyugyoku_features(output, pieces, hand, black: bool) -> None:
    """入玉宣言に関する特徴量: 玉が敵陣にいるか、10枚までの残り枚数、必要な点数までの残り点数."""
    in_field = pieces.reshape(14, 9, 9)[..., slice(0, 3) if black else slice(6, 9)].sum(axis=(1, 2))
    king = int(in_field[_KING])
    count = int(in_field.sum()) - king
    big = int(in_field[_BIG_PIECES].sum())
    in_hand = {piece_type.to_usi(): hand.count(piece_type) for piece_type, _ in _HAND_LIMITS}
    big += in_hand["B"] + in_hand["R"]
    small = count + sum(in_hand.values()) - big
    output[0] = king
    # 条件を超過している（残りが負の）場合は、どの面も立てない。dlshogi は 2026-10 の変更で「残り0」の面を
    # 立てるようになったが、それまでに学習されたモデルと cshogi に合わせている
    for offset, limit, rest in ((1, 10, 10 - count), (11, 20, (28 if black else 27) - small - 5 * big)):
        if 0 <= rest < limit:
            output[offset + rest] = 1
