"""ツリー間での、推移確率と末端評価の比較.

ツリーごとに末端局面が違うので、そのまま並べても比べられない。全ツリーの末端局面を合わせた集合を作り、
各モデルがその集合のそれぞれの進行に与える確率を計算して、同じ土俵で比較する。
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .engine import Evaluation
from .game import Game
from .tree import Tree, path_labels


@dataclass(frozen=True)
class Outlook:
    """推移確率で重み付けした見通し."""

    coverage: float  # 対象とした進行の確率の合計（1 に近いほど、起こりうる進行を網羅している）
    win_rate: float | None  # 先手の期待勝率（対象とした進行の中での加重平均）

    def cp(self, scale: float) -> int | None:
        """期待勝率に相当する評価値（±9999 で頭打ち）."""
        if self.win_rate is None:
            return None
        rate = min(max(self.win_rate, 1e-12), 1 - 1e-12)
        return round(min(max(scale * math.log(rate / (1 - rate)), -9999), 9999))


@dataclass(frozen=True)
class PathRow:
    """1つの進行（現局面 → 末端局面）の比較."""

    path: tuple[str, ...]
    labels: tuple[str, ...]
    evaluation: Evaluation
    edges: tuple[tuple[float, ...], ...]  # [モデル][何手目] の選択率
    in_tree: tuple[bool, ...]  # そのモデル自身のツリーにある進行か

    @property
    def probs(self) -> tuple[float, ...]:
        """モデルごとの推移確率."""
        return tuple(math.prod(edges) for edges in self.edges)


@dataclass(frozen=True)
class MoveRow:
    """現局面での候補手1つの比較."""

    usi: str
    label: str
    probs: tuple[float, ...]  # モデルごとの選択率
    # 以下は、この手がどれかのツリーで展開されている場合だけ値を持つ
    outlooks: tuple[Outlook, ...] | None = None  # この手の後の応手を、各モデルの選択率で重み付けした見通し
    best: PathRow | None = None  # 評価済みの進行の中で、双方が最善を選んだ場合の進行


@dataclass(frozen=True)
class Comparison:
    names: tuple[str, ...]
    moves: tuple[MoveRow, ...]
    paths: tuple[PathRow, ...]
    own: tuple[Outlook, ...]  # モデル自身のツリーの末端だけで計算した見通し
    union: tuple[Outlook, ...]  # 全ツリーの末端を合わせた、共通の集合で計算した見通し


def compare(trees: Sequence[Tree], *, scale: float, top: int) -> Comparison:
    """末端の評価が済んだツリーを比較する（top: 候補手の比較に含める、各モデルの上位手数）."""
    game = trees[0].root.game
    own_leaves = [{leaf.path for leaf in tree.root.leaves()} for tree in trees]
    evaluations = {leaf.path: leaf.evaluation for tree in trees for leaf in tree.root.leaves()}
    # あるツリーの末端が別のツリーではさらに展開されているときは、確率を二重に数えないよう深い方だけを使う
    inner = {path[:k] for path in evaluations for k in range(len(path))}
    paths = [path for path in evaluations if path not in inner]
    edges = [_edge_probs(tree, game, paths) for tree in trees]
    rows = [
        PathRow(
            path=path,
            labels=tuple(path_labels(game, path)),
            evaluation=evaluations[path],
            edges=tuple(model[path] for model in edges),
            in_tree=tuple(path in leaves for leaves in own_leaves),
        )
        for path in paths
    ]

    own = tuple(
        _outlook([(leaf.path_prob, leaf.evaluation) for leaf in tree.root.leaves()], scale) for tree in trees
    )
    union = tuple(
        _outlook([(row.probs[i], row.evaluation) for row in rows], scale) for i in range(len(trees))
    )

    moves = []
    root_probs = [tree.root.policy for tree in trees]
    expanded = dict.fromkeys(path[0] for path in paths)
    candidates = dict.fromkeys(usi for probs in root_probs for usi in list(probs)[:top])
    for usi in {**expanded, **candidates}:
        group = [row for row in rows if row.path[0] == usi]
        moves.append(
            MoveRow(
                usi=usi,
                label=game.label(usi),
                probs=tuple(probs.get(usi, 0.0) for probs in root_probs),
                outlooks=tuple(
                    _outlook([(math.prod(row.edges[i][1:]), row.evaluation) for row in group], scale)
                    for i in range(len(trees))
                )
                if group
                else None,
                best=_best_line(group, 1, game.black_to_move) if group else None,
            )
        )
    moves.sort(key=lambda move: -sum(move.probs))
    order = {move.usi: index for index, move in enumerate(moves)}
    rows.sort(key=lambda row: (order[row.path[0]], -sum(row.probs)))
    return Comparison(tuple(tree.name for tree in trees), tuple(moves), tuple(rows), own, union)


def _edge_probs(
    tree: Tree, game: Game, paths: Sequence[tuple[str, ...]]
) -> dict[tuple[str, ...], tuple[float, ...]]:
    """モデルが、各進行の1手ごとに与える選択率（ツリーに無い進行は、ここで追加で推論する）."""
    games = {(): game}
    for path in paths:
        for k in range(1, len(path)):
            if path[:k] not in games:
                games[path[:k]] = games[path[: k - 1]].child(path[k - 1])
    policies = dict(zip(games, tree.policy.predict(list(games.values())), strict=True))
    return {path: tuple(policies[path[:k]].get(path[k], 0.0) for k in range(len(path))) for path in paths}


def _outlook(items: Iterable[tuple[float, Evaluation]], scale: float) -> Outlook:
    items = list(items)
    rated = [(prob, rate) for prob, ev in items if (rate := ev.win_rate(scale)) is not None]
    total = sum(prob for prob, _ in rated)
    return Outlook(
        coverage=sum(prob for prob, _ in items),
        win_rate=sum(prob * rate for prob, rate in rated) / total if total > 0 else None,
    )


def _best_line(rows: Sequence[PathRow], ply: int, root_is_black: bool) -> PathRow | None:
    """rows（先頭 ply 手が共通）の中で、双方が自分に最も良い手を選んだときの進行."""
    if len(rows[0].path) == ply:
        return rows[0] if _strength(rows[0].evaluation) is not None else None
    lines = []
    for usi in dict.fromkeys(row.path[ply] for row in rows):
        line = _best_line([row for row in rows if row.path[ply] == usi], ply + 1, root_is_black)
        if line is not None:
            lines.append(line)
    if not lines:
        return None
    black_moves = root_is_black == (ply % 2 == 0)
    return (max if black_moves else min)(lines, key=lambda row: _strength(row.evaluation))


def _strength(evaluation: Evaluation) -> float | None:
    """先手にとっての良さ。勝ちは早い詰みほど、負けは遅い詰みほど良いとする."""
    if evaluation.kind == "failed":
        return None
    if evaluation.cp is not None:
        return evaluation.cp
    if evaluation.winner is None:
        return 0
    distance = 0 if evaluation.kind != "mate" else evaluation.mate_in or 1000
    return (1_000_000 - distance) * (1 if evaluation.winner == "black" else -1)
