"""解析の実行と、その結果."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .compare import Comparison, compare
from .engine import Limit, UsiEngine
from .game import Game, GameError
from .policies import Policy
from .tree import Node, Tree, TreeShape, build_tree, evaluate_leaves, path_labels


@dataclass(frozen=True)
class Analysis:
    """1局面についての解析結果（テキスト・HTML・JSON 出力の元データ）."""

    game: Game
    shape: TreeShape
    trees: tuple[Tree, ...]
    top: int  # 選択率上位として表示する手数
    scale: float  # 評価値 → 勝率の換算 1/(1+exp(-評価値/scale))
    engine_name: str | None = None
    limit: Limit | None = None
    comparison: Comparison | None = None  # エンジンで評価した場合だけ

    @property
    def warnings(self) -> list[str]:
        """末端の評価のうち、不完全なものの説明."""
        leaves = {leaf.path: leaf for tree in self.trees for leaf in tree.root.leaves()}
        return [
            f"{' '.join(path_labels(self.game, path))}: {leaf.evaluation.detail}"
            for path, leaf in leaves.items()
            if leaf.evaluation and leaf.evaluation.detail
        ]


def analyze(
    game: Game,
    policies: Sequence[Policy],
    *,
    shape: TreeShape,
    engine: UsiEngine | None = None,
    limit: Limit | None = None,
    top: int = 7,
    scale: float = 600.0,
    progress: Callable[[int, int, Node], None] | None = None,
) -> Analysis:
    """各方策で推定進行ツリーを作り、engine があれば末端を評価して比較する."""
    if game.outcome is not None:
        raise GameError(f"現局面ですでに対局が終わっています: {game.sfen}")
    if not policies:
        raise ValueError("方策を1つ以上指定してください")
    trees = tuple(build_tree(policy, game, shape) for policy in policies)
    if engine is None:
        return Analysis(game, shape, trees, top, scale)
    evaluate_leaves(trees, lambda g: engine.evaluate(g, limit), progress)
    comparison = compare(trees, scale=scale, top=top)
    return Analysis(game, shape, trees, top, scale, engine.name, limit, comparison)
