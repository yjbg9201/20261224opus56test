"""方策に従う推定進行ツリーの構築と、末端局面の評価."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field

from .engine import Evaluation
from .game import Game
from .policies import Policy


@dataclass(frozen=True)
class TreeShape:
    """ツリーの大きさ."""

    depth: int = 2
    width: tuple[int, ...] = (2,)  # 1手目から順の分岐数。足りない分は最後の値を使う
    min_prob: float = 0.0  # 選択率がこの値に満たない手は展開しない

    def __post_init__(self):
        if self.depth < 1:
            raise ValueError("深さは1以上で指定してください")
        if not self.width or min(self.width) < 1:
            raise ValueError("分岐数は1以上で指定してください")
        if not 0 <= self.min_prob < 1:
            raise ValueError("選択率の下限は0以上1未満で指定してください")

    def width_at(self, level: int) -> int:
        return self.width[min(level, len(self.width) - 1)]


@dataclass(eq=False)
class Node:
    """ツリーの1局面."""

    game: Game
    path: tuple[str, ...] = ()  # 現局面からの指し手（USI）
    label: str = "現局面"  # この局面に至った指し手の表記
    prob: float = 1.0  # 親局面での選択率
    path_prob: float = 1.0  # 現局面からの推移確率（選択率の積）
    policy: dict[str, float] = field(default_factory=dict)  # この局面での全候補の選択率（高い順）
    children: list[Node] = field(default_factory=list)
    evaluation: Evaluation | None = None  # 末端局面の評価

    def walk(self) -> Iterator[Node]:
        yield self
        for child in self.children:
            yield from child.walk()

    def leaves(self) -> list[Node]:
        return [node for node in self.walk() if not node.children]


@dataclass(eq=False)
class Tree:
    """1つの方策で作った推定進行ツリー."""

    policy: Policy
    root: Node

    @property
    def name(self) -> str:
        return self.policy.name


def build_tree(policy: Policy, game: Game, shape: TreeShape) -> Tree:
    """各局面で選択率の高い手から順に展開する。対局が終わった局面は展開しない."""
    root = Node(game)
    frontier = [root]
    for level in range(shape.depth):
        frontier = [node for node in frontier if node.game.outcome is None]
        for node, probabilities in zip(frontier, policy.predict([n.game for n in frontier]), strict=True):
            node.policy = probabilities
            for usi, prob in list(probabilities.items())[: shape.width_at(level)]:
                if prob >= shape.min_prob:
                    node.children.append(
                        Node(
                            game=node.game.child(usi),
                            path=(*node.path, usi),
                            label=node.game.label(usi),
                            prob=prob,
                            path_prob=node.path_prob * prob,
                        )
                    )
        frontier = [child for node in frontier for child in node.children]
    return Tree(policy, root)


def evaluate_leaves(
    trees: Iterable[Tree],
    evaluate: Callable[[Game], Evaluation],
    progress: Callable[[int, int, Node], None] | None = None,
) -> None:
    """全ツリーの末端局面を評価する。同じ局面は1回だけ評価し、ツリー間で共有する."""
    groups: dict[str, list[Node]] = {}
    for tree in trees:
        for leaf in tree.root.leaves():
            groups.setdefault(leaf.game.key, []).append(leaf)
    for index, nodes in enumerate(groups.values(), 1):
        if progress:
            progress(index, len(groups), nodes[0])
        evaluation = evaluate(nodes[0].game)
        for node in nodes:
            node.evaluation = evaluation


def path_labels(game: Game, path: Sequence[str]) -> list[str]:
    """現局面からの指し手の列を、日本語表記の列にする."""
    labels = []
    for usi in path:
        labels.append(game.label(usi))
        game = game.child(usi)
    return labels
