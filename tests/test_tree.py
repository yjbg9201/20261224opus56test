import math

import pytest
from conftest import TablePolicy

from policy_tree.compare import compare
from policy_tree.engine import Evaluation, finished_evaluation
from policy_tree.game import Game
from policy_tree.policies import PolicyError
from policy_tree.tree import TreeShape, build_tree, evaluate_leaves

ROOT = Game()
TABLE_A = {
    (): {"7g7f": 0.6, "2g2f": 0.3, "5g5f": 0.1},
    ("7g7f",): {"3c3d": 0.5, "8c8d": 0.4, "4a3b": 0.1},
    ("2g2f",): {"8c8d": 0.7, "3c3d": 0.3},
    ("5g5f",): {"3c3d": 0.9, "8c8d": 0.1},
}
TABLE_B = {
    (): {"2g2f": 0.8, "5g5f": 0.15, "7g7f": 0.05},
    ("7g7f",): {"8c8d": 0.9, "3c3d": 0.1},
    ("2g2f",): {"3c3d": 0.6, "8c8d": 0.4},
    ("5g5f",): {"8c8d": 1.0},
}
CP = {
    ("7g7f", "3c3d"): -600,
    ("7g7f", "8c8d"): 600,
    ("2g2f", "8c8d"): 0,
    ("2g2f", "3c3d"): 300,
    ("5g5f", "8c8d"): -300,
}


def evaluate(game):
    return finished_evaluation(game) or Evaluation("cp", cp=CP.get(game.moves, 0))


def rate(cp):
    return 1 / (1 + math.exp(-cp / 600))


def make(table, name="A", shape=None, root=ROOT):
    return build_tree(TablePolicy(root, table, name), root, shape or TreeShape(depth=2, width=(2,)))


def test_tree_follows_the_policy():
    tree = make(TABLE_A)
    assert [n.label for n in tree.root.children] == ["▲７六歩", "▲２六歩"]
    assert [n.prob for n in tree.root.children] == pytest.approx([0.6, 0.3])
    leaves = tree.root.leaves()
    assert [n.path for n in leaves] == [
        ("7g7f", "3c3d"),
        ("7g7f", "8c8d"),
        ("2g2f", "8c8d"),
        ("2g2f", "3c3d"),
    ]
    assert [n.path_prob for n in leaves] == pytest.approx([0.30, 0.24, 0.21, 0.09])
    assert tree.root.policy == pytest.approx(TABLE_A[()])  # 展開しなかった候補も一覧用に残す
    assert tree.policy.calls == [1, 2]  # 同じ深さの局面はまとめて推論する


def test_width_per_level_and_probability_threshold():
    tree = make(TABLE_A, shape=TreeShape(depth=2, width=(3, 1)))
    assert [n.path for n in tree.root.leaves()] == [("7g7f", "3c3d"), ("2g2f", "8c8d"), ("5g5f", "3c3d")]
    tree = make(TABLE_A, shape=TreeShape(depth=2, width=(3, 3), min_prob=0.35))
    assert [n.path for n in tree.root.leaves()] == [("7g7f", "3c3d"), ("7g7f", "8c8d")]


@pytest.mark.parametrize("kwargs", [{"depth": 0}, {"width": ()}, {"width": (2, 0)}, {"min_prob": 1.0}])
def test_invalid_shapes(kwargs):
    with pytest.raises(ValueError):
        TreeShape(**kwargs)


def test_finished_positions_are_not_expanded():
    # ▲５二金で詰み。詰んだ局面は、深さが残っていても末端になる
    root = Game.from_usi("4k4/9/4G4/9/9/9/9/9/4K4 b G 1")
    table = {(): {"G*5b": 0.9, "5i5h": 0.1}, ("5i5h",): {"5a4a": 0.8, "5a6a": 0.2}}
    tree = make(table, root=root)
    evaluate_leaves([tree], evaluate)
    mated = tree.root.children[0]
    assert (mated.children, mated.evaluation) == ([], Evaluation("mated", winner="black"))
    assert [n.path for n in tree.root.leaves()] == [("G*5b",), ("5i5h", "5a4a"), ("5i5h", "5a6a")]


def test_same_position_is_evaluated_once():
    # ▲７六歩△３四歩▲２六歩 と ▲２六歩△３四歩▲７六歩 は同じ局面
    table = {
        (): {"7g7f": 0.5, "2g2f": 0.5},
        ("7g7f",): {"3c3d": 1.0},
        ("2g2f",): {"3c3d": 1.0},
        ("7g7f", "3c3d"): {"2g2f": 1.0},
        ("2g2f", "3c3d"): {"7g7f": 1.0},
    }
    trees = [make(table, name, TreeShape(depth=3)) for name in "AB"]
    seen, progress = [], []
    evaluate_leaves(
        trees,
        lambda game: seen.append(game) or Evaluation("cp", cp=1),
        lambda i, n, node: progress.append((i, n, node.path)),
    )
    assert len(seen) == 1
    assert progress == [(1, 1, ("7g7f", "3c3d", "2g2f"))]
    assert all(leaf.evaluation.cp == 1 for tree in trees for leaf in tree.root.leaves())


def test_compare_two_trees():
    trees = [make(TABLE_A, "A"), make(TABLE_B, "B")]
    evaluate_leaves(trees, evaluate)
    result = compare(trees, scale=600, top=3)
    assert result.names == ("A", "B")

    # 末端局面の和集合について、ツリーに無い進行も含めて両モデルの推移確率を出す
    rows = {row.path: row for row in result.paths}
    assert rows.keys() == CP.keys()
    assert rows["7g7f", "3c3d"].probs == pytest.approx((0.6 * 0.5, 0.05 * 0.1))
    assert rows["7g7f", "3c3d"].in_tree == (True, False)
    assert rows["5g5f", "8c8d"].probs == pytest.approx((0.1 * 0.1, 0.15 * 1.0))
    assert rows["5g5f", "8c8d"].in_tree == (False, True)
    assert rows["2g2f", "8c8d"].labels == ("▲２六歩", "△８四歩")

    # 自分のツリーだけの見通しと、共通の集合での見通し
    own = {("7g7f", "3c3d"): 0.30, ("7g7f", "8c8d"): 0.24, ("2g2f", "8c8d"): 0.21, ("2g2f", "3c3d"): 0.09}
    assert result.own[0].coverage == pytest.approx(0.84)
    expected = sum(p * rate(CP[path]) for path, p in own.items()) / 0.84
    assert result.own[0].win_rate == pytest.approx(expected)
    assert result.union[0].coverage == pytest.approx(0.85)
    assert result.union[1].coverage == pytest.approx(1.0)

    # 候補手ごとの比較
    moves = {row.label: row for row in result.moves}
    assert [row.label for row in result.moves] == ["▲２六歩", "▲７六歩", "▲５六歩"]
    first = moves["▲７六歩"]
    assert first.probs == pytest.approx((0.6, 0.05))
    assert first.outlooks[0].coverage == pytest.approx(0.9)
    assert first.outlooks[0].win_rate == pytest.approx((0.5 * rate(-600) + 0.4 * rate(600)) / 0.9)
    assert first.outlooks[1].win_rate == pytest.approx(0.1 * rate(-600) + 0.9 * rate(600))
    assert first.best.path == ("7g7f", "3c3d")  # 後手の最善は、先手にとって最も悪い応手


def test_compare_handles_moves_a_model_never_plays():
    # 選択率0の手の後の見通しも、応手の選択率から計算できる
    table = {**TABLE_B, (): {"2g2f": 1.0}}
    trees = [make(TABLE_A, "A"), make(table, "B")]
    evaluate_leaves(trees, evaluate)
    moves = {row.label: row for row in compare(trees, scale=600, top=7).moves}
    assert moves["▲７六歩"].probs == pytest.approx((0.6, 0.0))
    assert moves["▲７六歩"].outlooks[1].win_rate == pytest.approx(0.1 * rate(-600) + 0.9 * rate(600))
    assert moves["▲５六歩"].outlooks is None and moves["▲５六歩"].best is None


def test_shallower_leaf_is_not_counted_twice():
    # B では▲７六歩の後の候補がすべて下限未満なので、そこで末端になる
    shape = TreeShape(depth=2, width=(1, 2), min_prob=0.4)
    table = {
        **TABLE_B,
        (): {"7g7f": 1.0},
        ("7g7f",): {"3c3d": 0.3, "8c8d": 0.3, "4a3b": 0.4 - 1e-9, "5c5d": 1e-9},
    }
    trees = [make(TABLE_A, "A", shape), make(table, "B", shape)]
    evaluate_leaves(trees, evaluate)
    assert [leaf.path for leaf in trees[1].root.leaves()] == [("7g7f",)]
    result = compare(trees, scale=600, top=1)
    assert [row.path for row in result.paths] == [("7g7f", "3c3d"), ("7g7f", "8c8d")]
    assert result.union[1].coverage == pytest.approx(0.6)


def test_failed_evaluations_are_excluded_from_expectations():
    tree = make(TABLE_A, shape=TreeShape(depth=1, width=(2,)))
    results = iter([Evaluation("failed"), Evaluation("cp", cp=600)])
    evaluate_leaves([tree], lambda game: next(results))
    result = compare([tree], scale=600, top=2)
    assert result.own[0].coverage == pytest.approx(0.9)
    assert result.own[0].win_rate == pytest.approx(rate(600))
    assert result.own[0].cp(600) == 600
    assert result.moves[0].best is None and result.moves[0].outlooks[0].win_rate is None
    assert result.moves[1].best.evaluation.cp == 600


def test_best_line_prefers_quick_wins_and_slow_losses():
    table = {(): {"7g7f": 1.0}, ("7g7f",): {"3c3d": 0.4, "8c8d": 0.3, "4a3b": 0.3}}
    tree = make(table, shape=TreeShape(depth=2, width=(1, 3)))
    scores = {
        "3c3d": Evaluation("mate", winner="white", mate_in=9),
        "8c8d": Evaluation("mate", winner="white", mate_in=3),
        "4a3b": Evaluation("cp", cp=-9000),
    }
    evaluate_leaves([tree], lambda game: scores[game.moves[-1]])
    assert compare([tree], scale=600, top=1).moves[0].best.path == ("7g7f", "8c8d")


def test_policy_output_is_validated_and_tempered():
    policy = TablePolicy(ROOT, TABLE_A, temperature=0.5)
    weights = [0.6**2, 0.3**2, 0.1**2]
    assert list(policy.predict([ROOT])[0].values()) == pytest.approx([w / sum(weights) for w in weights])
    for broken in ({"7g7f": 0.5}, {"7g7e": 1.0}, {"7g7f": float("nan")}, {"7g7f": 1.2, "2g2f": -0.2}, {}):
        with pytest.raises(PolicyError):
            TablePolicy(ROOT, {(): broken}).predict([ROOT])
    with pytest.raises(PolicyError):
        TablePolicy(ROOT, TABLE_A, temperature=0)
