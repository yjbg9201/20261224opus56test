"""解析結果の JSON 出力（ほかのプログラムでの再利用向け。指し手はすべて USI 表記）."""

from __future__ import annotations

import json
from dataclasses import asdict

from .compare import Comparison, Outlook, PathRow
from .engine import Evaluation
from .result import Analysis
from .tree import Node


def render_json(analysis: Analysis) -> str:
    game, shape = analysis.game, analysis.shape
    data = {
        "position": {
            "usi": "position " + game.usi_position(),
            "sfen": game.sfen,
            "ply": game.ply,
            "side_to_move": "black" if game.black_to_move else "white",
        },
        "tree": {"depth": shape.depth, "width": list(shape.width), "min_prob": shape.min_prob},
        "engine": analysis.engine_name and {"name": analysis.engine_name, "limit": asdict(analysis.limit)},
        "scale": analysis.scale,
        "trees": [
            {
                "name": tree.name,
                "kind": tree.policy.kind,
                "source": tree.policy.source,
                "temperature": tree.policy.temperature,
                "notes": tree.policy.notes,
                "root": _node(tree.root, analysis.scale),
            }
            for tree in analysis.trees
        ],
        "comparison": analysis.comparison and _comparison(analysis.comparison, analysis.scale),
    }
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def _node(node: Node, scale: float) -> dict:
    return {
        "path": list(node.path),
        "label": node.label,
        "prob": node.prob,
        "path_prob": node.path_prob,
        "sfen": node.game.sfen,
        "evaluation": node.evaluation and _evaluation(node.evaluation, scale),
        "policy": node.policy,
        "children": [_node(child, scale) for child in node.children],
    }


def _evaluation(evaluation: Evaluation, scale: float) -> dict:
    return {**asdict(evaluation), "text": evaluation.text, "win_rate": evaluation.win_rate(scale)}


def _comparison(comparison: Comparison, scale: float) -> dict:
    def outlooks(values: tuple[Outlook, ...] | None) -> list[dict] | None:
        return values and [{**asdict(o), "cp": o.cp(scale)} for o in values]

    def path(row: PathRow) -> dict:
        return {
            "path": list(row.path),
            "labels": list(row.labels),
            "evaluation": _evaluation(row.evaluation, scale),
            "path_probs": list(row.probs),
            "in_tree": list(row.in_tree),
        }

    return {
        "names": list(comparison.names),
        "moves": [
            {
                "usi": move.usi,
                "label": move.label,
                "probs": list(move.probs),
                "outlooks": outlooks(move.outlooks),
                "best": move.best and path(move.best),
            }
            for move in comparison.moves
        ],
        "paths": [path(row) for row in comparison.paths],
        "own": outlooks(comparison.own),
        "union": outlooks(comparison.union),
    }
