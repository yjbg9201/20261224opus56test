"""解析結果のテキスト表示."""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence

from .compare import Comparison, MoveRow, Outlook
from .engine import Evaluation
from .result import Analysis
from .tree import Node, Tree


def percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def score(evaluation: Evaluation | None) -> str:
    return evaluation.text if evaluation else ""


def outlook_text(outlook: Outlook, scale: float) -> str:
    """「61.2%（+273）」のような、期待勝率と評価値換算の表記."""
    if outlook.win_rate is None:
        return "-"
    return f"{percent(outlook.win_rate)}（{outlook.cp(scale):+d}）"


def best_reply_text(move: MoveRow) -> str:
    """双方最善の進行のうち、候補手より後の部分と、その評価値."""
    if move.best is None:
        return "-"
    return " ".join([*move.best.labels[1:], f"({score(move.best.evaluation)})"])


class TextReport:
    """ambiguous: ▲ や罫線など、環境によって幅の違う文字を何桁と数えるか（1 または 2）."""

    def __init__(self, analysis: Analysis, *, ambiguous: int = 1):
        self.analysis = analysis
        self.ambiguous = ambiguous

    def render(self) -> str:
        analysis = self.analysis
        blocks = [self._header()]
        blocks += [self._panel(tree, own) for tree, own in zip(analysis.trees, self._own(), strict=True)]
        if analysis.comparison:
            blocks += [self._moves_table(analysis.comparison), self._paths_table(analysis.comparison)]
        if analysis.warnings:
            blocks.append(["■ 注意", *analysis.warnings])
        return "\n\n".join("\n".join(line.rstrip() for line in block) for block in blocks) + "\n"

    def _own(self) -> Sequence[Outlook | None]:
        comparison = self.analysis.comparison
        return comparison.own if comparison else [None] * len(self.analysis.trees)

    # ---- 見出しとツリー ----

    def _header(self) -> list[str]:
        analysis = self.analysis
        game = analysis.game
        lines = [
            f"局面: {game.ply}手目まで（{'▲先手番' if game.black_to_move else '△後手番'}）",
            f"SFEN: {game.sfen}",
        ]
        if analysis.engine_name:
            lines.append(f"評価: {analysis.engine_name}（1局面 {analysis.limit.text}）")
            lines.append("評価値と勝率は、すべて先手から見た値")
        return lines

    def _panel(self, tree: Tree, own: Outlook | None) -> list[str]:
        """推定選択率の上位と、推定進行ツリーを左右に並べる."""
        ranking = list(tree.root.policy.items())[: self.analysis.top]
        left = ["推定選択率上位"]
        left += [f"{tree.root.game.label(usi)}({percent(prob)})" for usi, prob in ranking]
        right = ["推定進行ツリー", *self._tree(tree.root), "", "その他情報："]
        right += [f"  {line}" for line in self._information(tree, own)]
        height = max(len(left), len(right))
        width = max(map(self.width, left)) + 3
        rows = zip(left + [""] * (height - len(left)), right + [""] * (height - len(right)), strict=True)
        return [f"■ {tree.name}", *(self.pad(a, width) + b for a, b in rows)]

    def _information(self, tree: Tree, own: Outlook | None) -> list[str]:
        lines = [f"モデル: {tree.policy.source}"]
        if own:
            scale = self.analysis.scale
            lines.append(
                f"このツリーの網羅率 {percent(own.coverage)} / 先手期待勝率 {outlook_text(own, scale)}"
            )
        return lines + [f"注意: {note}" for note in tree.policy.notes]

    def _tree(self, root: Node) -> list[str]:
        widths: dict[int, int] = {}
        for node in root.walk():
            if node.children:
                level = len(node.path)
                widths[level] = max(widths.get(level, 0), self.width(self._node_text(node)))
        ply = f"({root.game.ply}手目)"
        widths[0] = max(widths.get(0, 0), self.width(ply))
        lines = self._branch(root, 0, widths)
        if len(lines) == 1:
            lines.append(" " * widths[0])
        lines[1] = self.pad(ply, widths[0]) + lines[1][widths[0] :]
        return lines

    def _branch(self, node: Node, level: int, widths: dict[int, int]) -> list[str]:
        text = self._node_text(node)
        if not node.children:
            return [f"{text} ({score(node.evaluation)})" if node.evaluation else text]
        gap = " " * self.ambiguous
        last = len(node.children) - 1
        lines: list[str] = []
        for index, child in enumerate(node.children):
            block = self._branch(child, level + 1, widths)
            if last == 0:
                first, rest = "───", gap * 3
            elif index == 0:
                first, rest = "─┬─", f"{gap}│{gap}"
            elif index < last:
                first, rest = f"{gap}├─", f"{gap}│{gap}"
            else:
                first, rest = f"{gap}└─", gap * 3
            lines += [first + block[0], *(rest + line for line in block[1:])]
            if level == 0 and index < last and len(block) > 1:
                lines.append(rest)
        fill = widths[level] - self.width(text)
        rule = " " * (fill % self.ambiguous) + "─" * (fill // self.ambiguous)
        return [text + rule + lines[0], *(" " * widths[level] + line for line in lines[1:])]

    @staticmethod
    def _node_text(node: Node) -> str:
        return f"{node.label}({percent(node.prob)})" if node.path else node.label

    # ---- 比較表 ----

    def _moves_table(self, comparison: Comparison) -> list[str]:
        scale = self.analysis.scale
        names = list(comparison.names)
        blank = [""] * (len(names) - 1)
        headers = [
            ["", "選択率", *blank, "先手期待勝率", *blank, ""],
            ["候補手", *names, *names, "双方最善の応手"],
        ]
        rows = [
            [
                move.label,
                *map(percent, move.probs),
                *([outlook_text(o, scale) for o in move.outlooks] if move.outlooks else ["-"] * len(names)),
                best_reply_text(move),
            ]
            for move in comparison.moves
        ]
        return [
            "■ 候補手の比較",
            *self._table(headers, rows, left={0, 2 * len(names) + 1}),
            "先手期待勝率: その手の後の進行を、各モデルの選択率で重み付けした勝率（括弧内は評価値換算）",
            "双方最善: 評価した進行の中で、双方が自分に最も良い手を選んだ場合",
        ]

    def _paths_table(self, comparison: Comparison) -> list[str]:
        scale, union = self.analysis.scale, comparison.union
        several = len(comparison.names) > 1
        rows = [
            [
                " ".join(row.labels),
                score(row.evaluation),
                *(
                    percent(prob) + ("*" if own and several else " ")
                    for prob, own in zip(row.probs, row.in_tree, strict=True)
                ),
            ]
            for row in comparison.paths
        ]
        footer = [
            ["合計（網羅率）", "", *(percent(o.coverage) + " " for o in union)],
            ["先手期待勝率", "", *("- " if o.win_rate is None else percent(o.win_rate) + " " for o in union)],
            ["  評価値換算", "", *("- " if o.win_rate is None else f"{o.cp(scale):+d} " for o in union)],
        ]
        header = ["進行", "評価値", *(name + " " for name in comparison.names)]
        table = self._table([header], rows + footer, left={0})
        table.insert(-len(footer), table[1])  # 合計の前に罫線を入れる
        if not several:
            return ["■ 進行ごとの推移確率と評価", *table]
        return [
            "■ ツリー間の比較（現局面からの推移確率）",
            *table,
            "* はそのモデル自身のツリーにある進行。印のない進行の確率は、比較のために追加で計算した値",
        ]

    def _table(self, headers: list[list[str]], rows: list[list[str]], left: set[int]) -> list[str]:
        widths = [max(self.width(row[i]) for row in [*headers, *rows]) for i in range(len(headers[0]))]

        def line(row: list[str]) -> str:
            return "  ".join(
                self.pad(cell, width, right=i not in left)
                for i, (cell, width) in enumerate(zip(row, widths, strict=True))
            )

        rule = "-" * (sum(widths) + 2 * (len(widths) - 1))
        return [*map(line, headers), rule, *map(line, rows)]

    # ---- 文字幅 ----

    def width(self, text: str) -> int:
        wide = {"W": 2, "F": 2, "A": self.ambiguous}
        return sum(wide.get(unicodedata.east_asian_width(c), 1) for c in text)

    def pad(self, text: str, width: int, *, right: bool = False) -> str:
        space = " " * max(0, width - self.width(text))
        return space + text if right else text + space
