"""解析結果の HTML レポート（1ファイルで完結し、外部のリソースを読み込まない）."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from html import escape
from importlib.resources import files

from .compare import Comparison, MoveRow, Outlook, PathRow
from .game import Game
from .result import Analysis
from .text_report import best_reply_text, outlook_text, percent, score
from .tree import Node, Tree, path_labels

_PV_LENGTH = 12


def render_html(analysis: Analysis) -> str:
    game = analysis.game
    parts = {
        "title": f"推定進行ツリー（{game.ply}手目）",
        "header": _header(analysis),
        "panels": "\n".join(_panel(analysis, index) for index in range(len(analysis.trees))),
        "tables": _tables(analysis) if analysis.comparison else "",
        # </script> などで JSON の外に出られないよう、< はエスケープして埋め込む
        "positions": json.dumps(_positions(analysis), ensure_ascii=False).replace("<", "\\u003c"),
    }
    template = files(__package__).joinpath("report_template.html").read_text(encoding="utf-8")
    return re.sub(r"\{\{(\w+)\}\}", lambda match: parts[match[1]], template)


def _header(analysis: Analysis) -> str:
    side = "▲先手番" if analysis.game.black_to_move else "△後手番"
    items = [f"{analysis.game.ply}手目まで進めた局面（{side}）"]
    if analysis.engine_name:
        items.append(f"評価エンジン: {analysis.engine_name}（1局面 {analysis.limit.text}）")
        items.append("評価値と勝率は、すべて先手から見た値")
    warnings = "".join(f'<p class="warning">⚠ 注意 — {escape(text)}</p>' for text in analysis.warnings)
    return f'<p class="meta">{escape(" ／ ".join(items))}</p>{warnings}'


# ---- 推定進行ツリー ----


def _series(index: int) -> str:
    """モデルの識別色。モデルの並び順に固定で割り当て、9個目以降は無彩色にする."""
    return f"--series: var({f'--s{index + 1}' if index < 8 else '--ink-2'})"


def _swatch(index: int) -> str:
    return f'<span class="swatch" style="{_series(index)}"></span>'


def _panel(analysis: Analysis, index: int) -> str:
    tree = analysis.trees[index]
    ranking = "\n".join(
        f"<li>{escape(analysis.game.label(usi))}({percent(prob)})</li>"
        for usi, prob in list(tree.root.policy.items())[: analysis.top]
    )
    return f"""<section class="panel">
<h3>{_swatch(index)}{escape(tree.name)}</h3>
<div class="columns">
<div class="ranking"><h4>推定選択率上位</h4><ol>
{ranking}
</ol></div>
<div><h4>推定進行ツリー</h4>
<div class="tree">{_node(tree.root)}<span class="ply">({analysis.game.ply}手目)</span></div>
<div class="info">{_information(analysis, tree, index)}</div>
</div>
</div>
</section>"""


def _information(analysis: Analysis, tree: Tree, index: int) -> str:
    lines = [f"モデル: {tree.policy.source}"]
    if analysis.comparison:
        own = analysis.comparison.own[index]
        rate = outlook_text(own, analysis.scale)
        lines.append(f"このツリーの網羅率 {percent(own.coverage)} ／ 先手期待勝率 {rate}")
    lines += [f"注意: {note}" for note in tree.policy.notes]
    return "その他情報：" + "".join(f"<p>{escape(line)}</p>" for line in lines)


def _node(node: Node) -> str:
    label = f"{escape(node.label)}({percent(node.prob)})" if node.path else escape(node.label)
    if node.evaluation:
        label += f' <span class="score">({escape(score(node.evaluation))})</span>'
    children = "".join(f'<div class="branch">{_node(child)}</div>' for child in node.children)
    return (
        f'<div class="node{"" if children else " leaf"}">'
        f'<div class="cell" data-level="{len(node.path)}">'
        f'<button type="button" data-node="{escape(_key(node.path))}">{label}</button></div>'
        + (f'<div class="children">{children}</div>' if children else "")
        + "</div>"
    )


# ---- 比較表 ----


def _tables(analysis: Analysis) -> str:
    comparison = analysis.comparison
    several = len(comparison.names) > 1
    models = "".join(
        f'<th colspan="2">{_swatch(i)}{escape(name)}</th>' for i, name in enumerate(comparison.names)
    )
    moves = "\n".join(_move_row(move, analysis.scale) for move in comparison.moves)
    path_models = "".join(f"<th>{_swatch(i)}{escape(name)}</th>" for i, name in enumerate(comparison.names))
    paths = "\n".join(_path_row(row, analysis.scale) for row in comparison.paths)
    note = (
        "薄い文字は、そのモデル自身のツリーには無い進行（比較のために追加で計算した確率）。"
        if several
        else ""
    )
    return f"""<section>
<h2>候補手の比較</h2>
<p class="note">先手期待勝率は、その手の後の進行を各モデルの選択率で重み付けした勝率（括弧内は評価値換算）。
双方最善の応手は、評価した進行の中で双方が自分に最も良い手を選んだ場合の、その後の進行と評価値。</p>
<div class="scroll"><table class="moves">
<thead><tr><th rowspan="2">候補手</th>{models}<th rowspan="2">双方最善の応手</th></tr>
<tr>{'<th>選択率</th><th class="num">先手期待勝率</th>' * len(comparison.names)}</tr></thead>
<tbody>
{moves}
</tbody></table></div>
</section>
<section>
<h2>{"ツリー間の比較" if several else "進行の一覧"}</h2>
<p class="note">現局面から末端局面までの推移確率（選択率の積）と、末端局面の評価。{note}</p>
<div class="scroll"><table>
<thead><tr><th>進行</th><th class="num">評価値</th><th class="middle">後手良し ← 勝率 → 先手良し</th>{path_models}</tr></thead>
<tbody>
{paths}
</tbody>
<tfoot>
{_footer(comparison, analysis.scale)}
</tfoot></table></div>
</section>"""


def _meter(prob: float, index: int) -> str:
    bar = f'<span class="bar" style="{_series(index)}"><i style="width:{prob * 100:.2f}%"></i></span>'
    return f'<span class="meter"><span class="num">{percent(prob)}</span>{bar}</span>'


def _move_row(move: MoveRow, scale: float) -> str:
    outlooks: Sequence[Outlook | None] = move.outlooks or [None] * len(move.probs)
    cells = "".join(
        f'<td>{_meter(prob, i)}</td><td class="num">{escape(outlook_text(o, scale)) if o else "-"}</td>'
        for i, (prob, o) in enumerate(zip(move.probs, outlooks, strict=True))
    )
    return (
        f'<tr data-node="{escape(_key((move.usi,)))}"><td>{escape(move.label)}</td>{cells}'
        f"<td>{escape(best_reply_text(move))}</td></tr>"
    )


def _path_row(row: PathRow, scale: float) -> str:
    cells = "".join(
        f"<td{'' if own else ' class=other'}>{_meter(prob, i)}</td>"
        for i, (prob, own) in enumerate(zip(row.probs, row.in_tree, strict=True))
    )
    return (
        f'<tr data-node="{escape(_key(row.path))}"><td>{escape(" ".join(row.labels))}</td>'
        f'<td class="num">{escape(score(row.evaluation))}</td>'
        f"<td>{_balance(row.evaluation.win_rate(scale))}</td>{cells}</tr>"
    )


def _rate(outlook: Outlook, scale: float) -> str:
    """勝率を上の行の選択率と同じ桁に揃え、評価値換算はその右に続ける."""
    if outlook.win_rate is None:
        return '<span class="num">-</span>'
    return f'<span class="num">{percent(outlook.win_rate)}</span>（{outlook.cp(scale):+d}）'


def _balance(rate: float | None) -> str:
    """勝率50%を中央として、先手良しなら右、後手良しなら左に伸びる棒."""
    if rate is None:
        return ""
    side = "plus" if rate >= 0.5 else "minus"
    return f'<span class="balance"><i class="{side}" style="width:{abs(rate - 0.5) * 100:.2f}%"></i></span>'


def _footer(comparison: Comparison, scale: float) -> str:
    coverage = "".join(f'<td><span class="num">{percent(o.coverage)}</span></td>' for o in comparison.union)
    rates = "".join(f"<td>{_rate(o, scale)}</td>" for o in comparison.union)
    return (
        f'<tr><td>合計（網羅率）</td><td colspan="2"></td>{coverage}</tr>\n'
        f'<tr><td>先手期待勝率</td><td colspan="2"></td>{rates}</tr>'
    )


# ---- 盤面表示用のデータ ----


def _key(path: Sequence[str]) -> str:
    return " ".join(path)


def _positions(analysis: Analysis) -> dict[str, dict]:
    """表示しうる全局面。キーは現局面からの指し手をつないだ文字列."""
    result = {}
    nodes: dict[tuple[str, ...], Node] = {}
    for node in (node for tree in analysis.trees for node in tree.root.walk()):
        if node.evaluation or node.path not in nodes:  # 末端になっているツリーがあれば、その評価を使う
            nodes[node.path] = node
    paths = [*nodes, *((move.usi,) for move in analysis.comparison.moves)] if analysis.comparison else nodes
    for path in dict.fromkeys(paths):
        game = Game(analysis.game.initial_sfen, (*analysis.game.moves, *path))
        labels = path_labels(analysis.game, path)
        detail = [["局面", f"{game.ply}手目まで（{'▲先手番' if game.black_to_move else '△後手番'}）"]]
        if labels:
            detail.append(["進行", " ".join(labels)])
        if path in nodes and (evaluation := nodes[path].evaluation):
            suffix = {"lower": "以上", "upper": "以下"}.get(evaluation.bound, "")
            detail.append(["評価値", evaluation.text + suffix])
            if evaluation.detail:
                detail.append(["備考", evaluation.detail])
            if evaluation.depth is not None:
                nodes_text = f"、{evaluation.nodes:,}ノード" if evaluation.nodes is not None else ""
                detail.append(["探索", f"深さ{evaluation.depth}{nodes_text}"])
            if pv := pv_labels(game, evaluation.pv):
                detail.append(["読み筋", " ".join(pv)])
        detail.append(["SFEN", game.sfen])
        result[_key(path)] = {
            "sfen": game.sfen,
            "last": game.moves[-1] if game.moves else None,
            "detail": detail,
        }
    return result


def pv_labels(game: Game, pv: Sequence[str], limit: int = _PV_LENGTH) -> list[str]:
    """エンジンの読み筋を日本語表記にする（指せない手や特殊な記号が出たら、そこで打ち切る）."""
    labels = []
    for usi in pv[:limit]:
        if usi not in game.legal_moves:
            break
        labels.append(game.label(usi))
        game = game.child(usi)
    return labels
