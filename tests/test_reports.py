import json
import re

import pytest
from conftest import TablePolicy

from policy_tree.engine import Evaluation, Limit
from policy_tree.game import Game, GameError
from policy_tree.html_report import pv_labels, render_html
from policy_tree.json_report import render_json
from policy_tree.result import analyze
from policy_tree.text_report import TextReport
from policy_tree.tree import TreeShape

# 要望の画像と同じ手・同じ数値になる局面と方策（残りの確率は、ほかの手に割り振る）
ROOT = Game.from_usi("8k/9/1p7/9/2p6/9/4+b4/7R1/K8 b GSN2L 115")
TOP = {
    "S*6g": 0.574,
    "L*8e": 0.119,
    "2h2g": 0.053,
    "L*2f": 0.045,
    "G*2b": 0.029,
    "N*3f": 0.025,
    "G*2a": 0.023,
}
REST = ["9i8i", "9i8h", "9i9h", "2h1h", "2h3h", "2h4h", "2h5h", "2h6h", "2h7h", "2h8h"]
TABLE = {
    (): {**TOP, **dict.fromkeys(REST, (1 - sum(TOP.values())) / len(REST))},
    ("S*6g",): {"5g6h": 0.481, "5g4g": 0.214, "5g5f": 0.1525, "1a1b": 0.1525},
    ("L*8e",): {"8c8d": 0.336, "7e7f": 0.238, "5g5f": 0.213, "1a1b": 0.213},
}
SCORES = {("S*6g", "5g6h"): -581, ("S*6g", "5g4g"): 2387, ("L*8e", "8c8d"): 2165, ("L*8e", "7e7f"): 2565}


class FakeEngine:
    name = "Fake <Engine>"

    def __init__(self, detail=None):
        self.detail = detail

    def evaluate(self, game, limit):
        return Evaluation(
            "cp",
            cp=SCORES.get(game.moves, 0),
            depth=20,
            nodes=12345,
            pv=("9i9h", "1a1b", "xxxx"),
            detail=self.detail,
        )


def run(*names, engine=True, detail=None, **shape):
    policies = [TablePolicy(ROOT, TABLE, name) for name in names or ("技巧",)]
    options = dict(engine=FakeEngine(detail), limit=Limit(seconds=2)) if engine else {}
    return analyze(ROOT, policies, shape=TreeShape(**shape), **options)


PANEL = """\
■ 技巧
推定選択率上位   推定進行ツリー
▲６七銀(57.4%)   現局面────┬─▲６七銀(57.4%)─┬─△６八馬(48.1%) (-581)
▲８五香(11.9%)   (114手目) │                └─△４七馬(21.4%) (+2387)
▲２七飛(5.3%)              │
▲２六香(4.5%)              └─▲８五香(11.9%)─┬─△８四歩(33.6%) (+2165)
▲２二金(2.9%)                               └─△７六歩(23.8%) (+2565)
▲３六桂(2.5%)
▲２一金(2.3%)    その他情報：
"""


def test_text_panel_reproduces_the_requested_layout():
    text = TextReport(run()).render()
    assert PANEL in text
    assert "局面: 114手目まで（▲先手番）" in text
    assert "評価: Fake <Engine>（1局面 2秒）" in text


def test_text_is_aligned_for_both_character_widths():
    analysis = run()
    for ambiguous in (1, 2):
        report = TextReport(analysis, ambiguous=ambiguous)
        lines = report.render().splitlines()
        start = lines.index("■ 技巧") + 2
        # 分岐の罫線が、縦に同じ桁へ並ぶ
        columns = [
            {report.width(line[: m.start()]) for m in re.finditer("[┬│└├]", line)}
            for line in lines[start : start + 5]
        ]
        assert len(columns[0]) == 2 and columns[1] == columns[0]
        assert columns[2] < columns[0] and columns[3] == columns[0] and columns[4] < columns[0]


def test_text_comparison_tables():
    text = TextReport(run("A", "B")).render()
    assert "■ ツリー間の比較（現局面からの推移確率）" in text
    assert re.search(r"▲６七銀 △６八馬 +-581 +27\.6%\* +27\.6%\*", text)
    assert re.search(r"合計（網羅率） +46\.7% +46\.7%", text)
    assert "■ 進行ごとの推移確率と評価" in TextReport(run()).render()


def test_text_can_be_written_in_cp932():
    # Windows でファイルやパイプに出力しても、文字が失われないこと
    TextReport(run("A", "B", detail="途中までの評価")).render().encode("cp932")


def test_tree_without_engine():
    analysis = run(engine=False)
    text = TextReport(analysis).render()
    assert "△６八馬(48.1%)\n" in text and "評価" not in text
    html = render_html(analysis)
    assert "△６八馬(48.1%)" in html and "候補手の比較" not in html
    data = json.loads(render_json(analysis))
    assert data["engine"] is None and data["comparison"] is None


def test_incomplete_evaluations_are_reported():
    analysis = run(detail="エンジンが異常終了したため、途中までの探索による評価")
    message = "▲６七銀 △６八馬: エンジンが異常終了したため、途中までの探索による評価"
    assert message in TextReport(analysis).render()
    assert message in render_html(analysis)
    assert run().warnings == []


def test_html_report():
    html = render_html(run("技巧", '<script>alert("x")</script>', depth=1, width=(3,)))
    assert html.count("<script>alert") == 0  # モデル名などはエスケープする
    assert "&lt;script&gt;alert" in html and "Fake &lt;Engine&gt;" in html
    assert "{{" not in html
    assert not re.search(
        r"(?:src|href)=|https?://(?!www\.w3\.org/2000/svg)", html
    )  # 外部リソースに依存しない
    blob = re.search(r'<script type="application/json" id="positions">(.*?)</script>', html, re.S)[1]
    positions = json.loads(blob)
    # 画面から選べる局面には、すべて盤面のデータがある
    assert set(re.findall(r'data-node="([^"]*)"', html)) <= positions.keys()
    assert positions[""]["sfen"] == ROOT.sfen and positions[""]["last"] is None
    detail = dict(positions["S*6g"]["detail"])
    assert detail["進行"] == "▲６七銀" and detail["探索"] == "深さ20、12,345ノード"


def test_html_shows_the_evaluation_when_trees_have_different_depths():
    # 一方のツリーでは展開済み、もう一方では末端になっている局面（▲６七銀）
    shallow = {**TABLE, ("S*6g",): dict.fromkeys(["5g6h", "5g4g", "5g5f", "1a1b"], 0.25)}
    for order in ((TABLE, shallow), (shallow, TABLE)):
        policies = [TablePolicy(ROOT, table, name) for name, table in zip("AB", order, strict=True)]
        analysis = analyze(
            ROOT,
            policies,
            shape=TreeShape(width=(1, 2), min_prob=0.3),
            engine=FakeEngine(),
            limit=Limit(nodes=1),
        )
        html = render_html(analysis)
        blob = re.search(r'<script type="application/json" id="positions">(.*?)</script>', html, re.S)[1]
        assert "評価値" in dict(json.loads(blob)["S*6g"]["detail"])


def test_pv_labels_stop_at_unplayable_moves():
    game = ROOT.child("S*6g").child("5g6h")
    assert pv_labels(game, ("9i9h", "1a1b", "xxxx", "9h9i")) == ["▲９八玉", "△１二玉"]
    assert pv_labels(game, ("9i9h", "1a1b"), limit=1) == ["▲９八玉"]


def test_json_report():
    data = json.loads(render_json(run("A", "B")))
    assert data["position"] == {
        "usi": "position sfen 8k/9/1p7/9/2p6/9/4+b4/7R1/K8 b GSN2L 115",
        "sfen": "8k/9/1p7/9/2p6/9/4+b4/7R1/K8 b GSN2L 115",
        "ply": 114,
        "side_to_move": "black",
    }
    leaf = data["trees"][0]["root"]["children"][0]["children"][1]
    assert (leaf["path"], leaf["label"]) == (["S*6g", "5g4g"], "△４七馬")
    assert leaf["prob"] == pytest.approx(0.214)
    assert leaf["evaluation"]["cp"] == 2387 and leaf["evaluation"]["win_rate"] == pytest.approx(
        0.98163, abs=1e-5
    )
    row = data["comparison"]["paths"][0]
    assert row["path"] == ["S*6g", "5g6h"] and row["path_probs"] == pytest.approx([0.574 * 0.481] * 2)


def test_finished_position_is_rejected():
    mated = Game.from_usi("4k4/4G4/4G4/9/9/9/9/9/4K4 w - 1")
    with pytest.raises(GameError, match="対局が終わっています"):
        analyze(mated, [], shape=TreeShape())
