import io
import sys
import time

import pytest

from policy_tree import engine as engine_module
from policy_tree.engine import EngineError, Evaluation, Limit, UsiEngine
from policy_tree.game import Game

BLACK = Game()  # 先手番
WHITE = Game(moves=("7g7f",))  # 後手番
NODES = Limit(nodes=1000)


@pytest.mark.parametrize(
    "game,score,expected",
    [
        (BLACK, "cp 120", Evaluation("cp", cp=120)),
        (WHITE, "cp 120", Evaluation("cp", cp=-120)),  # エンジンは手番側から見た値を返す
        (WHITE, "cp -2387", Evaluation("cp", cp=2387)),
        (BLACK, "mate 5", Evaluation("mate", winner="black", mate_in=5)),
        (WHITE, "mate 5", Evaluation("mate", winner="white", mate_in=5)),
        (WHITE, "mate -4", Evaluation("mate", winner="black", mate_in=4)),
        (BLACK, "mate +", Evaluation("mate", winner="black")),
        (BLACK, "mate -", Evaluation("mate", winner="white")),
        (BLACK, "cp 30 lowerbound", Evaluation("cp", cp=30, bound="lower")),
        (WHITE, "cp 30 lowerbound", Evaluation("cp", cp=-30, bound="upper")),
    ],
)
def test_scores_are_converted_to_black_view(fake_engines, game, score, expected):
    engine = fake_engines.start(
        default=[f"info depth 9 score {score} nodes 77 pv 2g2f 8c8d", "bestmove 2g2f"]
    )
    result = engine.evaluate(game, NODES)
    assert (result.kind, result.cp, result.winner, result.mate_in, result.bound) == (
        expected.kind,
        expected.cp,
        expected.winner,
        expected.mate_in,
        expected.bound,
    )
    assert (result.depth, result.nodes, result.pv) == (9, 77, ("2g2f", "8c8d"))


def test_last_score_of_the_first_line_is_used(fake_engines):
    engine = fake_engines.start(
        default=[
            "info string score cp 9999",
            "info depth 1 score cp 10 multipv 1 pv 2g2f",
            "info depth 2 score cp 20 multipv 1 pv 7g7f",
            "info depth 2 score cp 15 multipv 2 pv 2g2f",
            "info depth 3 nodes 500 currmove 2g2f",
            "info depth 3 string score cp 8888",
            "bestmove 7g7f",
        ]
    )
    assert engine.evaluate(BLACK, NODES).cp == 20


def test_declaration_win_and_missing_score(fake_engines):
    script = {
        WHITE.usi_position(): ["bestmove win"],
        BLACK.usi_position(): ["info string no score", "bestmove resign"],
    }
    engine = fake_engines.start(script=script)
    assert engine.evaluate(WHITE, NODES) == Evaluation("declared", winner="white")
    assert engine.evaluate(BLACK, NODES).kind == "failed"


@pytest.mark.parametrize(
    "limit,command",
    [
        (Limit(nodes=5000), "go nodes 5000"),
        (Limit(depth=12), "go depth 12"),
        (Limit(seconds=0.2), "go infinite"),
    ],
)
def test_limits(fake_engines, limit, command):
    stop = ["@wait_stop"] if limit.seconds else []
    engine = fake_engines.start(default=["info score cp 1 pv 2g2f", *stop, "bestmove 2g2f"])
    started = time.monotonic()
    assert engine.evaluate(BLACK, limit).cp == 1
    assert command in fake_engines.received
    assert ("stop" in fake_engines.received) == bool(limit.seconds)
    if limit.seconds:
        assert time.monotonic() - started >= limit.seconds


@pytest.mark.parametrize("kwargs", [{}, {"nodes": 1, "depth": 1}, {"nodes": 0}, {"seconds": -1.0}])
def test_invalid_limits(kwargs):
    with pytest.raises(EngineError):
        Limit(**kwargs)


def test_book_is_disabled_unless_requested(fake_engines):
    options = [
        "option name USI_Hash type spin default 256 min 1 max 1024",
        "option name USI_OwnBook type check default true",
        "option name OwnBook type check default true",
    ]
    fake_engines.start(options=options, engine_options={"USI_Hash": 64, "Ponder": True})
    assert "setoption name USI_OwnBook value false" in fake_engines.received
    assert "setoption name OwnBook value false" in fake_engines.received
    assert "setoption name USI_Hash value 64" in fake_engines.received
    assert fake_engines.engines[0].warnings == ["エンジンにないオプションです: Ponder"]

    fake_engines.start(options=options, engine_options={"OwnBook": True})
    assert "setoption name OwnBook value true" in fake_engines.received


def test_crash_is_retried_with_a_new_process(fake_engines, tmp_path):
    marker = tmp_path / "crashed"
    engine = fake_engines.start(
        default=[
            "info score cp 5 pv 2g2f",
            f"@crash_once {marker}",
            "info score cp 7 pv 2g2f",
            "bestmove 2g2f",
        ]
    )
    assert engine.evaluate(BLACK, NODES).cp == 7
    assert fake_engines.received.count("usi") == 2


def test_repeated_crash_does_not_stop_the_analysis(fake_engines):
    other = Game(moves=("2g2f",))
    script = {
        WHITE.usi_position(): ["info depth 3 score cp 5 pv 3c3d", "@crash"],
        other.usi_position(): ["@crash"],
        BLACK.usi_position(): ["info score cp 9 pv 2g2f", "bestmove 2g2f"],
    }
    engine = fake_engines.start(script=script)
    # 2回とも落ちたら、落ちる前までの評価を、その旨の説明を付けて使う
    partial = engine.evaluate(WHITE, NODES)
    assert (partial.cp, partial.depth) == (-5, 3)
    assert partial.detail == "エンジンが異常終了したため、途中までの探索による評価"
    failed = engine.evaluate(other, NODES)
    assert (failed.kind, failed.detail) == ("failed", "エンジンが異常終了した")
    complete = engine.evaluate(BLACK, NODES)
    assert (complete.cp, complete.detail) == (9, None)


def test_mate_found_before_a_crash_is_kept(fake_engines):
    # 技巧は、詰みのある局面を深さ8以上で探索すると異常終了することがある
    engine = fake_engines.start(default=["info score mate 1 pv G*5b", "@crash"])
    assert engine.evaluate(BLACK, NODES).text == "+1手詰"


def test_hanging_engine_is_given_up(fake_engines, monkeypatch):
    monkeypatch.setattr(engine_module, "_STOP_TIMEOUT", 0.2)
    engine = fake_engines.start(default=["@hang"], hang_timeout=0.2)
    result = engine.evaluate(BLACK, NODES)
    assert (result.kind, result.detail) == ("failed", "エンジンが応答しなくなった")


def test_startup_errors(tmp_path):
    with pytest.raises(EngineError, match="エンジンがありません"):
        UsiEngine(tmp_path / "missing.exe")
    with pytest.raises(EngineError, match="起動中に終了"):
        UsiEngine(sys.executable, args=["-c", "print('hello')"])


def test_finished_games_are_not_sent_to_the_engine(fake_engines):
    engine = fake_engines.start(default=["@crash"])
    mated = Game.from_usi("4k4/4G4/4G4/9/9/9/9/9/4K4 w - 1")
    assert engine.evaluate(mated, NODES) == Evaluation("mated", winner="black")
    draw = Game(moves=("2h3h", "8b7b", "3h2h", "7b8b") * 3)
    assert engine.evaluate(draw, NODES) == Evaluation("repetition")
    checks = Game("4k4/9/9/9/9/9/9/4R4/4K4 w - 1", ("5a4a", "5h4h", "4a5a", "4h5h") * 3)
    assert engine.evaluate(checks, NODES) == Evaluation("foul", winner="white")
    assert "go nodes 1000" not in fake_engines.received


def test_deeper_partial_result_is_kept(fake_engines, tmp_path):
    marker = tmp_path / "crashed"
    first = ["info depth 9 score cp 90 pv 2g2f", f"@crash_once {marker}"]
    engine = fake_engines.start(default=[*first, "info depth 4 score cp 40 pv 2g2f", "@crash"])
    # 2回目は台本の先頭（深さ9）からやり直し、深さ4を出力した後に落ちる
    assert engine.evaluate(BLACK, NODES).depth == 9


def test_log(fake_engines):
    log = io.StringIO()
    engine = fake_engines.start(default=["info score cp 1", "bestmove 2g2f"], log=log)
    engine.evaluate(BLACK, NODES)
    engine.close()
    log.close()  # 閉じた後に読み取りスレッドが書き込まないこと（書き込むと pytest が警告する）

    log = io.StringIO()
    engine = fake_engines.start(default=["info score cp 1", "bestmove 2g2f"], log=log)
    engine.evaluate(BLACK, NODES)
    assert "> position startpos" in log.getvalue()
    assert "< bestmove 2g2f" in log.getvalue()


@pytest.mark.parametrize(
    "evaluation,text,rate",
    [
        (Evaluation("cp", cp=2387), "+2387", 0.98163),
        (Evaluation("cp", cp=-581), "-581", 0.27521),
        (Evaluation("cp", cp=0), "0", 0.5),
        (Evaluation("cp", cp=10**9), "+1000000000", 1.0),
        (Evaluation("mate", winner="white", mate_in=5), "-5手詰", 0.0),
        (Evaluation("mate", winner="black"), "+詰", 1.0),
        (Evaluation("mated", winner="black"), "+詰み", 1.0),
        (Evaluation("repetition"), "千日手", 0.5),
        (Evaluation("foul", winner="white"), "-反則", 0.0),
        (Evaluation("declared", winner="black"), "+宣言", 1.0),
        (Evaluation("failed"), "評価不能", None),
    ],
)
def test_text_and_win_rate(evaluation, text, rate):
    assert evaluation.text == text
    assert evaluation.win_rate(600) == (rate if rate is None else pytest.approx(rate, abs=1e-5))
