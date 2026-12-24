import pytest
from rsshogi.record import Record

from policy_tree.game import START_SFEN, Game, GameError

MOVES = ("7g7f", "3c3d", "8h2b+", "3a2b", "B*4e")
KIF = """手合割：平手
先手：先手の人
後手：後手の人
手数----指手---------消費時間--
   1 ７六歩(77)   ( 0:01/00:00:01)
   2 ３四歩(33)   ( 0:02/00:00:02)
*  9 これはコメント行
   3 ２二角成(88) ( 0:01/00:00:02)
   4 同　銀(31)   ( 0:01/00:00:03)
   5 ４五角打     ( 0:01/00:00:03)
   6 投了         ( 0:01/00:00:04)
"""


@pytest.mark.parametrize(
    "text",
    [
        "startpos moves 7g7f 3c3d",
        "position startpos moves 7g7f 3c3d",
        f"sfen {START_SFEN} moves 7g7f 3c3d",
        f"{START_SFEN} moves 7g7f 3c3d",
        f"{START_SFEN.removesuffix(' 1')} moves 7g7f 3c3d",
        f"{START_SFEN.removesuffix('1')}0 moves 7g7f 3c3d",
    ],
)
def test_usi_and_sfen_variants(text):
    game = Game.from_usi(text)
    assert game == Game(START_SFEN, ("7g7f", "3c3d"))
    assert game.usi_position() == "startpos moves 7g7f 3c3d"
    assert (game.ply, game.black_to_move) == (2, True)


def test_absolute_ply_of_sfen_without_moves():
    # 画像の「114手目」: 114手まで指された局面 = SFEN の手数 115、先手番
    game = Game.from_usi("4k4/9/9/9/9/9/9/9/4K4 b G 115")
    assert (game.ply, game.black_to_move) == (114, True)
    assert game.child("G*5b").ply == 115
    assert game.usi_position() == "sfen 4k4/9/9/9/9/9/9/9/4K4 b G 115"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "startpos 7g7f",
        "startpos moves 7g7e",
        "startpos moves 7g7f 7f7e",
        "startpos moves xxxx",
        "sfen foo b - 1",
        "9/9/9/9/9/9/9/9/9 b - 1",  # 玉がない
        "4k4/9/9/9/9/9/9/9/4K4 b 19P 1",  # 歩が19枚
        "4k4/9/9/9/9/9/9/9/4K4 b - x",
    ],
)
def test_invalid_positions(text):
    with pytest.raises(GameError):
        Game.from_usi(text)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp932"])
def test_kif_file(tmp_path, encoding):
    path = tmp_path / "棋譜.kif"
    path.write_bytes(KIF.encode(encoding))
    game = Game.from_file(path)
    assert game.moves == MOVES
    assert game.at_ply(2).moves == MOVES[:2]
    assert game.at_ply(0).moves == ()
    with pytest.raises(GameError):
        game.at_ply(6)


def test_kif_ignores_variations(tmp_path):
    path = tmp_path / "a.kif"
    path.write_text(KIF + "\n変化：3手\n   3 ２六歩(27)\n   4 ８四歩(83)\n", encoding="utf-8")
    assert Game.from_file(path).moves == MOVES


@pytest.mark.parametrize("suffix,method", [(".ki2", "to_ki2"), (".csa", "to_csa"), (".kifu", "to_kif")])
def test_other_record_formats(tmp_path, suffix, method):
    path = tmp_path / ("a" + suffix)
    path.write_text(getattr(Record.from_kif_str(KIF), method)(), encoding="utf-8")
    assert Game.from_file(path).moves == MOVES


def test_usi_file(tmp_path):
    path = tmp_path / "a.sfen"
    path.write_text("startpos moves 7g7f\n\n", encoding="utf-8")
    assert Game.from_file(path).moves == ("7g7f",)
    path.write_text("startpos moves 7g7f\nstartpos\n", encoding="utf-8")
    with pytest.raises(GameError, match="1行だけ"):
        Game.from_file(path)


@pytest.mark.parametrize(
    "name,text",
    [
        ("a.kif", "ただの文章です"),
        ("a.ki2", "ただの文章です"),
        ("a.csa", "ただの文章です"),
        ("a.kif", KIF.replace("８八", "").replace("２二角成(88)", "読めない手")),
        ("a.kif", KIF.replace("３四歩(33)", "３五歩(33)")),  # 指せない手
        ("a.pdf", KIF),
    ],
)
def test_unreadable_records_are_rejected(tmp_path, name, text):
    # 途中で黙って打ち切られた棋譜から、別の局面を解析してしまわないこと
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    with pytest.raises(GameError):
        Game.from_file(path)


def test_labels():
    game = Game.from_usi("startpos moves 7g7f 3c3d")
    assert game.label("8h2b+") == "▲２二角成"
    after = game.child("8h2b+")
    assert after.label("3a2b") == "△同銀"
    assert after.child("3a2b").label("B*4e") == "▲４五角"
    # 同じ行き先に動ける駒が2枚あるときは区別が付く
    two = Game.from_usi("4k4/9/9/9/9/9/9/3G1G3/4K4 b - 1")
    assert {two.label("6h5h"), two.label("4h5h")} == {"▲５八金左", "▲５八金右"}


def test_outcomes():
    assert Game().outcome is None
    assert Game.from_usi("4k4/4G4/4G4/9/9/9/9/9/4K4 w - 1").outcome == "mated"

    cycle = ("2h3h", "8b7b", "3h2h", "7b8b")
    assert Game(moves=cycle * 2).outcome is None
    assert Game(moves=cycle * 3).outcome == "draw"

    # 先手が王手をかけ続けた千日手は、手番の後手の勝ち
    checks = ("5a4a", "5h4h", "4a5a", "4h5h")
    start = "4k4/9/9/9/9/9/9/4R4/4K4 w - 1"
    assert Game(start, checks * 2).outcome is None
    assert Game(start, checks * 3).outcome == "win"
    assert Game(start, (checks * 3)[:-1]).outcome is None
