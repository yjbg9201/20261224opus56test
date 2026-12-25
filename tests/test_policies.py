"""3種類のモデルの読み込みと推論.

実物のモデルはリポジトリに入れられないので、合成した重みで確かめる。
"""

import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

import pytest
from rsshogi.core import Board

from policy_tree import build_gikou
from policy_tree.game import Game
from policy_tree.policies import PolicyError, detect_kind, load_policy

GAMES = [
    Game(),
    Game.from_usi("startpos moves 7g7f 3c3d 2g2f 4c4d"),
    Game.from_usi("startpos moves 7g7f 3c3d 8h2b+"),
    Game.from_usi("sfen ln6l/1r4gk1/p1s2gnpp/1pp1p4/9/2PPPP+p2/PPSG3PP/2G1R4/LNK5L w BS3Pbsn 1 moves 4c4d"),
    Game.from_usi("8k/9/1p7/9/2p6/9/4+b4/7R1/K8 b GSN2L 115"),
]


def flipped(game):
    """先後を入れ替え、盤を180度回した同じ局面."""
    board, turn, hands, ply = game.initial_sfen.split()
    squares = re.findall(r"\+?[A-Za-z]|\d|/", board)
    sfen = " ".join(["".join(reversed(squares)).swapcase(), "wb"["bw".index(turn)], hands.swapcase(), ply])
    return Game(sfen, tuple(flipped_move(usi) for usi in game.moves)).checked()


def flipped_move(usi):
    turn = str.maketrans("123456789abcdefghi", "987654321ihgfedcba")
    return usi[:2] + usi[2:].translate(turn) if usi[1] == "*" else usi.translate(turn)


def assert_distribution(policy, game, probabilities):
    assert probabilities and set(probabilities) <= set(game.legal_moves)
    assert sum(probabilities.values()) == pytest.approx(1)
    assert list(probabilities.values()) == sorted(probabilities.values(), reverse=True)


# ---- 種別の判別 ----


@pytest.mark.parametrize(
    "names,target,kind",
    [
        (["probability.bin"], "probability.bin", "gikou"),
        (["move_probability.bin"], "move_probability.bin", "gikou"),
        (["move_probability.bin", "progress.bin"], "", "gikou"),
        (["model.onnx"], "model.onnx", "dlshogi"),
        (["model.onnx"], "", "dlshogi"),
        (["manifest.json", "policy.safetensors"], "", "human"),
        (["manifest.json", "policy.safetensors"], "policy.safetensors", "human"),
        (["manifest.json", "policy.safetensors"], "manifest.json", "human"),
    ],
)
def test_detect_kind(tmp_path, names, target, kind):
    for name in names:
        (tmp_path / name).touch()
    assert detect_kind(tmp_path / target) == kind


def test_unknown_models_are_rejected(tmp_path):
    (tmp_path / "readme.txt").touch()
    for path in (tmp_path, tmp_path / "readme.txt", tmp_path / "missing.onnx"):
        with pytest.raises(PolicyError):
            detect_kind(path)
    with pytest.raises(PolicyError, match="black_rating"):
        load_policy(tmp_path, kind="dlshogi", black_rating=1500)
    with pytest.raises(PolicyError, match="kind"):
        load_policy(tmp_path, kind="other")


# ---- dlshogi ----


def make_onnx(path, *, channels=57, batch="batch_size", output="output_policy", seed=0):
    """入力の1x1畳み込みを足し合わせるだけの、dlshogi と同じ入出力のモデル."""
    np, onnx = pytest.importorskip("numpy"), pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(seed)
    kernels = [rng.normal(0, 0.3, (27, c, 1, 1)).astype(np.float32) for c in (62, channels)]
    bias = rng.normal(0, 1, (1, 2187)).astype(np.float32)
    nodes = [
        helper.make_node("Conv", ["input1", "w1"], ["h1"]),
        helper.make_node("Conv", ["input2", "w2"], ["h2"]),
        helper.make_node("Add", ["h1", "h2"], ["h"]),
        helper.make_node("Flatten", ["h"], ["f"]),
        helper.make_node("Add", ["f", "b"], [output]),
        helper.make_node("ReduceMean", ["f"], ["output_value"], axes=[1], keepdims=1),
    ]
    inputs = [
        helper.make_tensor_value_info(f"input{i}", TensorProto.FLOAT, [batch, c, 9, 9])
        for i, c in ((1, 62), (2, channels))
    ]
    outputs = [
        helper.make_tensor_value_info(output, TensorProto.FLOAT, [batch, 2187]),
        helper.make_tensor_value_info("output_value", TensorProto.FLOAT, [batch, 1]),
    ]
    weights = [
        numpy_helper.from_array(a, n) for a, n in zip([*kernels, bias], ["w1", "w2", "b"], strict=True)
    ]
    graph = helper.make_graph(nodes, "policy", inputs, outputs, weights)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.save(model, str(path))
    return kernels, bias


@pytest.fixture
def ort():
    return pytest.importorskip("onnxruntime")


# dlshogi（DeepLearningShogi）の C++ 実装が出力した特徴量のハッシュ値（SFEN, 通常, 入玉特徴量つき）
# 後手番・王手・成駒・入玉、宣言条件を超過した局面を含む
DLSHOGI_FEATURES = [
    (
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
        "1eceb98cddf1c2ed",
        "d306f1f45af396bd",
    ),
    (
        "2+B1pg2l/5sk2/+R2pgpnpp/6Pn1/5n3/2P6/P+rpP1PSPP/5N1K1/4PG2L b SL4Pbgsl 115",
        "33cb775e843706ce",
        "763e827e4ee137e2",
    ),
    (
        "4pg2l/6k2/+R2p+Bpspp/7n1/5n3/2P6/P+rpP1PSPP/5N1K1/4PG2L w GSNL4Pbgslp 118",
        "ad68b29252313d31",
        "87506dd5499b1012",
    ),
    (
        "+L+P1g+b4/K2+b+S4/+P1+N6/2+p2+r1+P+p/G6+N+P/2+P+P3G1/2+L+S+P1+P+P1/+r3+P4/k+N2+l4 b GSL5Psnp 1",
        "c5924b7b466508c3",
        "79920a64ac2dfd30",
    ),
    (
        "2+P+p+p2+r1/+p2+N4K/1+p+p4+p1/4+b2G1/3+b3g+p/+N1+P+l+p+s2+l/5+s3/1+n2+R3+p/+P1+Pk1+s+s1+l w P2gnl4p 1",
        "75ae8b314550630e",
        "acd832a18315a2c9",
    ),
    (
        "3+P2+N+b1/+P1K5+P/1+p2+L4/1G4+L2/1+P1+P+P4/4+P1+P+N+P/+N4k1+P1/3+P3+b+R/3+p+SG3 w RGN2L4Pg3sp 1",
        "0bf3519a6768c621",
        "3a6301ebee2ffdc8",
    ),
    (
        "7G+P/G2+P+R3+N/K1+P+N2+L+P+P/1+P1+S2+S2/4+P+B1+L1/+S3+P4/5+P1+P1/k1+P2+P3/3G1G+B+P1 b RS2N2L5P 1",
        "a00f7341343ef1f3",
        "326844d01962ce3d",
    ),
]


@pytest.mark.parametrize("sfen,normal,nyugyoku", DLSHOGI_FEATURES)
def test_dlshogi_features_match_the_original(sfen, normal, nyugyoku):
    np = pytest.importorskip("numpy")
    from policy_tree.policies.dlshogi import input_features

    for expected, options in ((normal, {}), (nyugyoku, {"nyugyoku": True})):
        packed = [np.packbits(x.astype(bool)).tobytes() for x in input_features(Board(sfen=sfen), **options)]
        assert hashlib.sha256(b"".join(packed)).hexdigest()[:16] == expected


def dlshogi_label(usi, black):
    """dlshogi の make_move_label() を、USI の指し手から直接計算する."""

    def square(text):
        index = (int(text[0]) - 1) * 9 + "abcdefghi".index(text[1])
        return index if black else 80 - index

    to = square(usi[2:4])
    if usi[1] == "*":
        return 81 * (20 + "PLNSBRG".index(usi[0])) + to
    origin = square(usi[:2])
    dx, dy = origin // 9 - to // 9, to % 9 - origin % 9
    if abs(dx) == 1 and dy == -2:
        direction = 8 if dx < 0 else 9
    else:
        sign = ((dx > 0) - (dx < 0), (dy > 0) - (dy < 0))
        order = [(0, -1), (-1, -1), (1, -1), (-1, 0), (1, 0), (0, 1), (-1, 1), (1, 1)]
        direction = order.index(sign)
    return 81 * (direction + 10 * usi.endswith("+")) + to


def test_dlshogi_policy_matches_direct_calculation(tmp_path, ort):
    np = pytest.importorskip("numpy")
    from policy_tree.policies.dlshogi import input_features

    (w1, w2), bias = make_onnx(tmp_path / "model.onnx")
    policy = load_policy(tmp_path / "model.onnx")
    assert (policy.kind, policy.name) == ("dlshogi", "dlshogi")
    for game, result in zip(GAMES, policy.predict(GAMES), strict=True):
        assert_distribution(policy, game, result)
        x1, x2 = input_features(game.board)
        logits = np.einsum("oc,cyx->oyx", w1[..., 0, 0], x1) + np.einsum("oc,cyx->oyx", w2[..., 0, 0], x2)
        logits = logits.reshape(-1) + bias[0]
        z = {usi: float(logits[dlshogi_label(usi, game.black_to_move)]) for usi in game.legal_moves}
        total = sum(np.exp(v) for v in z.values())
        assert result == pytest.approx({usi: np.exp(v) / total for usi, v in z.items()}, rel=1e-4)


def test_dlshogi_policy_is_symmetric(tmp_path, ort):
    make_onnx(tmp_path / "model.onnx")
    policy = load_policy(tmp_path)
    for game in GAMES:
        original, mirrored = policy.predict([game, flipped(game)])
        assert {flipped_move(u): p for u, p in original.items()} == pytest.approx(mirrored, rel=1e-4)


@pytest.mark.parametrize("options", [{"batch": 3}, {"channels": 119}])
def test_dlshogi_model_variants(tmp_path, ort, options):
    # バッチサイズ固定のモデルと、入玉特徴量つき（NYUGYOKU_FEATURES）のモデル
    make_onnx(tmp_path / "model.onnx", **options)
    policy = load_policy(tmp_path / "model.onnx")
    for game, result in zip(GAMES, policy.predict(GAMES), strict=True):
        assert_distribution(policy, game, result)


@pytest.mark.parametrize("options", [{"channels": 60}, {"output": "policy"}])
def test_other_onnx_models_are_rejected(tmp_path, ort, options):
    make_onnx(tmp_path / "model.onnx", **options)
    with pytest.raises(PolicyError):
        load_policy(tmp_path / "model.onnx")


def test_dlshogi_errors(tmp_path, ort):
    (tmp_path / "broken.onnx").write_bytes(b"broken")
    with pytest.raises(PolicyError, match="読み込めません"):
        load_policy(tmp_path / "broken.onnx")
    make_onnx(tmp_path / "model.onnx")
    with pytest.raises(PolicyError, match="device"):
        load_policy(tmp_path / "model.onnx", device="tpu")


# ---- 技巧 ----

GIKOU_SOURCE = Path(os.environ.get("GIKOU_SOURCE", Path(__file__).parents[2] / "Gikou"))
# 下の合成重みを、技巧本体の MoveProbability::ComputeProbabilities() に与えて得た値（上位4手）。
GIKOU_EXPECTED = {
    0: (30, {"2h3h": 0.1636315, "2h7h": 0.148096, "2h5h": 0.1286043, "2h1h": 0.1279979}),
    1: (36, {"2h2g": 0.2077295, "2h7h": 0.1735962, "2h5h": 0.0741589, "2h3h": 0.0719577}),
    3: (130, {"5h3h": 0.0197512, "5h5g": 0.0183188, "5h4h": 0.0164054, "5h1h": 0.0161868}),
}


@pytest.fixture(scope="session")
def gikou_helper(tmp_path_factory):
    if not (GIKOU_SOURCE / "src" / "move_probability.cc").is_file():
        pytest.skip("技巧のソースコードがありません（GIKOU_SOURCE で場所を指定できます）")
    return build_gikou.build(GIKOU_SOURCE, output=tmp_path_factory.mktemp("bin") / build_gikou.HELPER.name)


@pytest.fixture(scope="session")
def gikou_files(tmp_path_factory):
    np = pytest.importorskip("numpy")
    directory = tmp_path_factory.mktemp("gikou")
    i, j = np.arange(1322572, dtype=np.float64)[:, None], np.arange(4, dtype=np.float64)[None]
    (np.sin(i * 0.7310 + j * 1.9) * 0.4).astype("<f4").tofile(directory / "probability.bin")
    k = np.arange(170910, dtype=np.float64)
    np.round(np.cos(k * 0.517) * 6000).astype("<i4").tofile(directory / "progress.bin")
    return directory


# 進行度の近似式を使う場合の進行度と上位3手（C++ とは別に、Python で計算した値）
GIKOU_APPROXIMATE = [
    (0.0, {"2h7h": 0.3260229, "2h3h": 0.2223721, "2h1h": 0.1783873}),
    (0.0, {"2h7h": 0.4562963, "2h2g": 0.3510401, "2h5h": 0.0535896}),
    (0.048961, {"8b3b": 0.5295026, "8b7b": 0.142251, "8b9b": 0.1130439}),
    (0.540598, {"7i8h": 0.0232893, "7i6h": 0.0226251, "1i1h": 0.0159546}),
    (0.925202, {"N*2e": 0.0440075, "S*2b": 0.0259201, "S*4b": 0.0207687}),
]


def test_gikou_policy_matches_the_engine(gikou_helper, gikou_files):
    with load_policy(gikou_files, helper=gikou_helper) as policy:
        assert (policy.kind, policy.name, policy.notes) == ("gikou", "技巧", [])
        results = policy.predict(GAMES)
    for game, result in zip(GAMES, results, strict=True):
        assert_distribution(policy, game, result)
    for index, (count, top) in GIKOU_EXPECTED.items():
        assert len(results[index]) == count
        assert dict(list(results[index].items())[:4]) == pytest.approx(top, rel=1e-5)


@pytest.mark.parametrize("name", ["probability.bin", "move_probability.bin"])
def test_gikou_policy_needs_only_the_probability_file(gikou_helper, gikou_files, tmp_path, name):
    shutil.copy(gikou_files / "probability.bin", tmp_path / name)
    with load_policy(tmp_path / name, helper=gikou_helper) as policy:
        assert "進行度は近似値" in policy.notes[0]
        for game, (progress, top) in zip(GAMES, GIKOU_APPROXIMATE, strict=True):
            assert policy._request(game)["progress"] == pytest.approx(progress, abs=1e-6)
            result = policy.predict([game])[0]
            assert_distribution(policy, game, result)
            assert dict(list(result.items())[:3]) == pytest.approx(top, rel=1e-4)


def test_gikou_pawn_drop_mates_are_removed(gikou_helper, gikou_files):
    # 技巧の指し手生成は打ち歩詰めを除かない（△４八歩打は、先手玉が詰むので反則）
    game = Game.from_usi("ln2g1kn+B/4psg2/3p3p1/prp5P/5Pp1p/P1P1g4/1PSPPsN2/1BG6/LN2LKPrL w S3p 84")
    with load_policy(gikou_files, helper=gikou_helper) as policy:
        assert "P*4h" in policy._request(game)["moves"]
        result = policy.predict([game])[0]
    assert "P*4h" not in result
    assert_distribution(policy, game, result)


def test_gikou_policy_uses_recent_moves(gikou_helper, gikou_files):
    game = GAMES[1]
    without_history = Game(game.sfen)
    with load_policy(gikou_files / "probability.bin", helper=gikou_helper, name="G") as policy:
        assert policy.name == "G"
        after, bare = policy.predict([game, without_history])
    assert after.keys() == bare.keys() and after != pytest.approx(bare, rel=1e-3)


def test_gikou_errors(tmp_path, gikou_helper, gikou_files):
    weights = tmp_path / "move_probability.bin"
    weights.write_bytes(b"\0" * 16)
    with pytest.raises(PolicyError, match="サイズが合いません（16 バイト"):
        load_policy(weights, helper=gikou_helper)
    with pytest.raises(PolicyError, match="missing.bin: 読み込めません"):
        load_policy(gikou_files, helper=gikou_helper, progress=tmp_path / "missing.bin")
    with pytest.raises(PolicyError, match="move_probability.bin: サイズが合いません"):
        load_policy(gikou_files, helper=gikou_helper, progress=weights)
    with pytest.raises(PolicyError, match="build-gikou"):
        load_policy(gikou_files, helper=tmp_path / "missing")
    with pytest.raises(PolicyError, match="(?s)異常終了.*build-gikou"):
        load_policy(gikou_files, helper=sys.executable)  # 版の合わない補助プログラムの代わり
    policy = load_policy(gikou_files, helper=gikou_helper)
    policy._process.kill()
    policy._process.wait()
    with pytest.raises(PolicyError, match="接続できません|異常終了"):
        policy.predict([Game()])


def test_build_errors(tmp_path):
    with pytest.raises(build_gikou.BuildError, match="move_probability.cc"):
        build_gikou.build(tmp_path)
    (tmp_path / "move_probability.cc").write_text("#error broken\n")
    with pytest.raises(build_gikou.BuildError, match="broken"):
        build_gikou.build(tmp_path, output=tmp_path / "helper")
    with pytest.raises(build_gikou.BuildError, match="コンパイラ"):
        build_gikou.build(tmp_path, cxx="no-such-compiler", output=tmp_path / "helper")


# ---- shogi-human-policy ----


@pytest.fixture(scope="session")
def human_model(tmp_path_factory):
    """公式パッケージが受け付ける形式の、小さな乱数モデル."""
    package = pytest.importorskip("shogi_human_policy")
    torch = pytest.importorskip("torch")
    from importlib.resources import files

    from safetensors.torch import save_file
    from shogi_human_policy.network import ModelSpec, parameter_shapes

    architecture = dict(
        model_family="shogi_transformer_v2",
        pe_input_layout="compact_2629",
        encoder_qk_norm="rms",
        hidden_dim=8,
        mha_dim=12,
        num_layers=2,
        num_attention_heads=3,
        intermediate_size=12,
        enc_channels=2,
        smolgen_hidden_channels=2,
        smolgen_hidden_dim=4,
        smolgen_gen_dim=3,
        policy_dim=4,
    )
    directory = tmp_path_factory.mktemp("human")
    generator = torch.Generator().manual_seed(0)
    shapes = parameter_shapes(ModelSpec.from_dict(architecture))
    weights = directory / "policy.safetensors"
    save_file({k: torch.randn(s, generator=generator) for k, s in shapes.items()}, str(weights))
    geometry = files("shogi_human_policy").joinpath("geometry.npz").read_bytes()
    manifest = dict(
        schema="shogi-human-policy-v1",
        architecture=architecture,
        selection="ema",
        policy_labels=1496,
        history_frames=8,
        history_padding="zero_board_hand31",
        draw_reference_plies=320,
        conditioning=dict(
            rating_order=["self", "opponent"],
            rating_center=1500,
            rating_scale=1500,
            time_encoding="log1p(seconds)/log1p(3600)",
            missing="paired rating and clock masks after normalization",
        ),
        files={weights.name: hashlib.sha256(weights.read_bytes()).hexdigest()},
        geometry_sha256=hashlib.sha256(geometry).hexdigest(),
    )
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return package, directory


def test_human_policy_receives_conditions_from_the_side_to_move(human_model):
    package, directory = human_model
    policy = load_policy(directory, black_rating=800, white_rating=2600, black_time=600, white_time=5)
    assert (policy.kind, policy.name) == ("human", "人間R800/2600")
    model = package.PolicyModel.from_directory(directory)
    for game, result in zip(GAMES, policy.predict(GAMES), strict=True):
        assert_distribution(policy, game, result)
        # 公式 API には (手番側, 相手側) の順で渡す
        black, white = (800, 600), (2600, 5)
        own, other = (black, white) if game.black_to_move else (white, black)
        expected = model.predict(
            package.Position(game.initial_sfen, game.moves),
            package.Conditions(ratings=(own[0], other[0]), clocks=(own[1], other[1])),
        )
        assert result == pytest.approx({m.usi: m.probability for m in expected.moves}, rel=1e-3, abs=1e-6)


def test_human_policy_without_conditions(human_model):
    _, directory = human_model
    plain = load_policy(directory / "manifest.json")
    assert plain.name == "人間"
    rated = load_policy(directory, black_rating=1500, white_rating=1500)
    assert rated.name == "人間R1500"
    assert plain.predict(GAMES[:1])[0] != pytest.approx(rated.predict(GAMES[:1])[0], rel=1e-3)


def test_human_errors(human_model, tmp_path):
    _, directory = human_model
    with pytest.raises(PolicyError, match="両方"):
        load_policy(directory, black_rating=1500)
    with pytest.raises(PolicyError, match="人間方策を読み込めません"):
        load_policy(directory, black_rating=-1, white_rating=1500)
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(PolicyError, match="policy.safetensors がありません"):
        load_policy(tmp_path)
