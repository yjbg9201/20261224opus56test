import json
import subprocess
import sys

import pytest
from conftest import TablePolicy
from test_reports import ROOT, TABLE

from policy_tree import cli
from policy_tree.config import ConfigError, load_config

SFEN = ROOT.initial_sfen


@pytest.fixture
def models(monkeypatch, tmp_path):
    """モデルの読み込みを、渡された設定を記録するだけの方策に置き換える."""
    loaded = []

    def load(path, *, name=None, kind=None, temperature=1.0, **options):
        loaded.append({"path": path, "name": name, **options})
        return TablePolicy(ROOT, TABLE, name or "モデル", temperature=temperature)

    monkeypatch.setattr(cli, "load_policy", load)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "human").mkdir()
    (tmp_path / "human" / "manifest.json").touch()
    (tmp_path / "model.onnx").touch()
    return loaded


def engine_arguments(fake_engines, **config):
    """疑似エンジンは引数付きの Python なので、設定ファイルから起動する."""
    args = fake_engines.write(**config)
    lines = [f"path = {json.dumps(sys.executable)}", f"args = {json.dumps(args)}"]
    return "[engine]\n" + "\n".join(lines) + "\n"


def test_analyze_writes_all_reports(models, fake_engines, tmp_path, capsys):
    engine = engine_arguments(fake_engines, default=["info depth 3 score cp 100 pv 9i9h", "bestmove 9i9h"])
    config = tmp_path / "settings.toml"
    config.write_text(
        engine + '[[policy]]\npath = "model.onnx"\n[[policy]]\npath = "human"\n', encoding="utf-8"
    )
    arguments = ["analyze", "--config", str(config), "--position", SFEN, "--nodes", "10"]
    assert cli.main([*arguments, "--html", "out/a.html", "--json", "out/a.json"]) == 0
    captured = capsys.readouterr()
    assert "▲６七銀(57.4%)" in captured.out and "■ モデル(2)" in captured.out
    assert "評価中 4/4" in captured.err
    assert "go nodes 10" in fake_engines.received
    assert (tmp_path / "out/a.html").read_text(encoding="utf-8").startswith("<!doctype html>")
    data = json.loads((tmp_path / "out/a.json").read_text(encoding="utf-8"))
    assert [tree["name"] for tree in data["trees"]] == ["モデル", "モデル(2)"]


def test_command_line_overrides_the_config_file(models, tmp_path, capsys):
    (tmp_path / "policy_tree.toml").write_text(
        '[tree]\ndepth = 2\nwidth = [1, 2]\n[[policy]]\npath = "model.onnx"\n', encoding="utf-8"
    )
    assert cli.main(["analyze", "--position", SFEN, "--depth", "1"]) == 0  # 既定の設定ファイルを使う
    output = capsys.readouterr()
    assert "現局面──────▲６七銀(57.4%)" in output.out and "△" not in output.out
    assert "末端局面は評価しません" in output.err
    assert models[-1]["path"] == "model.onnx"

    arguments = [
        "--policy",
        "人=human",
        "--policy",
        "model.onnx",
        "--black-rating",
        "1500",
        "--white-rating",
        "1800",
    ]
    assert cli.main(["analyze", "--position", SFEN, "--no-engine", *arguments]) == 0
    assert models[1:] == [
        {"path": "human", "name": "人", "black_rating": 1500.0, "white_rating": 1800.0},
        {"path": "model.onnx", "name": None},  # レーティングは人間方策にだけ渡す
    ]


def test_record_file_and_ply(models, tmp_path, capsys):
    (tmp_path / "a.usi").write_text(f"sfen {SFEN} moves S*6g 5g6h", encoding="utf-8")
    assert (
        cli.main(["analyze", "--file", "a.usi", "--ply", "0", "--policy", "model.onnx", "--no-engine"]) == 0
    )
    assert "114手目まで" in capsys.readouterr().out


@pytest.mark.parametrize(
    "arguments,message",
    [
        ([], "方策モデルを"),
        (["--policy", "model.onnx", "--position", "startpos moves 7g7e"], "指せません"),
        (["--policy", "model.onnx", "--ply", "3"], "0〜0"),
        (["--policy", "model.onnx", "--file", "missing.kif"], "missing.kif"),
        (["--policy", "model.onnx", "--engine", "missing.exe"], "エンジンがありません"),
        (["--policy", "model.onnx", "--engine-option", "Threads"], "名前=値"),
        (["--policy", "model.onnx", "--depth", "0"], "深さは1以上"),
        (["--policy", "model.onnx", "--top", "0"], "top と scale"),
        (["--policy", "model.onnx", "--black-rating", "1500"], "人間方策"),
        (["--config", "missing.toml"], "設定ファイルを読み込めません"),
    ],
)
def test_errors_are_explained(models, capsys, arguments, message):
    assert cli.main(["analyze", *arguments]) == 1
    assert message in capsys.readouterr().err


def test_usage_errors(capsys):
    for arguments in ([], ["analyze", "--width", "a"], ["analyze", "--time", "1", "--nodes", "1"]):
        with pytest.raises(SystemExit):
            cli.main(arguments)


def test_module_entry_point():
    result = subprocess.run([sys.executable, "-m", "policy_tree", "--help"], capture_output=True, text=True)
    assert result.returncode == 0 and "build-gikou" in result.stdout


def test_config_paths_are_relative_to_the_file(tmp_path):
    (tmp_path / "sub").mkdir()
    path = tmp_path / "sub" / "a.toml"
    path.write_text(
        '[engine]\npath = "../engine/yane.exe"\n[engine.options]\nThreads = 8\n'
        f'[[policy]]\npath = "gikou"\nprogress = {json.dumps(str(tmp_path / "progress.bin"))}\n',
        encoding="utf-8",
    )
    config = load_config(path)
    assert config["engine"]["path"] == str(tmp_path / "engine" / "yane.exe")
    assert config["policy"][0]["path"] == str(tmp_path / "sub" / "gikou")
    assert config["policy"][0]["progress"] == str(tmp_path / "progress.bin")


@pytest.mark.parametrize(
    "text,message",
    [
        ("[tree\n", "書式"),
        ("[trees]\ndepth = 2\n", "trees"),
        ("[tree]\ndeapth = 2\n", "deapth"),
        ('[tree]\ndepth = "2"\n', "depth の値"),
        ("[tree]\ndepth = true\n", "depth の値"),
        ('[policy]\npath = "a"\n', "[[policy]]"),
        ('[[policy]]\nname = "a"\n', "path"),
        ("engine = 1\n", "[engine]"),
    ],
)
def test_config_errors(tmp_path, text, message):
    path = tmp_path / "a.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError) as error:
        load_config(path)
    assert message in str(error.value)
