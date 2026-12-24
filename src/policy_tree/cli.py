"""コマンドライン."""

from __future__ import annotations

import argparse
import sys
from contextlib import ExitStack
from pathlib import Path

from .build_gikou import BuildError, build
from .config import DEFAULT_PATH, ConfigError, load_config
from .engine import EngineError, Limit, UsiEngine
from .game import Game, GameError
from .html_report import render_html
from .json_report import render_json
from .policies import Policy, PolicyError, detect_kind, load_policy
from .result import Analysis, analyze
from .text_report import TextReport
from .tree import TreeShape, path_labels


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # 端末の文字コードにない文字で止まらないようにする
    args = _parser().parse_args(argv)
    try:
        return args.run(args)
    except (GameError, PolicyError, EngineError, ConfigError, BuildError, OSError) as error:
        print(f"エラー: {error}", file=sys.stderr)
        return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="policy-tree",
        description="方策モデルに従う推定進行ツリーを作り、末端をUSIエンジンで評価して比較する",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("analyze", help="局面を解析する")
    run.set_defaults(run=_analyze)
    run.add_argument(
        "--config", type=Path, help=f"設定ファイル（省略時、カレントフォルダに {DEFAULT_PATH} があれば使う）"
    )
    group = run.add_argument_group("局面")
    source = group.add_mutually_exclusive_group()
    source.add_argument("--position", help="SFEN、または USI の position 文字列（省略時は平手の初期局面）")
    source.add_argument(
        "--file", type=Path, help="棋譜（KIF / KIFU / KI2 / CSA）または SFEN / USI のテキスト"
    )
    group.add_argument("--ply", type=int, help="入力の開始局面から何手進めた局面を解析するか（省略時は末尾）")
    group.add_argument("--encoding", help="棋譜の文字コード（省略時は UTF-8、CP932 の順に試す）")

    group = run.add_argument_group("方策モデル（指定すると、設定ファイルの policy は使わない）")
    group.add_argument(
        "--policy",
        action="append",
        metavar="[名前=]パス",
        help="技巧の probability.bin、dlshogi の .onnx、または shogi-human-policy のモデルのフォルダ。複数回指定できる",
    )
    for option, target in (("rating", "のレーティング"), ("time", "の残り時間（秒）")):
        for side, label in (("black", "先手"), ("white", "後手")):
            group.add_argument(f"--{side}-{option}", type=float, help=f"人間方策に与える{label}{target}")

    group = run.add_argument_group("ツリー")
    group.add_argument("--depth", type=int, help="深さ（手数。既定 2）")
    group.add_argument(
        "--width", type=_integers, metavar="N[,N...]", help="分岐数。1手目から順に指定（既定 2）"
    )
    group.add_argument("--min-prob", type=float, help="この選択率（0〜1）に満たない手は展開しない（既定 0）")
    group.add_argument("--top", type=int, help="選択率上位として表示する手数（既定 7）")

    group = run.add_argument_group("評価エンジン")
    group.add_argument("--engine", type=Path, help="USI エンジンの実行ファイル")
    group.add_argument("--engine-option", action="append", metavar="名前=値", help="setoption で送る設定")
    limit = group.add_mutually_exclusive_group()
    limit.add_argument("--time", type=float, help="1局面の思考時間（秒。既定 1）")
    limit.add_argument("--nodes", type=int, help="1局面の探索ノード数")
    limit.add_argument("--engine-depth", type=int, help="1局面の探索深さ")
    group.add_argument("--no-engine", action="store_true", help="評価せず、選択率のツリーだけを作る")
    group.add_argument(
        "--scale", type=float, help="評価値から勝率への換算 1/(1+exp(-評価値/SCALE))（既定 600）"
    )
    group.add_argument("--engine-log", type=Path, help="エンジンとの通信を記録するファイル")

    group = run.add_argument_group("出力（テキストは常に標準出力へ表示する）")
    group.add_argument("--html", type=Path, help="HTML レポートの保存先")
    group.add_argument("--json", type=Path, help="JSON の保存先")
    group.add_argument(
        "--ambiguous-width",
        type=int,
        choices=(1, 2),
        default=1,
        help="▲や罫線を何桁で表示する端末か。テキストの縦の線がずれるときは 2 にする（既定 1）",
    )

    helper = commands.add_parser("build-gikou", help="技巧の実現確率を計算する補助プログラムをビルドする")
    helper.set_defaults(run=_build_gikou)
    helper.add_argument("--source", type=Path, required=True, help="技巧のリポジトリ（または src フォルダ）")
    helper.add_argument("--cxx", default="g++", help="C++ コンパイラ（既定 g++）")
    return parser


def _build_gikou(args: argparse.Namespace) -> int:
    print(f"補助プログラムを作成しました: {build(args.source, cxx=args.cxx)}")
    return 0


def _analyze(args: argparse.Namespace) -> int:
    config = _merged_config(args)
    game = Game.from_file(args.file, encoding=args.encoding) if args.file else None
    game = (game or Game.from_usi(args.position or "startpos")).at_ply(args.ply)
    tree, engine = config["tree"], config["engine"]
    try:
        width = tree.get("width", 2)
        shape = TreeShape(
            depth=tree.get("depth", 2),
            width=tuple(width) if isinstance(width, list) else (width,),
            min_prob=tree.get("min_prob", 0.0),
        )
    except (ValueError, TypeError) as error:
        raise ConfigError(f"ツリーの設定が正しくありません: {error}") from error
    top, scale = tree.get("top", 7), engine.get("scale", 600.0)
    if top < 1 or scale <= 0:
        raise ConfigError("top と scale は正の数で指定してください")
    if not config["policy"]:
        raise ConfigError("方策モデルを --policy または設定ファイルの [[policy]] で指定してください")

    with ExitStack() as stack:
        policies: list[Policy] = []
        for options in config["policy"]:
            policies.append(stack.enter_context(load_policy(**options)))
            _progress(f"方策を読み込みました: {policies[-1].name}（{policies[-1].source}）")
        _make_names_unique(policies)

        usi, limit = None, None
        if not args.no_engine and "path" in engine:
            limit = Limit(seconds=engine.get("time"), nodes=engine.get("nodes"), depth=engine.get("depth"))
            log = (
                stack.enter_context(args.engine_log.open("w", encoding="utf-8")) if args.engine_log else None
            )
            usi = stack.enter_context(
                UsiEngine(engine["path"], args=engine.get("args", ()), options=engine.get("options"), log=log)
            )
            _progress(f"エンジンを起動しました: {usi.name}")
            for warning in usi.warnings:
                _progress(f"警告: {warning}")
        elif not args.no_engine:
            _progress("エンジンの指定がないため、末端局面は評価しません（--engine で指定できます）")

        analysis = analyze(
            game,
            policies,
            shape=shape,
            engine=usi,
            limit=limit,
            top=top,
            scale=scale,
            progress=lambda i, n, node: _progress(
                f"評価中 {i}/{n}: {' '.join(path_labels(game, node.path))}"
            ),
        )
        _write(args, analysis)
    return 0


def _write(args: argparse.Namespace, analysis: Analysis) -> None:
    print(TextReport(analysis, ambiguous=args.ambiguous_width).render(), end="")
    for path, render in ((args.html, render_html), (args.json, render_json)):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(render(analysis), encoding="utf-8")
            _progress(f"保存しました: {path}")


def _merged_config(args: argparse.Namespace) -> dict:
    """設定ファイルの内容を、コマンドラインの指定で上書きする."""
    path = args.config or (DEFAULT_PATH if DEFAULT_PATH.is_file() else None)
    config = load_config(path) if path else {"tree": {}, "engine": {}, "policy": []}
    if path:
        _progress(f"設定ファイル: {path}")

    for key in ("depth", "width", "min_prob", "top"):
        if getattr(args, key) is not None:
            config["tree"][key] = getattr(args, key)

    engine = config["engine"]
    if args.engine:
        engine["path"] = str(args.engine)
    for item in args.engine_option or []:
        name, separator, value = item.partition("=")
        if not separator:
            raise ConfigError(f"--engine-option は 名前=値 の形で指定してください: {item}")
        engine.setdefault("options", {})[name] = value
    limits = {"time": args.time, "nodes": args.nodes, "depth": args.engine_depth}
    if any(value is not None for value in limits.values()):
        engine.update(limits)
    elif not engine.keys() & limits.keys():
        engine["time"] = 1.0
    if args.scale is not None:
        engine["scale"] = args.scale

    if args.policy:
        config["policy"] = [_policy_argument(text) for text in args.policy]
    conditions = {
        key: value
        for key in ("black_rating", "white_rating", "black_time", "white_time")
        if (value := getattr(args, key)) is not None
    }
    if conditions:
        targets = [p for p in config["policy"] if _is_human(p)]
        if not targets:
            raise ConfigError("レーティングと残り時間は、人間方策（shogi-human-policy）でだけ使えます")
        for policy in targets:
            policy.update(conditions)
    return config


def _policy_argument(text: str) -> dict:
    name, separator, path = text.partition("=")
    if separator and not Path(text).exists():
        return {"name": name, "path": path}
    return {"path": text}


def _is_human(policy: dict) -> bool:
    return (policy.get("kind") or detect_kind(policy["path"])) == "human"


def _make_names_unique(policies: list[Policy]) -> None:
    """比較表で区別できるよう、同じ名前のモデルには番号を付ける."""
    seen: dict[str, int] = {}
    for policy in policies:
        seen[policy.name] = seen.get(policy.name, 0) + 1
        if seen[policy.name] > 1:
            policy.name += f"({seen[policy.name]})"


def _integers(text: str) -> list[int]:
    try:
        return [int(part) for part in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"2 または 3,2 のように指定してください: {text}") from None


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)
