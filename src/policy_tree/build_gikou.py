"""技巧の実現確率を計算する補助プログラム（native/gikou_policy.cc）のビルド.

特徴抽出は2000行近い C++ コードで、probability.bin の並びと1対1に対応している。書き写すと
技巧側の改造に追従できないので、モデルを学習した技巧のソースコードをそのまま使ってビルドする。
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

NATIVE = Path(__file__).parent / "native"
HELPER = NATIVE / ("gikou-policy.exe" if os.name == "nt" else "gikou-policy")

# 技巧の Makefile の TARGET=gikou（配布用。学習用コードを含まない）と同じ設定
_CXXFLAGS = (
    "-std=c++11 -O3 -DNDEBUG -DMINIMUM -DPSEUDO_RANDOM_DEVICE -msse4.2 -fno-exceptions -fno-rtti "
    "-D__STDC_CONSTANT_MACROS -fopenmp -w"
).split()


class BuildError(RuntimeError):
    """補助プログラムをビルドできないときのエラー."""


def build(source: str | Path, *, cxx: str = "g++", output: Path = HELPER) -> Path:
    """技巧のソースコード（リポジトリまたは src フォルダ）を使って補助プログラムを作る."""
    source = Path(source).expanduser().resolve()
    src = next((d for d in (source / "src", source) if (d / "move_probability.cc").is_file()), None)
    if src is None:
        raise BuildError(f"技巧のソースコード（src/move_probability.cc）が見つかりません: {source}")
    # move_probability.cc は gikou_policy.cc が取り込む。main.cc は main() が重複する。
    units = [NATIVE / "gikou_policy.cc"]
    units += [f for f in sorted(src.glob("*.cc")) if f.name not in ("main.cc", "move_probability.cc")]
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as work:

        def compile_unit(unit: Path) -> str:
            target = str(Path(work) / (unit.stem + ".o"))
            _run([cxx, *_CXXFLAGS, f"-I{src}", "-c", str(unit), "-o", target])
            return target

        with ThreadPoolExecutor(os.cpu_count()) as pool:
            objects = list(pool.map(compile_unit, units))
        built = Path(work) / output.name
        static = ["-static"] if os.name == "nt" else []  # MinGW の DLL を不要にする
        _run([cxx, *_CXXFLAGS, *static, "-o", str(built), *objects, "-lpthread"])
        output.write_bytes(built.read_bytes())
    output.chmod(0o755)
    return output


def _run(command: list[str]) -> None:
    try:
        result = subprocess.run(command, capture_output=True, text=True, errors="replace")
    except FileNotFoundError as error:
        raise BuildError(
            f"C++ コンパイラ {command[0]} が見つかりません（--cxx で指定できます。Windows は MinGW-w64 の g++）"
        ) from error
    if result.returncode != 0:
        raise BuildError(f"コンパイルに失敗しました: {' '.join(command)}\n{result.stderr.strip()[-4000:]}")
