# 推定進行ツリー検討ツール（policy-tree）

ある局面から方策モデル（policy）に従って深さ2〜3手の推定進行ツリーを作り、末端局面を USI エンジンで評価します。
複数のモデルのツリーを並べて、「その局面になる確率」と「そのときの評価値」を比較できます。

![レポートの例](docs/report.png)

## 読み込めるモデル

| プロジェクト | 指定するもの |
| --- | --- |
| 技巧（Gikou） | `probability.bin` |
| dlshogi（DeepLearningShogi） | `model.onnx`（方策の出力だけを使う） |
| shogi-human-policy | `manifest.json` と `policy.safetensors` のあるフォルダ |

技巧の実現確率ファイルは、配布物では `probability.bin` という名前です。`move_probability.bin` に改名していても読めます。

技巧のモデルは、序盤・中盤・終盤の重みを進行度に応じて混ぜて使います。
同じフォルダに技巧の `progress.bin` があれば進行度の計算に使い、技巧と同じ選択率になります。
なければ、盤上の駒の位置と持ち駒から進行度を近似します。
技巧2の公式モデルで比べると、近似しても選択率が最大の手は94%の局面で一致し、その選択率の差は平均2ポイントでした。

評価関数の `params.bin` は使いません。駒交換の損得を調べるのに必要な駒の価値だけ、技巧2の値を内蔵しています。

## 導入

Python 3.11〜3.13 が必要です。

```console
git clone https://github.com/yjbg9201/20261224opus56test
cd 20261224opus56test
pip install -e ".[dlshogi,human]"
```

使わないモデルの分は省けます（技巧だけなら `pip install -e .`）。

技巧のモデルを使う場合は、補助プログラムを一度だけビルドします。
モデルを学習した技巧のソースコードをそのまま使うので、特徴量を改造した技巧なら、そのリポジトリを指定してください。

```console
policy-tree build-gikou --source ../Gikou
```

x86-64 の CPU と g++ が必要です。Windows では MinGW-w64 の g++ を使います。

## 使い方

[`policy_tree.example.toml`](policy_tree.example.toml) を `policy_tree.toml` にコピーし、モデルとエンジンの場所を書き換えます。

```console
policy-tree analyze --file game.kif --ply 114 --html report.html
policy-tree analyze --position "startpos moves 7g7f 3c3d" --depth 3 --width 3,2,1
```

設定ファイルを使わず、すべて引数で指定することもできます。

```console
policy-tree analyze --file game.kif --ply 114 --policy gikou/probability.bin --policy model.onnx \
  --policy 人間=models/v0.1.1 --black-rating 1500 --white-rating 1800 \
  --engine engine/YaneuraOu.exe --engine-option Threads=8 --time 2
```

| 引数 | 内容 |
| --- | --- |
| `--file` / `--position` | 棋譜（KIF / KIFU / KI2 / CSA）、または SFEN・USI の position 文字列 |
| `--ply N` | 入力の開始局面から N 手進めた局面を調べる（省略時は末尾） |
| `--depth` / `--width` / `--min-prob` | ツリーの深さ、分岐数、展開する選択率の下限 |
| `--time` / `--nodes` / `--engine-depth` | 1局面あたりの探索量（既定は1秒） |
| `--html` / `--json` | 盤面つきレポートと、再利用向けデータの保存先 |
| `--no-engine` | 評価せず、選択率のツリーだけを作る |

残りの引数は `policy-tree analyze --help` で確認できます。

## 出力の見方

```text
■ 技巧
推定選択率上位     推定進行ツリー
▲３三歩成(33.9%)   現局面────┬─▲３三歩成(33.9%)─┬─△同玉(56.7%) (+14)
▲３八香(13.0%)     (114手目) │                  └─△同銀(32.8%) (-1288)
▲３九香(7.7%)                │
▲４六銀(6.2%)                └─▲３八香(13.0%)───┬─△３五香(34.8%) (-1347)
▲４六銀打(5.5%)                                 └─△３七桂成(29.3%) (-1377)

■ ツリー間の比較（現局面からの推移確率）
進行               評価値   技巧   dlshogi   人間R1500
-------------------------------------------------------
▲３三歩成 △同銀     -1288  11.1%*    86.9%*      82.8%*
▲３三歩成 △同玉       +14  19.2%*     6.4%*      10.4%*
```

評価値と勝率は、すべて**先手から見た値**です。

- **推移確率**: 現局面からその局面までの選択率の積。ほかのモデルのツリーにしかない進行についても計算し、全モデルを同じ進行の集合で比べます（`*` はそのモデル自身のツリーにある進行）。
- **網羅率**: 対象にした進行の推移確率の合計。低いほど、ツリーに現れていない進行が多く残っています。
- **先手期待勝率**: 末端の評価値を勝率に直し、推移確率で重み付けした平均。候補手の表では、その手を指した後について計算します。
- **双方最善の応手**: 評価した進行の中で、双方が自分に最も良い手を選んだ場合の続きと評価値。先手期待勝率との差が、相手の間違いやすさの目安になります。

テキストの縦線がずれる端末では `--ambiguous-width 2` を付けてください。

## 知っておくとよいこと

- 定跡にヒットすると探索せずに 0 点を返すエンジンがあるため、`OwnBook` と `USI_OwnBook` は自動で無効にします。
- エンジンが途中で異常終了した場合は、再起動して続けます。落ちる前までの評価を使った局面は「注意」に表示します。
- 千日手（4回目）と詰みの局面は、エンジンを使わずに判定します。
- 技巧の方策は、歩・角・飛が成らない手などを候補に含めません。これらの選択率は 0% になります。また、探索中に得られる統計を使う特徴は 0 として計算します。
- 人間方策は直前の指し手の履歴も使うので、SFEN より棋譜で渡す方が正確です。レーティングと残り時間は、ツリーの中では変化しないものとして扱います。
- dlshogi の入玉特徴量つきモデル（`NYUGYOKU_FEATURES`）も読めます。宣言の条件を超過した局面の特徴量は、2026年10月に dlshogi 側が変更する前の仕様で作ります。

## Python から使う

```python
from policy_tree import Game, Limit, TreeShape, UsiEngine, analyze, load_policy, render_html

game = Game.from_file("game.kif").at_ply(114)
policies = [load_policy("model.onnx"), load_policy("models/v0.1.1", black_rating=1500, white_rating=1500)]
with UsiEngine("engine/YaneuraOu.exe", options={"Threads": 4}) as engine:
    result = analyze(
        game, policies, shape=TreeShape(depth=2, width=(2,)), engine=engine, limit=Limit(seconds=1)
    )
for row in result.comparison.paths:
    print(" ".join(row.labels), row.evaluation.text, row.probs)
open("report.html", "w", encoding="utf-8").write(render_html(result))
```

## 開発

```console
pip install pytest ruff onnx
pytest
ruff check . && ruff format --check .
```

モデルの実物は使わず、合成した重みで検査します。技巧のテストには技巧のソースコードが必要です（既定は `../Gikou`、環境変数 `GIKOU_SOURCE` で変更可。なければ省略）。

## ライセンス

`src/policy_tree/native/gikou_policy.cc` と、それをビルドした補助プログラムは、技巧のソースコードを取り込むため GNU GPL v3 以降です。
