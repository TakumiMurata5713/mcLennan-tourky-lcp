# mclennan-tourky-lcp

McLennan and Tourky (2006) の模倣ゲーム法を、Julia の
[QuantEcon.jl](https://github.com/QuantEcon/QuantEcon.jl) と
[GameTheory.jl](https://github.com/QuantEcon/GameTheory.jl) に実装した変更をまとめたリポジトリです。
各反復で解く模倣ゲームを**線形相補性問題（LCP）**として定式化し、`lcp_lemke` の部品を使った
相補ピボット（Lemke–Howson 法）で解きます。

このリポジトリには、2 つのパッケージで追加・変更したファイルと、その差分（パッチ）だけが入っています。
パッケージ全体は、次のフォークのブランチにあります。

| パッケージ | ブランチ | 元にしたコミット |
|---|---|---|
| QuantEcon.jl | [TakumiMurata5713/QuantEcon.jl `compute-fp-imitation-game`](https://github.com/TakumiMurata5713/QuantEcon.jl/tree/compute-fp-imitation-game) | `4d15458`（ENH: Add `arnoldi_solve` (#415)） |
| GameTheory.jl | [TakumiMurata5713/GameTheory.jl `mclennan-tourky`](https://github.com/TakumiMurata5713/GameTheory.jl/tree/mclennan-tourky) | `9deacae`（TEST: Re-enable the Aqua `persistent_tasks` check (#258)） |

## 構成

```
QuantEcon.jl/        変更後のファイル（src/compute_fp.jl, src/lcp_lemke.jl, テスト）
GameTheory.jl/       変更後のファイル（src/mclennan_tourky.jl など, テスト）
patches/             git format-patch 形式の差分（それぞれ 1 コミット）
pr_descriptions/     公式リポジトリへの PR 説明文（英語）
```

## 変更箇所

### QuantEcon.jl

| 処理 | 関数 | ファイル | 区分 |
|---|---|---|---|
| 入口 | `compute_fixed_point(T, v; method=:imitation_game)` | `src/compute_fp.jl` | 変更（`method` キーワードを追加。既定の `:iteration` は不変） |
| 点列 $x_{m+1}=\sum_j \rho_j y_j$ を作る反復 | `_compute_fixed_point_ig` | `src/compute_fp.jl` | 新規 |
| 模倣ゲームの $M, q$ を作り（利得を列ごとに最小 1 へずらす前処理を含む）、LCP を解いて $\rho$ を返す。失敗時は警告 | `_solve_imitation_game` | `src/compute_fp.jl` | 新規 |
| $z = 0$ から $z_k$ を入れる相補ピボット | `_lcp_lemke_howson!` | `src/lcp_lemke.jl` | 新規 |
| 比検定・ピボット・解の取り出し | `_lex_min_ratio_test!`, `_pivoting!` ほか | `src/pivoting.jl` など | 再利用（変更なし） |

`_lcp_lemke_howson!` は `lcp_lemke!` から次の 3 点だけを変えたものです。

1. $q \ge 0$ でも自明な解 $z = 0$ を返して終わらない
2. 最初に入る変数を人工変数 $z_0$ ではなく $z_k$（`init_pivot`）にする
3. $w_k$ か $z_k$ が基底から出たら終了する

### GameTheory.jl

| 処理 | 関数 | ファイル | 区分 |
|---|---|---|---|
| 最適反応セレクション $T$ と $\varepsilon$-ナッシュ均衡の判定を作り、QuantEcon.jl の `_compute_fixed_point_ig` に渡す | `mclennan_tourky`, `MTResult` | `src/mclennan_tourky.jl` | 新規 |
| 読み込みと export、ドキュメント、テストの登録 | — | `src/GameTheory.jl` ほか | 追加のみ |

## なぜ LCP で解くのか

QuantEcon.py では模倣ゲームを `game_theory` の Lemke–Howson で解いています。
Julia では GameTheory.jl が QuantEcon.jl に依存しているため、不動点計算のある QuantEcon.jl から
GameTheory.jl の `lemke_howson` を呼べません。そこで模倣ゲームを

$$
M = \begin{pmatrix} 0 & -A \\ -I & 0 \end{pmatrix}, \qquad q = \mathbf 1
$$

の LCP として書き、QuantEcon.jl にある `lcp_lemke` の部品で解きます。
$M$ の対角ブロックが 0 なので、ピボットの順序は 2 枚のタブローを使う Lemke–Howson 法と一致します。

## 使い方

フォークのブランチを使う場合（GameTheory.jl は変更後の QuantEcon.jl を必要とします）:

```julia
using Pkg
Pkg.add(url="https://github.com/TakumiMurata5713/QuantEcon.jl", rev="compute-fp-imitation-game")
Pkg.add(url="https://github.com/TakumiMurata5713/GameTheory.jl", rev="mclennan-tourky")

using GameTheory
payoff_array = zeros(2, 2, 2)
payoff_array[1, :, :] .= 1.0
payoff_array[2, 1, 1] = 2.0
g = NormalFormGame(ntuple(_ -> Player(payoff_array), 3))
NE, res = mclennan_tourky(g; epsilon=1e-5, full_output=Val(true))
NE[1]           # ≈ [0.7071, 0.2929]
res.num_iter    # 18
```

パッチを公式リポジトリに当てる場合:

```bash
git -C QuantEcon.jl checkout 4d15458 && git -C QuantEcon.jl am ../mclennan-tourky-lcp/patches/QuantEcon.jl.patch
git -C GameTheory.jl checkout 9deacae && git -C GameTheory.jl am ../mclennan-tourky-lcp/patches/GameTheory.jl.patch
```

## 検証

- `Pkg.test()` 相当のテスト：QuantEcon.jl の `test_compute_fp.jl`（52）と `test_lcp_lemke.jl`（112）、
  GameTheory.jl の `test_mclennan_tourky.jl`（115）がすべて通過。
- LCP 版と 2 枚タブローの Lemke–Howson 法：ランダムな 2 人ゲーム 300 個 × すべての初期ピボット（3006 回）で、
  ピボット回数がすべて一致し、均衡の差は最大 3.6e-15。
- QuantEcon.py 0.11.2 との比較：N ≤ 7 人のランダムなゲーム 320 個（各プレイヤー 2〜10 行動）で、
  収束したかどうかと反復回数が 320 個すべてで一致。収束した 100 個の均衡の差は最大 5.4e-6。
  最適反応の列が異なった 23 個はすべて収束せず `max_iter = 200` で打ち切られたゲームで、
  違いは 165 回目以降にだけ現れる（浮動小数点の丸めの差が積み重なるため）。

## ライセンス

`QuantEcon.jl/` と `GameTheory.jl/` のファイルは、それぞれのパッケージのファイルに変更を加えたもので、
元のパッケージと同じ BSD-3 ライセンスに従います（各フォルダの `LICENSE.txt` / `LICENSE.md` を参照）。

## 参考文献

- A. McLennan and R. Tourky (2006), "From Imitation Games to Kakutani," working paper.
- C. E. Lemke and J. T. Howson (1964), "Equilibrium Points of Bimatrix Games," *J. SIAM*, 12, 413–423.
- B. von Stengel (2007), "Equilibrium Computation for Two-Player Games in Strategic and Extensive Form,"
  in *Algorithmic Game Theory*, Ch. 3.
