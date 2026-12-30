# 特異値分解（SVD）

[使い方とサンプル](../04_linear_algebra_samples.md#47-特異値分解svd) では NumPy と C++ の対応を示しています。ここでは、片側 Jacobi 法の計算手順、平方根の精度、固定 CSR の最適化を説明します。方式を選んだ理由や PC での評価結果は [SVD の詳細設計と検証](./07_svd_design.md) にまとめています。

実数の $M\times N$ 行列に対し、$K=\min(M,N)$、$D=\max(M,N)$ とします。求めるのは `np.linalg.svd(A, full_matrices=False)` と同じ形状の薄い SVD です。

```math
A=U S V^{\mathsf T},\qquad
S=\operatorname{diag}(\sigma_0,\ldots,\sigma_{K-1}),\qquad
\sigma_0\ge\cdots\ge\sigma_{K-1}\ge0.
```

$U$ は $M\times K$、$V^{\mathsf T}$ は $K\times N$ です。$U^{\mathsf T}U=V^{\mathsf T}V=I_K$ を満たします。特異値がゼロでも出力の長さは変わりません。

| ファイル | 役割 |
|---|---|
| [python_numpy_singular_value_decomposition.hpp](../../python_numpy/python_numpy_singular_value_decomposition.hpp) | 型からソルバを選択し、`solve`、状態、因子の取得を公開します。 |
| [base_matrix_singular_value_decomposition.hpp](../../base_matrix/base_matrix_singular_value_decomposition.hpp) | 片側 Jacobi 法、対角専用処理、並べ替え、直交基底の補完を行います。 |
| [base_matrix_svd_traversal.hpp](../../base_matrix/base_matrix_svd_traversal.hpp) | 列の組と、その計算で参照する行を決めます。 |

## 3 行 2 列の例

[Python](../../sample/singular_value_decomposition.py) と [C++](../../sample/singular_value_decomposition.cpp) で同じ行列を分解しています。

```math
A=\begin{bmatrix}3&1\\1&3\\0&0\end{bmatrix},\quad
x=\begin{bmatrix}3\\1\\0\end{bmatrix},\quad
y=\begin{bmatrix}1\\3\\0\end{bmatrix}.
```

両列の長さは $\sqrt{10}$、内積は $6$ です。長さが等しく内積が正なので、45 度回して $x'=(x-y)/\sqrt2$、$y'=(x+y)/\sqrt2$ とします。新しい列の内積はゼロで、長さは順に $2$ と $4$ です。長い列から並べ、各列を長さで割ると、例えば次の分解が得られます。

```math
U=\frac1{\sqrt2}\begin{bmatrix}1&1\\1&-1\\0&0\end{bmatrix},
\qquad S=\begin{bmatrix}4&0\\0&2\end{bmatrix},
\qquad V^{\mathsf T}=\frac1{\sqrt2}\begin{bmatrix}1&1\\1&-1\end{bmatrix}.
```

同じ添字の左右のベクトルをともに反転しても積は同じです。サンプルでは $U$ の各列の先頭成分が非負になるように左右の符号をそろえ、各因子と再構成結果を表示します。重複した特異値に対応する基底にはさらに回転の自由があるため、符号をそろえても基底が一致するとは限りません。

## 片側 Jacobi 法

### 縦長と横長の処理を共通化する

$M\ge N$ なら $X=A$、$M<N$ なら $X=A^{\mathsf T}$ とします。入力を読み込むときに向きを決め、作業用の $D\times K$ 行列 $B$ に直接格納します。$W=I_K$ から出発し、$B$ と $W$ の同じ 2 列に同じ回転を施すと $B=XW$ が保たれます。収束後、列長を特異値として取り出し、正規化した列を $Q$ とします。

| 入力 | $U$ | $V^{\mathsf T}$ |
|---|---|---|
| 正方または縦長 | $Q$ | $W^{\mathsf T}$ |
| 横長 | $W$ | $Q^{\mathsf T}$ |

特異値の降順に元の列番号を並べ、両因子の取得時に同じ置換を適用します。同値なら元の列番号の小さいものが先です。`ComputeVectors=false` では $W$ の記憶領域と更新、$Q$ の正規化と補完を省きます。対角型は各対角成分の絶対値を並べ、負号を左の座標ベクトルに持たせるだけで解けます。

### 列長と相関を求める

例えば $A=\left[\begin{smallmatrix}1&1\\0&2^{-28}\end{smallmatrix}\right]$ では、倍精度で $1+2^{-56}$ が $1$ に丸められます。先に $A^{\mathsf T}A$ を作ると、2 列目の小さな成分の情報が失われます。片側法ではその成分を列の中に保って回転します。

列 $x$ の最大絶対値を $f_x$、正規化した長さを $h_x$ とします。$f_x=0$ なら長さをゼロとして、除算とその列の回転を省きます。非ゼロの 2 列では

```math
h_x=\sqrt{\sum_i (x_i/f_x)^2},\quad
a=f_x h_x,\quad b=f_y h_y,\quad
\rho=\frac{\sum_i(x_i/f_x)(y_i/f_y)}{h_x h_y}.
```

二乗和と内積は行番号の昇順に Kahan の補償和で求めます。ゼロ項を加えた際の補正値の変化を避けるため、密・疎ともゼロ項は加算しません。各列の $f,h$ と長さを保存し、回転した 2 列だけを実データから再計算します。極端な入力には行列全体に共通の 2 のべき乗で倍率を調整し、特異値を返す前に元の単位に戻します。

### 回転と停止判定

列対 $(p,q)$ を $p<q$ の辞書順に調べます。$|\rho|\le8\sqrt{D}\,\epsilon_{\rm work}$ なら回転を省きます。$\epsilon_{\rm work}$ は作業型の機械イプシロンです。回すときは次の式で接線 $t$ を求めます。

```math
L=\max(a,b),\quad r=\min(a,b)/L,\quad
d=\frac{b-a}{L}(1+r),\quad g=2\rho r,
```
```math
t=\frac{\operatorname{sign}_+(d)g}{|d|+\sqrt{d^2+g^2}},\quad
c=\frac{1}{\sqrt{1+t^2}},\quad s=tc.
```

$a=b$ の場合は $t=\operatorname{sign}(\rho)$ を直接使います。$\sqrt{d^2+g^2}$ は $u=\max(|d|,|g|)$、$v=\min(|d|,|g|)$ として $u\sqrt{1+(v/u)^2}$ と計算します。両出力とも更新前の $x,y$ を使って $x'=cx-sy$、$y'=sx+cy$ を計算します。

全候補を 1 巡して更新がなければ収束です。最終巡で更新があった場合には、回転を行わず全候補の相関をもう一度確認します。上限は既定で 32 巡です。任意の入力に対して 32 巡以内の成功を保証するものではありません。

## 平方根の抽出回数

[SVD の平方根](../../base_matrix/base_matrix_singular_value_decomposition.hpp) は [`Base::Math::sqrt_extraction<WorkT, Bits>`](../../external_libraries/python_math_to_cpp/base_math/base_math_exponential_logarithmic.hpp) を使います。`Bits` が `EXTRACTION_FloatingPoint_REPEAT_NUMBER` に渡る値です。このライブラリの他の関数や依存先の既定値は変更していません。

列長と回転を正規化しているので、平方根の引数 $z$ は $1$ 以上、最大でも $\max(2,D)$ です。$z=1$ はそのまま返します。短い抽出で得た $y_0$ をそのまま使うと、回転のたびに $c^2+s^2$ が 1 からずれていきます。そこで抽出後に、次の補正を固定回数だけ展開します。

```math
y_{i+1}=\tfrac12(y_i+z/y_i),\qquad
e_i=\frac{y_i}{\sqrt z}-1,\qquad
e_{i+1}=\frac{e_i^2}{2(1+e_i)}.
```

右端の式は丸めを除いた関係です。誤差が小さい領域では補正のたびに有効な桁数がおよそ倍になります。抽出回数を増やすほど、必要な補正回数を減らせます。

| 作業型 | 補正 3 回 | 補正 2 回 | 補正 1 回 | 抽出結果を直接使用 |
|---|---:|---:|---:|---:|
| `double` | **7**〜13 | 14〜26 | 27〜51 | 52 |
| `float` | **4**〜6 | 7〜12 | 13〜23 | 24 |

太字が既定値です。第 5 テンプレート引数で切り替えられます。入力が `float` でも、作業型を省略すると `double` で計算します。

```cpp
auto usual = make_LinalgSolverSVD<decltype(A)>();
auto full = make_LinalgSolverSVD<decltype(A), true, 32, double, 52>();
// A_float has float elements.
auto single = make_LinalgSolverSVD<decltype(A_float), true, 32, float>();
```

## 疎行列と固定サイズの展開

- $K\le8$ かつ $D\le32$ でマスクが 1 ワードに収まるときは、列対の順序と対象行を C++11 のパックに展開します。初回の列長には入力の構造を使います。
- 2 列の非ゼロ候補集合を $X,Y$ とすると、内積は $X\cap Y$ だけで計算します。共通行がなければ列対自体を省略します。片側だけの行では、例えば $y_i=0$ なら $x'_i=cx_i,\ y'_i=sx_i$ の 2 つを計算します。
- 初回は回転し得るたびに両列の候補を $X\cup Y$ に更新します。実際に回転を見送っても元の集合はこの和集合に含まれます。後続の巡回と最後の正規化は連結成分全体を上界として使います。
- 大きい形状では `IndexRange` の短いパックを共有します。大きい CSR は列の連結成分を固定長の表にまとめ、成分をまたぐ列対を省きます。全列が 1 成分につながる場合は削減量が小さくなります。
- `BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_` は小型の列対と対象行の再帰展開、`BASE_MATRIX_USE_FOR_LOOP_OPERATION_` は全行・全列対を調べる比較用の巡回に切り替えます。両方の指定時は後者を優先します。

[設計資料の 8×6 の例](./07_svd_design.md#8-行-6-列の削減例) では、1 巡の内積に含まれる積の数は密行列で 120、固定 CSR の初回で 6、2 巡目以降で 15 です。これらは [回帰テスト](../../test_vs/check_singular_value_decomposition.hpp) でコンパイル時に確認しています。長さの計算や回転係数の算出もあるため、演算時間の比率はこの項数の比とは異なります。

## ランク落ちと終了状態

`numerical_rank()` は $\sigma_j>D\epsilon_T\sigma_0$ の個数を返します。$\epsilon_T$ は入力型の精度です。例えば倍精度の $\operatorname{diag}(1,10^{-20})$ の数値ランクは 1 ですが、特異値は $1,10^{-20}$ の両方が残ります。

従属列を含む場合は、丸めで微小な列が残り、相関が解消しないまま回転係数が表現できなくなることがあります。そこで、相関が許容値を超えるときに限り、次の 2 つの判定を使います。

1. **入力の刻み幅を使う判定**　各非ゼロ列の最大絶対値を $f_j$、最小の正の絶対値を $m_j$ とします。列ごとに $f_j$ で割ったと考えると、元の二進浮動小数点数の共通の刻み幅は少なくとも $\delta_j=(m_j/f_j)\epsilon_T/2$ です。ランク $r$ の非ゼロ小行列式は対応する $r$ 列の刻み幅の積以上で、正規化した小行列の各特異値は $D$ 以下です。したがって正の最小特異値の下限を保守的に見積もれます。実装は全非ゼロ列を含めてさらに余裕を取り、$(\min_j f_j)\prod_j(\delta_j/D)/8$ 未満の残存列をゼロにします。これは判定用の計算で、分解する行列の各列の倍率は変えていません。
2. **行の範囲と独立性を使う判定**　列が多いと上の積自体がゼロに丸められます。残存列の長さが入力の最小非ゼロ絶対値の $\epsilon_{\rm work}^2$ 倍未満なら、同じ行に値を持つ十分大きな列を調べます。対象の $h$ 本と残存列が使う行が計 $h$ 行で、対象列の相互の正規化内積の絶対値がすべて $1/K$ 未満なら、正規化した Gram 行列は狭義対角優位です。この $h$ 本は独立で、残存列が取り得る方向をすべて張るため、残存列をゼロとして扱えます。Gram 行列は保存しません。

いずれも浮動小数点での判定で、任意の悪条件行列の厳密ランクを証明する手続きではありません。ゼロ列には、確定済みの列に直交する成分が最も大きい標準基底を選び、修正 Gram–Schmidt 法を 2 回適用してから正規化します。補完は全 $D$ 行を使います。全ゼロ行列では先頭 $K$ 本の標準基底を両側に返します。

| `SVDStatus` | 意味 |
|---|---|
| `NotComputed` | まだ分解を行っていません。 |
| `Success` | 分解に成功しました。ランク落ちを含みます。 |
| `NonFiniteInput` | 格納値に NaN または無限大があります。 |
| `RangeLoss` | スケーリング、回転係数、出力型への変換などで必要な範囲を保てません。 |
| `NoConvergence` | 巡回上限後の確認でも相関が残っています。 |
| `BasisFailure` | 直交補完で十分な長さを持つ候補を得られませんでした。 |

`is_valid()` が偽のとき、各取得関数の出力と数値ランクはゼロです。失敗した場合も次の `solve` に同じソルバを使用できます。
