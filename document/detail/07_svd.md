# 特異値分解（SVD）

[使い方とサンプル](../04_linear_algebra_samples.md#47-特異値分解svd) では NumPy と C++ の対応を示しています。ここでは、片側 Jacobi 法の計算手順、複素行列の位相、平方根の精度、固定 CSR の最適化を説明します。

実数または複素数の $M\times N$ 行列に対し、$K=\min(M,N)$、$D=\max(M,N)$ とします。求めるのは `np.linalg.svd(A, full_matrices=False)` と同じ形状の薄い SVD です。

```math
A=U S V^{\mathsf H},\qquad
S=\operatorname{diag}(\sigma_0,\ldots,\sigma_{K-1}),\qquad
\sigma_0\ge\cdots\ge\sigma_{K-1}\ge0.
```

$U$ は $M\times K$、$V^{\mathsf H}$ は $K\times N$ です。$U^{\mathsf H}U=V^{\mathsf H}V=I_K$ を満たします。$\mathsf H$ は共役転置で、実数では転置 $\mathsf T$ に一致します。特異値は常に実数で、ゼロでも出力の長さは変わりません。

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

$M\ge N$ なら $X=A$、$M<N$ なら $X=A^{\mathsf H}$ とします。入力を読み込むときに向きを決め、作業用の $D\times K$ 行列 $B$ に直接格納します。$W=I_K$ から出発し、$B$ と $W$ の同じ 2 列に同じ回転を施すと $B=XW$ が保たれます。収束後、列長を特異値として取り出し、正規化した列を $Q$ とします。

| 入力 | $U$ | $V^{\mathsf H}$ |
|---|---|---|
| 正方または縦長 | $Q$ | $W^{\mathsf H}$ |
| 横長 | $W$ | $Q^{\mathsf H}$ |

特異値の降順に元の列番号を並べ、両因子の取得時に同じ置換を適用します。同値なら元の列番号の小さいものが先です。`ComputeVectors=false` では $W$ の記憶領域と更新、$Q$ の正規化と補完を省きます。対角型では対角要素 $z$ の絶対値を並べ、左の座標ベクトルに位相 $z/|z|$（ゼロなら 1）を持たせます。実数では符号だけを保存します。

### 実数の列長と相関を求める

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

### 複素行列に必要な位相の処理

`PythonNumpy::Complex<T>` と `std::complex<T>` は、作業領域に読み込む段階で共通の成分精度にそろえます。複素行列を倍の行数・列数の実行列に変換する必要はありません。$f_x$ には実部・虚部の絶対値の最大値を使い、両成分の二乗を足して長さを求めます。相関の実部・虚部は独立に補償しながら加算します。

```math
h_x=\sqrt{\sum_i |x_i/f_x|^2},\qquad
\rho=\frac{\sum_i\overline{(x_i/f_x)}(y_i/f_y)}{h_xh_y}.
```

相関が許容値を超えた列対に限り、実数用の接線の式で $\rho$ を $|\rho|$ に置き換えます。位相を正弦係数に含め、同じユニタリ回転を作業列と右特異ベクトルの両方に適用します。

```math
s=tc\,\frac{\rho}{|\rho|},\qquad
x'=cx-\overline{s}\,y,\qquad y'=sx+cy,\qquad c^2+|s|^2=1.
```

例えば $y=ix$ なら $\rho=i$ で $s=i/\sqrt{2}$ です。$x'=0$、$y'=\sqrt{2}\,ix$ となり、従属方向が消えます。内積の実部だけで判定すると、この列対を誤って直交と判断してしまいます。

`get_Vh()` と `get_Vt()` はどちらも $V^{\mathsf H}$ を返します。再構成のときにもう一度共役を取る必要はありません。各特異ベクトルには任意の単位位相を掛けられるため、[複素 SVD テスト](../../test_vs/check_complex_svd.hpp) では再構成と左右の直交性を調べます。

## 平方根の抽出回数

[SVD の平方根](../../base_matrix/base_matrix_singular_value_decomposition.hpp) は [`Base::Math::sqrt_extraction<WorkT, Bits>`](../../external_libraries/python_math_to_cpp/base_math/base_math_exponential_logarithmic.hpp) を使います。`Bits` が `EXTRACTION_FloatingPoint_REPEAT_NUMBER` に渡る値です。このライブラリの他の関数や依存先の既定値は変更していません。

列長と回転を正規化しているので、平方根の引数 $z$ は $1$ 以上で、上限は実数で $\max(2,D)$、複素数で $2D$ です。$z=1$ はそのまま返します。短い抽出で得た $y_0$ をそのまま使うと、回転のたびに $c^2+|s|^2$ が 1 からずれていきます。そこで抽出後に、次の補正を固定回数だけ展開します。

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

太字が既定値です。次のように第 2 テンプレート引数に特異ベクトルの要否を指定する場合、抽出回数は第 5 引数で切り替えられます。入力が `float` でも、作業型を省略すると `double` で計算します。

```cpp
auto usual = make_LinalgSolverSVD<decltype(A)>();
auto full = make_LinalgSolverSVD<decltype(A), true, 32, double, 52>();
// A_float has float elements.
auto single = make_LinalgSolverSVD<decltype(A_float), true, 32, float>();
```

## 分解方式を指定する

実数・複素数ともに、`make_LinalgSolverSVD` の第 2 テンプレート引数で `PythonNumpy::SVDMode` を指定できます。省略すると `Automatic` です。次の例では、同じ固定 CSR 疎行列を異なる方式で分解します。

```cpp
using namespace PythonNumpy;
using Pattern = SparseAvailable<ColumnAvailable<true, false>,
                                ColumnAvailable<true, true>,
                                ColumnAvailable<false, true>>;
const auto C = make_SparseMatrix<Pattern>(3.0, 1.0, 1.0, 3.0);
auto automatic = make_LinalgSolverSVD<decltype(C)>();
auto pruned = make_LinalgSolverSVD<decltype(C), SVDMode::Pruned>();
auto values_only = make_LinalgSolverSVD<decltype(C), SVDMode::Shared, false>();
pruned.solve(C);
values_only.solve(C);

// 自動選択の結果は solve() の前から決まっています。
using Solver = decltype(automatic);
constexpr auto selected = Solver::Decomposition_Type::mode;
```

| 指定値 | 入力 | 計算方法 |
|---|---|---|
| `Automatic` | 全形式 | 下表の条件でコンパイル時に選択します。 |
| `Fixed` | 密・固定 CSR | すべての列対と行を固定座標に展開します。疎行列でも全行を計算対象にします。 |
| `Pruned` | 固定 CSR | 固定座標に展開し、疎構造から不要と分かる列対や行の演算を省きます。 |
| `Shared` | 密・固定 CSR | 短いパック展開を共有します。固定 CSR では連結成分をまたぐ列対を省きます。 |
| `Loop` | 密・固定 CSR | 通常の `for` ループですべての列対と行を調べます。 |
| `Diagonal` | 対角 | 対角要素の絶対値を並べ替えて直接求めます。Jacobi 回転は行いません。 |

### 自動選択の条件

$K=\min(M,N)$、$D=\max(M,N)$、$w$ を `std::size_t` のビット数とします。通常の設定では以下の方式になります。

| 入力 | $K\le8$ かつ $D\le32$ かつ $D\le w$ | それ以外 |
|---|---|---|
| 密行列 | `Fixed` | `Shared` |
| 固定 CSR 疎行列 | `Pruned` | `Shared` |
| 対角行列 | `Diagonal` | `Diagonal` |

`BASE_MATRIX_USE_FOR_LOOP_OPERATION_` を定義すると、密行列・固定 CSR 疎行列の `Automatic` は常に `Loop` を選びます。方式を明示した場合は、その指定が優先されます。

`Fixed` と `Pruned` を明示する場合も、行の集合を 1 ワードで表せる $D\le w$ が必要です。入力形式やビット数の条件を満たさない指定はコンパイル時にエラーになります。列対は $K(K-1)/2$ 個あり、$K$ が大きいほどコンパイル時間やテンプレートの再帰の深さが増えるため、大きい行列では `Shared` または `Automatic` を推奨します。

### 巡回上限や精度も指定する場合

`make_LinalgSolverSVD` では方式を第 2 引数に置き、続けて特異ベクトルの要否、巡回上限、作業型、抽出回数を指定できます。従来の引数の順序を使うときや `LinalgSolverSVD_Type`、`LinalgSolverSVD` で型を指定するときは、方式を末尾の第 6 引数に置きます。次の例はすべて同じ型です。

```cpp
auto a = make_LinalgSolverSVD<decltype(C), SVDMode::Shared, false, 32, double, 52>();
auto b = make_LinalgSolverSVD<decltype(C), false, 32, double, 52, SVDMode::Shared>();
LinalgSolverSVD_Type<decltype(C), false, 32, double, 52, SVDMode::Shared> c;
```

## 疎行列と固定サイズの展開

- `Fixed` と `Pruned` では列対の順序と対象行を C++11 のパックに展開します。`BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_` を定義すると、列対と対象行を再帰的に展開します。
- `Pruned` では初回の列長に入力の構造を使います。
- 2 列の非ゼロ候補集合を $X,Y$ とすると、内積は $X\cap Y$ だけで計算します。共通行がなければ列対自体を省略します。片側だけの行では、例えば $y_i=0$ なら $x'_i=cx_i,\ y'_i=sx_i$ の 2 つを計算します。
- 初回は回転し得るたびに両列の候補を $X\cup Y$ に更新します。実際に回転を見送っても元の集合はこの和集合に含まれます。後続の巡回と最後の正規化は連結成分全体を上界として使います。
- `Shared` では `IndexRange` の短いパックを共有します。固定 CSR では同じ行に非ゼロ候補を持つ列をつなぎ、列の連結成分を固定長の表にまとめます。全列が 1 成分につながる場合は削減量が小さくなります。

[回帰テスト](../../test_vs/check_singular_value_decomposition.hpp) の 8×6 の例では、1 巡の内積に含まれる積の数は `Fixed` で 120、`Pruned` の初回で 6、2 巡目以降で 15 です。これはコンパイル時に確認しています。長さの計算や回転係数の算出もあるため、演算時間の比率はこの項数の比とは異なります。

## ランク落ちと終了状態

`numerical_rank()` は $\sigma_j>D\epsilon_T\sigma_0$ の個数を返します。$\epsilon_T$ は入力型の精度です。例えば倍精度の $\operatorname{diag}(1,10^{-20})$ の数値ランクは 1 ですが、特異値は $1,10^{-20}$ の両方が残ります。

従属列を含む場合は、丸めで微小な列が残り、相関が解消しないまま回転係数が表現できなくなることがあります。そこで、相関が許容値を超えるときに限り、次の 2 つの判定を使います。

1. **入力の刻み幅を使う判定**　各非ゼロ列の最大絶対値を $f_j$、最小の正の絶対値を $m_j$ とします。列ごとに $f_j$ で割ったと考えると、元の二進浮動小数点数の共通の刻み幅は少なくとも $\delta_j=(m_j/f_j)\epsilon_T/2$ です。ランク $r$ の非ゼロ小行列式は対応する $r$ 列の刻み幅の積以上で、正規化した小行列の各特異値は $D$ 以下です。したがって正の最小特異値の下限を保守的に見積もれます。実装は全非ゼロ列を含めてさらに余裕を取り、$(\min_j f_j)\prod_j(\delta_j/D)/8$ 未満の残存列をゼロにします。これは判定用の計算で、分解する行列の各列の倍率は変えていません。
2. **行の範囲と独立性を使う判定**　列が多いと上の積自体がゼロに丸められます。残存列の長さが入力の最小非ゼロ絶対値の $\epsilon_{\rm work}^2$ 倍未満なら、同じ行に値を持つ十分大きな列を調べます。対象の $h$ 本と残存列が使う行が計 $h$ 行で、対象列の相互の正規化内積の絶対値がすべて $1/K$ 未満なら、正規化した Gram 行列は狭義対角優位です。この $h$ 本は独立で、残存列が取り得る方向をすべて張るため、残存列をゼロとして扱えます。Gram 行列は保存しません。

複素行列では $m_j$ を実部・虚部の全非ゼロ成分から選びます。例えば、ごく小さな虚部だけで列が独立になっている場合にも、その値を判定に反映できます。正規化後の絶対値が最大 $\sqrt{2}$ となるため、判定 1 の $D$ の代わりに $2D$ を使います。積がゼロに丸められたときは、仮数の最下位の 1 の位置から各列に共通する 2 のべき乗の刻み幅を求め直します。

それでも積がゼロになり、共通の刻み幅で割った全成分が十分小さい整数なら、非ゼロの基準要素を含む 2 次小行列式がすべてゼロか確認します。成分の有効ビット数を $p$ とすると、整数の絶対値を $2^{\lfloor(p-1)/2\rfloor}$ 以下に制限することで、複素積の各成分を厳密に比較できます。ランク 1 と確認できた場合も、残存列をゼロとするしきい値は判定 2 で使う $m_{\min}\epsilon_{\rm work}^2$ 以下です。

任意の悪条件行列の厳密ランクを証明する手続きではありません。ゼロ列には、確定済みの列に直交する成分が最も大きい標準基底を選び、修正 Gram–Schmidt 法を 2 回適用してから正規化します。複素数の射影には $q(q^{\mathsf H}x)$ を使います。補完は全 $D$ 行を使います。全ゼロ行列では先頭 $K$ 本の標準基底を両側に返します。

| `SVDStatus` | 意味 |
|---|---|
| `NotComputed` | まだ分解を行っていません。 |
| `Success` | 分解に成功しました。ランク落ちを含みます。 |
| `NonFiniteInput` | 格納値に NaN または無限大があります。 |
| `RangeLoss` | スケーリング、回転係数、出力型への変換などで必要な範囲を保てません。 |
| `NoConvergence` | 巡回上限後の確認でも相関が残っています。 |
| `BasisFailure` | 直交補完で十分な長さを持つ候補を得られませんでした。 |

`is_valid()` が偽のとき、各取得関数の出力と数値ランクはゼロです。失敗した場合も次の `solve` に同じソルバを使用できます。
