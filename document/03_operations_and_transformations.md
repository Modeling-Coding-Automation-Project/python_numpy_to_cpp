# 03. 行列操作と数学関数

この章では、行列の演算・変形、ベクトルの畳み込み、要素ごとの判定や条件選択を扱います。

## 3.1 基本演算と表示

```cpp
auto result = A * C;

for (size_t i = 0; i < result.rows(); ++i) {
  for (size_t j = 0; j < result.cols(); ++j) {
    std::cout << result(i, j) << " ";
  }
}
```

- `rows()`, `cols()` でサイズ取得
- `operator()(row, col)` で要素アクセス

---

## 3.2 転置系 API

`sample/arithmetic_operation.cpp` で使う3パターン:

| API | NumPy 対応 |
|---|---|
| `A.transpose()` | `A.T` |
| `ATranspose_mul_B(A, C)` | `A.T @ C` |
| `A_mul_BTranspose(A, C)` | `A @ C.T` |

---

## 3.3 連結（縦・横・ブロック・タイル）

### 縦連結 / 横連結

```cpp
auto vertical = concatenate_vertically(A, C);
auto horizontal = concatenate_horizontally(A, B);
```

更新版 API:

```cpp
update_horizontally_concatenated_matrix(horizontal, A, 2.0 * B);
```

### ブロック連結

```cpp
constexpr std::size_t BLOCK_ROW_SIZE = 2;
constexpr std::size_t BLOCK_COLUMN_SIZE = 2;

auto ABCE = concatenate_block<BLOCK_ROW_SIZE, BLOCK_COLUMN_SIZE>(A, B, C, E);
update_block_concatenated_matrix<BLOCK_ROW_SIZE, BLOCK_COLUMN_SIZE>(
  ABCE, A, 2.0 * B, C, E
);
```

### タイル連結

```cpp
auto C_Tile = concatenate_tile<2, 3>(C);
```

```mermaid
flowchart LR
    A[A] --> H[concatenate_horizontally]
    B[B] --> H
    C[C] --> V[concatenate_vertically]
    D[D] --> V
    H --> BLK[block]
    V --> BLK
```

---

## 3.4 reshape と更新

`sample/matrix_action.cpp`:

```cpp
auto B = reshape<8, 2>(A);
update_reshaped_matrix(B, A);
```

- 要素数一致が前提（コンパイル時チェック）
- 形状だけ変えてデータを再配置

---

## 3.5 置換（substitute）

### 同サイズ置換

```cpp
substitute_matrix(C, A_s);
```

### 部分行列置換

```cpp
substitute_part_matrix<1, 1>(A, C);
```

- `<1,1>` は埋め込み先のオフセット（行, 列）

---

## 3.6 ノルム・要素ごとの積・内積

```cpp
auto C_norm = norm(C);
element_wise_multiply(E, C_dense, D);
auto total = inner_product(C, D);  // サンプルの C と D では 1840
```

NumPy 対応:

- `norm(C)` ↔ `np.linalg.norm(C)`
- `element_wise_multiply(E, X, Y)` ↔ `E = X * Y`

`inner_product(A, B)` は、行数・列数がともに一致する実数・整数行列の対応する要素を掛け、その総和をスカラーで返します。ベクトルも向きをそろえます。上の例は NumPy の `np.sum(C * D)` に対応します。

加算は右下から各行を右から左へ進めます。要素型が異なる場合も、各項を加えるたびに左辺の要素型に戻し、その型で結果を返します。左辺が `bool` の場合は、同じ位置で両方の値が非ゼロになる箇所が1つでもあれば `true` です。同じ形の空行列では、その型のゼロを返します。

`dot(A, B)` は要素型と掛け合わせる軸の長さをそろえて使います。行ベクトルと列ベクトルはどちらも 1 次元として扱います。

| 引数 | 戻り値 |
|---|---|
| ベクトル、ベクトル | スカラー内積。複素数は共役を取らずに掛ける |
| 行列、ベクトル | 行ごとの内積を並べた列ベクトル |
| ベクトル、行列 | 列ごとの内積を並べた行ベクトル |
| 行列、行列 | 通常の行列積 |

---

## 3.7 AugmentedMatrix（ブロック行列）

`sample/augmented_matrix.cpp` では、行列をタプル化して拡張行列を組み立てます。

```cpp
using AA_Tuple_Type = AugmentedMatrix_Tuple_Type<A_Type, A_Type, A_Type, A_Type>;

auto AA = make_AugmentedMatrixZeros<AA_Tuple_Type>();
auto AB = make_AugmentedMatrix(A, A, A, A);
auto C = AA * AB;
```

可変長のブロック行列を「型として固定」して扱いたいときのパターンです。

---

## 3.8 行列を引数にした数学関数（`sample/trigonometric.cpp`）

`python_numpy` では、数学関数を **スカラーだけでなく行列全体に適用**できます。
`sample/trigonometric.cpp` は、その使い方を示すサンプルです。

```cpp
auto time = PythonNumpy::make_DenseMatrix<11, 1>(
  0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0
);

auto series_data = PythonNumpy::sin(2.0 * PythonNumpy::PI * time);
```

この例でユーザーが押さえるべき点は次の 2 つです。

1. `time` が行列でも、`sin(...)` をそのまま呼べる
2. 関数は要素ごとに適用され、戻り値も同じ形状の行列になる

NumPy との対応は直感的で、次と同じ発想で記述できます。

- NumPy: `np.sin(2 * np.pi * time)`
- C++: `sin(2.0 * PI * time)`

`sin` 以外にも同様の行列引数 API が用意されています（例: `cos`, `tan`, `exp`, `sqrt`, `log`, `abs`, `pow`）。

スカラー向けの数学関数は `PythonMath` の関数を `PythonNumpy` から再公開しています。
両方の名前空間を使用しても、同じスカラー関数の重複定義による衝突は発生しません。

---

## 3.9 畳み込み

`numpy.convolve` に相当する1次元畳み込みとして、`convolve_full`, `convolve_same`, `convolve_valid` を使えます。
同じ入力で各モードの結果を比較できます。[C++ サンプル](../sample/math_operation.cpp)・[Python サンプル](../sample/math_operation.py)

```cpp
auto a = make_DenseMatrix<1, 5>(1.0, 2.0, 3.0, 4.0, 5.0);
auto v = make_DenseMatrix<1, 3>(1.0, 1.0, 1.0);

auto full = convolve_full(a, v);
auto same = convolve_same(a, v);
auto valid = convolve_valid(a, v);
```

| API | NumPy 対応 | 出力長（`a` の長さ N、`v` の長さ M） |
|---|---|---|
| `convolve_full(a, v)` | `np.convolve(a, v, mode="full")` | `N + M - 1` |
| `convolve_same(a, v)` | `np.convolve(a, v, mode="same")` | `max(N, M)` |
| `convolve_valid(a, v)` | `np.convolve(a, v, mode="valid")` | `max(N, M) - min(N, M) + 1` |

`a = [1, 2, 3, 4, 5]`, `v = [1, 1, 1]` の結果:

| mode | 結果 |
|---|---|
| `full` | `1 3 6 9 12 9 5` |
| `same` | `3 6 9 12 9` |
| `valid` | `6 9 12` |

利用上の条件:

- 引数は密行列（`DefDense`）または疎行列（`DefSparse`）で、4通りの組み合わせを指定できます。
- 各引数は行ベクトル（`1 x N`）または列ベクトル（`N x 1`）である必要があります。
- 2つの引数は同じ向きでなければなりません。
- `1 x 1` の行列や、行数・列数がともに2以上の行列は、コンパイル時エラーになります。
- 戻り値は、入力と同じ向きの密行列です。

---

## 3.10 値の判定と制限・差分・累積和

| C++ API | 計算と戻り値 |
|---|---|
| `isfinite(x)` | 有限値なら真。複素数は実部と虚部がともに有限なら真 |
| `isinf(x)` | 正または負の無限大なら真。複素数はいずれかの成分が無限大なら真 |
| `isnan(x)` | NaN なら真。複素数はいずれかの成分が NaN なら真 |
| `clip(x, lo, hi)` | 整数・実数の各値を下限 `lo` と上限 `hi` の範囲に収める。上下限は入力の要素と同じ型のスカラー |
| `diff(A)` / `diff_axis0(A)` | 次の要素から現在の要素を引く。2 次元行列では `diff` は各行、`diff_axis0` は各列で計算し、その方向の長さが 1 減る |
| `cumsum(A)` | ベクトルでは元の向きの累積和を返す。2 次元行列では行優先順に累積した列ベクトルを返す |
| `cumsum_axis0(A)` / `cumsum_axis1(A)` | 元の形状を保ち、軸 0 は列ごとに上から下へ、軸 1 は行ごとに左から右へ累積する |

`isfinite`、`isinf`、`isnan` は、スカラーに対しては `bool`、行列に対しては同じ形状のマスク（`unsigned char` の 0 または 1）を返します。マスクはそのまま `where` の条件に使えます。たとえば `where(isfinite(A), A, 0.0)` は `double` 行列の有限値を残し、無限大と NaN をゼロに置き換えます。

行・列ベクトルの差分は、`diff` と `diff_axis0` のどちらも元の向きに沿って計算します。長さが 0 または 1 なら、結果は空の列ベクトル（0×1）です。

```cpp
auto A = make_DenseMatrix<2, 3>(1, 4, 9, 2, 7, 11);
auto delta = diff(A);           // [[3, 5], [5, 4]]
auto total = cumsum_axis1(A);   // [[1, 5, 14], [2, 9, 20]]
```

---

## 3.11 挿入位置の探索・条件選択・非ゼロ要素の位置

`searchsorted(a, v)` は昇順の密な行・列ベクトル `a` に値 `v` を挿入する位置を 0 始まりで返します。`a` に NaN があれば末尾に並べます。同値が並ぶときは先頭位置、`searchsorted_right(a, v)` はその直後の位置を返します。`v` は `a` と同じ要素型のスカラーまたは行列で、行列を渡すと同じ形状の添字行列が得られます。

```cpp
auto a = make_DenseMatrix<1, 4>(1, 3, 3, 7);
auto left = searchsorted(a, 3);          // 1
auto right = searchsorted_right(a, 3);   // 3
```

`where(condition, x, y)` は、条件行列の各要素が非ゼロなら `x`、ゼロなら `y` を選び、条件と同じ形状の密行列を返します。`x` と `y` は同じ要素型とし、それぞれスカラーか条件と同じ形状の行列を渡します。

`auto p = nonzero(A);` は、非ゼロ要素の位置を行優先順に集めます。ベクトルなら `p.indices[k]`、2 次元行列なら `(p.rows[k], p.cols[k])` が 0 始まりの位置です。結果の配列では `0 <= k < p.count` の範囲を使います。[C++ サンプル](../sample/matrix_action.cpp)・[Python サンプル](../sample/matrix_action.py)

---

## 3.12 1 次元の線形補間

`interp(x, xp, fp)` は、隣り合う観測点 `(xp[i], fp[i])` を直線で結び、位置 `x` での値を求めます。NumPy の3引数形式に対応し、観測範囲より左では `fp` の先頭の値、右では末尾の値を返します。観測点が1点なら、どの位置でもその値になります。[NumPy の interp](https://numpy.org/doc/stable/reference/generated/numpy.interp.html)

`xp` と `fp` には同じ長さの密ベクトルを使い、観測点を1点以上用意します。行ベクトルと列ベクトルは組み合わせて使えます。`xp` は NaN を含まない整数または実数を狭義の昇順に、`fp` は各点の値を対応する順に並べます。

```cpp
auto xp = make_DenseMatrix<1, 3>(0.0, 2.0, 5.0);
auto fp = make_DenseMatrix<1, 3>(10.0, 14.0, 8.0);
auto value = interp(3.5, xp, fp);  // 11.0
auto query = make_DenseMatrix<2, 3>(-1.0, 1.0, 2.0, 3.5, 5.0, 6.0);
auto values = interp(query, xp, fp);  // [[10, 12, 14], [11, 8, 8]]
```

`x` には整数または実数のスカラー、密行列、対角行列、疎行列を渡せます。スカラー入力にはスカラー、行列入力には同じ形状の密行列を返します。補間値の型は `double` です。`fp` が複素数なら、実部と虚部を個別に補間した `Complex<double>` が各点の値になります。[C++ サンプル](../sample/math_operation.cpp)・[Python サンプル](../sample/math_operation.py)

---

## 3.13 最大・最小要素の位置

`argmax(A)` と `argmin(A)` は、最大値・最小値が最初に現れる位置を 0 始まりの `std::size_t` で返します。行列全体を調べるときは NumPy と同じく行ごとに左から右へ読みます。`M` 行 `N` 列の行列で、位置 `(i, j)` に対応する添字は `i * N + j` です。[NumPy の argmax](https://numpy.org/doc/stable/reference/generated/numpy.argmax.html)・[NumPy の argmin](https://numpy.org/doc/stable/reference/generated/numpy.argmin.html)

| C++ API | 調べる方向 | 戻り値 |
|---|---|---|
| `argmax(A)` / `argmin(A)` | 全要素を行優先順に調べる | 行列全体での添字 |
| `argmax_axis0(A)` / `argmin_axis0(A)` | 各列を上から下へ調べる | 行番号を並べた `1×N` の密行列 |
| `argmax_axis1(A)` / `argmin_axis1(A)` | 各行を左から右へ調べる | 列番号を並べた `M×1` の密行列 |

軸別の戻り値は `std::size_t` の行・列ベクトルです。NumPy で 2 次元配列に `axis=0` または `axis=1` と `keepdims=True` を指定したときと同じ形状になります。

```cpp
const auto scores = make_DenseMatrix<2, 3>(4, 9, -2, 9, -2, 9);
const auto highest = argmax(scores);        // 1 (first 9 at (0, 1))
const auto lowest = argmin(scores);         // 2 (first -2 at (0, 2))
const auto rows = argmax_axis0(scores);     // [[1, 0, 1]]
const auto cols = argmin_axis1(scores);     // [[2], [1]]
```

密行列・対角行列・疎行列を扱い、格納を省いた位置も値 0 として比較します。同じ値が並ぶときは走査順で最初の位置を選びます。探索範囲に NaN があると、最大・最小のどちらも最初の NaN の位置を返します。複素数は実部、実部が等しければ虚部の順に比較し、いずれかの成分が NaN ならその要素を NaN として扱います。行列全体を調べる場合は少なくとも 1 要素、軸を指定する場合はその軸の長さが 1 以上必要です。この条件はコンパイル時に確認されます。[C++ サンプル](../sample/math_operation.cpp)・[Python サンプル](../sample/math_operation.py)

---

## 3.14 乱数生成器 `Random_Generator`

`PythonNumpy::default_rng(seed)` で生成器を一度作り、サンプルが必要なときに同じオブジェクトを使います。たとえばセンサー3個のノイズを2回分作る場合、Python の `rng.normal(0, 0.25, size=(2, 3))` に対応する呼び出しは次のとおりです。

```cpp
#include "python_numpy.hpp"

auto rng = PythonNumpy::default_rng(42);
auto noise = rng.normal<2, 3, float>(0, 0.25f); // 2行3列、平均0、標準偏差0.25
auto dice = rng.integers<4>(1, 7);             // 1～6の整数を4個、4×1の列ベクトル
double u = rng.random();                        // [0, 1) のスカラー
```

**シードと精度。** C++ 版は64ビット状態の PCG32（ストリーム番号54）を使います。省略時のシードは0です。同じビルドで、同じシード・型・呼び出し順なら乱数列を再現できます。生成器のコピーはキャッシュした正規乱数も含めてその時点の状態を引き継ぎます。NumPy の `default_rng` は既定で PCG64 を使用するので、上の Python と C++ の例では値域・分布・形状が対応し、個々の値は異なります。[NumPy Generator](https://numpy.org/doc/stable/reference/random/generator.html)・[PCG32](https://www.pcg-random.org/using-pcg-c-basic.html)

### スカラーと固定サイズ行列

次の表で `rng` は生成器です。実数分布では `rng.random()` が `double`、`rng.random<float>()` が `float` を返します。どの分布も `<行数, 列数>` を指定すると密行列、`<個数>` を指定すると列ベクトルになります。実数の行列では、第3テンプレート引数に `float` を指定できます。生成順は行優先で、同じ型のスカラー呼び出しを左上から順に並べた結果と一致します。

| 呼び出し | 得られる値・引数 |
|---|---|
| `random()`、`uniform(low, high)` | それぞれ `[0, 1)`、`[low, high)` の一様乱数。`uniform` の既定値は 0 と 1 |
| `integers(high)`、`integers(low, high)` | `[0, high)`、`[low, high)` の一様整数（`std::int32_t`）。第3引数を `true` にすると上端を含む |
| `standard_normal()`、`normal(loc, scale)` | 正規分布。`loc` は平均、`scale` は標準偏差。既定値は 0 と 1 |
| `standard_exponential()`、`exponential(scale)` | 指数分布。`scale` は平均で、既定値は 1 |
| `laplace(loc, scale)` | ラプラス分布。位置と尺度の既定値は 0 と 1 |
| `rayleigh(scale)` | レイリー分布。尺度の既定値は 1 |
| `triangular(left, mode, right)` | 三角分布。`left <= mode <= right` かつ `left < right` とし、`mode` に密度の頂点を置く |

`uniform(a, a)` は `a` を返します。尺度0の分布は位置に相当する定数を返します。不正な実数パラメータ（非有限値、負の尺度、逆順の区間など）には quiet NaN、空の整数区間には下限を返します。これらの応答や、上表の分布で要素数0の行列を要求した場合は、生成器の状態を保ちます。

### 抽出と並べ替え

```cpp
std::array<int, 4> channels{{10, 20, 30, 40}};
auto one = rng.choice(channels);                        // 1個を等確率で抽出
auto draws = rng.choice<2, 3>(channels);                // 復元抽出を6回
auto pair = rng.choice_without_replacement<2>(channels); // 異なる位置を2個抽出
rng.shuffle(channels);                                  // 元の配列を並べ替える
auto order = rng.permutation<4>();                      // 0, 1, 2, 3 のランダム順
auto raw = rng.bytes<8>();                              // std::array<uint8_t, 8>
```

`choice(high)` は `integers(high)` と同じ整数抽出です。`permutation(a)` は元の配列や密行列を保ったまま、並べ替えたコピーを返します。密行列に `shuffle(A)` や `permutation(A)` を使うと各行がひとまとまりで移動します。`choice<2>(A)` は全列を保って2行を復元抽出します。配列からの非復元抽出は戻り値の `Count` 個だけを保持する方式です。要素の値が等しくても、別の位置にあれば別の抽出対象になります。