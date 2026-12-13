# 06. 並べ替え・探索・カウント

同じ 2 行 4 列のデータを使って、値を並べ替える方法、元の位置を求める方法、条件を満たす要素を取り出す方法を説明します。C++ と Python のサンプルは同じ順序で結果を表示します。[C++ サンプル](../sample/sorting_searching_and_counting.cpp)・[Python サンプル](../sample/sorting_searching_and_counting.py)・[NumPy の関数一覧](https://numpy.org/doc/stable/reference/routines.sort.html)

```cpp
#include "python_numpy.hpp"
#include <limits>

using namespace PythonNumpy;

const auto a = make_DenseMatrix<2, 4>(3, 0, 2, 3,
                                      0, -1, 4, 0);
```

行・列番号は 0 始まりです。行列全体を 1 列に並べるときは、各行を左から右へ読み、次の行に進みます。`M` 行 `N` 列の位置 `(i, j)` は、行優先の通し番号 `i * N + j` に対応します。たとえば、`a` の最大値 4 は `(1, 2)` にあり、通し番号は 6 です。

## 6.1 値を並べ替える、元の位置を求める

```cpp
const auto values = sort(a);        // [[0, 2, 3, 3], [-1, 0, 0, 4]]
const auto order = argsort(a);      // [[1, 2, 0, 3], [1, 0, 3, 2]]
const auto columns = sort_axis0(a); // [[0, -1, 2, 0], [3, 0, 4, 3]]
auto ordered = a;
ordered.sort();                    // ordered 自体を各行で昇順に並べ替える
```

`sort` は並べ替えた値を、`argsort` はその順に元の位置を並べた `std::size_t` の密行列を返します。上の例では `values(0, j)` と `a(0, order(0, j))` が一致します。`argsort` は同値の順序を保つので、先頭行の 2 個の 3 には元の列番号 0、3 がこの順で入ります。

| NumPy | C++ | 操作 |
|---|---|---|
| `np.sort(a)` / `np.argsort(a, kind="stable")` | `sort(a)` / `argsort(a)` | 2 次元では各行を昇順に、行・列ベクトルではベクトル全体を昇順に並べる |
| `np.sort(a, axis=0)` | `sort_axis0(a)` / `argsort_axis0(a)` | 列ごとに上から下へ並べる。添字は行番号 |
| `np.sort(a, axis=1)` | `sort_axis1(a)` / `argsort_axis1(a)` | 行ごとに左から右へ並べる。添字は列番号 |
| `np.sort(a, axis=None)` | `sort_flat(a)` / `argsort_flat(a)` | 全要素をまとめて並べる。結果は `(M*N)×1` の列ベクトル |
| `np.sort(a, descending=True)`（NumPy 2.5 以降） | `sort_descending(a)` / `argsort_descending(a)` | 既定の方向に降順で並べる |
| `a.sort()` | `a.sort()` / `sort_inplace(a)` | 密行列 `a` を直接更新する |

密行列を直接更新する方向は `sort_inplace_axis0(a)`、`sort_inplace_axis1(a)` でも指定できます。コピーを返す形式は対角行列や疎行列も受け取り、格納を省いた位置を 0 として並べます。実数の NaN は昇順でも降順でも末尾に集まります。[NumPy の sort](https://numpy.org/doc/stable/reference/generated/numpy.sort.html)

### 複数のキーで順位を決める

`lexsort` には同じ形状のキーを順に渡します。**最後のキーが最優先**です。次の例では `group` の昇順に並べ、同じグループ内で `score` の小さい順に並べます。全キーが同じ位置 1 と 3 は元の順序を保ちます。[NumPy の lexsort](https://numpy.org/doc/stable/reference/generated/numpy.lexsort.html)

```cpp
const auto score = make_DenseMatrix<1, 4>(8, 4, 3, 4);
const auto group = make_DenseMatrix<1, 4>(2, 1, 2, 1);
const auto indices = lexsort(score, group);  // [1, 3, 2, 0]
```

Python の `np.lexsort((score, group))` に対応します。複数行・列のキーでは `lexsort_axis0` と `lexsort_axis1` で方向を指定できます。

### 複素数の並べ替え

`sort_complex` は実部を比較し、実部が等しいときは虚部を比較します。NaN を含む要素は、他の値の後に「虚部だけが NaN」「実部だけが NaN」「両方が NaN」の順に並びます。

入力が実数の場合は虚部を 0 として複素数に変換します。`float`、`double` の入力はそれぞれ `Complex<float>`、`Complex<double>`、整数の入力は `Complex<double>` になります。

```cpp
using Z = Complex<double>;
const auto z = make_DenseMatrix<1, 3>(Z(2, 1), Z(1, 3), Z(1, -2));
const auto sorted_z = sort_complex(z);  // [1-2j, 1+3j, 2+1j]
```

## 6.2 指定した順位の値と位置

小さい方から 3 番目の値を求めるときは、0 始まりの `kth` に 2 を指定します。`partition` はその位置に昇順ソート時と同じ値を置き、`argpartition` は対応する元の位置を返します。前後の区間内の順序や同値同士の順序は任意です。[NumPy の partition](https://numpy.org/doc/stable/reference/generated/numpy.partition.html)

```cpp
const auto v = make_DenseMatrix<1, 5>(30, 10, 50, 20, 40);
const auto parts = partition(v, 2);
const auto positions = argpartition(v, 2);
// parts(0, 2) == 30、positions(0, 2) == 0、v(0, positions(0, 2)) == 30
```

`kth` には整数を 1 個指定します。長さ `L` の範囲では `-L` から `L-1` までが有効で、`-1` は末尾です。範囲外では `partition` は入力のコピー、`argpartition` は元の順序の添字を返します。軸は `partition_axis0`、`partition_axis1`、`argpartition_axis0`、`argpartition_axis1` で指定できます。

## 6.3 最大・最小要素の位置と NaN

| 探索範囲 | 通常 | NaN を除外 | 戻り値 |
|---|---|---|---|
| 全要素 | `argmax` / `argmin` | `nanargmax` / `nanargmin` | 行優先の通し番号 |
| 各列 | `argmax_axis0` / `argmin_axis0` | `nanargmax_axis0` / `nanargmin_axis0` | 行番号を並べた `1×N` 行列 |
| 各行 | `argmax_axis1` / `argmin_axis1` | `nanargmax_axis1` / `nanargmin_axis1` | 列番号を並べた `M×1` 行列 |

同値の場合は最初に現れる位置を選びます。複素数は実部、次に虚部の順で比較し、いずれかの成分が NaN ならその要素を NaN として扱います。密行列・対角行列・疎行列を扱い、格納を省いた位置も 0 として比較します。`argmax` と `argmin` では探索方向の長さが 1 以上あることをコンパイル時に確認します。

```cpp
const auto highest = argmax(a);        // 6
const auto lowest = argmin(a);         // 5
const auto rows = argmax_axis0(a);     // [[0, 0, 1, 0]]
const auto cols = argmin_axis1(a);     // [[1], [1]]
const double missing = std::numeric_limits<double>::quiet_NaN();
const auto readings = make_DenseMatrix<1, 4>(missing, 3.0, -2.0, 4.0);
const auto first_nan = argmax(readings);  // 0
const auto high = nanargmax(readings);    // 3
const auto low = nanargmin(readings);     // 2
```

`argmax` と `argmin` は NaN があれば最初の NaN の位置を返します。`nanargmax` と `nanargmin` は NaN を飛ばして探索します。すべてが NaN の場合、C++ 版は **探索範囲の長さ** を返します。全体なら `M*N`、列ごとなら `M`、行ごとなら `N` です。探索範囲が空の場合は 0 を返します。いずれも有効な添字の範囲外なので、行列の参照に使う前に判定してください。[NumPy の nanargmin](https://numpy.org/doc/stable/reference/generated/numpy.nanargmin.html)

## 6.4 挿入位置を探す

`searchsorted` の第 1 引数には、整数・実数・複素数を `sort` と同じ昇順に並べた密な行・列ベクトルを渡します。同じ値が連続している場合は `searchsorted` が先頭位置を、`searchsorted_right` が最後の一致の直後を返します。すべての要素より大きい値の挿入位置はベクトルの長さです。

```cpp
const auto sorted_values = make_DenseMatrix<1, 4>(1, 3, 3, 7);
const auto left = searchsorted(sorted_values, 3);         // 1
const auto right = searchsorted_right(sorted_values, 3);  // 3
const auto gap = searchsorted(sorted_z, Z(1, 2));         // 1（1-2j と 1+3j の間）
```

第 2 引数には同じ要素型のスカラーまたは行列を渡します。行列を渡すと、その形状に合わせて挿入位置を格納した密行列が得られます。

## 6.5 非ゼロ要素の位置と個数、条件による抽出

`a` の非ゼロ要素は 5 個です。行列の形を保ってゼロを置き換えるには `where` を、条件を満たした値だけを取り出すには `extract` を使います。

```cpp
const auto filled = where(a, a, -9); // [[3, -9, 2, 3], [-9, -1, 4, -9]]
const auto selected = extract(a, a); // values の先頭 5 個は 3, 2, 3, -1, 4
const auto count = count_nonzero(a); // 5
const auto per_column = count_nonzero_axis0(a); // [[1, 1, 2, 1]]
const auto per_row = count_nonzero_axis1(a);    // [[3], [2]]
```

`where(condition, x, y)` は条件が非ゼロの位置で `x`、ゼロの位置で `y` を選び、条件と同じ形状の密行列を返します。`x` と `y` は同じ要素型とし、それぞれスカラーか条件と同じ形状の行列を渡します。`extract(condition, a)` は条件と入力をそれぞれ行優先で並べて対応付けます。条件の要素数は入力の要素数以下とし、短い場合は先頭からその個数分を調べます。

非ゼロ要素の位置や抽出結果は、固定長の配列と有効件数 `count` をまとめて返します。使うのは **`0 <= k < result.count` の範囲**です。該当する要素がなければ `count` は 0 です。

| `result` を得る式 | 2 次元行列での `k` 番目の結果 | 行・列ベクトルの場合 |
|---|---|---|
| `nonzero(a)` / `where(a)` | `rows[k]` と `cols[k]` に行・列番号 | `indices[k]` に位置 |
| `argwhere(a)` | `indices[k][0]` に行番号、`indices[k][1]` に列番号 | `indices[k][0]` に位置 |
| `flatnonzero(a)` | `indices[k]` に行優先の通し番号 | `indices[k]` に位置 |
| `extract(condition, a)` | `values[k]` に条件を満たした値 | 同左 |

```cpp
const auto pairs = argwhere(a);
const auto flat = flatnonzero(a);
// 4 個目は pairs.indices[3] が (1, 1)、flat.indices[3] が 5。
```

個数だけが必要なときは `count_nonzero` で座標の配列を作らずに `std::size_t` の値を得られます。`-0.0` はゼロ、NaN は非ゼロとして数えます。軸別の個数と最大・最小の位置は、NumPy で `keepdims=True` とした場合に対応する行・列ベクトルです。

## 6.6 固定長の配列とメモリ

既定の固定長ストレージでは、入力の形状から戻り値と作業領域の大きさがコンパイル時に決まり、ヒープの確保は発生しません。組み込みでこの構成を使うときは `BASE_MATRIX_USE_STD_VECTOR_` を未定義にします。大きな密行列で元の値を保持する必要がなければ、`a.sort()` で結果用の行列 1 個分を省けます。

`nonzero`、`argwhere`、`flatnonzero` の配列の容量は、密行列なら全要素数、対角行列なら対角要素数、疎行列なら格納可能な要素数です。`extract` ではこの容量を条件行列から決めます。

並べ替えには `base_utility_cpp` の固定長ソートを利用します。軸ごとに並べるときは、1 行または 1 列ずつ作業領域を使い回します。`argsort` と `lexsort` では、比較するキーと元の位置を組にして並べ、すべてのキーが等しいときは元の位置で順序を決めます。[base_utility_cpp](../external_libraries/base_utility_cpp/)

C++ 版では軸や降順の指定を関数名で選びます。ソート手法を選ぶ `kind`、構造化配列用の `order`、出力先を指定する `out` などのキーワード引数は省略しています。[実装ヘッダー](../python_numpy/python_numpy_sorting_searching_and_counting.hpp)

## 6.7 マイコンでの測定結果

Arduino Due と Nucleo F401RE で、32 要素の列ベクトルを昇順に並べたときの CPU サイクル数を示します。どちらも 84 MHz なので、サイクル数を 84 で割ると処理時間をマイクロ秒に換算できます。たとえば Nucleo での `float` の `a.sort()` は約 40.7 µs です。

| 実機 | 型 | `Base::Utility::sort` | `a.sort()` | `sort(a)` | NaN を末尾に置く `std::sort` |
|---|---|---:|---:|---:|---:|
| Arduino Due | `int` | 4,274 | 4,278 | 4,447 | 未測定 |
| Arduino Due | `float` | 25,095 | 7,900 | 8,164 | 32,260 |
| Nucleo F401RE | `int` | 2,542 | 2,494 | 3,328 | 未測定 |
| Nucleo F401RE | `float` | 3,032 | 3,415 | 4,210 | 5,683 |

`Base::Utility::sort` の列は、固定長の `std::array` に対して通常の `<` で比較した場合です。Due では浮動小数点比較の負荷が高いため、`float` のビット列を大小関係が保たれる符号なし整数に変換して並べ替えます。Nucleo では単精度 FPU を使い、連続した列内の NaN を末尾にまとめてから数値部分を直接並べ替えます。この確認を含む `a.sort()` は、Nucleo で通常の `<` による直接呼び出しより約 13% 長く、同じ NaN 規則の `std::sort` より約 40% 短くなりました。

32 要素の `float` をその場で並べ替えたとき、呼び出し元の配列を除くスタック使用量の観測最大値は Due で 312 B、Nucleo で 144 B でした。`Base::Utility::sort` の直接呼び出しでは各 168 B、120 B です。Due の整数キー配列には 32 × 4 B が必要です。両ボードとも全機能の動作試験中に検出したヒープ確保は 0 回でした。

### 既存の探索・選択処理

既存関数の移設前（`50827e3`）と移設後で、32 要素の `float` を使った 1 回あたりのサイクル数を比較しました。`argmax` と `argmin` は一度の走査で結果を決め、`searchsorted` は二分探索で挿入位置を求めます。いずれも入力のソートを省き、符号付きゼロや NaN を考慮した整数の比較キーを使います。

| 関数 | Due 移設前 | Due 移設後 | Nucleo 移設前 | Nucleo 移設後 |
|---|---:|---:|---:|---:|
| `argmax` | 4,669 | 1,038 | 1,220 | 943 |
| `argmin` | 4,667 | 1,003 | 1,212 | 900 |
| `searchsorted` | 956 | 512 | 265 | 221 |
| `nonzero` | 763 | 763 | 1,342 | 1,344 |
| `where` | 712 | 701 | 1,966 | 1,967 |

この 5 関数だけを呼ぶ検証用ファームウェアでは、Flash 使用量は Due で 17,840 B から 17,568 B、Nucleo で 13,900 B から 13,748 B になりました。静的 RAM 使用量は移設前後とも Due が 3,324 B、Nucleo が 1,492 B です。

測定には PlatformIO の Arduino 環境で GNU C++11 と `-Os` を使いました。Arm GCC は Due が 7.2.1、Nucleo が 9.2.1 です。割り込みを停止し、DWT のサイクルカウンターで 192 回の処理を 5 組測定して、各組の平均値の中央値を掲載しました。入力準備と結果の検証は計測区間から除いています。ソートの時間測定では −63 から 63 までの重複を含む有限値を使い、NaN や無限大を含む入力は別に検証しました。
