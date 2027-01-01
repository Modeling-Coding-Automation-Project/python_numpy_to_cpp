# 04. 線形代数ソルバ（solve/inv/lu/cholesky/qr/eig/svd）

この章では線形代数ソルバの生成、実行、結果の確認方法を説明します。

## 複素行列を入力する場合

LU 分解、固有値分解、SVD は、密行列・対角行列・固定 CSR 疎行列で `PythonNumpy::Complex<T>` と `std::complex<T>` を受け取ります。`T` は `float` または `double` です。次の例は [C++](../sample/complex_decompositions.cpp) と [Python](../sample/complex_decompositions.py) で同じ複素行列を使います。

```cpp
#include "python_numpy.hpp"
#include <complex>
using namespace PythonNumpy;

using C = std::complex<double>;  // PythonNumpy::Complex<double> も指定可能
const auto A = make_DenseMatrix<2, 2>(C(1, 1), C(0, 2), C(0, -2), C(4, 1));
```

| 分解 | 結果の型 | 検算 |
|---|---|---|
| LU | `P`、`L`、`U`、行列式は `C` | $PA=LU$ |
| 固有値分解 | 固有値と右固有ベクトルは既定で `C` | $AV=V\operatorname{diag}(\lambda)$ |
| 薄い SVD | `U` と `Vh` は `C`、特異値は実数 `T` | $A=USV^{\mathsf H}$ |

行列の `.real()`、`.imag()` はどちらの表現でも実数行列を返します。要素 `z` から直接読む場合はライブラリ型なら `z.real` と `z.imag`、標準型なら `z.real()` と `z.imag()` です。既定の固定長配列設定では分解のための動的確保はありません。`BASE_MATRIX_USE_STD_VECTOR_` を有効にすると、行列などの格納に `std::vector` を使います。

### LU 分解

```cpp
auto lu = make_LinalgSolverLU<decltype(A)>();
lu.solve(A);
if (lu.is_valid()) {
  auto det = lu.get_det();  // -1 + 5i
  auto pa = lu.get_P() * A;
  auto factors = (lu.get_L() * lu.get_U()).create_dense();
}
```

この例では最初の列で $|1+i|<|-2i|$ なので行交換が起きます。SciPy の `scipy.linalg.lu` は $A=P_{\rm SciPy}LU$ の順で返すため、比較には $P=P_{\rm SciPy}^{\mathsf T}$ を使います。[ピボット選択と反復改良](./detail/02_lu.md)

固定 CSR 疎行列 `C` では、`make_LinalgSolverLU<decltype(C), SparseLUMode::Pruned>()` のように分解方式を指定できます。第 2 引数を省略すると従来どおり自動選択します。[各方式の違いと指定例](./detail/02_lu.md#疎行列の分解方式を指定する)・[C++ サンプル](../sample/lu.cpp)

## 4.1 連立一次方程式（左除算）

```cpp
auto solver = make_LinalgSolver<decltype(A), decltype(C)>();
LinalgSolver_Type<decltype(A), decltype(C)> solver_t = solver;
auto result = solver_t.solve(A, C);
```

NumPy 対応: `np.linalg.solve(A, C)`

---

## 4.2 逆行列

```cpp
auto solver = make_LinalgSolverInv<decltype(A)>();
LinalgSolverInv_Type<decltype(A)> solver_t = solver;
auto result = solver_t.inv(A);
```

NumPy 対応: `np.linalg.inv(A)`

---

## 4.3 コレスキー分解

```cpp
auto solver = make_LinalgSolverCholesky<decltype(A)>();
LinalgSolverCholesky_Type<decltype(A)> solver_t = solver;
auto SA = solver_t.solve(A);
```

`SA` は上三角因子です。`sample/cholesky.cpp` では `ATranspose_mul_B(SA, SA)` で元の行列を再構成します。[コレスキー分解の手順と計算例](./detail/06_cholesky.md)

---

## 4.4 QR 分解

```cpp
auto solver = make_LinalgSolverQR<decltype(A)>();
LinalgSolverQR_Type<decltype(A)> solver_t = solver;

solver_t.solve(A);
auto Q = solver_t.get_Q();
auto R = solver_t.get_R();

auto R_1_A = solver_t.backward_substitution(A);
```

NumPy 対応:

- `solver_t.solve(A)` + `get_Q()/get_R()` ↔ `Q, R = np.linalg.qr(A)`

---

## 4.5 固有値・固有ベクトル（実数）

```cpp
auto solver_r = make_LinalgSolverEigReal<decltype(A_r)>();
LinalgSolverEigReal_Type<decltype(A_r)> solver_r_t = solver_r;

solver_r_t.solve_eigen_values(A_r);
auto eigen_values_r = solver_r_t.get_eigen_values();

solver_r_t.solve_eigen_vectors(A_r);
auto eigen_vectors_r = solver_r_t.get_eigen_vectors();
```

NumPy 対応: `np.linalg.eig(A_r)`

---

## 4.6 固有値・固有ベクトル（複素）

```cpp
auto eig = make_LinalgSolverEig<decltype(A)>();
eig.solve_eigen_values_and_vectors(A);
if (eig.eigen_values_converged() && eig.eigen_vectors_converged()) {
  auto lambda = eig.get_eigen_values();
  auto V = eig.get_eigen_vectors();
  auto residual = eig.check_validity(A);
}
```

冒頭の行列の固有値は $i$ と $5+i$ です。順番や固有ベクトルの位相は一意に決まらないため、列ごとに $Av_j-\lambda_jv_j$ を検算します。密・疎行列では `check_validity(A)` で残差行列を取得できます。対角行列では対角要素がそのまま固有値、単位行列が固有ベクトルです。

[実数入力の例](../sample/eigen_values_vectors_complex.cpp) は既定で `PythonNumpy::Complex<T>` を返します。実数行列 `R` から標準型の出力を得る場合は `make_LinalgSolverEig<decltype(R), std::complex<double>>()` とします。成分精度は入力に合わせてください。`make_LinalgSolverEigReal` は実行列の実固有値用です。

---

## 4.7 特異値分解（SVD）

実数または複素数の $M \times N$ 行列を $A = U S V^{\mathsf H}$ に分解します。$\mathsf H$ は共役転置で、実数なら転置と同じです。NumPy の `full_matrices=False` に対応し、$K=\min(M,N)$ 個の非負の特異値を大きい順に返します。

[Python の例](../sample/singular_value_decomposition.py)

```python
A = np.array([[3., 1.], [1., 3.], [0., 0.]])
U, s, Vt = np.linalg.svd(A, full_matrices=False)
restored = U @ np.diag(s) @ Vt
```

[C++ の例](../sample/singular_value_decomposition.cpp)

```cpp
const auto A = make_DenseMatrix<3, 2>(3.0, 1.0, 1.0, 3.0, 0.0, 0.0);
auto svd = make_LinalgSolverSVD<decltype(A)>();
svd.solve(A);
if (svd.is_valid()) {
  auto s = svd.get_singular_values();
  auto restored = svd.get_U() * svd.get_S() * svd.get_Vt();
}
```

| C++ | NumPy | 形状と格納形式 |
|---|---|---|
| `get_U()` | `U` | $M \times K$ の密行列。各列が左特異ベクトル |
| `get_singular_values()` | `s.reshape(-1, 1)` | $K \times 1$ の列ベクトル |
| `get_S()` | `np.diag(s)` | $K \times K$ の対角行列 |
| `get_Vh()` または `get_Vt()` | `Vh`（実数例の `Vt`） | $K \times N$ の密行列。各行が右特異ベクトルの共役転置 |

複素行列でも `svd.get_U() * svd.get_S() * svd.get_Vh()` と書けます。`get_S()` は実数の対角行列のまま乗算でき、追加の共役操作は不要です。冒頭の複素行列の特異値は $\sqrt{26}$ と $1$ です。

この例の特異値は $4, 2$ です。サンプルでは Python と C++ の出力を比較しやすいように、$U$ の各列の先頭成分が負なら、その列と $V^{\mathsf T}$ の対応する行の符号を同時に反転して表示します。積は変わりません。再構成した行列と元の行列の差を要素ごとに絶対値で表示し、ゼロに近いことを確認します。

### 特異値だけを求める場合

NumPy の `np.linalg.svd(A, compute_uv=False)` には第 2 テンプレート引数の `false` が対応します。特異ベクトルの処理を省き、`get_U()`、`get_Vh()`、`get_Vt()` は使えなくなります。次の例では出力先をあらかじめ用意しています。

```cpp
using Solver = LinalgSolverSVD_Type<decltype(A), false>;
Solver solver;
Solver::SingularValues_Type s;
solver.solve(A);
if (solver.is_valid()) {
  solver.get_singular_values(s);
}
```

### SVD の方式を指定する場合

`make_LinalgSolverSVD` は、既定では行列の格納形式とサイズから方式を自動選択します。第 2 テンプレート引数に `SVDMode` を指定すると、ソルバごとに方式を固定できます。この書き方では、特異ベクトルの要否を第 3 引数に指定します。

```cpp
auto values_only = make_LinalgSolverSVD<decltype(A), SVDMode::Shared, false>();
values_only.solve(A);
```

この例は列対の計算処理を共有する `Shared` で特異値だけを求めます。固定 CSR 疎行列では、構造的にゼロの項を省く `Pruned` も選べます。[自動選択の条件と各方式の違い](./detail/07_svd.md#分解方式を指定する)

### 結果の確認と再利用

- `solve(A)` は入力を変更しません。同じ型の行列で繰り返し呼び出せます。疎行列の場合は格納位置のパターンも一致させます。各因子も `get_U(out)`、`get_S(out)`、`get_Vt(out)` で既存の行列に書き込めます。
- `get_singular_values(out)` は列ベクトルのほか `std::array<T, K>` にも書き込めます。行列の格納に `std::vector` を選んだ環境でも、特異値の取得に行列を新規作成する必要がありません。
- `is_valid()` は `status() == SVDStatus::Success` のときに真になります。未計算や失敗時には各取得関数がゼロを返すため、ゼロ行列の正常終了と区別するには状態を確認してください。
- `sweeps()` は Jacobi 法の巡回数です。対角行列は対角要素の絶対値を並べ替えて直接解くため 0 巡です。
- `numerical_rank()` は、最大特異値に $\max(M,N)$ と入力型の機械イプシロンを掛けた値を超える特異値の個数です。ランクが $K$ 未満でも、出力の形状は変わりません。

`make_LinalgSolverSVD<decltype(A)>()` は既定で特異ベクトルも求め、最大 32 巡、作業型 `double` で計算します。第 2 引数に特異ベクトルの要否を指定する書き方では、第 3 引数で巡回上限、第 4 引数で作業型、第 5 引数で `sqrt_extraction` の抽出回数、第 6 引数で方式を指定できます。複素入力でも作業型には成分の実数型を指定します。`float` 作業は入力の成分が `float` のときに選べます。[計算手順の概要](./detail/07_svd.md) を参照してください。

---

## 4.8 ソルバ系サンプルの読み方

```mermaid
sequenceDiagram
    participant U as User Code
    participant F as make_LinalgSolver*
    participant S as Solver Instance
    participant M as Matrix Input

    U->>F: 型を渡して生成
    F-->>U: solver
    U->>S: solve / inv / solve_eigen_*
    U->>S: get_* (必要な結果取得)
    S-->>U: 結果行列
```

