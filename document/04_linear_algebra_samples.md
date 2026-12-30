# 04. 線形代数ソルバ（solve/inv/cholesky/qr/eig/svd）

この章は `sample/left_divide.cpp` / `inverse.cpp` / `cholesky.cpp` / `qr.cpp` / `eigen_values_vectors_*.cpp` / `singular_value_decomposition.cpp` の使い方をまとめたものです。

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
auto solver_c = make_LinalgSolverEig<decltype(A_c)>();
LinalgSolverEig_Type<decltype(A_c)> solver_c_t = solver_c;
```

`sample/eigen_values_vectors_complex.cpp` では、複素型結果（実部・虚部）を表示し、`A*V - V*D` で検証しています。

---

## 4.7 特異値分解（SVD）

実数の $M \times N$ 行列を $A = U S V^{\mathsf T}$ に分解します。NumPy の `full_matrices=False` に対応し、$K=\min(M,N)$ 個の特異値を大きい順に返します。`float` と `double` の密行列・対角行列・疎行列が使えます。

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
| `get_Vt()` | `Vt` | $K \times N$ の密行列。各行が右特異ベクトルの転置 |

この例の特異値は $4, 2$ です。サンプルでは Python と C++ の出力を比較しやすいように、$U$ の各列の先頭成分が負なら、その列と $V^{\mathsf T}$ の対応する行の符号を同時に反転して表示します。積は変わりません。再構成した行列と元の行列の差を要素ごとに絶対値で表示し、ゼロに近いことを確認します。

### 特異値だけを求める場合

NumPy の `np.linalg.svd(A, compute_uv=False)` には第 2 テンプレート引数の `false` が対応します。特異ベクトルを求める処理を省き、`get_U()` と `get_Vt()` は使えなくなります。次の例では出力先をあらかじめ用意しています。

```cpp
using Solver = LinalgSolverSVD_Type<decltype(A), false>;
Solver solver;
Solver::SingularValues_Type s;
solver.solve(A);
if (solver.is_valid()) {
  solver.get_singular_values(s);
}
```

### 結果の確認と再利用

- `solve(A)` は入力を変更しません。同じ型の行列で繰り返し呼び出せます。疎行列の場合は格納位置のパターンも一致させます。各因子も `get_U(out)`、`get_S(out)`、`get_Vt(out)` で既存の行列に書き込めます。
- `get_singular_values(out)` は列ベクトルのほか `std::array<T, K>` にも書き込めます。行列の格納に `std::vector` を選んだ環境でも、特異値の取得に行列を新規作成する必要がありません。
- `is_valid()` は `status() == SVDStatus::Success` のときに真になります。未計算や失敗時には各取得関数がゼロを返すため、ゼロ行列の正常終了と区別するには状態を確認してください。
- `sweeps()` は Jacobi 法の巡回数です。対角行列は対角要素の絶対値を並べ替えて直接解くため 0 巡です。
- `numerical_rank()` は、最大特異値に $\max(M,N)$ と入力型の機械イプシロンを掛けた値を超える特異値の個数です。ランクが $K$ 未満でも、出力の形状は変わりません。

`make_LinalgSolverSVD<decltype(A)>()` は既定で特異ベクトルも求め、最大 32 巡、作業型 `double` で計算します。第 3 引数で巡回上限、第 4 引数で作業型、第 5 引数で `sqrt_extraction` の抽出回数を指定できます。作業型に `float` を指定できるのは入力も `float` のときです。出力は入力と同じ要素型です。精度と計算時間の比較は [特異値分解の計算手順と評価](./detail/07_svd.md) を参照してください。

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

