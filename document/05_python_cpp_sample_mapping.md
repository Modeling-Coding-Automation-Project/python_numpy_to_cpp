# 05. Python NumPy サンプルとの対応表

この章は `sample/*.py` と `sample/*.cpp` の対応を一覧化したものです。
「どの NumPy 記述をどの C++ API に置き換えるか」を素早く確認できます。

## 5.1 ファイル対応

| Python サンプル | C++ サンプル | 主題 |
|---|---|---|
| `arithmetic_operation.py` | `arithmetic_operation.cpp` | 行列生成・積・転置・ゼロ/1/定数埋め |
| `concatenation.py` | `concatenation.cpp` | 縦横連結、block、tile |
| [matrix_action.py](../sample/matrix_action.py) | [matrix_action.cpp](../sample/matrix_action.cpp) | reshape、部分置換、ノルム、要素積、内積、挿入位置の探索、条件選択、非ゼロ位置 |
| [math_operation.py](../sample/math_operation.py) | [math_operation.cpp](../sample/math_operation.cpp) | 有限値・無限大・NaN の判定、`any`・`all`、範囲制限、差分、累積和、線形補間、畳み込み |
| [sorting_searching_and_counting.py](../sample/sorting_searching_and_counting.py) | [sorting_searching_and_counting.cpp](../sample/sorting_searching_and_counting.cpp) | [並べ替え・探索・カウント](./06_sorting_searching_and_counting.md) |
| [random_generator.py](../sample/random_generator.py) | [random_generator.cpp](../sample/random_generator.cpp) | シードの再現、正規乱数、一様整数、非復元抽出 |
| `left_divide.py` | `left_divide.cpp` | 連立方程式 `solve` |
| `inverse.py` | `inverse.cpp` | 逆行列 `inv` |
| `cholesky.py` | `cholesky.cpp` | Cholesky 分解 |
| [lu.py](../sample/lu.py) | [lu.cpp](../sample/lu.cpp) | LU 分解と連立方程式の求解、[疎行列の分解方式の指定](./detail/02_lu.md#疎行列の分解方式を指定する) |
| `qr.py` | `qr.cpp` | QR 分解 |
| `eigen_values_vectors_real.py` | `eigen_values_vectors_real.cpp` | 実固有値・固有ベクトル |
| `eigen_values_vectors_complex.py` | `eigen_values_vectors_complex.cpp` | 複素固有値・固有ベクトル |
| [complex_decompositions.py](../sample/complex_decompositions.py) | [complex_decompositions.cpp](../sample/complex_decompositions.cpp) | 複素行列の LU 分解、固有値分解、SVD と残差の比較 |
| [singular_value_decomposition.py](../sample/singular_value_decomposition.py) | [singular_value_decomposition.cpp](../sample/singular_value_decomposition.cpp) | [特異値分解（SVD）](./04_linear_algebra_samples.md#47-特異値分解svd)、行列の再構成、[方式を指定](./detail/07_svd.md#分解方式を指定する)して特異値のみを取得 |
| `trigonometric.py` | `trigonometric.cpp` | 行列を引数にした数学関数（`sin`） |
| （なし） | `augmented_matrix.cpp` | AugmentedMatrix の C++ 専用例 |

---

## 5.2 API 対応（抜粋）

| NumPy | PythonNumpy (C++) |
|---|---|
| `np.array(...)` | `make_DenseMatrix<M,N>(...)` |
| `np.diag([...])` | `make_DiagMatrix<M>(...)` |
| 手書き疎行列 | `SparseAvailable` + `make_SparseMatrix<...>(...)` |
| `A @ B` | `A * B` |
| `A.T` | `A.transpose()` |
| `A.T @ B` | `ATranspose_mul_B(A, B)` |
| `A @ B.T` | `A_mul_BTranspose(A, B)` |
| `np.concatenate([A,B], axis=0)` | `concatenate_vertically(A, B)` |
| `np.concatenate([A,B], axis=1)` | `concatenate_horizontally(A, B)` |
| `np.block([[A,B],[C,D]])` | `concatenate_block<2,2>(A, B, C, D)` |
| `np.tile(C, (2,3))` | `concatenate_tile<2,3>(C)` |
| `A.reshape(8,2,order='F')` | `reshape<8,2>(A)` |
| `A[1:4,1:4] = C` | `substitute_part_matrix<1,1>(A, C)` |
| `np.linalg.norm(C)` | `norm(C)` |
| `E = C * D`（要素積） | `element_wise_multiply(E, C, D)` |
| `np.sum(A * B)`（同じ形状の実数行列） | `inner_product(A, B)` |
| `np.dot(a, b)` | `dot(a, b)` |
| `np.sort(A)` / `A.sort()` | `sort(A)` / `A.sort()`（密行列を直接更新） |
| `np.argsort(A, kind="stable")` / `np.lexsort((x, y))` | `argsort(A)` / `lexsort(x, y)` |
| `np.sort_complex(A)` | `sort_complex(A)` |
| `np.partition(A, k)` / `np.argpartition(A, k)` | `partition(A, k)` / `argpartition(A, k)` |
| `np.searchsorted(a, v)` / `np.searchsorted(a, v, side="right")` | `searchsorted(a, v)` / `searchsorted_right(a, v)` |
| `np.where(condition, x, y)` | `where(condition, x, y)` |
| `np.nonzero(A)` | `nonzero(A)`（有効件数は戻り値の `count`） |
| `np.argwhere(A)` / `np.flatnonzero(A)` | `argwhere(A)` / `flatnonzero(A)` |
| `np.extract(condition, A)` | `extract(condition, A)` |
| `np.count_nonzero(A)` | `count_nonzero(A)` |
| `np.argmax(A)` / `np.argmin(A)` | `argmax(A)` / `argmin(A)` |
| `np.nanargmax(A)` / `np.nanargmin(A)` | `nanargmax(A)` / `nanargmin(A)` |
| `np.argmax(A, axis=0)` / `np.argmin(A, axis=0)` | `argmax_axis0(A)` / `argmin_axis0(A)`（行ベクトル） |
| `np.argmax(A, axis=1)` / `np.argmin(A, axis=1)` | `argmax_axis1(A)` / `argmin_axis1(A)`（列ベクトル） |
| `np.linalg.solve(A,C)` | `make_LinalgSolver<...>().solve(A,C)` |
| `np.linalg.inv(A)` | `make_LinalgSolverInv<...>().inv(A)` |
| `np.linalg.cholesky(A).T`（上三角因子） | `make_LinalgSolverCholesky<...>().solve(A)` |
| `np.linalg.qr(A)` | `make_LinalgSolverQR<...>()` + `solve/get_Q/get_R` |
| `scipy.linalg.lu(A)` | `make_LinalgSolverLU<decltype(A)>()` + `solve/get_P/get_L/get_U`。C++ の `P` は SciPy の `P` の転置 |
| `U, s, Vh = np.linalg.svd(A, full_matrices=False)` | `make_LinalgSolverSVD<decltype(A)>()` + `solve/get_U/get_singular_values/get_Vh`（`get_Vt` も同じ結果） |
| `s = np.linalg.svd(A, compute_uv=False)` | `make_LinalgSolverSVD<decltype(A), false>()` + `solve/get_singular_values`（サンプルでは `make_LinalgSolverSVD<decltype(A), SVDMode::Shared, false>()`） |
| `np.linalg.eig(A)` | `make_LinalgSolverEig*<...>()` + `solve_eigen_*/get_*` |
| `np.sin(2*np.pi*time)` | `sin(2.0 * PI * time)` |
| `np.isfinite(A)` / `np.isinf(A)` / `np.isnan(A)` | `isfinite(A)` / `isinf(A)` / `isnan(A)` |
| `np.any(A)` / `np.all(A)` | `any(A)` / `all(A)` |
| `np.any(A, axis=0, keepdims=True)` / `np.all(A, axis=0, keepdims=True)` | `any_axis0(A)` / `all_axis0(A)`（行ベクトル） |
| `np.any(A, axis=1, keepdims=True)` / `np.all(A, axis=1, keepdims=True)` | `any_axis1(A)` / `all_axis1(A)`（列ベクトル） |
| `np.clip(A, lo, hi)` | `clip(A, lo, hi)` |
| `np.diff(A)` / `np.diff(A, axis=0)` | `diff(A)` / `diff_axis0(A)` |
| `np.cumsum(A)` | `cumsum(A)` |
| `np.cumsum(A, axis=0)` / `np.cumsum(A, axis=1)` | `cumsum_axis0(A)` / `cumsum_axis1(A)` |
| `np.interp(x, xp, fp)` | `interp(x, xp, fp)` |
| `np.convolve(a, v, mode="full")` / `"same"` / `"valid"` | `convolve_full(a, v)` / `convolve_same(a, v)` / `convolve_valid(a, v)` |

> 補足: `python_numpy` の数学関数は、スカラーだけでなく行列も引数に取れます。
> そのため `sin`, `cos`, `tan`, `exp`, `sqrt`, `log`, `abs`, `pow` などを、NumPy と同じ感覚で行列へ適用できます。

---

## 5.3 `numpy_deploy.py` の使いどころ

`sample/arithmetic_operation.py` では `NumpyDeploy.generate_matrix_cpp_code(...)` を使って、NumPy 配列を C++ 行列定義コードへ変換できます。

- Dense / Diag / Sparse を自動判定
- 生成コードは `python_numpy.hpp` の API 形式（`DenseMatrix_Type` など）で出力
- Python 側で作った行列定義を C++ 側へ移す初期作業を減らせる
