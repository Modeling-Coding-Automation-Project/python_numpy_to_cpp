/**
 * @file compile_large_matrix.cpp
 * @brief Compile public matrix operations at realistic large extents.
 * External functions and explicit instantiations require code generation,
 * including in builds where no such matrix could fit on the target device.
 */
#include "python_numpy.hpp"

#include <array>
#include <type_traits>
#include <utility>

namespace LargeMatrixCompileTest {

using namespace PythonNumpy;
using FloatDense = DenseMatrix_Type<float, 500, 500>;
using FloatDiag = DiagMatrix_Type<float, 500>;
using Column = DenseMatrix_Type<float, 500, 1>;
using Sparse = SparseMatrix_Type<float, DiagAvailable<500>>;

// CI compiles each group separately to bound peak compiler memory.
#if !defined(LARGE_MATRIX_TEST_GROUP) || LARGE_MATRIX_TEST_GROUP == 1
using Dense = PythonNumpy::DenseMatrix_Type<double, 500, 500>;
using Diag = PythonNumpy::DiagMatrix_Type<double, 500>;

/**
 * @brief Instantiates a 500-by-500 draw through the public random generator.
 * @param generator Seeded engine whose state advances with each draw.
 * @return Dense matrix of single-precision uniforms in row-major draw order.
 */
FloatDense random_values(Random_Generator &generator) {
  return generator.random<500, 500, float>();
}

/**
 * @brief Checks the result types and code generation of large matrix operators.
 *
 * Explicit instantiation requires the compiler to build each operator for the
 * selected dense and diagonal operand types.
 *
 * @tparam Left Left operand type.
 * @tparam Right Right operand type.
 * @tparam Result Expected matrix type for the operation.
 */
template <typename Left, typename Right, typename Result> struct Operators {
  /**
   * @brief Instantiates addition and checks its public result type.
   *
   * @param a Left operand.
   * @param b Right operand.
   * @return Result of a + b.
   */
  static Result add(const Left &a, const Right &b) {
    static_assert(std::is_same<decltype(a + b), Result>::value,
                  "addition result");
    return a + b;
  }
  /**
   * @brief Instantiates subtraction and checks its public result type.
   *
   * @param a Left operand.
   * @param b Right operand.
   * @return Result of a - b.
   */
  static Result subtract(const Left &a, const Right &b) {
    static_assert(std::is_same<decltype(a - b), Result>::value,
                  "subtraction result");
    return a - b;
  }
  /**
   * @brief Instantiates matrix multiplication and checks its public result
   * type.
   *
   * @param a Left operand.
   * @param b Right operand.
   * @return Result of a * b.
   */
  static Result multiply(const Left &a, const Right &b) {
    static_assert(std::is_same<decltype(a * b), Result>::value,
                  "multiplication result");
    return a * b;
  }
};

template struct Operators<Dense, Dense, Dense>;
template struct Operators<Diag, Diag, Diag>;
template struct Operators<Diag, Dense, Dense>;
template struct Operators<Dense, Diag, Dense>;

template struct Operators<FloatDense, FloatDense, FloatDense>;
template struct Operators<FloatDiag, FloatDiag, FloatDiag>;
template struct Operators<FloatDiag, FloatDense, FloatDense>;
template struct Operators<FloatDense, FloatDiag, FloatDense>;

/**
 * @brief Exercises filling dense, diagonal and CSR storage at the same matrix
 * dimensions.
 *
 * @param a Dense matrix to fill.
 * @param d Diagonal matrix to fill.
 * @param s Sparse matrix to fill at its stored positions.
 * @param value Value written to each stored entry.
 */
void fill_storage(FloatDense &a, FloatDiag &d, Sparse &s, float value) {
  a.fill(value);
  d.fill(value);
  s.fill(value);
}

/**
 * @brief Instantiates the full-matrix factory for a 500-by-500 result.
 *
 * @param out Destination for the constructed matrix.
 * @param value Initial value of every element.
 */
void fill_factories(FloatDense &out, float value) {
  out = make_DenseMatrixFull<500, 500>(value);
}

/**
 * @brief Exercises finite-value classification across a large dense matrix.
 *
 * @param a Input dense matrix.
 * @return Boolean mask indicating which entries are finite.
 */
auto element_masks(const FloatDense &a) -> decltype(isfinite(a)) {
  return isfinite(a);
}

/**
 * @brief Instantiates flat and axis-wise logical reductions at large extents.
 *
 * @param a Dense matrix with 500 rows and columns.
 * @param d Diagonal input for a column-wise reduction.
 * @param s Sparse input for a row-wise reduction.
 * @param columns Column-wise results of any and all.
 * @param rows Row-wise results of any and all.
 * @return Whole-matrix results of any and all.
 */
std::pair<bool, bool> logical_reductions(
    const FloatDense &a, const FloatDiag &d, const Sparse &s,
    std::array<DenseMatrix_Type<bool, 1, 500>, 2> &columns,
    std::array<DenseMatrix_Type<bool, 500, 1>, 2> &rows) {
  columns[0] = any_axis0(d);
  columns[1] = all_axis0(a);
  rows[0] = any_axis1(a);
  rows[1] = all_axis1(s);
  return std::make_pair(any(a), all(a));
}

/**
 * @brief Exercises element selection with a computed NaN mask.
 *
 * @param a Input dense matrix.
 * @return Copy of the input with NaN entries replaced by zero.
 */
auto selection(const FloatDense &a) -> decltype(where(isnan(a), 0.f, a)) {
  return where(isnan(a), 0.f, a);
}

/**
 * @brief Instantiates adjacent differences along the last axis.
 *
 * @param a Input dense matrix.
 * @return Differences between successive columns of each input row.
 */
auto differences(const FloatDense &a) -> decltype(diff(a)) { return diff(a); }
/**
 * @brief Instantiates a cumulative sum over the flattened matrix.
 *
 * @param a Input dense matrix.
 * @return Column vector of partial sums in row-major order.
 */
auto sums(const FloatDense &a) -> decltype(cumsum(a)) { return cumsum(a); }
/**
 * @brief Instantiates coordinate extraction for a large dense matrix.
 *
 * @param a Input dense matrix.
 * @return Row indices, column indices and count of nonzero entries.
 */
auto coordinates(const FloatDense &a) -> decltype(nonzero(a)) {
  return nonzero(a);
}

/**
 * @brief Instantiates sorting along the contiguous and strided axes.
 * @param a Matrix whose rows are sorted in place.
 * @return Column-wise ordering of the sorted matrix.
 */
auto sorted_columns(FloatDense &a) -> decltype(argsort_axis0(a)) {
  a.sort();
  return argsort_axis0(a);
}

/**
 * @brief Checks fixed-size partitioning and stable sorting across two keys.
 * @param a Matrix supplying the primary key.
 * @param b Matrix supplying partitioned secondary keys.
 * @return A dense index matrix with one permutation per row.
 */
auto ordered_indices(const FloatDense &a, const FloatDense &b)
    -> decltype(lexsort(b, a)) {
  return lexsort(partition(b, 250), a);
}

/**
 * @brief Instantiates counting, extraction and NaN-aware reductions at scale.
 * @param a Matrix to scan in logical row-major order.
 * @param mask Fixed sparse selection pattern.
 * @return Nonzero and selected counts plus the first maximum's flat index.
 */
std::size_t masked_count(const FloatDense &a, const Sparse &mask) {
  return count_nonzero(a) + extract(mask, a).count + nanargmax(a);
}

/**
 * @brief Instantiates both flat extremum-index reductions on a dense matrix.
 *
 * @param a Input dense matrix.
 * @return First row-major indices of the maximum and minimum.
 */
std::pair<std::size_t, std::size_t> dense_extrema(const FloatDense &a) {
  return std::make_pair(argmax(a), argmin(a));
}

/**
 * @brief Instantiates extremum-index reductions on large structured matrices.
 *
 * @param d Diagonal matrix with implicit off-diagonal zeros.
 * @param s Sparse matrix with the same logical shape.
 * @param columns Row indices of column maxima in d.
 * @param rows Column indices of row minima in s.
 */
void axis_extrema(const FloatDiag &d, const Sparse &s,
                  DenseMatrix_Type<std::size_t, 1, 500> &columns,
                  DenseMatrix_Type<std::size_t, 500, 1> &rows) {
  columns = argmax_axis0(d);
  rows = argmin_axis1(s);
}

/**
 * @brief Instantiates the inner product and matrix norm in a scalar expression.
 *
 * @param a Left operand.
 * @param b Right operand.
 * @return Sum of inner_product(a, b) and norm(a).
 */
float reduction(const FloatDense &a, const FloatDense &b) {
  return inner_product(a, b) + norm(a);
}

/**
 * @brief Exercises writing a large element-wise product into an existing
 * matrix.
 *
 * @param out Destination for the element-wise products.
 * @param a Left operand.
 * @param b Right operand.
 */
void entry_product(FloatDense &out, const FloatDense &a, const FloatDense &b) {
  element_wise_multiply(out, a, b);
}

/**
 * @brief Instantiates full convolution of two 500-element vectors.
 *
 * @param a First input column vector.
 * @param b Second input column vector.
 * @return Column vector containing all 999 convolution samples.
 */
auto convolution(const Column &a, const Column &b)
    -> decltype(convolve_full(a, b)) {
  return convolve_full(a, b);
}

/**
 * @brief Exercises binary searches for a matrix of query values.
 *
 * @param sorted Column vector of sorted keys.
 * @param queries Matrix of values whose insertion positions are required.
 * @return Left insertion indices with the shape of queries.
 */
auto search(const Column &sorted, const FloatDense &queries)
    -> decltype(searchsorted(sorted, queries)) {
  return searchsorted(sorted, queries);
}

/**
 * @brief Instantiates piecewise-linear interpolation for a matrix of queries.
 *
 * @param x Increasing sample coordinates.
 * @param y Sample values at those coordinates.
 * @param queries Coordinates at which to evaluate the interpolant.
 * @return Interpolated values with the shape of queries.
 */
auto interpolate(const Column &x, const Column &y, const FloatDense &queries)
    -> decltype(interp(queries, x, y)) {
  return interp(queries, x, y);
}

/**
 * @brief Exercises reshaping all 250,000 elements of a dense matrix.
 *
 * @param a Input dense matrix.
 * @return Reshaped 250-by-1000 dense matrix.
 */
auto reshape_large(const FloatDense &a) -> decltype(reshape<250, 1000>(a)) {
  return reshape<250, 1000>(a);
}

/**
 * @brief Instantiates nested element-wise absolute value and arctangent
 * operations.
 *
 * @param a Matrix supplying the magnitudes for the first atan2 argument.
 * @param b Matrix supplying the second atan2 argument.
 * @return Element-wise atan2(abs(a), b).
 */
auto math(const FloatDense &a, const FloatDense &b) -> decltype(atan2(a, b)) {
  return atan2(abs(a), b);
}

/**
 * @brief Exercises element-wise clipping with scalar bounds.
 *
 * @param a Input dense matrix.
 * @return Input values clipped to the interval [-1, 1].
 */
auto bounds(const FloatDense &a) -> decltype(clip(a, -1.f, 1.f)) {
  return clip(a, -1.f, 1.f);
}

/**
 * @brief Instantiates the scalar dot product of two column vectors.
 *
 * @param a First input column vector.
 * @param b Second input column vector.
 * @return Dot product of a and b.
 */
float vector_dot(const Column &a, const Column &b) { return dot(a, b); }
#endif

#if !defined(LARGE_MATRIX_TEST_GROUP) || LARGE_MATRIX_TEST_GROUP == 2
using Half = DenseMatrix_Type<float, 250, 500>;
/**
 * @brief Exercises vertical concatenation of two 250-row matrices.
 *
 * @param a Upper block.
 * @param b Lower block.
 * @return Stacked 500-by-500 dense matrix.
 */
FloatDense vertical(const Half &a, const Half &b) {
  return concatenate_vertically(a, b);
}

/**
 * @brief Instantiates tiling a single entry across a full matrix.
 *
 * @param a One-by-one source matrix.
 * @return 500-by-500 dense matrix filled with the source entry.
 */
FloatDense tiled(const DenseMatrix_Type<float, 1, 1> &a) {
  return concatenate_tile<500, 500>(a);
}

using Blocks = AugmentedMatrix<std::tuple<Half, Half>, 2, 1>;
/**
 * @brief Instantiates arithmetic between a block matrix and its dense
 * representation.
 *
 * @param a Matrix assembled from two vertical blocks.
 * @param b Dense right operand for the product.
 * @return Dense result of the negation, product, subtraction and addition
 * expression.
 */
FloatDense block_arithmetic(const Blocks &a, const FloatDense &b) {
  return -a + (a * b - a.template to_matrix<FloatDense>());
}

/**
 * @brief Exercises copying a block into the lower half of a dense matrix.
 *
 * @param out 500-row destination matrix.
 * @param a 250-row source block.
 */
void insert(FloatDense &out, const Half &a) {
  substitute_part_matrix<250, 0>(out, a);
}

/**
 * @brief Instantiates multiplication of two sparse diagonal patterns.
 *
 * @param a Left CSR matrix.
 * @param b Right CSR matrix.
 * @return Sparse product a * b.
 */
auto multiply_stored(const Sparse &a, const Sparse &b) -> decltype(a * b) {
  return a * b;
}
/**
 * @brief Instantiates sparse multiplication with a transposed right operand.
 *
 * @param a Left CSR matrix.
 * @param b Right CSR matrix.
 * @return Sparse product of a and the transpose of b.
 */
auto transpose_product(const Sparse &a, const Sparse &b)
    -> decltype(A_mul_BTranspose(a, b)) {
  return A_mul_BTranspose(a, b);
}

/**
 * @brief Exercises multiplication with sparse and dense operands.
 *
 * @param a Sparse left operand.
 * @param b Dense right operand.
 * @return Dense matrix product.
 */
FloatDense sparse_times_dense(const Sparse &a, const FloatDense &b) {
  return a * b;
}

using FullSparse = SparseMatrix_Type<float, DenseAvailable<500, 500>>;
/**
 * @brief Exercises filling a CSR matrix that stores all 250,000 coordinates.
 *
 * @param a Sparse matrix with a full sparsity pattern.
 * @param value Value to write to each stored entry.
 */
void fill_full_csr(FullSparse &a, float value) { a.fill(value); }

// A rectangular pattern covers empty output rows and non-diagonal products.
using IrregularMask = Base::Matrix::CreateSparseAvailableFromIndicesAndPointers<
    500, Base::Matrix::CSRIndices<0, 17, 499, 17, 255>,
    Base::Matrix::CSRPointers<0, 3, 5>>;
using Irregular = SparseMatrix_Type<float, IrregularMask>;
/**
 * @brief Exercises a transposed product with an irregular two-row CSR input.
 *
 * @param a Rectangular matrix with a fixed, non-diagonal sparsity pattern.
 * @return Sparse Gram matrix formed as transpose(a) * a.
 */
auto sparse_gram(const Irregular &a) -> decltype(ATranspose_mul_B(a, a)) {
  return ATranspose_mul_B(a, a);
}
#endif

#if !defined(LARGE_MATRIX_TEST_GROUP) || LARGE_MATRIX_TEST_GROUP == 3
using Tall = DenseMatrix_Type<float, 501, 500>;
using Right = DenseMatrix_Type<float, 501, 1>;
/**
 * @brief Instantiates least-squares solution of a 501-by-500 system.
 *
 * @param a Coefficient matrix.
 * @param b Right-hand side with 501 entries.
 * @return Column vector containing the 500 solution entries.
 */
Column least_squares(const Tall &a, const Right &b) {
  auto solver = make_LinalgLstsqSolver<Tall, Right>();
  return solver.solve(a, b);
}
/**
 * @brief Instantiates inversion of a large square matrix.
 *
 * @param a Input dense matrix.
 * @return Inverse matrix computed by the solver.
 */
FloatDense inverse(const FloatDense &a) {
  auto solver = make_LinalgSolver<FloatDense, FloatDense>();
  return solver.inv(a);
}

/**
 * @brief Instantiates the real eigensolver and accesses both outputs.
 *
 * @param a Input dense matrix.
 * @return Sum of the first eigenvalue and the (0, 0) eigenvector entry.
 */
float eigen(const FloatDense &a) {
  auto solver = make_LinalgSolverEigReal<FloatDense>();
  solver.solve_eigen_values(a);
  solver.solve_eigen_vectors(a);
  return solver.get_eigen_values()(0, 0) + solver.get_eigen_vectors()(0, 0);
}
#endif

#if !defined(LARGE_MATRIX_TEST_GROUP) || LARGE_MATRIX_TEST_GROUP == 4
using UpperPattern = Base::Matrix::UpperTriangularAvailable<500, 500>;
using UpperIndices = Base::Matrix::CSRIndicesFromSparseAvailable<UpperPattern>;
using UpperPointers =
    Base::Matrix::CSRPointersFromSparseAvailable<UpperPattern>;
static_assert(UpperPointers::list[1] == 500 &&
                  UpperPointers::list[500] == 125250,
              "Upper triangular row offsets");
static_assert(UpperIndices::list[499] == 499 && UpperIndices::list[500] == 1 &&
                  UpperIndices::list[125249] == 499,
              "Upper triangular columns at row boundaries");
static_assert(UpperPattern::lists[499][499] && !UpperPattern::lists[499][498],
              "The final upper triangular row stores only its diagonal");

/**
 * @brief Instantiates LU factorization and all dense factor extractions.
 *
 * @param a Input dense matrix.
 * @return Sum of selected entries of L, U and P and the determinant.
 */
float triangular_factors(const FloatDense &a) {
  auto solver = make_LinalgSolverLU<FloatDense>();
  solver.solve(a);
  return solver.get_L().template get<499, 0>() +
         solver.get_U().template get<0, 499>() +
         solver.get_P().template get<499, 499>() + solver.get_det();
}

/**
 * @brief Instantiates the sparse LU solver and its public triangular factors.
 *
 * @param a Square CSR input with a 500-element diagonal pattern.
 * @return Selected entries of the factors and the signed determinant.
 */
float sparse_triangular_factors(const Sparse &a) {
  auto solver = make_LinalgSolverLU<Sparse>();
  solver.solve(a);
  return solver.get_L().template get<499, 0>() +
         solver.get_U().template get<0, 499>() + solver.get_det();
}

/**
 * @brief Exercises QR factorization, access to R and back substitution.
 *
 * @param a Square matrix to factor.
 * @param b Right-hand side for back substitution.
 * @return Sum of the upper-right entry of R and the first solution entry.
 */
float qr(const FloatDense &a, const Column &b) {
  auto solver = make_LinalgSolverQR<FloatDense>();
  solver.solve(a);
  return solver.get_R().template get<0, 499>() +
         solver.backward_substitution(b)(0, 0);
}

/**
 * @brief Instantiates Cholesky factorization and accesses its final diagonal
 * entry.
 *
 * @param a Symmetric positive-definite input matrix.
 * @return Last diagonal entry of the computed factor.
 */
float cholesky(const FloatDense &a) {
  auto solver = make_LinalgSolverCholesky<FloatDense>();
  return solver.solve(a).template get<499, 499>();
}
#endif

#if !defined(LARGE_MATRIX_TEST_GROUP) || LARGE_MATRIX_TEST_GROUP == 5
/**
 * @brief Instantiates the shared dense sweep and the diagonal SVD shortcut.
 *
 * @tparam MatrixType Fixed 500-by-500 input matrix.
 * @param solver Caller-owned workspace for the decomposition.
 * @param a Matrix to factor.
 * @param u Output buffer for left singular vectors.
 * @param s Output buffer for the singular values.
 * @param vt Output buffer for transposed right singular vectors.
 */
template <class MatrixType>
void svd(LinalgSolverSVD<MatrixType> &solver, const MatrixType &a,
         FloatDense &u, FloatDiag &s, FloatDense &vt) {
  solver.solve(a);
  solver.get_U(u);
  solver.get_S(s);
  solver.get_Vt(vt);
}

template void svd(LinalgSolverSVD<FloatDense> &, const FloatDense &,
                  FloatDense &, FloatDiag &, FloatDense &);
template void svd(LinalgSolverSVD<FloatDiag> &, const FloatDiag &,
                  FloatDense &, FloatDiag &, FloatDense &);

/**
 * @brief Instantiates the large CSR path without singular vector storage.
 *
 * @param solver Workspace for the 500 independent sparse columns.
 * @param a Matrix with a compile-time diagonal sparsity pattern.
 * @return Smallest singular value.
 */
float sparse_singular_values(LinalgSolverSVD<Sparse, false> &solver,
                             const Sparse &a) {
  solver.solve(a);
  return solver.get_singular_values()(499, 0);
}
#endif

} // namespace LargeMatrixCompileTest
