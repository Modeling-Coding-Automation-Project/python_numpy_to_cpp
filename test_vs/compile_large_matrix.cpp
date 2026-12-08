/**
 * @file compile_large_matrix.cpp
 * @brief Compile public matrix operations at realistic large extents.
 * External functions and explicit instantiations require code generation,
 * including in builds where no such matrix could fit on the target device.
 */
#include "python_numpy.hpp"

#include <type_traits>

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

/** @brief Check the public return types and emit each operator into the object.
 */
template <typename Left, typename Right, typename Result> struct Operators {
  static Result add(const Left &a, const Right &b) {
    static_assert(std::is_same<decltype(a + b), Result>::value,
                  "addition result");
    return a + b;
  }
  static Result subtract(const Left &a, const Right &b) {
    static_assert(std::is_same<decltype(a - b), Result>::value,
                  "subtraction result");
    return a - b;
  }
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

void fill_storage(FloatDense &a, FloatDiag &d, Sparse &s, float value) {
  a.fill(value);
  d.fill(value);
  s.fill(value);
}

void fill_factories(FloatDense &out, float value) {
  out = make_DenseMatrixFull<500, 500>(value);
}

auto element_masks(const FloatDense &a) -> decltype(isfinite(a)) {
  return isfinite(a);
}

auto selection(const FloatDense &a) -> decltype(where(isnan(a), 0.f, a)) {
  return where(isnan(a), 0.f, a);
}

auto differences(const FloatDense &a) -> decltype(diff(a)) { return diff(a); }
auto sums(const FloatDense &a) -> decltype(cumsum(a)) { return cumsum(a); }
auto coordinates(const FloatDense &a) -> decltype(nonzero(a)) {
  return nonzero(a);
}

float reduction(const FloatDense &a, const FloatDense &b) {
  return inner_product(a, b) + norm(a);
}

void entry_product(FloatDense &out, const FloatDense &a, const FloatDense &b) {
  element_wise_multiply(out, a, b);
}

auto convolution(const Column &a, const Column &b)
    -> decltype(convolve_full(a, b)) {
  return convolve_full(a, b);
}

auto search(const Column &sorted, const FloatDense &queries)
    -> decltype(searchsorted(sorted, queries)) {
  return searchsorted(sorted, queries);
}

auto interpolate(const Column &x, const Column &y, const FloatDense &queries)
    -> decltype(interp(queries, x, y)) {
  return interp(queries, x, y);
}

auto reshape_large(const FloatDense &a) -> decltype(reshape<250, 1000>(a)) {
  return reshape<250, 1000>(a);
}

auto math(const FloatDense &a, const FloatDense &b) -> decltype(atan2(a, b)) {
  return atan2(abs(a), b);
}

auto bounds(const FloatDense &a) -> decltype(clip(a, -1.f, 1.f)) {
  return clip(a, -1.f, 1.f);
}

float vector_dot(const Column &a, const Column &b) { return dot(a, b); }
#endif

#if !defined(LARGE_MATRIX_TEST_GROUP) || LARGE_MATRIX_TEST_GROUP == 2
using Half = DenseMatrix_Type<float, 250, 500>;
FloatDense vertical(const Half &a, const Half &b) {
  return concatenate_vertically(a, b);
}

FloatDense tiled(const DenseMatrix_Type<float, 1, 1> &a) {
  return concatenate_tile<500, 500>(a);
}

using Blocks = AugmentedMatrix<std::tuple<Half, Half>, 2, 1>;
FloatDense block_arithmetic(const Blocks &a, const FloatDense &b) {
  return -a + (a * b - a.template to_matrix<FloatDense>());
}

void insert(FloatDense &out, const Half &a) {
  substitute_part_matrix<250, 0>(out, a);
}

// These calls require the public sparsity pattern and numeric kernels.
auto multiply_stored(const Sparse &a, const Sparse &b) -> decltype(a * b) {
  return a * b;
}
auto transpose_product(const Sparse &a, const Sparse &b)
    -> decltype(A_mul_BTranspose(a, b)) {
  return A_mul_BTranspose(a, b);
}

FloatDense sparse_times_dense(const Sparse &a, const FloatDense &b) {
  return a * b;
}

using FullSparse = SparseMatrix_Type<float, DenseAvailable<500, 500>>;
void fill_full_csr(FullSparse &a, float value) { a.fill(value); }

// A rectangular pattern covers empty output rows and non-diagonal products.
using IrregularMask = Base::Matrix::CreateSparseAvailableFromIndicesAndPointers<
    500, Base::Matrix::CSRIndices<0, 17, 499, 17, 255>,
    Base::Matrix::CSRPointers<0, 3, 5>>;
using Irregular = SparseMatrix_Type<float, IrregularMask>;
auto sparse_gram(const Irregular &a) -> decltype(ATranspose_mul_B(a, a)) {
  return ATranspose_mul_B(a, a);
}
#endif

#if !defined(LARGE_MATRIX_TEST_GROUP) || LARGE_MATRIX_TEST_GROUP == 3
using Tall = DenseMatrix_Type<float, 501, 500>;
using Right = DenseMatrix_Type<float, 501, 1>;
Column least_squares(const Tall &a, const Right &b) {
  auto solver = make_LinalgLstsqSolver<Tall, Right>();
  return solver.solve(a, b);
}
FloatDense inverse(const FloatDense &a) {
  auto solver = make_LinalgSolver<FloatDense, FloatDense>();
  return solver.inv(a);
}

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

float triangular_factors(const FloatDense &a) {
  auto solver = make_LinalgSolverLU<FloatDense>();
  solver.solve(a);
  return solver.get_L().template get<499, 0>() +
         solver.get_U().template get<0, 499>();
}

float qr(const FloatDense &a, const Column &b) {
  auto solver = make_LinalgSolverQR<FloatDense>();
  solver.solve(a);
  return solver.get_R().template get<0, 499>() +
         solver.backward_substitution(b)(0, 0);
}

float cholesky(const FloatDense &a) {
  auto solver = make_LinalgSolverCholesky<FloatDense>();
  return solver.solve(a).template get<499, 499>();
}
#endif

} // namespace LargeMatrixCompileTest
