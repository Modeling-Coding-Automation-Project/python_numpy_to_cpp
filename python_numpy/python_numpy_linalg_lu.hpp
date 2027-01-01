/**
 * @file python_numpy_linalg_lu.hpp
 * @brief LU Decomposition Solver for Python-like Numpy Linear Algebra in C++
 *
 * This file defines the `PythonNumpy` namespace, which provides a generic LU
 * decomposition solver for dense, diagonal, and sparse matrices, mimicking
 * Python's numpy.linalg functionality in C++. The main class, `LinalgSolverLU`,
 * is a template class designed to work with various matrix types, supporting
 * real and complex elements in single or double precision. The solver provides
 * methods for factorization, solving with iterative refinement, extracting
 * L and U matrices, and computing the determinant.
 *
 * @note
 * tparam M is the number of rows in the matrix.
 * tparam N is the number of columns in the matrix.
 * Somehow Programming custom is vice versa,
 * but in this project, we use the mathematical custom.
 */
#ifndef PYTHON_NUMPY_LINALG_LU_HPP_
#define PYTHON_NUMPY_LINALG_LU_HPP_

#include "base_matrix.hpp"
#include "python_numpy_base.hpp"
#include "python_numpy_templates.hpp"

#include <cstddef>
#include <type_traits>

namespace PythonNumpy {

const double DEFAULT_DIVISION_MIN_LINALG_LU = 1.0e-10;

/** @brief Compile-time traversal options for fixed CSR factorization. */
using SparseLUMode = Base::Matrix::SparseLUMode;

namespace LinalgLU_Operation {

/**
 * @brief Selects compact dense LU for dense and diagonal matrix types.
 *
 * @tparam A_Type Matrix type used to construct the solver.
 * @tparam Mode Dense and diagonal solvers accept only Automatic.
 * @tparam Sparse Whether the solver uses the input CSR pattern.
 */
template <typename A_Type, SparseLUMode Mode,
          bool Sparse = Is_Sparse_Matrix<A_Type>::value>
struct Factorization {
  static_assert(Mode == SparseLUMode::Automatic,
                "An explicit sparse LU mode requires a sparse matrix type.");
  using T = typename A_Type::Value_Complex_Type;
  static constexpr std::size_t M = A_Type::ROWS;
  using Type = Base::Matrix::LUDecomposition<T, M>;

  /** @brief Accepts a compatible sparse input on a dense or diagonal solver. */
  template <typename Input> static void solve_sparse(Type &lu, const Input &A) {
    lu.solve(Base::Matrix::output_dense_matrix(A));
  }

  /** @brief Copies the lower triangle directly into the returned matrix. */
  template <typename Output> static void lower(const Type &lu, Output &out) {
    Base::Matrix::set_values_LowerTriangularSparseMatrix<T, M, M>(out,
                                                                  lu.get_L());
  }

  /** @brief Copies the upper triangle directly into the returned matrix. */
  template <typename Output> static void upper(const Type &lu, Output &out) {
    Base::Matrix::set_values_UpperTriangularSparseMatrix<T, M, M>(out,
                                                                  lu.get_U());
  }
};

/**
 * @brief Factors a compiled sparse matrix directly in triangular CSR storage.
 *
 * The public getters return independent values. Only the decomposition owns
 * the persistent factors, so the wrapper needs no additional work matrices.
 *
 * @tparam A_Type Sparse matrix type whose CSR structure selects the solver.
 * @tparam Mode Traversal passed to the compiled sparse decomposition.
 */
template <typename A_Type, SparseLUMode Mode>
struct Factorization<A_Type, Mode, true> {
  using Input = decltype(A_Type::matrix);
  using Type = Base::Matrix::CompiledSparseLU<Input, false, Mode>;

  /** @brief Passes the sparse values and their compile-time pattern to LU. */
  static void solve_sparse(Type &lu, const Input &A) { lu.solve(A); }

  /** @brief Copies the stored lower factor into the returned matrix. */
  template <typename Output> static void lower(const Type &lu, Output &out) {
    out = lu.get_L();
  }

  /** @brief Copies the stored upper factor into the returned matrix. */
  template <typename Output> static void upper(const Type &lu, Output &out) {
    out = lu.get_U();
  }
};

} // namespace LinalgLU_Operation

/**
 * @brief Computes a partial-pivoted factorization P A = L U.
 *
 * A sparse A_Type selects CompiledSparseLU. Dense and diagonal A_Type use
 * LUDecomposition. The solver retains its storage type across calls to solve.
 *
 * @tparam A_Type The type of the matrix (dense, diagonal, or sparse).
 * @tparam Mode Sparse traversal override. Automatic preserves the configured
 * selection, available as Decomposition_Type::mode for sparse matrices.
 */
template <typename A_Type, SparseLUMode Mode = SparseLUMode::Automatic>
class LinalgSolverLU {
  using Factorization = LinalgLU_Operation::Factorization<A_Type, Mode>;

public:
  /* Type */
  using Value_Type = typename A_Type::Value_Type;
  using Value_Complex_Type = typename A_Type::Value_Complex_Type;
  static_assert(A_Type::ROWS == A_Type::COLS, "LU requires a square matrix.");
  static_assert(std::is_same<Value_Type, double>::value ||
                    std::is_same<Value_Type, float>::value,
                "LU requires float or double components.");

  using SparseAvailable_Type = typename A_Type::SparseAvailable_Type;
  using Decomposition_Type = typename Factorization::Type;

  using UpperTriangular_SparseAvailable_Type =
      Base::Matrix::UpperTriangularAvailable<A_Type::ROWS, A_Type::ROWS>;

  using LowerTriangular_SparseAvailable_Type =
      Base::Matrix::LowerTriangularAvailable<A_Type::ROWS, A_Type::ROWS>;

protected:
  /* Type */
  using T_ = Value_Complex_Type;
  using Vector_ = Base::Matrix::Vector<T_, A_Type::ROWS>;

  using Lower_Type_ = Matrix<DefSparse, T_, A_Type::ROWS, A_Type::ROWS,
                             LowerTriangular_SparseAvailable_Type>;
  using Upper_Type_ = Matrix<DefSparse, T_, A_Type::ROWS, A_Type::ROWS,
                             UpperTriangular_SparseAvailable_Type>;

public:
  /* Constructor */
  LinalgSolverLU() = default;

  /* Copy Constructor */
  LinalgSolverLU(const LinalgSolverLU &) = default;
  LinalgSolverLU &operator=(const LinalgSolverLU &) = default;

  /* Move Constructor */
  LinalgSolverLU(LinalgSolverLU &&) noexcept = default;
  LinalgSolverLU &operator=(LinalgSolverLU &&) noexcept = default;

public:
  /* Solve function */

  /**
   * @brief Factors a dense input using every entry, regardless of A_Type.
   * @param A The dense coefficient matrix, left unchanged.
   */
  inline void solve(const Matrix<DefDense, T_, A_Type::ROWS, A_Type::ROWS> &A) {
    this->LU_decomposer_.solve(A.matrix);
  }

  /**
   * @brief Initializes identity P and L and diagonal U at the default
   * threshold.
   * @param A The diagonal coefficient matrix, left unchanged.
   */
  inline void solve(const Matrix<DefDiag, T_, A_Type::ROWS> &A) {
    this->LU_decomposer_ = Decomposition_Type(A.matrix);
  }

  /**
   * @brief Factors the CSR input directly when A_Type is sparse.
   * @param A The sparse coefficient matrix, left unchanged.
   */
  inline void solve(const Matrix<DefSparse, T_, A_Type::ROWS, A_Type::ROWS,
                                 SparseAvailable_Type> &A) {

    Factorization::solve_sparse(this->LU_decomposer_, A.matrix);
  }

  /**
   * @brief Factors A once and refines each solution of A X = B.
   *
   * @tparam CORRECTIONS Number of correction passes per column, two by
   * default. Zero returns the initial triangular solve.
   * @tparam ResidualT Accumulator, or component precision for complex inputs.
   * @param coefficients Original coefficient matrix.
   * @param rhs Dense right-hand sides, one per column, or a base vector.
   * @return Solutions in the shape of B, or zeros on factorization failure.
   */
  template <std::size_t CORRECTIONS = 2, typename ResidualT = T_, class A,
            class B>
  B solve_refined(const A &coefficients, const B &rhs) {
    this->solve(coefficients);
    return this->_solve_refined<ResidualT>(
        coefficients.matrix, rhs,
        std::integral_constant<std::size_t, CORRECTIONS>{});
  }

  /** @brief Solves with a correction count supplied at runtime. */
  template <typename ResidualT = T_, class A, class B>
  B solve_refined(const A &coefficients, const B &rhs,
                  std::size_t corrections) {
    this->solve(coefficients);
    return this->_solve_refined<ResidualT>(coefficients.matrix, rhs,
                                           corrections);
  }

  /* Get */

  /**
   * @brief Returns the unit lower triangular factor of P A = L U.
   * @return L in sparse triangular storage for all input types.
   */
  inline Lower_Type_ get_L() const {
    Lower_Type_ result;
    Factorization::lower(this->LU_decomposer_, result.matrix);
    return result;
  }

  /**
   * @brief Returns the upper triangular factor of P A = L U.
   * @return U in sparse triangular storage for all input types.
   */
  inline Upper_Type_ get_U() const {
    Upper_Type_ result;
    Factorization::upper(this->LU_decomposer_, result.matrix);
    return result;
  }

  /**
   * @brief Computes the determinant including the sign of the row permutation.
   * @return The determinant of A, or zero if factorization failed.
   */
  inline T_ get_det() const { return this->LU_decomposer_.get_determinant(); }

  /** P satisfies P * A = L * U. */
  inline Matrix<DefDense, T_, A_Type::ROWS, A_Type::ROWS> get_P() const {
    return Matrix<DefDense, T_, A_Type::ROWS, A_Type::ROWS>(
        this->LU_decomposer_.get_P());
  }

  inline Base::Matrix::Vector<std::size_t, A_Type::ROWS>
  get_pivot_indices() const {
    return this->LU_decomposer_.get_pivot_indices();
  }

  inline bool is_valid() const { return this->LU_decomposer_.is_valid(); }
  inline bool is_singular() const { return this->LU_decomposer_.is_singular(); }
  inline bool threshold_was_adjusted() const {
    return this->LU_decomposer_.threshold_was_adjusted();
  }

  /* Set */

  /**
   * @brief Sets the absolute pivot threshold in the real component type.
   *
   * This function allows the user to specify a minimum value for division
   * during the LU decomposition process. It can help avoid numerical issues
   * when dealing with very small values.
   *
   * @param division_min The minimum value for division.
   */
  inline void set_division_min(const Value_Type &division_min) {
    this->LU_decomposer_.division_min = division_min;
  }

public:
  /* Constant */
  static constexpr std::size_t ROWS = A_Type::ROWS;
  static constexpr std::size_t COLS = A_Type::COLS;

  static constexpr bool IS_COMPLEX = Is_Complex_Type<T_>::value;

protected:
  /* Variable */
  Decomposition_Type LU_decomposer_;

private:
  /** @brief Reuses the same factors and original matrix for every column. */
  template <typename ResidualT, class Input, std::size_t K, class Count>
  Matrix<DefDense, T_, ROWS, K>
  _solve_refined(const Input &A, const Matrix<DefDense, T_, ROWS, K> &B,
                 Count corrections) const {
    Matrix<DefDense, T_, ROWS, K> result;
    Base::Matrix::IndexRange::apply<K>([&](std::size_t j) {
      const auto x =
          this->_solve_refined<ResidualT>(A, B.matrix.get_row(j), corrections);
      result.matrix.set_row(j, x);
    });
    return result;
  }

  /** @brief Computes one initial solution and corrects it in place. */
  template <typename ResidualT, class Input, class Count>
  Vector_ _solve_refined(const Input &A, const Vector_ &b,
                         Count corrections) const {
    auto x = this->LU_decomposer_.solve_rhs(b);
    Base::Matrix::LURefinement::apply<ResidualT>(this->LU_decomposer_, A, b, x,
                                                 corrections);
    return x;
  }
};

/* make LinalgSolverLU */

/**
 * @brief Creates a partial-pivoted LU solver with optional CSR traversal.
 *
 * @tparam A_Type The type of the matrix (dense, diagonal, or sparse).
 * @tparam Mode Selects the sparse LU algorithm for this solver at compile time.
 * @return A reusable solver for the requested matrix type and traversal.
 */
template <typename A_Type, SparseLUMode Mode = SparseLUMode::Automatic>
inline auto make_LinalgSolverLU(void) -> LinalgSolverLU<A_Type, Mode> {
  return {};
}

/** @brief Solver type corresponding to make_LinalgSolverLU<A_Type, Mode>(). */
template <typename A_Type, SparseLUMode Mode = SparseLUMode::Automatic>
using LinalgSolverLU_Type = LinalgSolverLU<A_Type, Mode>;

} // namespace PythonNumpy

#endif // PYTHON_NUMPY_LINALG_LU_HPP_
