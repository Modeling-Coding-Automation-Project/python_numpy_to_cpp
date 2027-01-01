/**
 * @file python_numpy_base.hpp
 * @brief Core matrix class templates and operations for PythonNumpy C++
 * library.
 *
 * This file defines the main matrix class templates and arithmetic operations
 * for the PythonNumpy namespace, providing dense, diagonal, and sparse matrix
 * types with static shape and type information. The classes are designed to
 * mimic the behavior and flexibility of NumPy matrices in C++, supporting a
 * wide range of matrix operations (addition, subtraction, multiplication,
 * transpose, etc.) and conversions between matrix types.
 *
 * @note
 * tparam M is the number of rows in the matrix.
 * tparam N is the number of columns in the matrix.
 * Somehow Programming custom is vice versa,
 * but in this project, we use the mathematical custom.
 */
#ifndef PYTHON_NUMPY_BASE_HPP_
#define PYTHON_NUMPY_BASE_HPP_

#include "base_matrix.hpp"
#include "python_numpy_base_substitution.hpp"
#include "python_numpy_complex.hpp"
#include "python_numpy_templates.hpp"

#include <cstddef>
#include <initializer_list>
#include <thread>
#include <tuple>
#include <utility>

namespace PythonNumpy {

/* Matrix class definition */
class DefDense {};

class DefDiag {};

class DefSparse {};

/* Matrix Type Checker */
template <typename MatrixInput>
using Is_Dense_Matrix =
    std::is_same<typename MatrixInput::Matrix_Type, DefDense>;

template <typename MatrixInput>
using Is_Diag_Matrix = std::is_same<typename MatrixInput::Matrix_Type, DefDiag>;

template <typename MatrixInput>
using Is_Sparse_Matrix =
    std::is_same<typename MatrixInput::Matrix_Type, DefSparse>;

template <typename C, typename T, std::size_t M, std::size_t N = 1,
          typename SparseAvailable = void>
class Matrix;

namespace SparseResultOperation {

constexpr std::size_t MIN_DIRECT_SPARSE_RESULT_EXTENT = 256;

/**
 * @brief Selects direct writes into the result storage for large matrix
 * operations.
 *
 * An extent of at least MIN_DIRECT_SPARSE_RESULT_EXTENT selects this path for
 * pack-enabled scalars. The explicit-loop and conventional template
 * configurations use the base matrix operators.
 *
 * @tparam T Element type used to select the arithmetic implementation.
 * @tparam M First dimension of the operation.
 * @tparam N Second dimension of the operation.
 * @tparam K Optional third dimension of a matrix product.
 */
template <typename T, std::size_t M, std::size_t N, std::size_t K = 1>
#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_
using Share = std::false_type;
#else
using Share =
    std::integral_constant<bool, Base::Matrix::IndexRange::UsePack<T>::value &&
                                     (M >= MIN_DIRECT_SPARSE_RESULT_EXTENT ||
                                      N >= MIN_DIRECT_SPARSE_RESULT_EXTENT ||
                                      K >= MIN_DIRECT_SPARSE_RESULT_EXTENT)>;
#endif

/**
 * @brief Multiplies two sparse matrices into the prescribed output pattern.
 *
 * The numeric kernel writes directly into the CSR storage owned by the result.
 *
 * @tparam Result Python sparse matrix wrapper with the output shape and
 * sparsity pattern.
 * @tparam A Type of the left operand.
 * @tparam B Type of the right operand.
 * @param a Left operand.
 * @param b Right operand.
 * @return Matrix product a * b.
 */
template <typename Result, typename A, typename B>
inline Result multiply(const A &a, const B &b, std::true_type) {
  Result out;
  Base::Matrix::SparseMatrixMultiplySparse::compute(a, b, out.matrix);
  return out;
}
/**
 * @brief Wraps the product returned by the base sparse matrix operator.
 *
 * @tparam Result Python sparse matrix wrapper with the output shape and
 * sparsity pattern.
 * @tparam A Type of the left operand.
 * @tparam B Type of the right operand.
 * @param a Left operand.
 * @param b Right operand.
 * @return Matrix product a * b.
 */
template <typename Result, typename A, typename B>
inline Result multiply(const A &a, const B &b, std::false_type) {
  return Result(std::move(a * b));
}
/**
 * @brief Adds two sparse matrices into their combined sparsity pattern.
 *
 * Each operand is accumulated into the initially zero result.
 *
 * @tparam Result Python sparse matrix wrapper with the output shape and
 * sparsity pattern.
 * @tparam A Type of the left operand.
 * @tparam B Type of the right operand.
 * @param a Left operand.
 * @param b Right operand.
 * @return Element-wise sum of a and b.
 */
template <typename Result, typename A, typename B>
inline Result add(const A &a, const B &b, std::true_type) {
  Result out;
  Base::Matrix::SparseMatrixAddSparseMatrix::compute(a, out.matrix);
  Base::Matrix::SparseMatrixAddSparseMatrix::compute(b, out.matrix);
  return out;
}
/**
 * @brief Wraps the sum returned by the base sparse matrix operator.
 *
 * @tparam Result Python sparse matrix wrapper with the output shape and
 * sparsity pattern.
 * @tparam A Type of the left operand.
 * @tparam B Type of the right operand.
 * @param a Left operand.
 * @param b Right operand.
 * @return Element-wise sum of a and b.
 */
template <typename Result, typename A, typename B>
inline Result add(const A &a, const B &b, std::false_type) {
  return Result(a + b);
}
/**
 * @brief Subtracts two sparse matrices into their combined sparsity pattern.
 *
 * The kernel adds the left operand to the initially zero result, then subtracts
 * the right operand.
 *
 * @tparam Result Python sparse matrix wrapper with the output shape and
 * sparsity pattern.
 * @tparam A Type of the left operand.
 * @tparam B Type of the right operand.
 * @param a Left operand.
 * @param b Right operand.
 * @return Element-wise difference a - b.
 */
template <typename Result, typename A, typename B>
inline Result subtract(const A &a, const B &b, std::true_type) {
  Result out;
  Base::Matrix::SparseMatrixAddSparseMatrix::compute(a, out.matrix);
  Base::Matrix::SparseMatrixSubSparseMatrix::compute(b, out.matrix);
  return out;
}
/**
 * @brief Wraps the difference returned by the base sparse matrix operator.
 *
 * @tparam Result Python sparse matrix wrapper with the output shape and
 * sparsity pattern.
 * @tparam A Type of the left operand.
 * @tparam B Type of the right operand.
 * @param a Left operand.
 * @param b Right operand.
 * @return Element-wise difference a - b.
 */
template <typename Result, typename A, typename B>
inline Result subtract(const A &a, const B &b, std::false_type) {
  return Result(a - b);
}
/**
 * @brief Transposes stored CSR entries into a result with a known sparsity
 * pattern.
 *
 * Each stored entry at (row, column) is written to (column, row). The source
 * rows are visited in descending order.
 *
 * @tparam Result Python matrix wrapper with the transposed pattern.
 * @tparam T Matrix element type.
 * @tparam M Number of matrix rows.
 * @tparam N Number of matrix columns.
 * @tparam I Type containing the CSR column indices.
 * @tparam P Type containing the CSR row offsets.
 * @param a Sparse source matrix.
 * @return Transpose of a.
 */
template <typename Result, typename T, std::size_t M, std::size_t N, typename I,
          typename P>
inline Result
transpose(const Base::Matrix::CompiledSparseMatrix<T, M, N, I, P> &a,
          std::true_type) {
  Result out;
  Base::Matrix::IndexRange::apply<M>([&](std::size_t i) {
    const auto row = M - 1 - i;
    Base::Matrix::IndexRange::apply_span<P::list[M]>(
        P::list[row], P::list[row + 1] - P::list[row], [&](std::size_t k) {
          MatrixTraversal::write(out, I::list[k], row, a.values[k]);
        });
  });
  return out;
}
/**
 * @brief Wraps the transpose returned by the base sparse matrix operation.
 *
 * @tparam Result Python matrix wrapper for the transposed result.
 * @tparam A Type of the base sparse matrix.
 * @param a Sparse source matrix.
 * @return Transpose of a.
 */
template <typename Result, typename A>
inline Result transpose(const A &a, std::false_type) {
  return Result(Base::Matrix::output_matrix_transpose(a));
}
} // namespace SparseResultOperation

/**
 * @brief Dense matrix class template specialization for DefDense storage.
 *
 * This class represents a fixed-size dense matrix with elements of type T,
 * with dimensions M (rows) x N (cols). It provides constructors for various
 * initialization methods, copy/move semantics, element access, and common
 * matrix operations such as transpose and conversion to complex types.
 *
 * @tparam T   Element type of the matrix (e.g., float, double, std::complex).
 * @tparam M   Number of rows in the matrix.
 * @tparam N   Number of columns in the matrix.
 *
 * @note
 * - The underlying storage is provided by Base::Matrix::Matrix<T, M, N>.
 * - Provides compile-time dimension checks for element access.
 * - Supports creation of zero, one, and full-valued matrices.
 * - Supports conversion to complex, and extraction of real/imaginary parts.
 */
template <typename T, std::size_t M, std::size_t N>
class Matrix<DefDense, T, M, N> {
  // Preserve packed-bit proxy references when vector storage is selected.
  using Storage = Base::Matrix::Matrix<T, M, N>;
  using Reference = decltype(std::declval<Storage &>()(0, 0));
  using ConstReference = decltype(std::declval<const Storage &>()(0, 0));

public:
  /* Type */
  using Value_Type = typename UnderlyingType<T>::Type;
  using Value_Complex_Type = T;
  using Matrix_Type = DefDense;
  using SparseAvailable_Type = DenseAvailable<M, N>;

public:
  /* Constant */
  static constexpr std::size_t COLS = N;
  static constexpr std::size_t ROWS = M;

  static constexpr bool IS_COMPLEX = Is_Complex_Type<T>::value;

public:
  /* Constructor */
  Matrix() {}

  Matrix(const std::initializer_list<std::initializer_list<T>> &input)
      : matrix(input) {}

  // A pointer to a zero-width C array is ill-formed even for an empty matrix.
  Matrix(T input[][N == 0 ? 1 : N]) : matrix(input) {}

  Matrix(Base::Matrix::Matrix<T, M, N> &input) : matrix(input) {}

  Matrix(Base::Matrix::Matrix<T, M, N> &&input) noexcept
      : matrix(std::move(input)) {}

  // initialize with diagonal matrix
  template <typename DiagMatrix_In,
            typename std::enable_if<Is_Diag_Matrix<DiagMatrix_In>::value,
                                    int>::type = 0>
  Matrix(DiagMatrix_In &input) : matrix() {
    static_assert(DiagMatrix_In::COLS == M && DiagMatrix_In::ROWS == N,
                  "Diagonal matrix dimensions must match the dense matrix.");
    static_assert(M == N, "Diagonal matrix must be square.");

    substitute_matrix(*this, input);
  }

  template <typename DiagMatrix_In,
            typename std::enable_if<Is_Diag_Matrix<DiagMatrix_In>::value,
                                    int>::type = 0>
  Matrix(DiagMatrix_In &&input) : matrix() {
    static_assert(DiagMatrix_In::COLS == M && DiagMatrix_In::ROWS == N,
                  "Diagonal matrix dimensions must match the dense matrix.");
    static_assert(M == N, "Diagonal matrix must be square.");

    substitute_matrix(*this, input);
  }

  // initialize with sparse matrix
  template <typename SparseMatrix,
            typename std::enable_if<Is_Sparse_Matrix<SparseMatrix>::value,
                                    int>::type = 0>
  Matrix(SparseMatrix &input) : matrix() {
    static_assert(SparseMatrix::COLS == M && SparseMatrix::ROWS == N,
                  "Sparse matrix dimensions must match the dense matrix.");

    substitute_matrix(*this, input);
  }

  template <typename SparseMatrix,
            typename std::enable_if<Is_Sparse_Matrix<SparseMatrix>::value,
                                    int>::type = 0>
  Matrix(SparseMatrix &&input) : matrix() {
    static_assert(SparseMatrix::COLS == M && SparseMatrix::ROWS == N,
                  "Sparse matrix dimensions must match the dense matrix.");

    substitute_matrix(*this, input);
  }

  /* Copy Constructor */
  Matrix(const Matrix<DefDense, T, M, N> &input) : matrix(input.matrix) {}

  Matrix<DefDense, T, M, N> &operator=(const Matrix<DefDense, T, M, N> &input) {
    if (this != &input) {
      this->matrix = input.matrix;
    }
    return *this;
  }

  /* Move Constructor */
  Matrix(Matrix<DefDense, T, M, N> &&input) noexcept
      : matrix(std::move(input.matrix)) {}

  Matrix<DefDense, T, M, N> &
  operator=(Matrix<DefDense, T, M, N> &&input) noexcept {
    if (this != &input) {
      this->matrix = std::move(input.matrix);
    }
    return *this;
  }

public:
  /* Function */

  /**
   * @brief Retrieves the element at the specified column and row indices from
   * the matrix.
   *
   * @tparam ROW The zero-based column index (must be less than M).
   * @tparam COL The zero-based row index (must be less than N).
   * @return T The value at the specified column and row.
   *
   * @note Compile-time assertions ensure that the provided indices are within
   * valid bounds.
   */
  template <std::size_t ROW, std::size_t COL> inline T get() const {
    static_assert(ROW < M, "Row Index is out of range.");
    static_assert(COL < N, "Column Index is out of range.");

    return matrix.template get<ROW, COL>();
  }

  /**
   * @brief Sets the element at the specified column and row indices to the
   * provided value.
   *
   * @tparam ROW The zero-based column index (must be less than M).
   * @tparam COL The zero-based row index (must be less than N).
   * @param value The value to set at the specified column and row.
   *
   * @note Compile-time assertions ensure that the provided indices are within
   * valid bounds.
   */
  template <std::size_t ROW, std::size_t COL> inline void set(const T &value) {
    static_assert(ROW < M, "Row Index is out of range.");
    static_assert(COL < N, "Column Index is out of range.");

    matrix.template set<ROW, COL>(value);
  }

  /**
   * @brief Retrieves the underlying matrix data.
   *
   * @return Base::Matrix::Matrix<T, M, N> The underlying matrix data.
   */
  constexpr std::size_t cols() const { return COLS; }

  /**
   * @brief Retrieves the number of rows in the matrix.
   *
   * @return std::size_t The number of rows in the matrix.
   */
  constexpr std::size_t rows() const { return ROWS; }

  /**
   * @brief Retrieves the number of elements in the matrix.
   *
   * @return std::size_t The total number of elements in the matrix (ROWS *
   * COLS).
   */
  constexpr std::size_t size() const { return ROWS * COLS; }

  /**
   * @brief Retrieves the shape of the matrix as a tuple of (ROWS, COLS).
   *
   * @return std::tuple<std::size_t, std::size_t> A tuple containing the number
   * of rows and columns in the matrix.
   */
  std::tuple<std::size_t, std::size_t> shape() const {
    return std::make_tuple(static_cast<std::size_t>(ROWS),
                           static_cast<std::size_t>(COLS));
  }

  /**
   * @brief Retrieves the number of dimensions of the matrix.
   *
   * @return std::size_t The number of dimensions (always 2 for a matrix).
   */
  std::size_t ndim() const { return 2; }

  /**
   * @brief Retrieves the element at the specified index in the matrix.
   *
   * @param index The zero-based index (must be less than ROWS * COLS).
   * @return T The value at the specified index.
   *
   * @note If the index is out of bounds, it is clamped to the maximum valid
   * index (ROWS * COLS - 1).
   */
  Reference operator()(std::size_t index) {
    if (index >= ROWS * COLS) {
      index = ROWS * COLS - 1;
    }

    std::size_t row = index / COLS;
    std::size_t col = index % COLS;

    return this->matrix(row, col);
  }

  /**
   * @brief Retrieves the element at the specified index in the matrix.
   *
   * @param index The zero-based index (must be less than ROWS * COLS).
   * @return The stored reference, or a value for packed boolean storage.
   *
   * @note If the index is out of bounds, it is clamped to the maximum valid
   * index (ROWS * COLS - 1).
   */
  ConstReference operator()(std::size_t index) const {
    if (index >= ROWS * COLS) {
      index = ROWS * COLS - 1;
    }

    std::size_t row = index / COLS;
    std::size_t col = index % COLS;

    return this->matrix(row, col);
  }

  /**
   * @brief Accesses a writable dense entry by row and column.
   * @return A reference or a packed-bit proxy for boolean vector storage.
   */
  Reference operator()(std::size_t row, std::size_t col) {
    if (row >= ROWS) {
      row = ROWS - 1;
    }
    if (col >= COLS) {
      col = COLS - 1;
    }
    return this->matrix(row, col);
  }

  /**
   * @brief Retrieves the element at the specified column and row indices.
   *
   * @param col The zero-based column index (must be less than COLS).
   * @param row The zero-based row index (must be less than ROWS).
   * @return The stored reference, or a value for packed boolean storage.
   *
   * @note If the indices are out of bounds, they are clamped to the maximum
   * valid index.
   */
  ConstReference operator()(std::size_t row, std::size_t col) const {
    if (row >= ROWS) {
      row = ROWS - 1;
    }
    if (col >= COLS) {
      col = COLS - 1;
    }
    return this->matrix(row, col);
  }

  /**
   * @brief Accesses the element at the specified column and row indices.
   *
   * @param col The zero-based column index (must be less than COLS).
   * @param row The zero-based row index (must be less than ROWS).
   * @return A reference or a packed-bit proxy for boolean vector storage.
   *
   * @note This method is fast but may cause segmentation faults if indices are
   * out of bounds.
   */
  inline Reference unsafe_access(const std::size_t &row,
                                 const std::size_t &col) {

    return this->matrix(col)[row];
  }

  /**
   * @brief Accesses the element at the specified column and row indices.
   *
   * @param col The zero-based column index (must be less than COLS).
   * @param row The zero-based row index (must be less than ROWS).
   * @return The stored reference, or a value for packed boolean storage.
   *
   * @note This method is fast but may cause segmentation faults if indices are
   * out of bounds.
   */
  inline ConstReference unsafe_access(const std::size_t &row,
                                      const std::size_t &col) const {
    return this->matrix(col)[row];
  }

  /**
   * @brief Accesses the element at the specified column and row indices.
   *
   * @param col The zero-based column index (must be less than M).
   * @param row The zero-based row index (must be less than N).
   * @return const T& A constant reference to the value at the specified column
   * and row.
   *
   * @note This method is fast but may cause segmentation faults if indices are
   * out of bounds.
   */
  static inline auto zeros(void) -> Matrix<DefDense, T, M, N> {
    return Matrix<DefDense, T, M, N>();
  }

  /**
   * @brief Creates and returns a dense matrix of ones.
   *
   * This static method constructs a dense matrix of size M x N,
   * where all elements are set to 1 (of type T).
   *
   * @return Matrix<DefDense, T, M, N> A dense matrix of ones with dimensions M
   * x N.
   */
  static inline auto ones(void) -> Matrix<DefDense, T, M, N> {
    return Matrix<DefDense, T, M, N>(Base::Matrix::Matrix<T, M, N>::ones());
  }

  /**
   * @brief Creates and returns a dense matrix filled with a specified value.
   *
   * This static method constructs a dense matrix of size M x N,
   * where all elements are set to the specified value.
   *
   * @param value The value to fill the matrix with.
   * @return Matrix<DefDense, T, M, N> A dense matrix filled with the specified
   * value, with dimensions M x N.
   */
  static inline auto full(const T &value) -> Matrix<DefDense, T, M, N> {
    return Matrix<DefDense, T, M, N>(
        Base::Matrix::Matrix<T, M, N>::full(value));
  }

  /**
   * @brief Transposes the matrix.
   *
   * This method returns a new matrix that is the transpose of the current
   * matrix, swapping cols and rows.
   *
   * @return Matrix<DefDense, T, N, M> A new matrix that is the transpose of the
   * current matrix.
   */
  inline auto transpose(void) const -> Matrix<DefDense, T, N, M> {
    return Matrix<DefDense, T, N, M>(
        Base::Matrix::output_matrix_transpose(this->matrix));
  }

  /**
   * @brief Creates a complex matrix from the current matrix.
   *
   * This method converts the current real matrix into a complex matrix,
   * where the real part is the current matrix and the imaginary part is zero.
   *
   * @return Matrix<DefDense, Complex<T>, M, N> A new complex matrix with the
   * same dimensions as the current matrix.
   */
  inline auto create_complex(void) const -> Matrix<DefDense, Complex<T>, M, N> {

    return Matrix<DefDense, Complex<T>, M, N>(
        Base::Matrix::convert_matrix_real_to_complex(this->matrix));
  }

  /**
   * @brief Extracts the real part of a complex matrix.
   *
   * This method returns a new matrix containing only the real part of the
   * current complex matrix.
   *
   * @return Matrix<DefDense, Value_Type, M, N> A new matrix containing the real
   * part of the current complex matrix.
   */
  inline auto real(void) const -> Matrix<DefDense, Value_Type, M, N> {
    return Matrix<DefDense, Value_Type, M, N>(
        ComplexOperation::GetRealFromComplexDenseMatrix<
            Value_Type, T, M, N, IS_COMPLEX>::get(this->matrix));
  }

  /**
   * @brief Extracts the imaginary part of a complex matrix.
   *
   * This method returns a new matrix containing only the imaginary part of the
   * current complex matrix.
   *
   * @return Matrix<DefDense, Value_Type, M, N> A new matrix containing the
   * imaginary part of the current complex matrix.
   */
  inline auto imag(void) const -> Matrix<DefDense, Value_Type, M, N> {
    return Matrix<DefDense, Value_Type, M, N>(
        ComplexOperation::GetImagFromComplexDenseMatrix<
            Value_Type, T, M, N, IS_COMPLEX>::get(this->matrix));
  }

  /**
   * @brief Fills all elements of the dense matrix with the specified value.
   *
   * This method overwrites every element in the dense matrix with the given
   * scalar value.
   *
   * @param value The value to fill all elements with.
   */
  inline void fill(const T &value) { this->matrix.fill(value); }

  /** @brief Sorts a vector or each matrix row in ascending order in place. */
  void sort();

public:
  /* Variable */
  Base::Matrix::Matrix<T, M, N> matrix;
};

/**
 * @brief Diagonal matrix class template specialization for DefDiag storage.
 *
 * This class represents a fixed-size diagonal matrix with elements of type T,
 * with dimensions M x M. It provides constructors for various initialization
 * methods, copy/move semantics, element access, and common matrix operations
 * such as transpose and conversion to complex types.
 *
 * @tparam T   Element type of the matrix (e.g., float, double, std::complex).
 * @tparam M   Number of rows/cols in the square matrix.
 *
 * @note
 * - The underlying storage is provided by Base::Matrix::DiagMatrix<T, M>.
 * - Provides compile-time dimension checks for element access.
 * - Supports creation of identity, full-valued matrices.
 * - Supports conversion to complex, and extraction of real/imaginary parts.
 */
template <typename T, std::size_t M> class Matrix<DefDiag, T, M> {
public:
  /* Type */
  using Value_Type = typename UnderlyingType<T>::Type;
  using Value_Complex_Type = T;
  using Matrix_Type = DefDiag;
  using SparseAvailable_Type = DiagAvailable<M>;

public:
  /* Constant */
  static constexpr std::size_t COLS = M;
  static constexpr std::size_t ROWS = M;

  static constexpr bool IS_COMPLEX = Is_Complex_Type<T>::value;

public:
  /* Constructor */
  Matrix() {}

  Matrix(const std::initializer_list<T> &input) : matrix(input) {}

  Matrix(T input[M]) : matrix(input) {}

  Matrix(const Base::Matrix::Matrix<T, M, 1> &input) : matrix(input.data[0]) {}

  Matrix(Base::Matrix::Matrix<T, M, 1> &input) : matrix(input.data[0]) {}

  Matrix(const Matrix<DefDense, T, M, 1> &input)
      : matrix(input.matrix.data[0]) {}

  Matrix(Matrix<DefDense, T, M, 1> &input) : matrix(input.matrix.data[0]) {}

  Matrix(Base::Matrix::DiagMatrix<T, M> &input) : matrix(input) {}

  Matrix(Base::Matrix::DiagMatrix<T, M> &&input) noexcept
      : matrix(std::move(input)) {}

  // initialize with dense matrix
  template <typename DenseMatrix_In,
            typename std::enable_if<Is_Dense_Matrix<DenseMatrix_In>::value,
                                    int>::type = 0>
  Matrix(DenseMatrix_In &input) : matrix() {
    static_assert(DenseMatrix_In::COLS == M && DenseMatrix_In::ROWS == M,
                  "Dense matrix dimensions must match the diagonal matrix.");

    substitute_matrix(*this, input);
  }

  template <typename DenseMatrix_In,
            typename std::enable_if<Is_Dense_Matrix<DenseMatrix_In>::value,
                                    int>::type = 0>
  Matrix(DenseMatrix_In &&input) : matrix() {
    static_assert(DenseMatrix_In::COLS == M && DenseMatrix_In::ROWS == M,
                  "Dense matrix dimensions must match the diagonal matrix.");

    substitute_matrix(*this, input);
  }

  // initialize with sparse matrix
  template <typename SparseMatrix,
            typename std::enable_if<Is_Sparse_Matrix<SparseMatrix>::value,
                                    int>::type = 0>
  Matrix(SparseMatrix &input) : matrix() {
    static_assert(SparseMatrix::COLS == M && SparseMatrix::ROWS == M,
                  "Sparse matrix dimensions must match the diagonal matrix.");

    substitute_matrix(*this, input);
  }

  template <typename SparseMatrix,
            typename std::enable_if<Is_Sparse_Matrix<SparseMatrix>::value,
                                    int>::type = 0>
  Matrix(SparseMatrix &&input) : matrix() {
    static_assert(SparseMatrix::COLS == M && SparseMatrix::ROWS == M,
                  "Sparse matrix dimensions must match the diagonal matrix.");

    substitute_matrix(*this, input);
  }

  /* Copy Constructor */
  Matrix(const Matrix<DefDiag, T, M> &input) : matrix(input.matrix) {}

  Matrix<DefDiag, T, M> &operator=(const Matrix<DefDiag, T, M> &input) {
    if (this != &input) {
      this->matrix = input.matrix;
    }
    return *this;
  }

  /* Move Constructor */
  Matrix(Matrix<DefDiag, T, M> &&input) noexcept
      : matrix(std::move(input.matrix)) {}

  Matrix<DefDiag, T, M> &operator=(Matrix<DefDiag, T, M> &&input) noexcept {
    if (this != &input) {
      this->matrix = std::move(input.matrix);
    }
    return *this;
  }

public:
  /* Function */

  template <typename U, std::size_t P, std::size_t I_Row, std::size_t I_Row_Col>
  struct GetSetDiagMatrix {
    /** @brief Gets the value at the specified column and row indices from the
     * diagonal matrix.
     *
     * @param matrix The diagonal matrix to get the value from.
     * @return U The value at the specified column and row.
     *
     * @note This function returns zero for non-diagonal elements.
     */
    static U get_value(const Base::Matrix::DiagMatrix<U, P> &matrix) {
      static_cast<void>(matrix);
      return static_cast<U>(0);
    }

    /** @brief Sets the element at the specified column and row indices to the
     * provided value.
     *
     * @param matrix The diagonal matrix to set the value in.
     * @param value The value to set at the specified column and row.
     *
     * @note This function does nothing for non-diagonal elements.
     */
    static void set_value(Base::Matrix::DiagMatrix<U, P> &matrix, T value) {
      static_cast<void>(matrix);
      static_cast<void>(value);
    }
  };

  template <typename U, std::size_t P, std::size_t I_Row>
  struct GetSetDiagMatrix<U, P, I_Row, 0> {
    /**
     * @brief Gets the value at the specified column index from the diagonal
     * matrix.
     *
     * @param matrix The diagonal matrix to get the value from.
     * @return U The value at the specified column index.
     *
     * @note This function returns the diagonal element for the specified column
     * index.
     */
    static T get_value(const Base::Matrix::DiagMatrix<U, P> &matrix) {

      return matrix.data[I_Row];
    }

    /**
     * @brief Sets the element at the specified column index to the provided
     * value.
     *
     * @param matrix The diagonal matrix to set the value in.
     * @param value The value to set at the specified column index.
     *
     * @note This function sets the diagonal element for the specified column
     * index.
     */
    static void set_value(Base::Matrix::DiagMatrix<U, P> &matrix, T value) {

      matrix.data[I_Row] = value;
    }
  };

  /**
   * @brief Gets the value at the specified column and row indices from the
   * diagonal matrix.
   *
   * @tparam ROW The zero-based column index (must be less than M).
   * @tparam COL The zero-based row index (must be less than M).
   * @return T The value at the specified column and row.
   *
   * @note Compile-time assertions ensure that the provided indices are within
   * valid bounds.
   */
  template <std::size_t ROW, std::size_t COL> inline T get() const {
    static_assert(ROW < M, "Row Index is out of range.");
    static_assert(COL < M, "Column Index is out of range.");

    return GetSetDiagMatrix<T, M, ROW, (ROW - COL)>::get_value(this->matrix);
  }

  /**
   * @brief Sets the element at the specified column and row indices to the
   * provided value.
   *
   * @tparam ROW The zero-based column index (must be less than M).
   * @tparam COL The zero-based row index (must be less than M).
   * @param value The value to set at the specified column and row.
   *
   * @note Compile-time assertions ensure that the provided indices are within
   * valid bounds.
   */
  template <std::size_t ROW, std::size_t COL> inline void set(const T &value) {
    static_assert(ROW < M, "Row Index is out of range.");
    static_assert(COL < M, "Column Index is out of range.");

    GetSetDiagMatrix<T, M, ROW, (ROW - COL)>::set_value(this->matrix, value);
  }

  /**
   * @brief Retrieves the underlying diagonal matrix data.
   *
   * @return Base::Matrix::DiagMatrix<T, M> The underlying diagonal matrix data.
   */
  constexpr std::size_t cols() const { return COLS; }

  /**
   * @brief Retrieves the number of rows in the diagonal matrix.
   *
   * @return std::size_t The number of rows in the diagonal matrix (equal to
   * M).
   */
  constexpr std::size_t rows() const { return ROWS; }

  /**
   * @brief Retrieves the number of elements in the diagonal matrix.
   *
   * @return std::size_t The total number of elements in the diagonal matrix
   * (ROWS * COLS).
   */
  constexpr std::size_t size() const { return ROWS * COLS; }

  /**
   * @brief Retrieves the shape of the diagonal matrix as a tuple of (ROWS,
   * COLS).
   *
   * @return std::tuple<std::size_t, std::size_t> A tuple containing the number
   * of rows and columns in the diagonal matrix.
   */
  std::tuple<std::size_t, std::size_t> shape() const {
    return std::make_tuple(static_cast<std::size_t>(ROWS),
                           static_cast<std::size_t>(COLS));
  }

  /**
   * @brief Retrieves the number of dimensions of the diagonal matrix.
   *
   * @return std::size_t The number of dimensions (always 2 for a matrix).
   */
  std::size_t ndim() const { return 2; }

  /**
   * @brief Retrieves the number of elements in the diagonal matrix.
   *
   * @return std::size_t The total number of elements in the diagonal matrix
   * (M).
   */
  T &operator()(std::size_t index) {
    if (index >= ROWS) {
      index = ROWS - 1;
    }

    return this->matrix[index];
  }

  /**
   * @brief Retrieves the element at the specified index in the diagonal matrix.
   *
   * @param index The zero-based index (must be less than M).
   * @return const T& The value at the specified index.
   *
   * @note If the index is out of bounds, it is clamped to the maximum valid
   * index (M - 1).
   */
  const T &operator()(std::size_t index) const {
    if (index >= ROWS) {
      index = ROWS - 1;
    }

    return this->matrix[index];
  }

  /**
   * @brief Accesses the element at the specified row and column in the diagonal
   * matrix.
   *
   * @param col The zero-based column index (must be less than COLS).
   * @param row The zero-based row index (must be less than ROWS).
   * @return T& A reference to the value at the specified row and column.
   *
   * @note If the row or column index is out of bounds, it is clamped to the
   * maximum valid index (ROWS - 1).
   */
  T &operator()(std::size_t row, std::size_t col) {
    if (row >= ROWS) {
      row = ROWS - 1;
    }
    if (col >= COLS) {
      col = COLS - 1;
    }

    if (row != col) {
      static thread_local T dummy{};
      dummy = static_cast<T>(0);
      return dummy;

    } else {
      return this->matrix[row];
    }
  }

  /**
   * @brief Accesses the element at the specified row and column in the diagonal
   * matrix.
   *
   * @param col The zero-based column index (must be less than COLS).
   * @param row The zero-based row index (must be less than ROWS).
   * @return const T& A constant reference to the value at the specified row and
   * column.
   *
   * @note If the row or column index is out of bounds, it is clamped to the
   * maximum valid index (ROWS - 1).
   */
  const T &operator()(std::size_t row, std::size_t col) const {
    if (row >= ROWS) {
      row = ROWS - 1;
    }
    if (col >= COLS) {
      col = COLS - 1;
    }

    if (row != col) {
      static thread_local T dummy{};
      dummy = static_cast<T>(0);
      return dummy;

    } else {
      return this->matrix[row];
    }
  }

  /**
   * @brief Accesses the element at the specified index in the diagonal matrix.
   *
   * @param index The zero-based index (must be less than M).
   * @return T& A reference to the value at the specified index.
   *
   * @note This method is fast but may cause segmentation faults if the index is
   * out of bounds.
   */
  inline T &unsafe_access(const std::size_t &index) {
    // This is fast but may cause segmentation fault.

    return this->matrix[index];
  }

  inline const T &unsafe_access(const std::size_t &index) const {
    // This is fast but may cause segmentation fault.

    return this->matrix[index];
  }

  /**
   * @brief Accesses the element at the specified index in the diagonal matrix.
   *
   * @param index The zero-based index (must be less than M).
   * @return const T& A constant reference to the value at the specified index.
   *
   * @note This method is fast but may cause segmentation faults if the index is
   * out of bounds.
   */
  static inline auto identity(void) -> Matrix<DefDiag, T, M> {
    return Matrix<DefDiag, T, M>(Base::Matrix::DiagMatrix<T, M>::identity());
  }

  /**
   * @brief Creates and returns a diagonal matrix filled with zeros.
   *
   * This static method constructs a diagonal matrix of size M x M,
   * where all diagonal elements are set to zero, and all off-diagonal
   * elements are also zero.
   *
   * @return Matrix<DefDiag, T, M> A diagonal matrix of zeros with dimensions M
   * x M.
   */
  static inline auto full(const T &value) -> Matrix<DefDiag, T, M> {
    return Matrix<DefDiag, T, M>(Base::Matrix::DiagMatrix<T, M>::full(value));
  }

  /**
   * @brief Creates a diagonal matrix filled with zeros.
   *
   * This static method constructs a diagonal matrix of size M x M,
   * where all diagonal elements are set to zero, and all off-diagonal
   * elements are also zero.
   *
   * @return Matrix<DefDiag, T, M> A diagonal matrix of zeros with dimensions M
   * x M.
   */
  inline auto create_dense(void) const -> Matrix<DefDense, T, M, M> {
    return Matrix<DefDense, T, M, M>(
        Base::Matrix::output_dense_matrix(this->matrix));
  }

  /**
   * @brief Transposes the diagonal matrix.
   *
   * This method returns a new diagonal matrix that is the transpose of the
   * current matrix. For diagonal matrices, the transpose is the same as the
   * original matrix.
   *
   * @return Matrix<DefDiag, T, M> A new diagonal matrix that is the transpose
   * of the current matrix.
   */
  inline auto transpose(void) const -> Matrix<DefDiag, T, M> { return *this; }

  inline auto diagonal_vector(void) const -> Matrix<DefDense, T, M, 1> {
    return Matrix<DefDense, T, M, 1>(
        Base::Matrix::output_diagonal_vector(this->matrix));
  }

  /**
   * @brief Creates a complex diagonal matrix from the current diagonal matrix.
   *
   * This method converts the current real diagonal matrix into a complex
   * diagonal matrix, where the real part is the current matrix and the
   * imaginary part is zero.
   *
   * @return Matrix<DefDiag, Complex<T>, M> A new complex diagonal matrix with
   * the same dimensions as the current matrix.
   */
  inline auto create_complex(void) const -> Matrix<DefDiag, Complex<T>, M> {

    return Matrix<DefDiag, Complex<T>, M>(
        Base::Matrix::convert_matrix_real_to_complex(this->matrix));
  }

  /**
   * @brief Extracts the real part of a complex diagonal matrix.
   *
   * This method returns a new diagonal matrix containing only the real part of
   * the current complex diagonal matrix.
   *
   * @return Matrix<DefDiag, Value_Type, M> A new diagonal matrix containing the
   * real part of the current complex diagonal matrix.
   */
  inline auto real(void) const -> Matrix<DefDiag, Value_Type, M> {
    return Matrix<DefDiag, Value_Type, M>(
        ComplexOperation::GetRealFromComplexDiagMatrix<
            Value_Type, T, M, IS_COMPLEX>::get(this->matrix));
  }

  /**
   * @brief Extracts the imaginary part of a complex diagonal matrix.
   *
   * This method returns a new diagonal matrix containing only the imaginary
   * part of the current complex diagonal matrix.
   *
   * @return Matrix<DefDiag, Value_Type, M> A new diagonal matrix containing the
   * imaginary part of the current complex diagonal matrix.
   */
  inline auto imag(void) const -> Matrix<DefDiag, Value_Type, M> {
    return Matrix<DefDiag, Value_Type, M>(
        ComplexOperation::GetImagFromComplexDiagMatrix<
            Value_Type, T, M, IS_COMPLEX>::get(this->matrix));
  }

  /**
   * @brief Fills all diagonal elements of the diagonal matrix with the
   * specified value.
   *
   * This method overwrites every diagonal element in the diagonal matrix with
   * the given scalar value.
   *
   * @param value The value to fill all diagonal elements with.
   */
  inline void fill(const T &value) { this->matrix.fill(value); }

public:
  /* Variable */
  Base::Matrix::DiagMatrix<T, M> matrix;
};

/**
 * @brief Sparse matrix class template specialization for DefSparse storage.
 *
 * This class represents a fixed-size sparse matrix with elements of type T,
 * with dimensions M x N. It provides constructors for various initialization
 * methods, copy/move semantics, element access, and common matrix operations
 * such as transpose and conversion to complex types.
 *
 * @tparam T   Element type of the matrix (e.g., float, double, std::complex).
 * @tparam M   Number of rows in the matrix.
 * @tparam N   Number of columns in the matrix.
 * @tparam SparseAvailable Type indicating the availability of sparse features.
 *
 * @note
 * - The underlying storage is provided by Base::Matrix::CompiledSparseMatrix<T,
 * M, N, CSRIndices_Type, CSRPointers_Type>.
 * - Provides compile-time dimension checks for element access.
 * - Supports creation of full-valued matrices.
 * - Supports conversion to complex, and extraction of real/imaginary parts.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
class Matrix<DefSparse, T, M, N, SparseAvailable> {
public:
  /* Type */
  using Value_Type = typename UnderlyingType<T>::Type;
  using Value_Complex_Type = T;
  using Matrix_Type = DefSparse;
  using SparseAvailable_Type = SparseAvailable;

protected:
  /* Type */
  using ValidateSparseAvailable_ = ValidateSparseAvailable<SparseAvailable>;
  using CSRIndices_Type_ = CSRIndicesFromSparseAvailable<SparseAvailable>;
  using CSRPointers_Type_ = CSRPointersFromSparseAvailable<SparseAvailable>;

  using BaseMatrix_Type_ =
      Base::Matrix::CompiledSparseMatrix<T, M, N, CSRIndices_Type_,
                                         CSRPointers_Type_>;

public:
  /* Constant */
  static constexpr std::size_t COLS = N;
  static constexpr std::size_t ROWS = M;

  static constexpr std::size_t NumberOfValues = CSRPointers_Type_::list[M];

  static constexpr bool IS_COMPLEX = Is_Complex_Type<T>::value;

public:
  /* Constructor */
  Matrix() {}

  Matrix(const std::initializer_list<T> &values) : matrix(values) {}

  Matrix(BaseMatrix_Type_ &input) : matrix(input) {}

  Matrix(BaseMatrix_Type_ &&input) noexcept : matrix(std::move(input)) {}

  // initialize with dense matrix
  template <typename DenseMatrix_In,
            typename std::enable_if<Is_Dense_Matrix<DenseMatrix_In>::value,
                                    int>::type = 0>
  Matrix(DenseMatrix_In &input) : matrix() {
    static_assert(DenseMatrix_In::COLS == N && DenseMatrix_In::ROWS == M,
                  "Dense matrix dimensions must match the sparse matrix.");

    substitute_matrix(*this, input);
  }

  template <typename DenseMatrix_In,
            typename std::enable_if<Is_Dense_Matrix<DenseMatrix_In>::value,
                                    int>::type = 0>
  Matrix(DenseMatrix_In &&input) : matrix() {
    static_assert(DenseMatrix_In::COLS == N && DenseMatrix_In::ROWS == M,
                  "Dense matrix dimensions must match the sparse matrix.");

    substitute_matrix(*this, input);
  }

  // initialize with diag matrix
  template <typename DiagMatrix_In,
            typename std::enable_if<Is_Diag_Matrix<DiagMatrix_In>::value,
                                    int>::type = 0>
  Matrix(DiagMatrix_In &input) : matrix() {
    static_assert(DiagMatrix_In::COLS == M && DiagMatrix_In::ROWS == N,
                  "Diagonal matrix dimensions must match the sparse matrix.");

    substitute_matrix(*this, input);
  }

  template <typename DiagMatrix_In,
            typename std::enable_if<Is_Diag_Matrix<DiagMatrix_In>::value,
                                    int>::type = 0>
  Matrix(DiagMatrix_In &&input) : matrix() {
    static_assert(DiagMatrix_In::COLS == M && DiagMatrix_In::ROWS == N,
                  "Diagonal matrix dimensions must match the sparse matrix.");

    substitute_matrix(*this, input);
  }

  /* Copy Constructor */
  Matrix(const Matrix<DefSparse, T, M, N, SparseAvailable> &input)
      : matrix(input.matrix) {}

  Matrix<DefSparse, T, M, N, SparseAvailable> &
  operator=(const Matrix<DefSparse, T, M, N, SparseAvailable> &input) {
    if (this != &input) {
      this->matrix = input.matrix;
    }
    return *this;
  }

  /* Move Constructor */
  Matrix(Matrix<DefSparse, T, M, N, SparseAvailable> &&input) noexcept
      : matrix(std::move(input.matrix)) {}

  Matrix<DefSparse, T, M, N, SparseAvailable> &
  operator=(Matrix<DefSparse, T, M, N, SparseAvailable> &&input) noexcept {
    if (this != &input) {
      this->matrix = std::move(input.matrix);
    }
    return *this;
  }

public:
  /* Function */

  /**
   * @brief Creates a dense matrix from the sparse matrix.
   *
   * This method converts the current sparse matrix into a dense matrix,
   * where all elements are represented explicitly.
   *
   * @return Matrix<DefDense, T, M, N> A new dense matrix with the same
   * dimensions as the current sparse matrix.
   */
  inline auto create_dense(void) const -> Matrix<DefDense, T, M, N> {
    return Matrix<DefDense, T, M, N>(
        Base::Matrix::output_dense_matrix(this->matrix));
  }

  /**
   * @brief Retrieves the element at the specified column and row indices from
   * the sparse matrix.
   *
   * @tparam ROW The zero-based column index (must be less than M).
   * @tparam COL The zero-based row index (must be less than N).
   * @return T The value at the specified column and row.
   *
   * @note Compile-time assertions ensure that the provided indices are within
   * valid bounds.
   */
  template <std::size_t ROW, std::size_t COL> inline T get() const {
    static_assert(ROW < M, "Row Index is out of range.");
    static_assert(COL < N, "Column Index is out of range.");

    return Base::Matrix::get_sparse_matrix_value<ROW, COL>(this->matrix);
  }

  /**
   * @brief Retrieves the value of a specific element in the sparse matrix.
   *
   * @tparam ELEMENT The zero-based index of the element (must be less than
   * NumberOfValues).
   * @return T The value of the specified element.
   *
   * @note Compile-time assertions ensure that the provided index is within
   * valid bounds.
   */
  template <std::size_t ELEMENT> inline T get() const {
    static_assert(ELEMENT < NumberOfValues,
                  "ELEMENT must be the same or less than the number "
                  "of elements of Sparse Matrix.");

    return Base::Matrix::get_sparse_matrix_element_value<ELEMENT>(this->matrix);
  }

  /**
   * @brief Sets the element at the specified column and row indices to the
   * provided value.
   *
   * @tparam ROW The zero-based column index (must be less than M).
   * @tparam COL The zero-based row index (must be less than N).
   * @param value The value to set at the specified column and row.
   *
   * @note Compile-time assertions ensure that the provided indices are within
   * valid bounds.
   */
  template <std::size_t ROW, std::size_t COL> inline void set(const T &value) {
    static_assert(ROW < M, "Row Index is out of range.");
    static_assert(COL < N, "Column Index is out of range.");

    Base::Matrix::set_sparse_matrix_value<ROW, COL>(this->matrix, value);
  }

  /**
   * @brief Sets the value of a specific element in the sparse matrix.
   *
   * @tparam ELEMENT The zero-based index of the element (must be less than
   * NumberOfValues).
   * @param value The value to set for the specified element.
   *
   * @note Compile-time assertions ensure that the provided index is within
   * valid bounds.
   */
  template <std::size_t ELEMENT> inline void set(const T &value) {
    static_assert(ELEMENT < NumberOfValues,
                  "ELEMENT must be the same or less than the number "
                  "of elements of Sparse Matrix.");

    Base::Matrix::set_sparse_matrix_element_value<ELEMENT>(this->matrix, value);
  }

  /**
   * @brief Retrieves the underlying sparse matrix data.
   *
   * @return BaseMatrix_Type_ The underlying sparse matrix data.
   */
  constexpr std::size_t cols() const { return COLS; }

  /**
   * @brief Retrieves the number of rows in the sparse matrix.
   *
   * @return std::size_t The number of rows in the sparse matrix (equal to
   * M).
   */
  constexpr std::size_t rows() const { return ROWS; }

  /**
   * @brief Retrieves the number of elements in the sparse matrix.
   *
   * @return std::size_t The total number of elements in the sparse matrix (ROWS
   * * COLS).
   */
  constexpr std::size_t size() const { return ROWS * COLS; }

  /**
   * @brief Retrieves the shape of the sparse matrix as a tuple of (ROWS, COLS).
   *
   * @return std::tuple<std::size_t, std::size_t> A tuple containing the number
   * of rows and columns in the sparse matrix.
   */
  std::tuple<std::size_t, std::size_t> shape() const {
    return std::make_tuple(static_cast<std::size_t>(ROWS),
                           static_cast<std::size_t>(COLS));
  }

  /**
   * @brief Retrieves the number of dimensions of the sparse matrix.
   *
   * @return std::size_t The number of dimensions in the sparse matrix (2 for
   * 2D matrices).
   */
  std::size_t ndim() const { return 2; }

  /**
   * @brief Retrieves the number of elements in the sparse matrix.
   *
   * @return std::size_t The total number of elements in the sparse matrix (ROWS
   * * COLS).
   */
  T &operator()(std::size_t value_index) {
    if (value_index >= this->matrix.values.size()) {
      value_index = this->matrix.values.size() - 1;
    }

    return this->matrix[value_index];
  }

  /**
   * @brief Retrieves the element at the specified index in the sparse matrix.
   *
   * @param value_index The zero-based index of the element (must be less than
   * NumberOfValues).
   * @return const T& The value at the specified index.
   *
   * @note If the index is out of bounds, it is clamped to the maximum valid
   * index (NumberOfValues - 1).
   */
  const T &operator()(std::size_t value_index) const {
    if (value_index >= this->matrix.values.size()) {
      value_index = this->matrix.values.size() - 1;
    }

    return this->matrix[value_index];
  }

  /**
   * @brief Accesses the element at the specified row and column in the sparse
   * matrix.
   *
   * @param col The zero-based column index (must be less than N).
   * @param row The zero-based row index (must be less than M).
   * @return T& A reference to the value at the specified row and column.
   *
   * @note If the row or column index is out of bounds, it is clamped to the
   * maximum valid index (M - 1 for rows, N - 1 for columns). If the indices
   * are valid but do not correspond to a non-zero element in the sparse matrix,
   * a reference to a thread-local dummy variable initialized to zero is
   * returned.
   */
  T &operator()(std::size_t row, std::size_t col) {
    if (row >= ROWS) {
      row = ROWS - 1;
    }
    if (col >= COLS) {
      col = COLS - 1;
    }

    if (!this->matrix.is_valid_indices(row, col)) {
      static thread_local T dummy{};
      dummy = static_cast<T>(0);
      return dummy;

    } else {
      return this->matrix[this->matrix.get_value_index(row, col)];
    }
  }

  /**
   * @brief Accesses the element at the specified row and column in the sparse
   * matrix.
   *
   * @param row The zero-based row index (must be less than M).
   * @param col The zero-based column index (must be less than N).
   * @return const T& A constant reference to the value at the specified row and
   * column.
   *
   * @note If the row or column index is out of bounds, it is clamped to the
   * maximum valid index (M - 1 for rows, N - 1 for columns). If the indices
   * are valid but do not correspond to a non-zero element in the sparse matrix,
   * a reference to a thread-local dummy variable initialized to zero is
   * returned.
   */
  const T &operator()(std::size_t row, std::size_t col) const {
    if (row >= ROWS) {
      row = ROWS - 1;
    }
    if (col >= COLS) {
      col = COLS - 1;
    }

    if (!this->matrix.is_valid_indices(row, col)) {
      static thread_local T dummy{};
      dummy = static_cast<T>(0);
      return dummy;
    } else {
      return this->matrix[this->matrix.get_value_index(row, col)];
    }
  }

  /**
   * @brief Accesses the element at the specified index in the sparse matrix.
   *
   * @param value_index The zero-based index of the element (must be less than
   * NumberOfValues).
   * @return T& A reference to the value at the specified index.
   *
   * @note This method is fast but may cause segmentation faults if the index is
   * out of bounds.
   */
  inline T &unsafe_access(const std::size_t &value_index) {
    // This is fast but may cause segmentation fault.

    return this->matrix[value_index];
  }

  inline const T &unsafe_access(const std::size_t &value_index) const {
    // This is fast but may cause segmentation fault.

    return this->matrix[value_index];
  }

  /**
   * @brief Accesses the element at the specified index in the sparse matrix.
   *
   * @param value_index The zero-based index of the element (must be less than
   * NumberOfValues).
   * @return const T& A constant reference to the value at the specified index.
   *
   * @note This method is fast but may cause segmentation faults if the index is
   * out of bounds.
   */
  static inline auto full(const T &value)
      -> Matrix<DefSparse, T, M, N, SparseAvailable> {
    return Matrix<DefSparse, T, M, N, SparseAvailable>(
        BaseMatrix_Type_::full(value));
  }

  /**
   * @brief Transposes the sparse matrix.
   *
   * This method returns a new sparse matrix that is the transpose of the
   * current matrix, swapping cols and rows.
   *
   * @return Matrix<DefSparse, T, N, M,
   * SparseAvailableTranspose<SparseAvailable>> A new sparse matrix that is the
   * transpose of the current matrix.
   */
  inline auto transpose(void) const
      -> Matrix<DefSparse, T, N, M, SparseAvailableTranspose<SparseAvailable>> {

    using Result =
        Matrix<DefSparse, T, N, M, SparseAvailableTranspose<SparseAvailable>>;
    return SparseResultOperation::transpose<Result>(
        this->matrix, SparseResultOperation::Share<T, M, N>{});
  }

  /**
   * @brief Creates a complex sparse matrix from the current sparse matrix.
   *
   * This method converts the current real sparse matrix into a complex sparse
   * matrix, where the real part is the current matrix and the imaginary part is
   * zero.
   *
   * @return Matrix<DefSparse, Complex<T>, M, N, SparseAvailable> A new complex
   * sparse matrix with the same dimensions as the current matrix.
   */
  inline auto create_complex(void) const
      -> Matrix<DefSparse, Complex<T>, M, N, SparseAvailable> {

    return Matrix<DefSparse, Complex<T>, M, N, SparseAvailable>(
        Base::Matrix::convert_matrix_real_to_complex(this->matrix));
  }

  /**
   * @brief Extracts the real part of a complex sparse matrix.
   *
   * This method returns a new sparse matrix containing only the real part of
   * the current complex sparse matrix.
   *
   * @return Matrix<DefSparse, Value_Type, M, N, SparseAvailable> A new sparse
   * matrix containing the real part of the current complex sparse matrix.
   */
  inline auto real(void) const
      -> Matrix<DefSparse, Value_Type, M, N, SparseAvailable> {
    return Matrix<DefSparse, Value_Type, M, N, SparseAvailable>(
        ComplexOperation::GetRealFromComplexSparseMatrix<
            Value_Type, T, M, N, SparseAvailable,
            IS_COMPLEX>::get(this->matrix));
  }

  /**
   * @brief Extracts the imaginary part of a complex sparse matrix.
   *
   * This method returns a new sparse matrix containing only the imaginary part
   * of the current complex sparse matrix.
   *
   * @return Matrix<DefSparse, Value_Type, M, N, SparseAvailable> A new sparse
   * matrix containing the imaginary part of the current complex sparse matrix.
   */
  inline auto imag(void) const
      -> Matrix<DefSparse, Value_Type, M, N, SparseAvailable> {
    return Matrix<DefSparse, Value_Type, M, N, SparseAvailable>(
        ComplexOperation::GetImagFromComplexSparseMatrix<
            Value_Type, T, M, N, SparseAvailable,
            IS_COMPLEX>::get(this->matrix));
  }

  /**
   * @brief Fills all stored non-zero elements of the sparse matrix with the
   * specified value.
   *
   * This method overwrites every stored element in the underlying sparse
   * storage with the given scalar value. The sparsity pattern is unchanged.
   *
   * @param value The value to fill all stored elements with.
   */
  inline void fill(const T &value) { this->matrix.fill(value); }

public:
  /* Variable */
  BaseMatrix_Type_ matrix;
};

/* Matrix Addition */

/**
 * @brief Adds two matrices together.
 *
 * This function overloads the '+' operator to add two matrices of the same type
 * and dimensions. It returns a new matrix containing the sum of the two input
 * matrices.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows in the matrices.
 * @tparam N The number of columns in the matrices.
 * @param A The first matrix to add.
 * @param B The second matrix to add.
 * @return Matrix<DefDense, T, M, N> A new matrix containing the sum of A and B.
 */
template <typename T, std::size_t M, std::size_t N>
inline auto operator+(const Matrix<DefDense, T, M, N> &A,
                      const Matrix<DefDense, T, M, N> &B)
    -> Matrix<DefDense, T, M, N> {

  return Matrix<DefDense, T, M, N>(std::move(A.matrix + B.matrix));
}

/**
 * @brief Adds a dense matrix and a diagonal matrix together.
 *
 * This function overloads the '+' operator to add a dense matrix and a
 * diagonal matrix of the same size. It returns a new dense matrix containing
 * the sum of the two matrices.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows/cols in the square matrices.
 * @param A The dense matrix to add.
 * @param B The diagonal matrix to add.
 * @return Matrix<DefDense, T, M, N> A new dense matrix containing the sum of A
 * and B.
 */
template <typename T, std::size_t M, std::size_t N>
inline auto operator+(const Matrix<DefDense, T, M, N> &A,
                      const Matrix<DefDiag, T, M> &B)
    -> Matrix<DefDense, T, M, N> {
  static_assert(M == N, "Argument is not square matrix.");

  return Matrix<DefDense, T, M, N>(std::move(A.matrix + B.matrix));
}

/**
 * @brief Adds a dense matrix and a sparse matrix together.
 *
 * This function overloads the '+' operator to add a dense matrix and a sparse
 * matrix of the same size. It returns a new dense matrix containing the sum of
 * the two matrices.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows in the matrices.
 * @tparam N The number of columns in the matrices.
 * @param A The dense matrix to add.
 * @param B The sparse matrix to add.
 * @return Matrix<DefDense, T, M, N> A new dense matrix containing the sum of A
 * and B.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto operator+(const Matrix<DefDense, T, M, N> &A,
                      const Matrix<DefSparse, T, M, N, SparseAvailable> &B)
    -> Matrix<DefDense, T, M, N> {

  return Matrix<DefDense, T, M, N>(std::move(A.matrix + B.matrix));
}

/**
 * @brief Adds a diagonal matrix and a dense matrix together.
 *
 * This function overloads the '+' operator to add a diagonal matrix and a
 * dense matrix of the same size. It returns a new dense matrix containing the
 * sum of the two matrices.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows/cols in the square matrices.
 * @param A The diagonal matrix to add.
 * @param B The dense matrix to add.
 * @return Matrix<DefDense, T, M, N> A new dense matrix containing the sum of A
 * and B.
 */
template <typename T, std::size_t M, std::size_t N>
inline auto operator+(const Matrix<DefDiag, T, M> &A,
                      const Matrix<DefDense, T, M, N> &B)
    -> Matrix<DefDense, T, M, N> {
  static_assert(M == N, "Argument is not square matrix.");

  return Matrix<DefDense, T, M, N>(std::move(A.matrix + B.matrix));
}

/**
 * @brief Adds two diagonal matrices together.
 *
 * This function overloads the '+' operator to add two diagonal matrices of the
 * same size. It returns a new diagonal matrix containing the sum of the two
 * matrices.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows/cols in the square matrices.
 * @param A The first diagonal matrix to add.
 * @param B The second diagonal matrix to add.
 * @return Matrix<DefDiag, T, M> A new diagonal matrix containing the sum of A
 * and B.
 */
template <typename T, std::size_t M>
inline auto operator+(const Matrix<DefDiag, T, M> &A,
                      const Matrix<DefDiag, T, M> &B) -> Matrix<DefDiag, T, M> {

  return Matrix<DefDiag, T, M>(std::move(A.matrix + B.matrix));
}

/**
 * @brief Adds a diagonal matrix and a sparse matrix together.
 *
 * This function overloads the '+' operator to add a diagonal matrix and a
 * sparse matrix of the same size. It returns a new sparse matrix containing the
 * sum of the two matrices.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows/cols in the square matrices.
 * @param A The diagonal matrix to add.
 * @param B The sparse matrix to add.
 * @return Matrix<DefSparse, T, M, N> A new sparse matrix containing the sum of
 * A and B.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto operator+(const Matrix<DefDiag, T, M> &A,
                      const Matrix<DefSparse, T, M, N, SparseAvailable> &B)
    -> Matrix<DefSparse, T, M, N,
              MatrixAddSubSparseAvailable<DiagAvailable<M>, SparseAvailable>> {
  static_assert(M == N, "Argument is not square matrix.");

  return Matrix<DefSparse, T, M, N,
                MatrixAddSubSparseAvailable<DiagAvailable<M>, SparseAvailable>>(
      std::move(A.matrix + B.matrix));
}

/**
 * @brief Adds a sparse matrix and a dense matrix together.
 *
 * This function overloads the '+' operator to add a sparse matrix and a dense
 * matrix of the same size. It returns a new dense matrix containing the sum of
 * the two matrices.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows in the matrices.
 * @tparam N The number of columns in the matrices.
 * @param A The sparse matrix to add.
 * @param B The dense matrix to add.
 * @return Matrix<DefDense, T, M, N> A new dense matrix containing the sum of A
 * and B.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto operator+(const Matrix<DefSparse, T, M, N, SparseAvailable> &A,
                      const Matrix<DefDense, T, M, N> &B)
    -> Matrix<DefDense, T, M, N> {

  return Matrix<DefDense, T, M, N>(std::move(A.matrix + B.matrix));
}

/**
 * @brief Adds a sparse matrix and a diagonal matrix together.
 *
 * This function overloads the '+' operator to add a sparse matrix and a
 * diagonal matrix of the same size. It returns a new sparse matrix containing
 * the sum of the two matrices.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows/cols in the square matrices.
 * @param A The sparse matrix to add.
 * @param B The diagonal matrix to add.
 * @return Matrix<DefSparse, T, M, N> A new sparse matrix containing the sum of
 * A and B.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto operator+(const Matrix<DefSparse, T, M, N, SparseAvailable> &A,
                      const Matrix<DefDiag, T, M> &B)
    -> Matrix<DefSparse, T, M, N,
              MatrixAddSubSparseAvailable<SparseAvailable, DiagAvailable<M>>> {
  static_assert(M == N, "Argument is not square matrix.");

  return Matrix<DefSparse, T, M, N,
                MatrixAddSubSparseAvailable<SparseAvailable, DiagAvailable<M>>>(
      std::move(A.matrix + B.matrix));
}

/**
 * @brief Adds two sparse matrices together.
 *
 * This function overloads the '+' operator to add two sparse matrices of the
 * same type and dimensions. It returns a new sparse matrix containing the sum
 * of the two input matrices.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows in the matrices.
 * @tparam N The number of columns in the matrices.
 * @param A The first sparse matrix to add.
 * @param B The second sparse matrix to add.
 * @return Matrix<DefSparse, T, M, N> A new sparse matrix containing the sum of
 * A and B.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable_A,
          typename SparseAvailable_B>
inline auto operator+(const Matrix<DefSparse, T, M, N, SparseAvailable_A> &A,
                      const Matrix<DefSparse, T, M, N, SparseAvailable_B> &B)
    -> Matrix<
        DefSparse, T, M, N,
        MatrixAddSubSparseAvailable<SparseAvailable_A, SparseAvailable_B>> {

  using Result =
      Matrix<DefSparse, T, M, N,
             MatrixAddSubSparseAvailable<SparseAvailable_A, SparseAvailable_B>>;
  return SparseResultOperation::add<Result>(
      A.matrix, B.matrix, SparseResultOperation::Share<T, M, N>{});
}

/* Matrix Subtraction */

/**
 * @brief Subtracts two matrices.
 *
 * This function overloads the '-' operator to subtract one matrix from another
 * of the same type and dimensions. It returns a new matrix containing the
 * result of the subtraction.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows in the matrices.
 * @tparam N The number of columns in the matrices.
 * @param A The matrix to subtract from.
 * @param B The matrix to subtract.
 * @return Matrix<DefDense, T, M, N> A new matrix containing the result of A -
 * B.
 */
template <typename T, std::size_t M, std::size_t N>
inline auto operator-(const Matrix<DefDense, T, M, N> &A)
    -> Matrix<DefDense, T, M, N> {

  return Matrix<DefDense, T, M, N>(std::move(-A.matrix));
}

/**
 * @brief Subtracts a dense matrix from a diagonal matrix.
 *
 * This function overloads the '-' operator to subtract a dense matrix from a
 * diagonal matrix of the same size. It returns a new dense matrix containing
 * the result of the subtraction.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows/cols in the square matrices.
 * @param A The diagonal matrix to subtract from.
 * @param B The dense matrix to subtract.
 * @return Matrix<DefDense, T, M, N> A new dense matrix containing the result of
 * A - B.
 */
template <typename T, std::size_t M>
inline auto operator-(const Matrix<DefDiag, T, M> &A) -> Matrix<DefDiag, T, M> {

  return Matrix<DefDiag, T, M>(std::move(-A.matrix));
}

/**
 * @brief Subtracts a dense matrix from a sparse matrix.
 *
 * This function overloads the '-' operator to subtract a dense matrix from a
 * sparse matrix of the same size. It returns a new dense matrix containing the
 * result of the subtraction.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows in the matrices.
 * @tparam N The number of columns in the matrices.
 * @param A The dense matrix to subtract from.
 * @param B The sparse matrix to subtract.
 * @return Matrix<DefDense, T, M, N> A new dense matrix containing the result of
 * A - B.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto operator-(const Matrix<DefSparse, T, M, N, SparseAvailable> &A)
    -> Matrix<DefSparse, T, M, N, SparseAvailable> {

  return Matrix<DefSparse, T, M, N, SparseAvailable>(std::move(-A.matrix));
}

/**
 * @brief Subtracts a dense matrix from another dense matrix.
 *
 * This function overloads the '-' operator to subtract one dense matrix from
 * another of the same type and dimensions. It returns a new dense matrix
 * containing the result of the subtraction.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows in the matrices.
 * @tparam N The number of columns in the matrices.
 * @param A The first dense matrix to subtract from.
 * @param B The second dense matrix to subtract.
 * @return Matrix<DefDense, T, M, N> A new dense matrix containing the result of
 * A - B.
 */
template <typename T, std::size_t M, std::size_t N>
inline auto operator-(const Matrix<DefDense, T, M, N> &A,
                      const Matrix<DefDense, T, M, N> &B)
    -> Matrix<DefDense, T, M, N> {

  return Matrix<DefDense, T, M, N>(std::move(A.matrix - B.matrix));
}

/**
 * @brief Subtracts a diagonal matrix from a dense matrix.
 *
 * This function overloads the '-' operator to subtract a diagonal matrix from
 * a dense matrix of the same size. It returns a new dense matrix containing the
 * result of the subtraction.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows/cols in the square matrices.
 * @param A The dense matrix to subtract from.
 * @param B The diagonal matrix to subtract.
 * @return Matrix<DefDense, T, M, N> A new dense matrix containing the result of
 * A - B.
 */
template <typename T, std::size_t M, std::size_t N>
inline auto operator-(const Matrix<DefDense, T, M, N> &A,
                      const Matrix<DefDiag, T, M> &B)
    -> Matrix<DefDense, T, M, N> {
  static_assert(M == N, "Argument is not square matrix.");

  return Matrix<DefDense, T, M, N>(std::move(A.matrix - B.matrix));
}

/**
 * @brief Subtracts a dense matrix from a sparse matrix.
 *
 * This function overloads the '-' operator to subtract a dense matrix from a
 * sparse matrix of the same size. It returns a new dense matrix containing the
 * result of the subtraction.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows in the matrices.
 * @tparam N The number of columns in the matrices.
 * @param A The dense matrix to subtract from.
 * @param B The sparse matrix to subtract.
 * @return Matrix<DefDense, T, M, N> A new dense matrix containing the result of
 * A - B.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto operator-(const Matrix<DefDense, T, M, N> &A,
                      const Matrix<DefSparse, T, M, N, SparseAvailable> &B)
    -> Matrix<DefDense, T, M, N> {

  return Matrix<DefDense, T, M, N>(std::move(A.matrix - B.matrix));
}

/**
 * @brief Subtracts a diagonal matrix from a dense matrix.
 *
 * This function overloads the '-' operator to subtract a diagonal matrix from
 * a dense matrix of the same size. It returns a new dense matrix containing the
 * result of the subtraction.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows/cols in the square matrices.
 * @param A The diagonal matrix to subtract from.
 * @param B The dense matrix to subtract.
 * @return Matrix<DefDense, T, M, N> A new dense matrix containing the result of
 * A - B.
 */
template <typename T, std::size_t M, std::size_t N>
inline auto operator-(const Matrix<DefDiag, T, M> &A,
                      const Matrix<DefDense, T, M, N> &B)
    -> Matrix<DefDense, T, M, N> {
  static_assert(M == N, "Argument is not square matrix.");

  return Matrix<DefDense, T, M, N>(std::move(A.matrix - B.matrix));
}

/**
 * @brief Subtracts two diagonal matrices.
 *
 * This function overloads the '-' operator to subtract one diagonal matrix
 * from another of the same type and dimensions. It returns a new diagonal
 * matrix containing the result of the subtraction.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows/cols in the square matrices.
 * @param A The first diagonal matrix to subtract from.
 * @param B The second diagonal matrix to subtract.
 * @return Matrix<DefDiag, T, M> A new diagonal matrix containing the result of
 * A
 * - B.
 */
template <typename T, std::size_t M>
inline auto operator-(const Matrix<DefDiag, T, M> &A,
                      const Matrix<DefDiag, T, M> &B) -> Matrix<DefDiag, T, M> {

  return Matrix<DefDiag, T, M>(std::move(A.matrix - B.matrix));
}

/**
 * @brief Subtracts a diagonal matrix from a sparse matrix.
 *
 * This function overloads the '-' operator to subtract a diagonal matrix from
 * a sparse matrix of the same size. It returns a new sparse matrix containing
 * the result of the subtraction.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows/cols in the square matrices.
 * @param A The diagonal matrix to subtract from.
 * @param B The sparse matrix to subtract.
 * @return Matrix<DefSparse, T, M, N> A new sparse matrix containing the result
 * of A - B.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto operator-(const Matrix<DefDiag, T, M> &A,
                      const Matrix<DefSparse, T, M, N, SparseAvailable> &B)
    -> Matrix<DefSparse, T, M, N,
              MatrixAddSubSparseAvailable<DiagAvailable<M>, SparseAvailable>> {
  static_assert(M == N, "Argument is not square matrix.");

  return Matrix<DefSparse, T, M, N,
                MatrixAddSubSparseAvailable<DiagAvailable<M>, SparseAvailable>>(
      std::move(A.matrix - B.matrix));
}

/**
 * @brief Subtracts a sparse matrix from a dense matrix.
 *
 * This function overloads the '-' operator to subtract a sparse matrix from a
 * dense matrix of the same size. It returns a new dense matrix containing the
 * result of the subtraction.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows in the matrices.
 * @tparam N The number of columns in the matrices.
 * @param A The sparse matrix to subtract from.
 * @param B The dense matrix to subtract.
 * @return Matrix<DefDense, T, M, N> A new dense matrix containing the result of
 * A - B.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto operator-(const Matrix<DefSparse, T, M, N, SparseAvailable> &A,
                      const Matrix<DefDense, T, M, N> &B)
    -> Matrix<DefDense, T, M, N> {

  return Matrix<DefDense, T, M, N>(std::move(A.matrix - B.matrix));
}

/**
 * @brief Subtracts a sparse matrix from a dense matrix.
 *
 * This function overloads the '-' operator to subtract a dense matrix from a
 * sparse matrix of the same size. It returns a new sparse matrix containing the
 * result of the subtraction.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows in the matrices.
 * @tparam N The number of columns in the matrices.
 * @param A The sparse matrix to subtract from.
 * @param B The dense matrix to subtract.
 * @return Matrix<DefDense, T, M, N> A new dense matrix containing the result of
 * A - B.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto operator-(const Matrix<DefSparse, T, M, N, SparseAvailable> &A,
                      const Matrix<DefDiag, T, M> &B)
    -> Matrix<DefSparse, T, M, N,
              MatrixAddSubSparseAvailable<SparseAvailable, DiagAvailable<M>>> {
  static_assert(M == N, "Argument is not square matrix.");

  return Matrix<DefSparse, T, M, N,
                MatrixAddSubSparseAvailable<SparseAvailable, DiagAvailable<M>>>(
      std::move(A.matrix - B.matrix));
}

/**
 * @brief Subtracts two sparse matrices.
 *
 * This function overloads the '-' operator to subtract one sparse matrix from
 * another of the same type and dimensions. It returns a new sparse matrix
 * containing the result of the subtraction.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows in the matrices.
 * @tparam N The number of columns in the matrices.
 * @param A The first sparse matrix to subtract from.
 * @param B The second sparse matrix to subtract.
 * @return Matrix<DefSparse, T, M, N> A new sparse matrix containing the result
 * of A - B.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable_A,
          typename SparseAvailable_B>
inline auto operator-(const Matrix<DefSparse, T, M, N, SparseAvailable_A> &A,
                      const Matrix<DefSparse, T, M, N, SparseAvailable_B> &B)
    -> Matrix<
        DefSparse, T, M, N,
        MatrixAddSubSparseAvailable<SparseAvailable_A, SparseAvailable_B>> {

  using Result =
      Matrix<DefSparse, T, M, N,
             MatrixAddSubSparseAvailable<SparseAvailable_A, SparseAvailable_B>>;
  return SparseResultOperation::subtract<Result>(
      A.matrix, B.matrix, SparseResultOperation::Share<T, M, N>{});
}

/* Matrix Multiply Scalar */

/**
 * @brief Multiplies a scalar with a dense matrix.
 *
 * This function overloads the '*' operator to multiply a scalar with a dense
 * matrix. It returns a new dense matrix containing the result of the
 * multiplication.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows in the matrices.
 * @tparam N The number of columns in the matrices.
 * @param a The scalar to multiply with.
 * @param B The dense matrix to multiply.
 * @return Matrix<DefDense, T, M, N> A new dense matrix containing the result of
 * a * B.
 */
template <typename T, std::size_t M, std::size_t N>
inline auto operator*(const T &a, const Matrix<DefDense, T, M, N> &B)
    -> Matrix<DefDense, T, M, N> {

  return Matrix<DefDense, T, M, N>(std::move(a * B.matrix));
}

/**
 * @brief Multiplies a dense matrix with a scalar.
 *
 * This function overloads the '*' operator to multiply a dense matrix with a
 * scalar. It returns a new dense matrix containing the result of the
 * multiplication.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows in the matrices.
 * @tparam N The number of columns in the matrices.
 * @param B The dense matrix to multiply.
 * @param a The scalar to multiply with.
 * @return Matrix<DefDense, T, M, N> A new dense matrix containing the result of
 * B * a.
 */
template <typename T, std::size_t M, std::size_t N>
inline auto operator*(const Matrix<DefDense, T, M, N> &B, const T &a)
    -> Matrix<DefDense, T, M, N> {

  return Matrix<DefDense, T, M, N>(std::move(B.matrix * a));
}

/**
 * @brief Multiplies a scalar with a diagonal matrix.
 *
 * This function overloads the '*' operator to multiply a scalar with a
 * diagonal matrix. It returns a new diagonal matrix containing the result of
 * the multiplication.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows/cols in the square matrices.
 * @param a The scalar to multiply with.
 * @param B The diagonal matrix to multiply.
 * @return Matrix<DefDiag, T, M> A new diagonal matrix containing the result of
 * a * B.
 */
template <typename T, std::size_t M>
inline auto operator*(const T &a, const Matrix<DefDiag, T, M> &B)
    -> Matrix<DefDiag, T, M> {

  return Matrix<DefDiag, T, M>(std::move(a * B.matrix));
}

/**
 * @brief Multiplies a diagonal matrix with a scalar.
 *
 * This function overloads the '*' operator to multiply a diagonal matrix with
 * a scalar. It returns a new diagonal matrix containing the result of the
 * multiplication.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows/cols in the square matrices.
 * @param B The diagonal matrix to multiply.
 * @param a The scalar to multiply with.
 * @return Matrix<DefDiag, T, M> A new diagonal matrix containing the result of
 * B * a.
 */
template <typename T, std::size_t M>
inline auto operator*(const Matrix<DefDiag, T, M> &B, const T &a)
    -> Matrix<DefDiag, T, M> {

  return Matrix<DefDiag, T, M>(std::move(B.matrix * a));
}

/**
 * @brief Multiplies a scalar with a sparse matrix.
 *
 * This function overloads the '*' operator to multiply a scalar with a sparse
 * matrix. It returns a new sparse matrix containing the result of the
 * multiplication.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows in the matrices.
 * @tparam N The number of columns in the matrices.
 * @param a The scalar to multiply with.
 * @param B The sparse matrix to multiply.
 * @return Matrix<DefSparse, T, M, N> A new sparse matrix containing the result
 * of a * B.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto operator*(const T &a,
                      const Matrix<DefSparse, T, M, N, SparseAvailable> &B)
    -> Matrix<DefSparse, T, M, N, SparseAvailable> {

  return Matrix<DefSparse, T, M, N, SparseAvailable>(std::move(a * B.matrix));
}

/**
 * @brief Multiplies a sparse matrix with a scalar.
 *
 * This function overloads the '*' operator to multiply a sparse matrix with a
 * scalar. It returns a new sparse matrix containing the result of the
 * multiplication.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows in the matrices.
 * @tparam N The number of columns in the matrices.
 * @param B The sparse matrix to multiply.
 * @param a The scalar to multiply with.
 * @return Matrix<DefSparse, T, M, N> A new sparse matrix containing the result
 * of B * a.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto operator*(const Matrix<DefSparse, T, M, N, SparseAvailable> &B,
                      const T &a)
    -> Matrix<DefSparse, T, M, N, SparseAvailable> {

  return Matrix<DefSparse, T, M, N, SparseAvailable>(std::move(B.matrix * a));
}

/* Matrix Multiply Matrix */

/**
 * @brief Multiplies two dense matrices.
 *
 * This function overloads the '*' operator to multiply two dense matrices of
 * compatible dimensions. It returns a new dense matrix containing the result of
 * the multiplication.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows in the first matrix.
 * @tparam N The number of columns in the first matrix and rows in the second
 * matrix.
 * @tparam K The number of columns in the second matrix.
 * @param A The first dense matrix to multiply.
 * @param B The second dense matrix to multiply.
 * @return Matrix<DefDense, T, M, K> A new dense matrix containing the result of
 * A * B.
 */
template <typename T, std::size_t M, std::size_t N, std::size_t K>
inline auto operator*(const Matrix<DefDense, T, M, N> &A,
                      const Matrix<DefDense, T, N, K> &B)
    -> Matrix<DefDense, T, M, K> {

  return Matrix<DefDense, T, M, K>(std::move(A.matrix * B.matrix));
}

/**
 * @brief Multiplies a dense matrix and a diagonal matrix.
 *
 * This function overloads the '*' operator to multiply a dense matrix and a
 * diagonal matrix of compatible dimensions. It returns a new dense matrix
 * containing the result of the multiplication.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows in the dense matrix and cols in the diagonal
 * matrix.
 * @tparam N The number of columns in the dense matrix and rows in the diagonal
 * matrix.
 * @param A The dense matrix to multiply.
 * @param B The diagonal matrix to multiply.
 * @return Matrix<DefDense, T, M, N> A new dense matrix containing the result of
 * A * B.
 */
template <typename T, std::size_t M, std::size_t N>
inline auto operator*(const Matrix<DefDense, T, M, N> &A,
                      const Matrix<DefDiag, T, N> &B)
    -> Matrix<DefDense, T, M, N> {

  return Matrix<DefDense, T, M, N>(std::move(A.matrix * B.matrix));
}

/** @brief Scales columns of a complex matrix by a real diagonal matrix. */
template <class C, std::size_t M, std::size_t N>
inline typename std::enable_if<Is_Complex_Type<C>::value,
                               Matrix<DefDense, C, M, N>>::type
operator*(const Matrix<DefDense, C, M, N> &a,
          const Matrix<DefDiag, typename UnderlyingType<C>::Type, N> &s) {
  return Matrix<DefDense, C, M, N>(a.matrix * s.matrix);
}

/** @brief Scales rows of a complex matrix by a real diagonal matrix. */
template <class C, std::size_t M, std::size_t N>
inline typename std::enable_if<Is_Complex_Type<C>::value,
                               Matrix<DefDense, C, M, N>>::type
operator*(const Matrix<DefDiag, typename UnderlyingType<C>::Type, M> &s,
          const Matrix<DefDense, C, M, N> &a) {
  return Matrix<DefDense, C, M, N>(s.matrix * a.matrix);
}

/**
 * @brief Multiplies a dense matrix and a sparse matrix.
 *
 * This function overloads the '*' operator to multiply a dense matrix and a
 * sparse matrix of compatible dimensions. It returns a new dense matrix
 * containing the result of the multiplication.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows in the dense matrix and cols in the sparse
 * matrix.
 * @tparam N The number of columns in the dense matrix and rows in the sparse
 * matrix.
 * @param A The dense matrix to multiply.
 * @param B The sparse matrix to multiply.
 * @return Matrix<DefDense, T, M, N> A new dense matrix containing the result of
 * A * B.
 */
template <typename T, std::size_t M, std::size_t N, std::size_t K,
          typename SparseAvailable>
inline auto operator*(const Matrix<DefDense, T, M, N> &A,
                      const Matrix<DefSparse, T, N, K, SparseAvailable> &B)
    -> Matrix<DefDense, T, M, K> {

  return Matrix<DefDense, T, M, K>(std::move(A.matrix * B.matrix));
}

/**
 * @brief Multiplies a diagonal matrix and a dense matrix.
 *
 * This function overloads the '*' operator to multiply a diagonal matrix and a
 * dense matrix of compatible dimensions. It returns a new dense matrix
 * containing the result of the multiplication.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows in the diagonal matrix and cols in the dense
 * matrix.
 * @tparam N The number of columns in the diagonal matrix and rows in the dense
 * matrix.
 * @param A The diagonal matrix to multiply.
 * @param B The dense matrix to multiply.
 * @return Matrix<DefDense, T, M, N> A new dense matrix containing the result of
 * A * B.
 */
template <typename T, std::size_t M, std::size_t N>
inline auto operator*(const Matrix<DefDiag, T, M> &A,
                      const Matrix<DefDense, T, M, N> &B)
    -> Matrix<DefDense, T, M, N> {

  return Matrix<DefDense, T, M, N>(std::move(A.matrix * B.matrix));
}

/**
 * @brief Multiplies two diagonal matrices.
 *
 * This function overloads the '*' operator to multiply two diagonal matrices
 * of the same size. It returns a new diagonal matrix containing the result of
 * the multiplication.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows/cols in the square matrices.
 * @param A The first diagonal matrix to multiply.
 * @param B The second diagonal matrix to multiply.
 * @return Matrix<DefDiag, T, M> A new diagonal matrix containing the result of
 * A * B.
 */
template <typename T, std::size_t M>
inline auto operator*(const Matrix<DefDiag, T, M> &A,
                      const Matrix<DefDiag, T, M> &B) -> Matrix<DefDiag, T, M> {

  return Matrix<DefDiag, T, M>(std::move(A.matrix * B.matrix));
}

/**
 * @brief Multiplies a diagonal matrix and a sparse matrix.
 *
 * This function overloads the '*' operator to multiply a diagonal matrix and a
 * sparse matrix of compatible dimensions. It returns a new sparse matrix
 * containing the result of the multiplication.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows/cols in the square matrices.
 * @param A The diagonal matrix to multiply.
 * @param B The sparse matrix to multiply.
 * @return Matrix<DefSparse, T, M, N> A new sparse matrix containing the result
 * of A * B.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto operator*(const Matrix<DefDiag, T, M> &A,
                      const Matrix<DefSparse, T, M, N, SparseAvailable> &B)
    -> Matrix<DefSparse, T, M, N, SparseAvailable> {

  return Matrix<DefSparse, T, M, N, SparseAvailable>(
      std::move(A.matrix * B.matrix));
}

/**
 * @brief Multiplies a sparse matrix and a dense matrix.
 *
 * This function overloads the '*' operator to multiply a sparse matrix and a
 * dense matrix of compatible dimensions. It returns a new dense matrix
 * containing the result of the multiplication.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows in the sparse matrix and cols in the dense
 * matrix.
 * @tparam N The number of columns in the sparse matrix and rows in the dense
 * matrix.
 * @param A The sparse matrix to multiply.
 * @param B The dense matrix to multiply.
 * @return Matrix<DefDense, T, M, N> A new dense matrix containing the result of
 * A * B.
 */
template <typename T, std::size_t M, std::size_t N, std::size_t K,
          typename SparseAvailable>
inline auto operator*(const Matrix<DefSparse, T, M, N, SparseAvailable> &A,
                      const Matrix<DefDense, T, N, K> &B)
    -> Matrix<DefDense, T, M, K> {

  return Matrix<DefDense, T, M, K>(std::move(A.matrix * B.matrix));
}

/**
 * @brief Multiplies a sparse matrix and a diagonal matrix.
 *
 * This function overloads the '*' operator to multiply a sparse matrix and a
 * diagonal matrix of compatible dimensions. It returns a new sparse matrix
 * containing the result of the multiplication.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows in the sparse matrix and cols in the diagonal
 * matrix.
 * @tparam N The number of columns in the sparse matrix and rows in the diagonal
 * matrix.
 * @param A The sparse matrix to multiply.
 * @param B The diagonal matrix to multiply.
 * @return Matrix<DefSparse, T, M, N> A new sparse matrix containing the result
 * of A * B.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto operator*(const Matrix<DefSparse, T, M, N, SparseAvailable> &A,
                      const Matrix<DefDiag, T, N> &B)
    -> Matrix<DefSparse, T, M, N, SparseAvailable> {

  return Matrix<DefSparse, T, M, N, SparseAvailable>(
      std::move(A.matrix * B.matrix));
}

/**
 * @brief Multiplies two sparse matrices.
 *
 * This function overloads the '*' operator to multiply two sparse matrices of
 * compatible dimensions. It returns a new sparse matrix containing the result
 * of the multiplication.
 *
 * @tparam T The type of elements in the matrices (e.g., float, double).
 * @tparam M The number of rows in the first sparse matrix.
 * @tparam N The number of columns in the first sparse matrix and rows in the
 * second sparse matrix.
 * @tparam K The number of columns in the second sparse matrix.
 * @param A The first sparse matrix to multiply.
 * @param B The second sparse matrix to multiply.
 * @return Matrix<DefSparse, T, M, K> A new sparse matrix containing the result
 * of A * B.
 */
template <typename T, std::size_t M, std::size_t N, std::size_t K,
          typename SparseAvailable_A, typename SparseAvailable_B>
inline auto operator*(const Matrix<DefSparse, T, M, N, SparseAvailable_A> &A,
                      const Matrix<DefSparse, T, N, K, SparseAvailable_B> &B)
    -> Matrix<
        DefSparse, T, M, K,
        SparseAvailableMatrixMultiply<SparseAvailable_A, SparseAvailable_B>> {

  using Result = Matrix<
      DefSparse, T, M, K,
      SparseAvailableMatrixMultiply<SparseAvailable_A, SparseAvailable_B>>;
  return SparseResultOperation::multiply<Result>(
      A.matrix, B.matrix, SparseResultOperation::Share<T, M, N, K>{});
}

/* Type */
template <typename A_Type, typename B_Type>
using A_Multiply_B_Type =
    decltype(std::declval<A_Type>() * std::declval<B_Type>());

template <typename A_Type>
using Transpose_Type = decltype(std::declval<A_Type>().transpose());

} // namespace PythonNumpy

#endif // PYTHON_NUMPY_BASE_HPP_
