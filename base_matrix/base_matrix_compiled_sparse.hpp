/**
 * @file base_matrix_compiled_sparse.hpp
 * @brief Provides a highly generic, template-based implementation of sparse
 * matrix operations for fixed-size matrices.
 *
 * This file defines the `Base::Matrix` namespace, which contains the
 * `CompiledSparseMatrix` class template and a suite of supporting functions and
 * meta-programming utilities for manipulating sparse matrices in a highly
 * efficient and type-safe manner. The implementation supports both standard
 * vector and fixed-size array storage, and provides compile-time and runtime
 * algorithms for:
 *   - Construction and assignment of sparse matrices
 *   - Conversion between dense and sparse representations
 *   - Element-wise and block-wise access and modification
 *   - Transposition, real/complex conversion, and diagonal operations
 *   - Efficient loop unrolling via template meta-programming for performance
 *
 * The code is designed for use in high-performance scientific computing, code
 * generation, or embedded systems where matrix sparsity patterns are known at
 * compile time.
 *
 * Classes and Main Components:
 *
 * - CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers>:
 *     Represents a sparse matrix with compile-time fixed dimensions and
 * sparsity pattern.
 *     - T: Element type (e.g., double, Complex<double>)
 *     - M: Number of rows
 *     - N: Number of columns
 *     - CSRIndices: Type encoding the row indices of nonzero elements
 *     - CSRPointers: Type encoding the start/end of each row's nonzero elements
 *     Provides constructors, copy/move semantics, element access, and static
 * creation utilities.
 *
 * @note
 * tparam M is the number of rows in the matrix.
 * tparam N is the number of columns in the matrix.
 * Somehow Programming custom is vice versa,
 * but in this project, we use the mathematical custom.
 */
#ifndef BASE_MATRIX_COMPILED_SPARSE_HPP_
#define BASE_MATRIX_COMPILED_SPARSE_HPP_

#include "base_matrix_macros.hpp"

#include "base_matrix_diagonal.hpp"
#include "base_matrix_matrix.hpp"
#include "base_matrix_reciprocal.hpp"
#include "base_matrix_templates.hpp"
#include "base_matrix_vector.hpp"

#include <array>
#include <cstddef>
#include <initializer_list>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace Base {
namespace Matrix {

/** @brief Size cutoffs for shared compiled sparse kernels. */
constexpr std::size_t MIN_COMPILED_SPARSE_SHARED_EXTENT = 256;
constexpr std::size_t MIN_COMPILED_SPARSE_SHARED_ENTRIES = 512;

class Is_CompiledSparseMatrix {
public:
  Is_CompiledSparseMatrix() = default;

  /* Copy Constructor */
  Is_CompiledSparseMatrix(const Is_CompiledSparseMatrix &) = default;
  Is_CompiledSparseMatrix &operator=(const Is_CompiledSparseMatrix &) = default;

  /* Move Constructor */
  Is_CompiledSparseMatrix(Is_CompiledSparseMatrix &&) = default;
  Is_CompiledSparseMatrix &operator=(Is_CompiledSparseMatrix &&) = default;
};

/*
 * @class CompiledSparseMatrix
 * @brief A fixed-size, template-based sparse matrix class for efficient storage
 * and operations.
 *
 * This class represents a sparse matrix with compile-time fixed dimensions and
 * a compile-time sparsity pattern, specified by CSRIndices and CSRPointers
 * types. It supports both std::vector and std::array storage for the nonzero
 * values, depending on the compile-time macro.
 * With fixed storage, the initializer-list and vector constructors copy as
 * many entries as fit. Unfilled value slots are value-initialized.
 *
 * Key Features:
 * - Efficient storage of only nonzero elements, with access via operator[].
 * - Copy/move constructors and assignment operators.
 * - Static creation utilities for full, dense, and diagonal matrices.
 * - Conversion to dense matrix representation.
 * - Compile-time and runtime algorithms for element access, assignment, and
 * manipulation.
 *
 * Template Parameters:
 * @tparam T           Element type (e.g., double, Complex<double>)
 * @tparam M           Number of rows (mathematical convention)
 * @tparam N           Number of columns
 * @tparam CSRIndices  Type encoding the row indices of nonzero elements
 * @tparam CSRPointers Type encoding the start/end of each row's nonzero
 * elements
 *
 * Usage:
 *   - For high-performance scientific computing, code generation, or embedded
 * systems where the sparsity pattern is known at compile time.
 */
template <typename T, std::size_t M, std::size_t N, typename CSRIndices,
          typename CSRPointers>
class CompiledSparseMatrix {
public:
  /* Type */
  using MatrixType = Is_CompiledSparseMatrix;

public:
#ifdef BASE_MATRIX_USE_STD_VECTOR_

  CompiledSparseMatrix() : values(CSRPointers::list[M], static_cast<T>(0)) {}

  CompiledSparseMatrix(const std::initializer_list<T> &values)
      : values(values) {}

  CompiledSparseMatrix(const std::vector<T> &values) : values(values) {}

#else // BASE_MATRIX_USE_STD_VECTOR_

  CompiledSparseMatrix() : values{} {}

  CompiledSparseMatrix(const std::initializer_list<T> &values) : values{} {
    auto source = values.begin();
    for (T &value : this->values) {
      if (source == values.end()) {
        break;
      }
      value = *source;
      ++source;
    }
  }

  CompiledSparseMatrix(const std::array<T, CSRIndices::size> &values)
      : values(values) {}

  CompiledSparseMatrix(const std::vector<T> &values) : values{} {
    auto source = values.begin();
    for (T &value : this->values) {
      if (source == values.end()) {
        break;
      }
      value = *source;
      ++source;
    }
  }

#endif // BASE_MATRIX_USE_STD_VECTOR_

  /* Copy Constructor */
  CompiledSparseMatrix(
      const CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> &other)
      : values(other.values) {}

  CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> &operator=(
      const CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> &other) {
    if (this != &other) {
      this->values = other.values;
    }
    return *this;
  }

  /* Move Constructor */
  CompiledSparseMatrix(
      CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> &&other) noexcept
      : values(std::move(other.values)) {}

  CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> &operator=(
      CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> &&other) noexcept {
    if (this != &other) {
      this->values = std::move(other.values);
    }
    return *this;
  }

  /* Function */

  /**
   * @brief Provides access to the element at the specified index in the matrix
   * values.
   *
   * @param index The position of the element to access.
   * @return Reference to the element of type T at the given index.
   */
  T &operator[](std::size_t index) { return this->values[index]; }

  /**
   * @brief Provides constant access to the element at the specified index in
   * the matrix values.
   *
   * @param index The position of the element to access.
   * @return Constant reference to the element of type T at the given index.
   */
  const T &operator[](std::size_t index) const { return this->values[index]; }

  /**
   * @brief Creates a CompiledSparseMatrix where all elements are initialized to
   * the given value.
   *
   * This static inline function constructs and returns a CompiledSparseMatrix
   * object with all entries set to the specified value. The size of the
   * underlying storage is determined by the number of non-zero elements as
   * indicated by CSRPointers::list[M].
   *
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of columns in the matrix.
   * @tparam N            The number of rows in the matrix.
   * @tparam CSRIndices   The type representing row indices.
   * @tparam CSRPointers  The type representing row pointers.
   * @param value         The value to initialize all elements of the matrix
   * with.
   * @return CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers>
   *         A sparse matrix with all elements set to the specified value.
   */
  /* Compile-time full via template metaprogramming */

  // when I_idx > 0
  template <typename U, std::size_t O, std::size_t P, typename CI, typename CP,
            std::size_t I_idx>
  struct SparseMatrixFull {
    static void compute(CompiledSparseMatrix<U, O, P, CI, CP> &Full,
                        const U &value) {
      Full[I_idx] = value;
      SparseMatrixFull<U, O, P, CI, CP, I_idx - 1>::compute(Full, value);
    }
  };

  // recursion termination at index 0
  template <typename U, std::size_t O, std::size_t P, typename CI, typename CP>
  struct SparseMatrixFull<U, O, P, CI, CP, 0> {
    static void compute(CompiledSparseMatrix<U, O, P, CI, CP> &Full,
                        const U &value) {
      Full[0] = value;
    }
  };

  /**
   * @brief Fills the stored values of a compiled sparse matrix.
   */
  struct SharedFill {
    /**
     * @brief Assigns the same value to every occupied CSR slot in descending
     * storage order.
     *
     * @tparam U Element type.
     * @tparam O Number of output rows.
     * @tparam P Number of output columns.
     * @tparam CI CSR column-index type.
     * @tparam CP CSR row-pointer type.
     * @param out Sparse matrix whose stored values are filled.
     * @param value Value assigned to each stored element.
     */
    template <typename U, std::size_t O, std::size_t P, typename CI,
              typename CP>
    static void compute(CompiledSparseMatrix<U, O, P, CI, CP> &out,
                        const U &value) {
      IndexRange::apply<CP::list[O]>(
          [&](std::size_t i) { out.values[CP::list[O] - 1 - i] = value; });
    }
  };

  template <typename U, std::size_t O, std::size_t P, typename CI, typename CP>
  static inline void
  COMPILED_SPARSE_MATRIX_FULL(CompiledSparseMatrix<U, O, P, CI, CP> &Full,
                              const U &value) {
    using Kernel = typename std::conditional<
        CP::list[O] == 0 ||
            (IndexRange::UsePack<U>::value &&
             (O >= MIN_COMPILED_SPARSE_SHARED_EXTENT ||
              P >= MIN_COMPILED_SPARSE_SHARED_EXTENT ||
              CP::list[O] >= MIN_COMPILED_SPARSE_SHARED_ENTRIES)),
        SharedFill, SparseMatrixFull<U, O, P, CI, CP, CP::list[O] - 1>>::type;
    Kernel::compute(Full, value);
  }

  static inline CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers>
  full(const T &value) {
    CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> Full;
#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

    for (std::size_t i = 0; i < CSRPointers::list[M]; i++) {
      Full[i] = value;
    }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

    COMPILED_SPARSE_MATRIX_FULL<T, M, N, CSRIndices, CSRPointers>(Full, value);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

    return Full;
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
  inline void fill(const T &value) {

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

    for (std::size_t i = 0; i < CSRPointers::list[M]; i++) {
      this->values[i] = value;
    }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

    COMPILED_SPARSE_MATRIX_FULL<T, M, N, CSRIndices, CSRPointers>(*this, value);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_
  }

  /**
   * @brief Checks if the given column and row indices correspond to a non-zero
   * element in the sparse matrix.
   *
   * This function verifies whether the specified column and row indices are
   * valid and correspond to a non-zero element in the sparse matrix. It checks
   * the bounds of the indices and then iterates through the non-zero elements
   * of the specified row to find a match for the column index.
   *
   * @param row The zero-based row index to check (must be less than M).
   * @param col The zero-based column index to check (must be less than N).
   * @return true if the indices correspond to a non-zero element; false
   * otherwise.
   */
  bool is_valid_indices(const std::size_t &row, const std::size_t &col) const {
    if (row >= M || col >= N) {
      return false;
    }

    for (std::size_t j = 0; j < M; j++) {
      for (std::size_t k = CSRPointers::list[j]; k < CSRPointers::list[j + 1];
           k++) {
        if (row == j && col == CSRIndices::list[k]) {
          return true;
        }
      }
    }

    return false;
  }

  /**
   * @brief Retrieves the index of the value corresponding to the specified
   * column and row indices in the sparse matrix.
   *
   * This function checks if the provided column and row indices are valid and
   * correspond to a non-zero element in the sparse matrix. If valid, it
   * iterates through the non-zero elements of the specified row to find a match
   * for the column index and returns the corresponding value index. If the
   * indices are invalid or do not correspond to a non-zero element, it returns
   * static_cast<std::size_t>(-1).
   *
   * @param col The zero-based column index (must be less than M).
   * @param row The zero-based row index (must be less than N).
   * @return std::size_t The index of the value in the sparse matrix if valid;
   * static_cast<std::size_t>(-1) otherwise.
   */
  std::size_t get_value_index(const std::size_t &row,
                              const std::size_t &col) const {
    if (row >= M || col >= N) {
      return static_cast<std::size_t>(-1);
    }

    for (std::size_t j = 0; j < M; j++) {
      for (std::size_t k = CSRPointers::list[j]; k < CSRPointers::list[j + 1];
           k++) {
        if (row == j && col == CSRIndices::list[k]) {
          return k;
        }
      }
    }

    return static_cast<std::size_t>(-1);
  }

  /* Constant */
  static constexpr std::size_t ROWS = M;
  static constexpr std::size_t COLS = N;

  /* Variable */
#ifdef BASE_MATRIX_USE_STD_VECTOR_
  std::vector<T> values;
#else  // BASE_MATRIX_USE_STD_VECTOR_
  std::array<T, CSRPointers::list[M]> values;
#endif // BASE_MATRIX_USE_STD_VECTOR_
};

/* Output dense matrix */
namespace OutputDenseMatrix {

/**
 * @brief Scatters stored CSR entries into a dense destination.
 */
struct Shared {
  /**
   * @brief Visits rows in reverse order and slots in ascending order, so the
   * last stored entry for a repeated column supplies its value.
   *
   * @tparam T Scalar type of the matrix or vector elements.
   * @tparam M Number of rows.
   * @tparam N Number of columns.
   * @tparam I CSR column-index type.
   * @tparam P CSR row-pointer type.
   * @param a Sparse input matrix.
   * @param out Dense destination, initially zero for a full sparse-to-dense
   * conversion.
   */
  template <typename T, std::size_t M, std::size_t N, typename I, typename P>
  static void compute(const CompiledSparseMatrix<T, M, N, I, P> &a,
                      Matrix<T, M, N> &out) {
    IndexRange::apply<M>([&](std::size_t i) {
      const auto row = M - 1 - i;
      IndexRange::apply_span<P::list[M]>(
          P::list[row], P::list[row + 1] - P::list[row], [&](std::size_t slot) {
            out.data[I::list[slot]][row] = a.values[slot];
          });
    });
  }
};

// Start < End (Core)
template <typename T, std::size_t M, std::size_t N, typename CSRIndices,
          typename CSRPointers, std::size_t J, std::size_t K, std::size_t Start,
          std::size_t End>
struct Loop {
  /**
   * @brief Core loop for computing the output dense matrix from a compiled
   * sparse matrix.
   *
   * This template struct recursively computes the values of the output dense
   * matrix by iterating over the non-zero elements of the compiled sparse
   * matrix.
   *
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices   The type representing row indices.
   * @tparam CSRPointers  The type representing row pointers.
   * @tparam J            Current row index in the output dense matrix.
   * @tparam K            Current column index in the output dense matrix.
   * @tparam Start        Starting index for the current row's non-zero
   * elements.
   * @tparam End          Ending index for the current row's non-zero elements.
   */
  static void
  compute(const CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> &mat,
          Matrix<T, M, N> &result) {

    result(J, CSRIndices::list[Start]) = mat.values[Start];
    Loop<T, M, N, CSRIndices, CSRPointers, J, K, Start + 1, End>::compute(
        mat, result);
  }
};

// Start == End (End of Core Loop)
template <typename T, std::size_t M, std::size_t N, typename CSRIndices,
          typename CSRPointers, std::size_t J, std::size_t K, std::size_t End>
struct Loop<T, M, N, CSRIndices, CSRPointers, J, K, End, End> {
  /**
   * @brief End of the core loop for computing the output dense matrix.
   *
   * This template struct represents the termination condition of the core loop
   * for computing the output dense matrix from a compiled sparse matrix.
   *
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices   The type representing row indices.
   * @tparam CSRPointers  The type representing row pointers.
   * @tparam J            Current row index in the output dense matrix.
   * @tparam K            Current column index in the output dense matrix.
   * @tparam End          Ending index for the current row's non-zero elements.
   */
  static void
  compute(const CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> &mat,
          Matrix<T, M, N> &result) {

    static_cast<void>(mat);
    static_cast<void>(result);
    // End of loop, do nothing
  }
};

// Pointer loop
template <typename T, std::size_t M, std::size_t N, typename CSRIndices,
          typename CSRPointers, std::size_t J, std::size_t K>
struct Core {
  /**
   * @brief Core loop for computing the output dense matrix from a compiled
   * sparse matrix.
   *
   * This template struct recursively computes the values of the output dense
   * matrix by iterating over the non-zero elements of the compiled sparse
   * matrix.
   *
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices   The type representing row indices.
   * @tparam CSRPointers  The type representing row pointers.
   * @tparam J            Current row index in the output dense matrix.
   * @tparam K            Current column index in the output dense matrix.
   */
  static void
  compute(const CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> &mat,
          Matrix<T, M, N> &result) {

    Loop<T, M, N, CSRIndices, CSRPointers, J, K, CSRPointers::list[J],
         CSRPointers::list[J + 1]>::compute(mat, result);
  }
};

// Column loop
template <typename T, std::size_t M, std::size_t N, typename CSRIndices,
          typename CSRPointers, std::size_t J>
struct Column {
  /**
   * @brief Column loop for computing the output dense matrix from a compiled
   * sparse matrix.
   *
   * This template struct recursively computes the values of the output dense
   * matrix by iterating over the cols of the compiled sparse matrix.
   *
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices   The type representing row indices.
   * @tparam CSRPointers  The type representing row pointers.
   * @tparam J            Current row index in the output dense matrix.
   */
  static void
  compute(const CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> &mat,
          Matrix<T, M, N> &result) {

    Core<T, M, N, CSRIndices, CSRPointers, J, 0>::compute(mat, result);
    Column<T, M, N, CSRIndices, CSRPointers, J - 1>::compute(mat, result);
  }
};

// End of column loop
template <typename T, std::size_t M, std::size_t N, typename CSRIndices,
          typename CSRPointers>
struct Column<T, M, N, CSRIndices, CSRPointers, 0> {
  /**
   * @brief End of the column loop for computing the output dense matrix.
   *
   * This template struct represents the termination condition of the column
   * loop for computing the output dense matrix from a compiled sparse matrix.
   *
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices   The type representing row indices.
   * @tparam CSRPointers  The type representing row pointers.
   */
  static void
  compute(const CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> &mat,
          Matrix<T, M, N> &result) {

    Core<T, M, N, CSRIndices, CSRPointers, 0, 0>::compute(mat, result);
  }
};

/**
 * @brief Computes the output dense matrix from a compiled sparse matrix.
 *
 * This function computes the output dense matrix by iterating over the
 * non-zero elements of the compiled sparse matrix and filling in the
 * corresponding entries in the result matrix.
 *
 * @tparam T            The type of the matrix elements.
 * @tparam M            The number of rows in the matrix.
 * @tparam N            The number of columns in the matrix.
 * @tparam CSRIndices   The type representing row indices.
 * @tparam CSRPointers  The type representing row pointers.
 * @param mat           The compiled sparse matrix to convert to dense format.
 * @param result        The resulting dense matrix to fill with computed values.
 */
template <typename T, std::size_t M, std::size_t N, typename CSRIndices,
          typename CSRPointers>
inline void
compute(const CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> &mat,
        Matrix<T, M, N> &result) {

  using Kernel = typename std::conditional<
      IndexRange::UsePack<T>::value &&
          (M >= MIN_COMPILED_SPARSE_SHARED_EXTENT ||
           N >= MIN_COMPILED_SPARSE_SHARED_EXTENT),
      Shared, Column<T, M, N, CSRIndices, CSRPointers, M - 1>>::type;
  Kernel::compute(mat, result);
}

} // namespace OutputDenseMatrix

/**
 * @brief Converts a compiled sparse matrix to a dense matrix.
 *
 * This function takes a compiled sparse matrix and converts it to a dense
 * matrix by iterating over the non-zero elements and filling in the
 * corresponding entries in the result matrix.
 *
 * @tparam T            The type of the matrix elements.
 * @tparam M            The number of rows in the matrix.
 * @tparam N            The number of columns in the matrix.
 * @tparam CSRIndices   The type representing row indices.
 * @tparam CSRPointers  The type representing row pointers.
 * @param mat           The compiled sparse matrix to convert to dense format.
 * @return Matrix<T, M, N> A dense matrix containing the values from the sparse
 * matrix.
 */
template <typename T, std::size_t M, std::size_t N, typename CSRIndices,
          typename CSRPointers>
inline Matrix<T, M, N> output_dense_matrix(
    const CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> &mat) {
  Matrix<T, M, N> result;

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  for (std::size_t j = 0; j < M; j++) {
    for (std::size_t k = CSRPointers::list[j]; k < CSRPointers::list[j + 1];
         k++) {
      result(j, CSRIndices::list[k]) = mat.values[k];
    }
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  OutputDenseMatrix::compute<T, M, N, CSRIndices, CSRPointers>(mat, result);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  return result;
}

/* Substitute Dense Matrix to Sparse Matrix */
namespace SubstituteDenseMatrixToSparseMatrix {

// when J_idx < N
template <typename T, std::size_t M, std::size_t N, typename CSRIndices_A,
          typename CSRPointers_A, std::size_t I, std::size_t J_idx>
struct Row {
  /**
   * @brief Recursive computation of a column in the sparse matrix.
   *
   * This template struct recursively computes the values of a specific column
   * in the sparse matrix by accessing the corresponding elements in the dense
   * matrix.
   *
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices_A The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers_A The type representing row pointers of the sparse
   * matrix.
   * @tparam I            Current row index in the sparse matrix.
   * @tparam J_idx        Current column index in the dense matrix.
   */
  static void
  compute(const Matrix<T, M, N> &A,
          CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &Y) {

    Y.values[I * N + J_idx] = A.template get<I, J_idx>();
    Row<T, M, N, CSRIndices_A, CSRPointers_A, I, J_idx - 1>::compute(A, Y);
  }
};

// column recursion termination
template <typename T, std::size_t M, std::size_t N, typename CSRIndices_A,
          typename CSRPointers_A, std::size_t I>
struct Row<T, M, N, CSRIndices_A, CSRPointers_A, I, 0> {
  /**
   * @brief Termination condition for the column computation.
   *
   * This template struct represents the termination condition of the column
   * computation, where J_idx is 0. It sets the first element of the column in
   * the sparse matrix.
   *
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices_A The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers_A The type representing row pointers of the sparse
   * matrix.
   * @tparam I            Current row index in the sparse matrix.
   */
  static void
  compute(const Matrix<T, M, N> &A,
          CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &Y) {

    Y.values[I * N] = A.template get<I, 0>();
  }
};

// when I_idx < M
template <typename T, std::size_t M, std::size_t N, typename CSRIndices_A,
          typename CSRPointers_A, std::size_t I_idx>
struct Column {
  /**
   * @brief Recursive computation of a row in the sparse matrix.
   *
   * This template struct recursively computes the values of a specific row in
   * the sparse matrix by accessing the corresponding elements in the dense
   * matrix.
   *
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices_A The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers_A The type representing row pointers of the sparse
   * matrix.
   * @tparam I_idx        Current row index in the sparse matrix.
   */
  static void
  compute(const Matrix<T, M, N> &A,
          CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &Y) {

    Row<T, M, N, CSRIndices_A, CSRPointers_A, I_idx, N - 1>::compute(A, Y);
    Column<T, M, N, CSRIndices_A, CSRPointers_A, I_idx - 1>::compute(A, Y);
  }
};

// row recursion termination
template <typename T, std::size_t M, std::size_t N, typename CSRIndices_A,
          typename CSRPointers_A>
struct Column<T, M, N, CSRIndices_A, CSRPointers_A, 0> {
  /**
   * @brief Termination condition for the row computation.
   *
   * This template struct represents the termination condition of the row
   * computation, where I_idx is 0. It computes the last column of the sparse
   * matrix.
   *
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices_A The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers_A The type representing row pointers of the sparse
   * matrix.
   */
  static void
  compute(const Matrix<T, M, N> &A,
          CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &Y) {
    Row<T, M, N, CSRIndices_A, CSRPointers_A, 0, N - 1>::compute(A, Y);
  }
};

/**
 * @brief Computes the sparse matrix from a dense matrix.
 *
 * This function computes the sparse matrix by iterating over the cols and
 * rows of the dense matrix and filling in the corresponding entries in the
 * sparse matrix.
 *
 * @tparam T            The type of the matrix elements.
 * @tparam M            The number of rows in the matrix.
 * @tparam N            The number of columns in the matrix.
 * @tparam CSRIndices_A The type representing row indices of the sparse
 * matrix.
 * @tparam CSRPointers_A The type representing row pointers of the sparse
 * matrix.
 * @param A             The dense matrix to convert to sparse format.
 * @param Y             The resulting sparse matrix to fill with computed
 * values.
 */
template <typename T, std::size_t M, std::size_t N, typename CSRIndices_A,
          typename CSRPointers_A>
static inline void
compute(const Matrix<T, M, N> &A,
        CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &Y) {
  Column<T, M, N, CSRIndices_A, CSRPointers_A, M - 1>::compute(A, Y);
}

} // namespace SubstituteDenseMatrixToSparseMatrix

/**
 * @brief Creates a compiled sparse matrix from a dense matrix.
 *
 * This function constructs a compiled sparse matrix from a given dense matrix
 * by iterating over its elements and filling in the non-zero values in the
 * sparse matrix representation.
 *
 * @tparam T            The type of the matrix elements.
 * @tparam M            The number of rows in the matrix.
 * @tparam N            The number of columns in the matrix.
 * @param A             The dense matrix to convert to sparse format.
 * @return CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers>
 *         A sparse matrix representation of the input dense matrix.
 */
template <typename T, std::size_t M, std::size_t N>
inline auto create_compiled_sparse(const Matrix<T, M, N> &A)
    -> CompiledSparseMatrix<T, M, N, DenseMatrixCSRIndices<M, N>,
                            DenseMatrixCSRPointers<M, N>> {
  CompiledSparseMatrix<T, M, N, DenseMatrixCSRIndices<M, N>,
                       DenseMatrixCSRPointers<M, N>>
      Y;

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  std::size_t consecutive_index = 0;
  for (std::size_t i = 0; i < M; i++) {
    for (std::size_t j = 0; j < N; j++) {
      Y.values[consecutive_index] = A(i, j);
      consecutive_index++;
    }
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  SubstituteDenseMatrixToSparseMatrix::compute<
      T, M, N, DenseMatrixCSRIndices<M, N>, DenseMatrixCSRPointers<M, N>>(A, Y);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  return Y;
}

/* Create Sparse Matrix from Diag Matrix */
template <std::size_t M>
using DiagMatrixCSRIndices = typename TemplatesOperation::ToCSRIndices<
    TemplatesOperation::MatrixRowNumbers<M>>::type;

template <std::size_t M>
using DiagMatrixCSRPointers = typename TemplatesOperation::ToCSRIndices<
    TemplatesOperation::MatrixRowNumbers<(M + 1)>>::type;

/**
 * @brief Creates a compiled sparse matrix from a diagonal matrix.
 *
 * This function constructs a compiled sparse matrix from a given diagonal
 * matrix by copying the diagonal elements into the sparse matrix
 * representation.
 *
 * @tparam T            The type of the matrix elements.
 * @tparam M            The number of columns and rows in the diagonal matrix.
 * @param A             The diagonal matrix to convert to sparse format.
 * @return CompiledSparseMatrix<T, M, M, DiagMatrixCSRIndices<M>,
 *         DiagMatrixCSRPointers<M>>
 *         A sparse matrix representation of the input diagonal matrix.
 */
template <typename T, std::size_t M>
inline auto create_compiled_sparse(const DiagMatrix<T, M> &A)
    -> CompiledSparseMatrix<T, M, M, DiagMatrixCSRIndices<M>,
                            DiagMatrixCSRPointers<M>> {
  CompiledSparseMatrix<T, M, M, DiagMatrixCSRIndices<M>,
                       DiagMatrixCSRPointers<M>>
      Y;

  Y.values = A.data;

  return Y;
}

/* Create Compiled Sparse Matrix from SparseAvailable */

/**
 * @brief Creates a compiled sparse matrix from a sparse available type.
 *
 * This function constructs a compiled sparse matrix from a given sparse
 * available type, which contains the necessary information about the sparsity
 * pattern and the number of rows and cols.
 *
 * @tparam T            The type of the matrix elements.
 * @tparam SparseAvailable The type representing the sparsity pattern and size.
 * @param values        An initializer list of values to fill the sparse matrix.
 * @return CompiledSparseMatrix<T, SparseAvailable::number_of_rows,
 *         SparseAvailable::row_size,
 * CSRIndicesFromSparseAvailable<SparseAvailable>,
 *         CSRPointersFromSparseAvailable<SparseAvailable>>
 *         A sparse matrix representation of the input values.
 */
template <typename T, typename SparseAvailable>
inline auto create_compiled_sparse(std::initializer_list<T> values)
    -> CompiledSparseMatrix<T, SparseAvailable::number_of_rows,
                            SparseAvailable::row_size,
                            CSRIndicesFromSparseAvailable<SparseAvailable>,
                            CSRPointersFromSparseAvailable<SparseAvailable>> {
  CompiledSparseMatrix<T, SparseAvailable::number_of_rows,
                       SparseAvailable::row_size,
                       CSRIndicesFromSparseAvailable<SparseAvailable>,
                       CSRPointersFromSparseAvailable<SparseAvailable>>
      Y;

  // The input must contain at least
  // CSRIndicesFromSparseAvailable<SparseAvailable>::size values.
  for (std::size_t i = 0;
       i < CSRIndicesFromSparseAvailable<SparseAvailable>::size; ++i) {
    Y.values[i] = values.begin()[i];
  }

  return Y;
}

/**
 * @brief Compile-time lookup for fixed sparse matrix coordinates.
 *
 * Search positions are constexpr function arguments, so a row search does not
 * instantiate one helper class per entry. Balanced recursion also supports rows
 * longer than the compiler's default constexpr recursion limit. Access helpers
 * receive the resulting positions as template arguments; no search runs when
 * reading or writing the matrix values.
 */
namespace StaticSparseLookup {

constexpr std::size_t missing = static_cast<std::size_t>(-1);

template <typename Indices>
constexpr std::size_t first(std::size_t column, std::size_t begin,
                            std::size_t end);

template <typename Indices>
constexpr std::size_t last(std::size_t column, std::size_t begin,
                           std::size_t end);

/**
 * @brief Search the second half only when the first searched half has no match.
 */
template <typename Indices>
constexpr std::size_t first_or_search(std::size_t position, std::size_t column,
                                      std::size_t begin, std::size_t end) {
  return position != missing ? position : first<Indices>(column, begin, end);
}

/**
 * @brief Search the first half only when the second searched half has no match.
 */
template <typename Indices>
constexpr std::size_t last_or_search(std::size_t position, std::size_t column,
                                     std::size_t begin, std::size_t end) {
  return position != missing ? position : last<Indices>(column, begin, end);
}

/**
 * @brief Search for the first occurrence of a column in a range of indices.
 */
template <typename Indices>
constexpr std::size_t first(std::size_t column, std::size_t begin,
                            std::size_t end) {
  return begin == end ? missing
         : end - begin == 1
             ? (Indices::list[begin] == column ? begin : missing)
             : first_or_search<Indices>(
                   first<Indices>(column, begin, begin + (end - begin) / 2),
                   column, begin + (end - begin) / 2, end);
}

/**
 * @brief Search for the last occurrence of a column in a range of indices.
 */
template <typename Indices>
constexpr std::size_t last(std::size_t column, std::size_t begin,
                           std::size_t end) {
  return begin == end ? missing
         : end - begin == 1
             ? (Indices::list[begin] == column ? begin : missing)
             : last_or_search<Indices>(
                   last<Indices>(column, begin + (end - begin) / 2, end),
                   column, begin, begin + (end - begin) / 2);
}

/**
 * @brief Recursive write operation for sparse matrix with potential duplicate
 * indices.
 *
 * This template struct splits the write operation into two halves to maintain
 * ascending write order when a low-level CSR descriptor contains repeated
 * indices.
 */
template <typename Indices, std::size_t Column, std::size_t Begin,
          std::size_t End,
          std::size_t First = first<Indices>(Column, Begin, End),
          std::size_t Last = last<Indices>(Column, Begin, End)>
struct Write {
  /**
   * @brief Apply the recursive write operation for the given matrix and value.
   */
  template <typename Matrix, typename T>
  static void apply(Matrix &matrix, const T &value) {
    constexpr std::size_t middle = First + (Last - First) / 2 + 1;
    Write<Indices, Column, First, middle, First,
          last<Indices>(Column, First, middle)>::apply(matrix, value);
    Write<Indices, Column, middle, Last + 1,
          first<Indices>(Column, middle, Last + 1), Last>::apply(matrix, value);
  }
};

template <typename Indices, std::size_t Column, std::size_t Begin,
          std::size_t End, std::size_t Position>
struct Write<Indices, Column, Begin, End, Position, Position> {
  /**
   * @brief Specialization for the case where the write position is known and
   * unique.
   */
  template <typename Matrix, typename T>
  static void apply(Matrix &matrix, const T &value) {
    matrix.values[Position] = value;
  }
};

template <typename Indices, std::size_t Column, std::size_t Begin,
          std::size_t End>
struct Write<Indices, Column, Begin, End, missing, missing> {
  /**
   * @brief Specialization for the case where the write position is missing.
   */
  template <typename Matrix, typename T>
  static void apply(Matrix &, const T &) {}
};

/**
 * @brief Read operation for sparse matrix with a known or missing position.
 */
template <std::size_t Position> struct Read {
  /**
   * @brief Apply the read operation for the given matrix and value.
   */
  template <typename Matrix, typename T>
  static void apply(const Matrix &matrix, T &value) {
    value = matrix.values[Position];
  }
};

template <> struct Read<missing> {
  /**
   * @brief Apply the read operation for the case where the read position is
   * missing.
   */
  template <typename Matrix, typename T>
  static void apply(const Matrix &, T &) {}
};

} // namespace StaticSparseLookup

/* Set Sparse Matrix Value */
namespace SetSparseMatrixValue {

// check if RowToSet == CSRIndices_A::list[K]
template <typename T, std::size_t M, std::size_t N, typename CSRIndices_A,
          typename CSRPointers_A, std::size_t K, std::size_t RowToGet_I>
struct CoreIf {
  /**
   * @brief Core conditional operation for setting sparse matrix value.
   *
   * This template struct checks if the current row index matches the specified
   * row index and sets the value accordingly.
   *
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices_A The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers_A The type representing row pointers of the sparse
   * matrix.
   * @tparam K            Current index in the row indices list.
   * @tparam RowToGet_I   The row index to check against.
   */
  static void
  compute(CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &A,
          const T &value) {
    /* Do nothing */
    static_cast<void>(A);
    static_cast<void>(value);
  }
};

template <typename T, std::size_t M, std::size_t N, typename CSRIndices_A,
          typename CSRPointers_A, std::size_t K>
struct CoreIf<T, M, N, CSRIndices_A, CSRPointers_A, K, 0> {
  /**
   * @brief Core conditional operation for setting sparse matrix value when
   * RowToSet == CSRIndices_A::list[K].
   *
   * This template struct sets the value in the sparse matrix if the current
   * row index matches the specified row index.
   *
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices_A The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers_A The type representing row pointers of the sparse
   * matrix.
   * @tparam K            Current index in the row indices list.
   */
  static void
  compute(CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &A,
          const T &value) {

    A.values[K] = value;
  }
};

// Core conditional operation for setting sparse matrix value
template <std::size_t ColumnToSet, std::size_t RowToSet, typename T,
          std::size_t M, std::size_t N, typename CSRIndices_A,
          typename CSRPointers_A, std::size_t J, std::size_t K, std::size_t L>
struct CoreConditional {
  /**
   * @brief Core conditional operation for setting sparse matrix value.
   *
   * This template struct checks if the current row index matches the specified
   * row index and sets the value accordingly.
   *
   * @tparam ColumnToSet  The column index to set.
   * @tparam RowToSet     The row index to check against.
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices_A The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers_A The type representing row pointers of the sparse
   * matrix.
   * @tparam J            Current index in the row indices list.
   * @tparam K            Current index in the row pointers list.
   * @tparam L            Difference between RowToSet and CSRIndices_A::list[K].
   */
  static void
  compute(CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &A,
          const T &value) {
    /* Do nothing */
    static_cast<void>(A);
    static_cast<void>(value);
  }
};

template <std::size_t ColumnToSet, std::size_t RowToSet, typename T,
          std::size_t M, std::size_t N, typename CSRIndices_A,
          typename CSRPointers_A, std::size_t J, std::size_t K>
struct CoreConditional<ColumnToSet, RowToSet, T, M, N, CSRIndices_A,
                       CSRPointers_A, J, K, 0> {
  /**
   * @brief Core conditional operation for setting sparse matrix value when
   * RowToSet == CSRIndices_A::list[K].
   *
   * This template struct sets the value in the sparse matrix if the current
   * row index matches the specified row index.
   *
   * @tparam ColumnToSet  The column index to set.
   * @tparam RowToSet     The row index to check against.
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices_A The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers_A The type representing row pointers of the sparse
   * matrix.
   * @tparam J            Current index in the row indices list.
   * @tparam K            Current index in the row pointers list.
   */
  static void
  compute(CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &A,
          const T &value) {

    CoreIf<T, M, N, CSRIndices_A, CSRPointers_A, K,
           (RowToSet - CSRIndices_A::list[K])>::compute(A, value);
  }
};

// Core inner loop for setting sparse matrix value
template <std::size_t ColumnToSet, std::size_t RowToSet, typename T,
          std::size_t M, std::size_t N, typename CSRIndices_A,
          typename CSRPointers_A, std::size_t J, std::size_t K,
          std::size_t K_End>
struct InnerLoop {
  /**
   * @brief Core inner loop for setting sparse matrix value.
   *
   * This template struct iterates over the non-zero elements of the sparse
   * matrix and sets the value at the specified column and row index.
   *
   * @tparam ColumnToSet  The column index to set.
   * @tparam RowToSet     The row index to check against.
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices_A The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers_A The type representing row pointers of the sparse
   * matrix.
   * @tparam J            Current index in the row indices list.
   * @tparam K            Current index in the row pointers list.
   * @tparam K_End        Ending index for the current row's non-zero elements.
   */
  static void
  compute(CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &A,
          const T &value) {

    CoreConditional<ColumnToSet, RowToSet, T, M, N, CSRIndices_A, CSRPointers_A,
                    J, K, (RowToSet - CSRIndices_A::list[K])>::compute(A,
                                                                       value);

    InnerLoop<ColumnToSet, RowToSet, T, M, N, CSRIndices_A, CSRPointers_A, J,
              (K + 1), (K_End - 1)>::compute(A, value);
  }
};

// End of inner loop
template <std::size_t ColumnToSet, std::size_t RowToSet, typename T,
          std::size_t M, std::size_t N, typename CSRIndices_A,
          typename CSRPointers_A, std::size_t J, std::size_t K>
struct InnerLoop<ColumnToSet, RowToSet, T, M, N, CSRIndices_A, CSRPointers_A, J,
                 K, 0> {
  /**
   * @brief End of the inner loop for setting sparse matrix value.
   *
   * This template struct represents the termination condition of the inner
   * loop for setting sparse matrix value, where K_End is 0. It does nothing
   * as there are no more elements to process.
   *
   * @tparam ColumnToSet  The column index to set.
   * @tparam RowToSet     The row index to check against.
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices_A The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers_A The type representing row pointers of the sparse
   * matrix.
   * @tparam J            Current index in the row indices list.
   * @tparam K            Current index in the row pointers list.
   */
  static void
  compute(CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &A,
          const T &value) {
    static_cast<void>(A);
    static_cast<void>(value);
    // End of inner loop, do nothing
  }
};

// Conditional operation for ColumnSet != J
template <std::size_t ColumnToSet, std::size_t RowToSet, typename T,
          std::size_t M, std::size_t N, typename CSRIndices_A,
          typename CSRPointers_A, std::size_t C_J, std::size_t J,
          std::size_t J_End>
struct OuterConditional {
  /**
   * @brief Conditional operation for setting sparse matrix value.
   *
   * This template struct checks if the current column index matches the
   * specified column index and performs the necessary operations accordingly.
   *
   * @tparam ColumnToSet  The column index to set.
   * @tparam RowToSet     The row index to check against.
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices_A The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers_A The type representing row pointers of the sparse
   * matrix.
   * @tparam C_J          Current column index in the output dense matrix.
   * @tparam J            Current row index in the output dense matrix.
   * @tparam J_End        Ending index for the current row's non-zero elements.
   */
  static void
  compute(CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &A,
          const T &value) {
    static_cast<void>(A);
    static_cast<void>(value);
    // End of conditional operation, do nothing
  }
};

// Conditional operation for ColumnSet == J
template <std::size_t ColumnToSet, std::size_t RowToSet, typename T,
          std::size_t M, std::size_t N, typename CSRIndices_A,
          typename CSRPointers_A, std::size_t J, std::size_t J_End>
struct OuterConditional<ColumnToSet, RowToSet, T, M, N, CSRIndices_A,
                        CSRPointers_A, 0, J, J_End> {
  /**
   * @brief Conditional operation for setting sparse matrix value when
   * ColumnToSet == J.
   *
   * This template struct sets the value in the sparse matrix if the current
   * column index matches the specified column index.
   *
   * @tparam ColumnToSet  The column index to set.
   * @tparam RowToSet     The row index to check against.
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices_A The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers_A The type representing row pointers of the sparse
   * matrix.
   * @tparam J            Current row index in the output dense matrix.
   * @tparam J_End        Ending index for the current row's non-zero elements.
   */
  static void
  compute(CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &A,
          const T &value) {

    InnerLoop<ColumnToSet, RowToSet, T, M, N, CSRIndices_A, CSRPointers_A, J,
              CSRPointers_A::list[J],
              (CSRPointers_A::list[J + 1] -
               CSRPointers_A::list[J])>::compute(A, value);
  }
};

// Core outer loop for setting sparse matrix value
template <std::size_t ColumnToSet, std::size_t RowToSet, typename T,
          std::size_t M, std::size_t N, typename CSRIndices_A,
          typename CSRPointers_A, std::size_t J, std::size_t J_End>
struct OuterLoop {
  /**
   * @brief Core outer loop for setting sparse matrix value.
   *
   * This template struct iterates over the rows of the sparse matrix and
   * performs the necessary operations to set the value at the specified column
   * and row index.
   *
   * @tparam ColumnToSet  The column index to set.
   * @tparam RowToSet     The row index to check against.
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices_A The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers_A The type representing row pointers of the sparse
   * matrix.
   * @tparam J            Current index in the row indices list.
   * @tparam J_End        Ending index for the current row's non-zero elements.
   */
  static void
  compute(CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &A,
          const T &value) {

    OuterConditional<ColumnToSet, RowToSet, T, M, N, CSRIndices_A,
                     CSRPointers_A, (ColumnToSet - J), J,
                     J_End>::compute(A, value);

    OuterLoop<ColumnToSet, RowToSet, T, M, N, CSRIndices_A, CSRPointers_A,
              (J + 1), (J_End - 1)>::compute(A, value);
  }
};

// End of outer loop
template <std::size_t ColumnToSet, std::size_t RowToSet, typename T,
          std::size_t M, std::size_t N, typename CSRIndices_A,
          typename CSRPointers_A, std::size_t J>
struct OuterLoop<ColumnToSet, RowToSet, T, M, N, CSRIndices_A, CSRPointers_A, J,
                 0> {
  /**
   * @brief End of the outer loop for setting sparse matrix value.
   *
   * This template struct represents the termination condition of the outer
   * loop for setting sparse matrix value, where J_End is 0. It does nothing as
   * there are no more rows to process.
   *
   * @tparam ColumnToSet  The column index to set.
   * @tparam RowToSet     The row index to check against.
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices_A The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers_A The type representing row pointers of the sparse
   * matrix.
   * @tparam J            Current index in the row indices list.
   */
  static void
  compute(CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &A,
          const T &value) {
    static_cast<void>(A);
    static_cast<void>(value);
    // End of outer loop, do nothing
  }
};

/**
 * @brief Computes the sparse matrix value at a specific column and row index.
 *
 * This function sets the value at the specified column and row index in the
 * sparse matrix by iterating over the non-zero elements and updating the
 * corresponding entry.
 *
 * @tparam ColumnToSet  The column index to set.
 * @tparam RowToSet     The row index to check against.
 * @tparam T            The type of the matrix elements.
 * @tparam M            The number of rows in the matrix.
 * @tparam N            The number of columns in the matrix.
 * @tparam CSRIndices_A The type representing row indices of the sparse
 * matrix.
 * @tparam CSRPointers_A The type representing row pointers of the sparse
 * matrix.
 * @param A             The sparse matrix to update.
 * @param value         The value to set at the specified column and row index.
 */
template <std::size_t ColumnToSet, std::size_t RowToSet, typename T,
          std::size_t M, std::size_t N, typename CSRIndices_A,
          typename CSRPointers_A>
inline void
compute(CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &A,
        const T &value) {

  OuterLoop<ColumnToSet, RowToSet, T, M, N, CSRIndices_A, CSRPointers_A, 0,
            M>::compute(A, value);
}

} // namespace SetSparseMatrixValue

/**
 * @brief Sets a value in the sparse matrix at a specific column and row index.
 *
 * This function updates the value at the specified column and row index in the
 * sparse matrix. The default implementation resolves matching CSR positions at
 * compile time and writes them directly. Absent coordinates are unchanged.
 *
 * @tparam ColumnToSet  The column index to set.
 * @tparam RowToSet     The row index to check against.
 * @tparam T            The type of the matrix elements.
 * @tparam M            The number of rows in the matrix.
 * @tparam N            The number of columns in the matrix.
 * @tparam CSRIndices_A The type representing row indices of the sparse
 * matrix.
 * @tparam CSRPointers_A The type representing row pointers of the sparse
 * matrix.
 * @param A             The sparse matrix to update.
 * @param value         The value to set at the specified column and row index.
 */
template <std::size_t ColumnToSet, std::size_t RowToSet, typename T,
          std::size_t M, std::size_t N, typename CSRIndices_A,
          typename CSRPointers_A>
inline void set_sparse_matrix_value(
    CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &A,
    const T &value) {
  static_assert(ColumnToSet < M, "Column number must be less than M");
  static_assert(RowToSet < N, "Row number must be less than N");

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  for (std::size_t j = 0; j < M; ++j) {
    if (ColumnToSet == j) {

      for (std::size_t k = CSRPointers_A::list[j];
           k < CSRPointers_A::list[j + 1]; ++k) {
        if (RowToSet == CSRIndices_A::list[k]) {

          A.values[k] = value;
        }
      }
    }
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  StaticSparseLookup::Write<CSRIndices_A, RowToSet,
                            CSRPointers_A::list[ColumnToSet],
                            CSRPointers_A::list[ColumnToSet + 1]>::apply(A,
                                                                         value);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_
}

/* Set Sparse Matrix each element values */

/**
 * @brief Sets the value of a specific element in the sparse matrix.
 *
 * This function updates the value at the specified element index in the sparse
 * matrix. It uses a static assertion to ensure that the element index is valid
 * and then sets the value at that index.
 *
 * @tparam ElementToSet The index of the element to set.
 * @tparam T            The type of the matrix elements.
 * @tparam M            The number of rows in the matrix.
 * @tparam N            The number of columns in the matrix.
 * @tparam CSRIndices_A The type representing row indices of the sparse
 * matrix.
 * @tparam CSRPointers_A The type representing row pointers of the sparse
 * matrix.
 * @param A             The sparse matrix to update.
 * @param value         The value to set at the specified element index.
 */
template <std::size_t ElementToSet, typename T, std::size_t M, std::size_t N,
          typename CSRIndices_A, typename CSRPointers_A>
inline void set_sparse_matrix_element_value(
    CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &A,
    const T &value) {

  static_assert(ElementToSet < CSRPointers_A::list[M],
                "Element number must be less than CSRPointers::list[M]");

  A.values[ElementToSet] = value;
}

/* Get Sparse Matrix Value */
namespace GetSparseMatrixValue {

// check if RowToGet == CSRIndices_A::list[K]
template <typename T, std::size_t M, std::size_t N, typename CSRIndices_A,
          typename CSRPointers_A, std::size_t K, std::size_t RowToGet_I>
struct CoreIf {
  /**
   * @brief Core conditional operation for getting sparse matrix value.
   *
   * This template struct checks if the current row index matches the specified
   * row index and retrieves the value accordingly.
   *
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices_A The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers_A The type representing row pointers of the sparse
   * matrix.
   * @tparam K            Current index in the row indices list.
   * @tparam RowToGet_I   The row index to check against.
   */
  static void
  compute(const CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &A,
          T &value) {
    /* Do nothing */
    static_cast<void>(A);
    static_cast<void>(value);
  }
};

template <typename T, std::size_t M, std::size_t N, typename CSRIndices_A,
          typename CSRPointers_A, std::size_t K>
struct CoreIf<T, M, N, CSRIndices_A, CSRPointers_A, K, 0> {
  /**
   * @brief Core conditional operation for getting sparse matrix value when
   * RowToGet == CSRIndices_A::list[K].
   *
   * This template struct retrieves the value from the sparse matrix if the
   * current row index matches the specified row index.
   *
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices_A The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers_A The type representing row pointers of the sparse
   * matrix.
   * @tparam K            Current index in the row indices list.
   */
  static void
  compute(const CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &A,
          T &value) {

    value = A.values[K];
  }
};

// Core conditional operation for setting sparse matrix value
template <std::size_t ColumnToGet, std::size_t RowToGet, typename T,
          std::size_t M, std::size_t N, typename CSRIndices_A,
          typename CSRPointers_A, std::size_t J, std::size_t K, std::size_t L>
struct CoreConditional {
  /**
   * @brief Core conditional operation for getting sparse matrix value.
   *
   * This template struct checks if the current row index matches the specified
   * row index and retrieves the value accordingly.
   *
   * @tparam ColumnToGet  The column index to get.
   * @tparam RowToGet     The row index to check against.
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices_A The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers_A The type representing row pointers of the sparse
   * matrix.
   * @tparam J            Current index in the row indices list.
   * @tparam K            Current index in the row pointers list.
   * @tparam L            Difference between RowToGet and CSRIndices_A::list[K].
   */
  static void
  compute(const CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &A,
          T &value) {
    /* Do nothing */
    static_cast<void>(A);
    static_cast<void>(value);
  }
};

template <std::size_t ColumnToGet, std::size_t RowToGet, typename T,
          std::size_t M, std::size_t N, typename CSRIndices_A,
          typename CSRPointers_A, std::size_t J, std::size_t K>
struct CoreConditional<ColumnToGet, RowToGet, T, M, N, CSRIndices_A,
                       CSRPointers_A, J, K, 0> {
  /**
   * @brief Core conditional operation for getting sparse matrix value when
   * RowToGet == CSRIndices_A::list[K].
   *
   * This template struct retrieves the value from the sparse matrix if the
   * current row index matches the specified row index.
   *
   * @tparam ColumnToGet  The column index to get.
   * @tparam RowToGet     The row index to check against.
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices_A The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers_A The type representing row pointers of the sparse
   * matrix.
   * @tparam J            Current index in the row indices list.
   * @tparam K            Current index in the row pointers list.
   */
  static void
  compute(const CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &A,
          T &value) {

    CoreIf<T, M, N, CSRIndices_A, CSRPointers_A, K,
           (RowToGet - CSRIndices_A::list[K])>::compute(A, value);
  }
};

// Core inner loop for setting sparse matrix value
template <std::size_t ColumnToGet, std::size_t RowToGet, typename T,
          std::size_t M, std::size_t N, typename CSRIndices_A,
          typename CSRPointers_A, std::size_t J, std::size_t K,
          std::size_t K_End>
struct InnerLoop {
  /**
   * @brief Core inner loop for getting sparse matrix value.
   *
   * This template struct iterates over the non-zero elements of the sparse
   * matrix and retrieves the value at the specified column and row index.
   *
   * @tparam ColumnToGet  The column index to get.
   * @tparam RowToGet     The row index to check against.
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices_A The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers_A The type representing row pointers of the sparse
   * matrix.
   * @tparam J            Current index in the row indices list.
   * @tparam K            Current index in the row pointers list.
   * @tparam K_End        Ending index for the current row's non-zero elements.
   */
  static void
  compute(const CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &A,
          T &value) {

    CoreConditional<ColumnToGet, RowToGet, T, M, N, CSRIndices_A, CSRPointers_A,
                    J, K, (RowToGet - CSRIndices_A::list[K])>::compute(A,
                                                                       value);

    InnerLoop<ColumnToGet, RowToGet, T, M, N, CSRIndices_A, CSRPointers_A, J,
              (K + 1), (K_End - 1)>::compute(A, value);
  }
};

// End of inner loop
template <std::size_t ColumnToGet, std::size_t RowToGet, typename T,
          std::size_t M, std::size_t N, typename CSRIndices_A,
          typename CSRPointers_A, std::size_t J, std::size_t K>
struct InnerLoop<ColumnToGet, RowToGet, T, M, N, CSRIndices_A, CSRPointers_A, J,
                 K, 0> {
  /**
   * @brief End of the inner loop for getting sparse matrix value.
   *
   * This template struct represents the termination condition of the inner
   * loop for getting sparse matrix value, where K_End is 0. It does nothing
   * as there are no more elements to process.
   *
   * @tparam ColumnToGet  The column index to get.
   * @tparam RowToGet     The row index to check against.
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices_A The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers_A The type representing row pointers of the sparse
   * matrix.
   * @tparam J            Current index in the row indices list.
   * @tparam K            Current index in the row pointers list.
   */
  static void
  compute(const CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &A,
          T &value) {
    static_cast<void>(A);
    static_cast<void>(value);
    // End of inner loop, do nothing
  }
};

// Conditional operation for ColumnGet != J
template <std::size_t ColumnToGet, std::size_t RowToGet, typename T,
          std::size_t M, std::size_t N, typename CSRIndices_A,
          typename CSRPointers_A, std::size_t C_J, std::size_t J,
          std::size_t J_End>
struct OuterConditional {
  /**
   * @brief Conditional operation for getting sparse matrix value.
   *
   * This template struct checks if the current column index matches the
   * specified column index and performs the necessary operations accordingly.
   *
   * @tparam ColumnToGet  The column index to get.
   * @tparam RowToGet     The row index to check against.
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices_A The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers_A The type representing row pointers of the sparse
   * matrix.
   * @tparam C_J          Current column index in the output dense matrix.
   * @tparam J            Current row index in the output dense matrix.
   * @tparam J_End        Ending index for the current row's non-zero elements.
   */
  static void
  compute(const CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &A,
          T &value) {
    static_cast<void>(A);
    static_cast<void>(value);
    // End of conditional operation, do nothing
  }
};

// Conditional operation for ColumnGet == J
template <std::size_t ColumnToGet, std::size_t RowToGet, typename T,
          std::size_t M, std::size_t N, typename CSRIndices_A,
          typename CSRPointers_A, std::size_t J, std::size_t J_End>
struct OuterConditional<ColumnToGet, RowToGet, T, M, N, CSRIndices_A,
                        CSRPointers_A, 0, J, J_End> {
  /**
   * @brief Conditional operation for getting sparse matrix value when
   * ColumnToGet == J.
   *
   * This template struct retrieves the value from the sparse matrix if the
   * current column index matches the specified column index.
   *
   * @tparam ColumnToGet  The column index to get.
   * @tparam RowToGet     The row index to check against.
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices_A The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers_A The type representing row pointers of the sparse
   * matrix.
   * @tparam J            Current row index in the output dense matrix.
   * @tparam J_End        Ending index for the current row's non-zero elements.
   */
  static void
  compute(const CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &A,
          T &value) {

    InnerLoop<ColumnToGet, RowToGet, T, M, N, CSRIndices_A, CSRPointers_A, J,
              CSRPointers_A::list[J],
              (CSRPointers_A::list[J + 1] -
               CSRPointers_A::list[J])>::compute(A, value);
  }
};

// Core outer loop for setting sparse matrix value
template <std::size_t ColumnToGet, std::size_t RowToGet, typename T,
          std::size_t M, std::size_t N, typename CSRIndices_A,
          typename CSRPointers_A, std::size_t J, std::size_t J_End>
struct OuterLoop {
  /**
   * @brief Core outer loop for getting sparse matrix value.
   *
   * This template struct iterates over the rows of the sparse matrix and
   * performs the necessary operations to retrieve the value at the specified
   * column and row index.
   *
   * @tparam ColumnToGet  The column index to get.
   * @tparam RowToGet     The row index to check against.
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices_A The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers_A The type representing row pointers of the sparse
   * matrix.
   * @tparam J            Current index in the row indices list.
   * @tparam J_End        Ending index for the current row's non-zero elements.
   */
  static void
  compute(const CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &A,
          T &value) {

    OuterConditional<ColumnToGet, RowToGet, T, M, N, CSRIndices_A,
                     CSRPointers_A, (ColumnToGet - J), J,
                     J_End>::compute(A, value);

    OuterLoop<ColumnToGet, RowToGet, T, M, N, CSRIndices_A, CSRPointers_A,
              (J + 1), (J_End - 1)>::compute(A, value);
  }
};

// End of outer loop
template <std::size_t ColumnToGet, std::size_t RowToGet, typename T,
          std::size_t M, std::size_t N, typename CSRIndices_A,
          typename CSRPointers_A, std::size_t J>
struct OuterLoop<ColumnToGet, RowToGet, T, M, N, CSRIndices_A, CSRPointers_A, J,
                 0> {
  /**
   * @brief End of the outer loop for getting sparse matrix value.
   *
   * This template struct represents the termination condition of the outer
   * loop for getting sparse matrix value, where J_End is 0. It does nothing as
   * there are no more rows to process.
   *
   * @tparam ColumnToGet  The column index to get.
   * @tparam RowToGet     The row index to check against.
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices_A The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers_A The type representing row pointers of the sparse
   * matrix.
   * @tparam J            Current index in the row indices list.
   */
  static void
  compute(const CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &A,
          T &value) {
    static_cast<void>(A);
    static_cast<void>(value);
    // End of outer loop, do nothing
  }
};

/**
 * @brief Computes the sparse matrix value at a specific column and row index.
 *
 * This function retrieves the value at the specified column and row index in
 * the sparse matrix by iterating over the non-zero elements and returning the
 * corresponding entry.
 *
 * @tparam ColumnToGet  The column index to get.
 * @tparam RowToGet     The row index to check against.
 * @tparam T            The type of the matrix elements.
 * @tparam M            The number of rows in the matrix.
 * @tparam N            The number of columns in the matrix.
 * @tparam CSRIndices_A The type representing row indices of the sparse
 * matrix.
 * @tparam CSRPointers_A The type representing row pointers of the sparse
 * matrix.
 * @param A             The sparse matrix to query.
 * @param value         Reference to store the retrieved value.
 */
template <std::size_t ColumnToGet, std::size_t RowToGet, typename T,
          std::size_t M, std::size_t N, typename CSRIndices_A,
          typename CSRPointers_A>
inline void
compute(const CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &A,
        T &value) {
  OuterLoop<ColumnToGet, RowToGet, T, M, N, CSRIndices_A, CSRPointers_A, 0,
            M>::compute(A, value);
}

} // namespace GetSparseMatrixValue

/**
 * @brief Retrieves the value at a specific column and row index in the sparse
 * matrix.
 *
 * The default implementation resolves the CSR position at compile time and
 * reads it directly. It returns zero for absent coordinates and the last
 * matching value when a low-level CSR descriptor contains duplicate indices.
 *
 * @tparam ColumnToGet  The column index to get.
 * @tparam RowToGet     The row index to check against.
 * @tparam T            The type of the matrix elements.
 * @tparam M            The number of rows in the matrix.
 * @tparam N            The number of columns in the matrix.
 * @tparam CSRIndices_A The type representing row indices of the sparse
 * matrix.
 * @tparam CSRPointers_A The type representing row pointers of the sparse
 * matrix.
 * @param A             The sparse matrix to query.
 * @return The value at the specified column and row index, or zero if not
 * found.
 */
template <std::size_t ColumnToGet, std::size_t RowToGet, typename T,
          std::size_t M, std::size_t N, typename CSRIndices_A,
          typename CSRPointers_A>
inline T get_sparse_matrix_value(
    const CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &A) {
  static_assert(ColumnToGet < M, "Column number must be less than M");
  static_assert(RowToGet < N, "Row number must be less than N");

  T value = static_cast<T>(0);

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  for (std::size_t j = 0; j < M; ++j) {
    if (ColumnToGet == j) {

      for (std::size_t k = CSRPointers_A::list[j];
           k < CSRPointers_A::list[j + 1]; ++k) {
        if (RowToGet == CSRIndices_A::list[k]) {

          value = A.values[k];
        }
      }
    }
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  constexpr std::size_t position = StaticSparseLookup::last<CSRIndices_A>(
      RowToGet, CSRPointers_A::list[ColumnToGet],
      CSRPointers_A::list[ColumnToGet + 1]);
  StaticSparseLookup::Read<position>::apply(A, value);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  return value;
}

/* Get Sparse Matrix each element values */

/**
 * @brief Retrieves the value of a specific element in the sparse matrix.
 *
 * This function returns the value at the specified element index in the sparse
 * matrix. It uses a static assertion to ensure that the element index is valid.
 *
 * @tparam ElementToGet The index of the element to get.
 * @tparam T            The type of the matrix elements.
 * @tparam M            The number of rows in the matrix.
 * @tparam N            The number of columns in the matrix.
 * @tparam CSRIndices_A The type representing row indices of the sparse
 * matrix.
 * @tparam CSRPointers_A The type representing row pointers of the sparse
 * matrix.
 * @param A             The sparse matrix to query.
 * @return The value at the specified element index.
 */
template <std::size_t ElementToGet, typename T, std::size_t M, std::size_t N,
          typename CSRIndices_A, typename CSRPointers_A>
inline T get_sparse_matrix_element_value(
    const CompiledSparseMatrix<T, M, N, CSRIndices_A, CSRPointers_A> &A) {
  static_assert(ElementToGet < CSRPointers_A::list[M],
                "Element number must be less than CSRPointers::list[M]");

  return A.values[ElementToGet];
}

/* Output transpose matrix */
namespace OutputTransposeMatrix {

// Start < End (Core)
template <typename T, std::size_t M, std::size_t N, typename CSRIndices,
          typename CSRPointers, typename Result_Type, std::size_t J,
          std::size_t K, std::size_t Start, std::size_t End>
struct OutputTransposeMatrixLoop {
  /**
   * @brief Core loop for outputting the transpose of a sparse matrix.
   *
   * This template struct iterates over the non-zero elements of the sparse
   * matrix and sets the corresponding values in the result matrix.
   *
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices   The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers  The type representing row pointers of the sparse
   * matrix.
   * @tparam Result_Type  The type of the result matrix.
   * @tparam J            Current index in the row indices list.
   * @tparam K            Current index in the row pointers list.
   * @tparam Start        Starting index for the current row's non-zero
   * elements.
   * @tparam End          Ending index for the current row's non-zero elements.
   */
  static void
  compute(const CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> &mat,
          Result_Type &result) {

    set_sparse_matrix_value<CSRIndices::list[Start], J>(result,
                                                        mat.values[Start]);
    OutputTransposeMatrixLoop<T, M, N, CSRIndices, CSRPointers, Result_Type, J,
                              K, Start + 1, End>::compute(mat, result);
  }
};

// Start == End (End of Core Loop)
template <typename T, std::size_t M, std::size_t N, typename CSRIndices,
          typename CSRPointers, typename Result_Type, std::size_t J,
          std::size_t K, std::size_t End>
struct OutputTransposeMatrixLoop<T, M, N, CSRIndices, CSRPointers, Result_Type,
                                 J, K, End, End> {
  /**
   * @brief End of the core loop for outputting the transpose of a sparse
   * matrix.
   *
   * This template struct represents the termination condition of the core loop
   * for outputting the transpose of a sparse matrix, where Start == End. It
   * does nothing as there are no more elements to process.
   *
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices   The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers  The type representing row pointers of the sparse
   * matrix.
   * @tparam Result_Type  The type of the result matrix.
   * @tparam J            Current index in the row indices list.
   * @tparam K            Current index in the row pointers list.
   */
  static void
  compute(const CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> &mat,
          Result_Type &result) {
    static_cast<void>(mat);
    static_cast<void>(result);
    // End of loop, do nothing
  }
};

// Pointer loop
template <typename T, std::size_t M, std::size_t N, typename CSRIndices,
          typename CSRPointers, typename Result_Type, std::size_t J,
          std::size_t K>
struct OutputTransposeMatrixCore {
  /**
   * @brief Core loop for outputting the transpose of a sparse matrix.
   *
   * This template struct iterates over the cols of the sparse matrix and
   * processes the non-zero elements to set the corresponding values in the
   * result matrix.
   *
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices   The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers  The type representing row pointers of the sparse
   * matrix.
   * @tparam Result_Type  The type of the result matrix.
   * @tparam J            Current index in the row indices list.
   * @tparam K            Current index in the row pointers list.
   */
  static void
  compute(const CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> &mat,
          Result_Type &result) {

    OutputTransposeMatrixLoop<T, M, N, CSRIndices, CSRPointers, Result_Type, J,
                              K, CSRPointers::list[J],
                              CSRPointers::list[J + 1]>::compute(mat, result);
  }
};

// Column loop
template <typename T, std::size_t M, std::size_t N, typename CSRIndices,
          typename CSRPointers, typename Result_Type, std::size_t J>
struct OutputTransposeMatrixRow {
  /**
   * @brief Column loop for outputting the transpose of a sparse matrix.
   *
   * This template struct iterates over the cols of the sparse matrix and
   * processes each row to set the corresponding values in the result matrix.
   *
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices   The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers  The type representing row pointers of the sparse
   * matrix.
   * @tparam Result_Type  The type of the result matrix.
   * @tparam J            Current index in the row indices list.
   */
  static void
  compute(const CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> &mat,
          Result_Type &result) {

    OutputTransposeMatrixCore<T, M, N, CSRIndices, CSRPointers, Result_Type, J,
                              0>::compute(mat, result);
    OutputTransposeMatrixRow<T, M, N, CSRIndices, CSRPointers, Result_Type,
                             J - 1>::compute(mat, result);
  }
};

// End of column loop
template <typename T, std::size_t M, std::size_t N, typename CSRIndices,
          typename CSRPointers, typename Result_Type>
struct OutputTransposeMatrixRow<T, M, N, CSRIndices, CSRPointers, Result_Type,
                                0> {
  /**
   * @brief End of the column loop for outputting the transpose of a sparse
   * matrix.
   *
   * This template struct represents the termination condition of the column
   * loop for outputting the transpose of a sparse matrix, where J is 0. It does
   * nothing as there are no more cols to process.
   *
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices   The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers  The type representing row pointers of the sparse
   * matrix.
   * @tparam Result_Type  The type of the result matrix.
   */
  static void
  compute(const CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> &mat,
          Result_Type &result) {

    OutputTransposeMatrixCore<T, M, N, CSRIndices, CSRPointers, Result_Type, 0,
                              0>::compute(mat, result);
  }
};

/**
 * @brief Computes the transpose of a sparse matrix and stores it in the result
 * matrix.
 *
 * This function uses compile-time loops to iterate over the cols and non-zero
 * elements of the sparse matrix, setting the corresponding values in the
 * result matrix.
 *
 * @tparam T            The type of the matrix elements.
 * @tparam M            The number of rows in the matrix.
 * @tparam N            The number of columns in the matrix.
 * @tparam CSRIndices   The type representing row indices of the sparse
 * matrix.
 * @tparam CSRPointers  The type representing row pointers of the sparse
 * matrix.
 * @tparam Result_Type  The type of the result matrix.
 * @param mat           The sparse matrix to transpose.
 * @param result        Reference to store the transposed result.
 */
template <typename T, std::size_t M, std::size_t N, typename CSRIndices,
          typename CSRPointers, typename Result_Type>
inline void
compute(const CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> &mat,
        Result_Type &result) {

  OutputTransposeMatrixRow<T, M, N, CSRIndices, CSRPointers, Result_Type,
                           M - 1>::compute(mat, result);
}

} // namespace OutputTransposeMatrix

namespace CompiledSparseOperation {

template <typename T, std::size_t M, std::size_t N, typename CSRIndices,
          typename CSRPointers>
struct Transpose {

  using SparseAvailable_In =
      CreateSparseAvailableFromIndicesAndPointers<N, CSRIndices, CSRPointers>;

  using SparseAvailable_Out = SparseAvailableTranspose<SparseAvailable_In>;

  using CSRIndices_Out = CSRIndicesFromSparseAvailable<SparseAvailable_Out>;

  using CSRPointers_Out = CSRPointersFromSparseAvailable<SparseAvailable_Out>;

  using Result_Type =
      CompiledSparseMatrix<T, N, M, CSRIndices_Out, CSRPointers_Out>;
};

} // namespace CompiledSparseOperation

/**
 * @brief Outputs the transpose of a sparse matrix.
 *
 * This function computes the transpose of the given sparse matrix and returns
 * it as a new sparse matrix with transposed dimensions.
 *
 * @tparam T            The type of the matrix elements.
 * @tparam M            The number of rows in the input matrix.
 * @tparam N            The number of columns in the input matrix.
 * @tparam CSRIndices   The type representing row indices of the sparse
 * matrix.
 * @tparam CSRPointers  The type representing row pointers of the sparse
 * matrix.
 * @param mat           The sparse matrix to transpose.
 * @return A new sparse matrix representing the transpose of the input matrix.
 */
template <typename T, std::size_t M, std::size_t N, typename CSRIndices,
          typename CSRPointers>
inline auto output_matrix_transpose(
    const CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> &mat) ->
    typename CompiledSparseOperation::Transpose<T, M, N, CSRIndices,
                                                CSRPointers>::Result_Type {

  using Result_Type =
      typename CompiledSparseOperation::Transpose<T, M, N, CSRIndices,
                                                  CSRPointers>::Result_Type;

  Result_Type result;

  OutputTransposeMatrix::compute<T, M, N, CSRIndices, CSRPointers, Result_Type>(
      mat, result);

  return result;
}

/* Convert Real Matrix to Complex Matrix */
namespace ConvertRealSparseMatrixToComplex {

/**
 * @brief Copies real CSR values into complex storage.
 *
 * @tparam Count Number of occupied CSR slots, visited from last to first.
 */
template <std::size_t Count> struct Shared {
  /**
   * @brief Writes each real value into the real component at the same CSR
   * offset.
   *
   * @tparam From Type of the source sparse matrix.
   * @tparam To Type of the output sparse matrix with matching CSR storage.
   * @param a Input matrix supplying the stored values.
   * @param out Destination matrix with the same sparsity pattern.
   */
  template <typename From, typename To>
  static void compute(const From &a, To &out) {
    IndexRange::apply<Count>([&](std::size_t k) {
      const auto i = Count - 1 - k;
      out.values[i].real = a.values[i];
    });
  }
};

/* Helper struct for unrolling the loop */
template <typename T, std::size_t M, std::size_t N, typename CSRIndices,
          typename CSRPointers, std::size_t I>
struct Loop {
  /**
   * @brief Core loop for converting a real sparse matrix to a complex sparse
   * matrix.
   *
   * This template struct iterates over the non-zero elements of the real sparse
   * matrix and sets the corresponding values in the complex sparse matrix.
   *
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices   The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers  The type representing row pointers of the sparse
   * matrix.
   * @tparam I            Current index in the values list.
   */
  static void compute(
      const CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> &From_matrix,
      CompiledSparseMatrix<Complex<T>, M, N, CSRIndices, CSRPointers>
          &To_matrix) {

    To_matrix.values[I - 1].real = From_matrix.values[I - 1];
    Loop<T, M, N, CSRIndices, CSRPointers, I - 1>::compute(From_matrix,
                                                           To_matrix);
  }
};

/* Specialization to end the recursion */
template <typename T, std::size_t M, std::size_t N, typename CSRIndices,
          typename CSRPointers>
struct Loop<T, M, N, CSRIndices, CSRPointers, 0> {
  /**
   * @brief End of the core loop for converting a real sparse matrix to a
   * complex sparse matrix.
   *
   * This template struct represents the termination condition of the core loop
   * for converting a real sparse matrix to a complex sparse matrix, where I is
   * 0. It does nothing as there are no more elements to process.
   *
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices   The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers  The type representing row pointers of the sparse
   * matrix.
   */
  static void compute(
      const CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> &From_matrix,
      CompiledSparseMatrix<Complex<T>, M, N, CSRIndices, CSRPointers>
          &To_matrix) {
    /* Do Nothing. */
    static_cast<void>(From_matrix);
    static_cast<void>(To_matrix);
  }
};

/**
 * @brief Computes the conversion from a real sparse matrix to a complex sparse
 * matrix.
 *
 * This function uses compile-time loops to iterate over the non-zero elements
 * of the real sparse matrix and sets the corresponding values in the complex
 * sparse matrix.
 *
 * @tparam T            The type of the matrix elements.
 * @tparam M            The number of rows in the matrix.
 * @tparam N            The number of columns in the matrix.
 * @tparam CSRIndices   The type representing row indices of the sparse
 * matrix.
 * @tparam CSRPointers  The type representing row pointers of the sparse
 * matrix.
 * @param From_matrix   The real sparse matrix to convert.
 * @param To_matrix     Reference to store the converted complex sparse matrix.
 */
template <typename T, std::size_t M, std::size_t N, typename CSRIndices,
          typename CSRPointers>
inline void compute(
    const CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> &From_matrix,
    CompiledSparseMatrix<Complex<T>, M, N, CSRIndices, CSRPointers>
        &To_matrix) {

  using Kernel = typename std::conditional<
      IndexRange::UsePack<T>::value &&
          (M >= MIN_COMPILED_SPARSE_SHARED_EXTENT ||
           N >= MIN_COMPILED_SPARSE_SHARED_EXTENT ||
           CSRPointers::list[M] >= MIN_COMPILED_SPARSE_SHARED_ENTRIES),
      Shared<CSRPointers::list[M]>,
      Loop<T, M, N, CSRIndices, CSRPointers, CSRPointers::list[M]>>::type;
  Kernel::compute(From_matrix, To_matrix);
}

} // namespace ConvertRealSparseMatrixToComplex

/**
 * @brief Converts a real sparse matrix to a complex sparse matrix.
 *
 * This function takes a real sparse matrix and converts it to a complex sparse
 * matrix by setting the real part of each element in the complex matrix to the
 * corresponding value in the real matrix.
 *
 * @tparam T            The type of the matrix elements.
 * @tparam M            The number of rows in the matrix.
 * @tparam N            The number of columns in the matrix.
 * @tparam CSRIndices   The type representing row indices of the sparse
 * matrix.
 * @tparam CSRPointers  The type representing row pointers of the sparse
 * matrix.
 * @param From_matrix   The real sparse matrix to convert.
 * @return A new complex sparse matrix with the converted values.
 */
template <typename T, std::size_t M, std::size_t N, typename CSRIndices,
          typename CSRPointers>
inline CompiledSparseMatrix<Complex<T>, M, N, CSRIndices, CSRPointers>
convert_matrix_real_to_complex(
    const CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> &From_matrix) {

  CompiledSparseMatrix<Complex<T>, M, N, CSRIndices, CSRPointers> To_matrix;

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  for (std::size_t i = 0; i < CSRPointers::list[M]; ++i) {
    To_matrix.values[i].real = From_matrix.values[i];
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  ConvertRealSparseMatrixToComplex::compute<T, M, N, CSRIndices, CSRPointers>(
      From_matrix, To_matrix);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  return To_matrix;
}

/* Get Real Matrix from Complex Matrix */
namespace GetRealSparseMatrixFromComplex {

/**
 * @brief Extracts the real components of a sparse complex matrix.
 *
 * @tparam Count Number of occupied CSR slots, visited from last to first.
 */
template <std::size_t Count> struct Shared {
  /**
   * @brief Writes the real component of each stored complex value into the
   * matching real-valued CSR slot.
   *
   * @tparam From Type of the source sparse matrix.
   * @tparam To Type of the output sparse matrix with matching CSR storage.
   * @param a Input matrix supplying the stored values.
   * @param out Destination matrix with the same sparsity pattern.
   */
  template <typename From, typename To>
  static void compute(const From &a, To &out) {
    IndexRange::apply<Count>([&](std::size_t k) {
      const auto i = Count - 1 - k;
      out.values[i] = a.values[i].real;
    });
  }
};

/* Helper struct for unrolling the loop */
template <typename T, std::size_t M, std::size_t N, typename CSRIndices,
          typename CSRPointers, std::size_t I>
struct Loop {
  /**
   * @brief Core loop for extracting the real part from a complex sparse matrix.
   *
   * This template struct iterates over the non-zero elements of the complex
   * sparse matrix and sets the corresponding values in the real sparse matrix.
   *
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices   The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers  The type representing row pointers of the sparse
   * matrix.
   * @tparam I            Current index in the values list.
   */
  static void
  compute(const CompiledSparseMatrix<Complex<T>, M, N, CSRIndices, CSRPointers>
              &From_matrix,
          CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> &To_matrix) {

    To_matrix.values[I - 1] = From_matrix.values[I - 1].real;
    Loop<T, M, N, CSRIndices, CSRPointers, I - 1>::compute(From_matrix,
                                                           To_matrix);
  }
};

/* Specialization to end the recursion */
template <typename T, std::size_t M, std::size_t N, typename CSRIndices,
          typename CSRPointers>
struct Loop<T, M, N, CSRIndices, CSRPointers, 0> {
  /**
   * @brief End of the core loop for extracting the real part from a complex
   * sparse matrix.
   *
   * This template struct represents the termination condition of the core loop
   * for extracting the real part from a complex sparse matrix, where I is 0. It
   * does nothing as there are no more elements to process.
   *
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices   The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers  The type representing row pointers of the sparse
   * matrix.
   */
  static void
  compute(const CompiledSparseMatrix<Complex<T>, M, N, CSRIndices, CSRPointers>
              &From_matrix,
          CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> &To_matrix) {

    /* Do Nothing. */
    static_cast<void>(From_matrix);
    static_cast<void>(To_matrix);
  }
};

/**
 * @brief Computes the conversion from a complex sparse matrix to a real sparse
 * matrix.
 *
 * This function uses compile-time loops to iterate over the non-zero elements
 * of the complex sparse matrix and sets the corresponding values in the real
 * sparse matrix.
 *
 * @tparam T            The type of the matrix elements.
 * @tparam M            The number of rows in the matrix.
 * @tparam N            The number of columns in the matrix.
 * @tparam CSRIndices   The type representing row indices of the sparse
 * matrix.
 * @tparam CSRPointers  The type representing row pointers of the sparse
 * matrix.
 * @param From_matrix   The complex sparse matrix to convert.
 * @param To_matrix     Reference to store the converted real sparse matrix.
 */
template <typename T, std::size_t M, std::size_t N, typename CSRIndices,
          typename CSRPointers>
inline void
compute(const CompiledSparseMatrix<Complex<T>, M, N, CSRIndices, CSRPointers>
            &From_matrix,
        CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> &To_matrix) {

  using Kernel = typename std::conditional<
      IndexRange::UsePack<T>::value &&
          (M >= MIN_COMPILED_SPARSE_SHARED_EXTENT ||
           N >= MIN_COMPILED_SPARSE_SHARED_EXTENT ||
           CSRPointers::list[M] >= MIN_COMPILED_SPARSE_SHARED_ENTRIES),
      Shared<CSRPointers::list[M]>,
      Loop<T, M, N, CSRIndices, CSRPointers, CSRPointers::list[M]>>::type;
  Kernel::compute(From_matrix, To_matrix);
}

} // namespace GetRealSparseMatrixFromComplex

/**
 * @brief Converts a complex sparse matrix to a real sparse matrix.
 *
 * This function takes a complex sparse matrix and extracts the real part of
 * each element, returning a new real sparse matrix with the converted values.
 *
 * @tparam T            The type of the matrix elements.
 * @tparam M            The number of rows in the matrix.
 * @tparam N            The number of columns in the matrix.
 * @tparam CSRIndices   The type representing row indices of the sparse
 * matrix.
 * @tparam CSRPointers  The type representing row pointers of the sparse
 * matrix.
 * @param From_matrix   The complex sparse matrix to convert.
 * @return A new real sparse matrix with the converted values.
 */
template <typename T, std::size_t M, std::size_t N, typename CSRIndices,
          typename CSRPointers>
inline CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers>
get_real_matrix_from_complex_matrix(
    const CompiledSparseMatrix<Complex<T>, M, N, CSRIndices, CSRPointers>
        &From_matrix) {

  CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> To_matrix;

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  for (std::size_t i = 0; i < CSRPointers::list[M]; ++i) {
    To_matrix.values[i] = From_matrix.values[i].real;
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  GetRealSparseMatrixFromComplex::compute<T, M, N, CSRIndices, CSRPointers>(
      From_matrix, To_matrix);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  return To_matrix;
}

/* Get Imag Matrix from Complex Matrix */
namespace GetImagSparseMatrixFromComplex {

/**
 * @brief Extracts the imaginary components of a sparse complex matrix.
 *
 * @tparam Count Number of occupied CSR slots, visited from last to first.
 */
template <std::size_t Count> struct Shared {
  /**
   * @brief Writes the imaginary component of each stored complex value into the
   * matching real-valued CSR slot.
   *
   * @tparam From Type of the source sparse matrix.
   * @tparam To Type of the output sparse matrix with matching CSR storage.
   * @param a Input matrix supplying the stored values.
   * @param out Destination matrix with the same sparsity pattern.
   */
  template <typename From, typename To>
  static void compute(const From &a, To &out) {
    IndexRange::apply<Count>([&](std::size_t k) {
      const auto i = Count - 1 - k;
      out.values[i] = a.values[i].imag;
    });
  }
};

/* Helper struct for unrolling the loop */
template <typename T, std::size_t M, std::size_t N, typename CSRIndices,
          typename CSRPointers, std::size_t I>
struct Loop {
  /**
   * @brief Core loop for extracting the imaginary part from a complex sparse
   * matrix.
   *
   * This template struct iterates over the non-zero elements of the complex
   * sparse matrix and sets the corresponding values in the imaginary sparse
   * matrix.
   *
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices   The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers  The type representing row pointers of the sparse
   * matrix.
   * @tparam I            Current index in the values list.
   */
  static void
  compute(const CompiledSparseMatrix<Complex<T>, M, N, CSRIndices, CSRPointers>
              &From_matrix,
          CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> &To_matrix) {

    To_matrix.values[I - 1] = From_matrix.values[I - 1].imag;
    Loop<T, M, N, CSRIndices, CSRPointers, I - 1>::compute(From_matrix,
                                                           To_matrix);
  }
};

/* Specialization to end the recursion */
template <typename T, std::size_t M, std::size_t N, typename CSRIndices,
          typename CSRPointers>
struct Loop<T, M, N, CSRIndices, CSRPointers, 0> {
  /**
   * @brief End of the core loop for extracting the imaginary part from a
   * complex sparse matrix.
   *
   * This template struct represents the termination condition of the core loop
   * for extracting the imaginary part from a complex sparse matrix, where I is
   * 0. It does nothing as there are no more elements to process.
   *
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices   The type representing row indices of the sparse
   * matrix.
   * @tparam CSRPointers  The type representing row pointers of the sparse
   * matrix.
   */
  static void
  compute(const CompiledSparseMatrix<Complex<T>, M, N, CSRIndices, CSRPointers>
              &From_matrix,
          CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> &To_matrix) {

    /* Do Nothing. */
    static_cast<void>(From_matrix);
    static_cast<void>(To_matrix);
  }
};

/**
 * @brief Computes the conversion from a complex sparse matrix to an imaginary
 * sparse matrix.
 *
 * This function uses compile-time loops to iterate over the non-zero elements
 * of the complex sparse matrix and sets the corresponding values in the
 * imaginary sparse matrix.
 *
 * @tparam T            The type of the matrix elements.
 * @tparam M            The number of rows in the matrix.
 * @tparam N            The number of columns in the matrix.
 * @tparam CSRIndices   The type representing row indices of the sparse
 * matrix.
 * @tparam CSRPointers  The type representing row pointers of the sparse
 * matrix.
 * @param From_matrix   The complex sparse matrix to convert.
 * @param To_matrix     Reference to store the converted imaginary sparse
 * matrix.
 */
template <typename T, std::size_t M, std::size_t N, typename CSRIndices,
          typename CSRPointers>
inline void
compute(const CompiledSparseMatrix<Complex<T>, M, N, CSRIndices, CSRPointers>
            &From_matrix,
        CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> &To_matrix) {

  using Kernel = typename std::conditional<
      IndexRange::UsePack<T>::value &&
          (M >= MIN_COMPILED_SPARSE_SHARED_EXTENT ||
           N >= MIN_COMPILED_SPARSE_SHARED_EXTENT ||
           CSRPointers::list[M] >= MIN_COMPILED_SPARSE_SHARED_ENTRIES),
      Shared<CSRPointers::list[M]>,
      Loop<T, M, N, CSRIndices, CSRPointers, CSRPointers::list[M]>>::type;
  Kernel::compute(From_matrix, To_matrix);
}

} // namespace GetImagSparseMatrixFromComplex

/**
 * @brief Converts a complex sparse matrix to an imaginary sparse matrix.
 *
 * This function takes a complex sparse matrix and extracts the imaginary part
 * of each element, returning a new imaginary sparse matrix with the converted
 * values.
 *
 * @tparam T            The type of the matrix elements.
 * @tparam M            The number of rows in the matrix.
 * @tparam N            The number of columns in the matrix.
 * @tparam CSRIndices   The type representing row indices of the sparse
 * matrix.
 * @tparam CSRPointers  The type representing row pointers of the sparse
 * matrix.
 * @param From_matrix   The complex sparse matrix to convert.
 * @return A new imaginary sparse matrix with the converted values.
 */
template <typename T, std::size_t M, std::size_t N, typename CSRIndices,
          typename CSRPointers>
inline CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers>
get_imag_matrix_from_complex_matrix(
    const CompiledSparseMatrix<Complex<T>, M, N, CSRIndices, CSRPointers>
        &From_matrix) {

  CompiledSparseMatrix<T, M, N, CSRIndices, CSRPointers> To_matrix;

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  for (std::size_t i = 0; i < CSRPointers::list[M]; ++i) {
    To_matrix.values[i] = From_matrix.values[i].imag;
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  GetImagSparseMatrixFromComplex::compute<T, M, N, CSRIndices, CSRPointers>(
      From_matrix, To_matrix);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  return To_matrix;
}

/* Diagonal Inverse Multiply Sparse */
namespace DiagonalInverseMultiplySparse {

// Start < End (Core)
template <typename T, std::size_t M, std::size_t N, typename CSRIndices_B,
          typename CSRPointers_B, std::size_t Start, std::size_t End>
struct Loop {
  /**
   * @brief Core loop for diagonal inverse multiplication of a sparse matrix.
   *
   * This template struct iterates over the non-zero elements of the sparse
   * matrix and performs the diagonal inverse multiplication with the diagonal
   * matrix.
   *
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices_B The type representing row indices of the sparse
   * matrix B.
   * @tparam CSRPointers_B The type representing row pointers of the sparse
   * matrix B.
   * @tparam Start        Starting index for the current row's non-zero
   * elements.
   * @tparam End          Ending index for the current row's non-zero elements.
   * @param divide_by_diagonal The prepared division for the current row.
   */
  static void
  compute(const CompiledSparseMatrix<T, M, N, CSRIndices_B, CSRPointers_B> &B,
          const Detail::RepeatedDivision<T> &divide_by_diagonal,
          CompiledSparseMatrix<T, M, N, CSRIndices_B, CSRPointers_B> &result) {

    result.values[Start] = divide_by_diagonal.apply(B.values[Start]);

    Loop<T, M, N, CSRIndices_B, CSRPointers_B, Start + 1, End>::compute(
        B, divide_by_diagonal, result);
  }
};

// Start == End (End of Core Loop)
template <typename T, std::size_t M, std::size_t N, typename CSRIndices_B,
          typename CSRPointers_B, std::size_t End>
struct Loop<T, M, N, CSRIndices_B, CSRPointers_B, End, End> {
  /**
   * @brief End of the core loop for diagonal inverse multiplication of a sparse
   * matrix.
   *
   * This template struct represents the termination condition of the core loop
   * for diagonal inverse multiplication of a sparse matrix, where Start == End.
   * It does nothing as there are no more elements to process.
   *
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices_B The type representing row indices of the sparse
   * matrix B.
   * @tparam CSRPointers_B The type representing row pointers of the sparse
   * matrix B.
   * @tparam End          Ending index for the current row's non-zero elements.
   */
  static void
  compute(const CompiledSparseMatrix<T, M, N, CSRIndices_B, CSRPointers_B> &B,
          const Detail::RepeatedDivision<T> &divide_by_diagonal,
          CompiledSparseMatrix<T, M, N, CSRIndices_B, CSRPointers_B> &result) {

    static_cast<void>(B);
    static_cast<void>(divide_by_diagonal);
    static_cast<void>(result);
    // End of loop, do nothing
  }
};

// Pointer loop
template <typename T, std::size_t M, std::size_t N, typename CSRIndices_B,
          typename CSRPointers_B, std::size_t J>
struct Core {
  /**
   * @brief Core loop for diagonal inverse multiplication of a sparse matrix.
   *
   * This template struct iterates over the non-zero elements of the sparse
   * matrix and performs the diagonal inverse multiplication with the diagonal
   * matrix.
   *
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices_B The type representing row indices of the sparse
   * matrix B.
   * @tparam CSRPointers_B The type representing row pointers of the sparse
   * matrix B.
   * @tparam J            Current row of B.
   */
  static void
  compute(const DiagMatrix<T, M> &A,
          const CompiledSparseMatrix<T, M, N, CSRIndices_B, CSRPointers_B> &B,
          const T &division_min,
          CompiledSparseMatrix<T, M, N, CSRIndices_B, CSRPointers_B> &result) {

    constexpr std::size_t start = CSRPointers_B::list[J];
    constexpr std::size_t end = CSRPointers_B::list[J + 1];
    if (start != end) {
      const Detail::RepeatedDivision<T> divide_by_diagonal(
          Base::Utility::avoid_zero_divide(A[J], division_min));
      Loop<T, M, N, CSRIndices_B, CSRPointers_B, start, end>::compute(
          B, divide_by_diagonal, result);
    }
  }
};

// Column loop
template <typename T, std::size_t M, std::size_t N, typename CSRIndices_B,
          typename CSRPointers_B, std::size_t J>
struct Column {
  /**
   * @brief Column loop for diagonal inverse multiplication of a sparse matrix.
   *
   * This template struct iterates over the cols of the sparse matrix and
   * processes each row to perform the diagonal inverse multiplication with the
   * diagonal matrix.
   *
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices_B The type representing row indices of the sparse
   * matrix B.
   * @tparam CSRPointers_B The type representing row pointers of the sparse
   * matrix B.
   * @tparam J            Current index in the row indices list of B.
   */
  static void
  compute(const DiagMatrix<T, M> &A,
          const CompiledSparseMatrix<T, M, N, CSRIndices_B, CSRPointers_B> &B,
          const T &division_min,
          CompiledSparseMatrix<T, M, N, CSRIndices_B, CSRPointers_B> &result) {

    Core<T, M, N, CSRIndices_B, CSRPointers_B, J>::compute(A, B, division_min,
                                                           result);
    Column<T, M, N, CSRIndices_B, CSRPointers_B, J - 1>::compute(
        A, B, division_min, result);
  }
};

// End of column loop
template <typename T, std::size_t M, std::size_t N, typename CSRIndices_B,
          typename CSRPointers_B>
struct Column<T, M, N, CSRIndices_B, CSRPointers_B, 0> {
  /**
   * @brief End of the column loop for diagonal inverse multiplication of a
   * sparse matrix.
   *
   * This template struct represents the termination condition of the column
   * loop for diagonal inverse multiplication of a sparse matrix, where J is 0.
   * It does nothing as there are no more cols to process.
   *
   * @tparam T            The type of the matrix elements.
   * @tparam M            The number of rows in the matrix.
   * @tparam N            The number of columns in the matrix.
   * @tparam CSRIndices_B The type representing row indices of the sparse
   * matrix B.
   * @tparam CSRPointers_B The type representing row pointers of the sparse
   * matrix B.
   */
  static void
  compute(const DiagMatrix<T, M> &A,
          const CompiledSparseMatrix<T, M, N, CSRIndices_B, CSRPointers_B> &B,
          const T &division_min,
          CompiledSparseMatrix<T, M, N, CSRIndices_B, CSRPointers_B> &result) {

    Core<T, M, N, CSRIndices_B, CSRPointers_B, 0>::compute(A, B, division_min,
                                                           result);
  }
};

/**
 * @brief Computes the diagonal inverse multiplication of a sparse matrix.
 *
 * This function uses compile-time loops to iterate over the cols and non-zero
 * elements of the sparse matrix, performing the diagonal inverse multiplication
 * with the diagonal matrix.
 *
 * @tparam T            The type of the matrix elements.
 * @tparam M            The number of rows in the matrix.
 * @tparam N            The number of columns in the matrix.
 * @tparam CSRIndices_B The type representing row indices of the sparse matrix
 * B.
 * @tparam CSRPointers_B The type representing row pointers of the sparse matrix
 * B.
 * @param A             The diagonal matrix to multiply with.
 * @param B             The sparse matrix to multiply.
 * @param division_min  Minimum value to avoid division by zero.
 * @param result        Reference to store the result of the multiplication.
 */
template <typename T, std::size_t M, std::size_t N, typename CSRIndices_B,
          typename CSRPointers_B>
inline void
compute(const DiagMatrix<T, M> &A,
        const CompiledSparseMatrix<T, M, N, CSRIndices_B, CSRPointers_B> &B,
        const T &division_min,
        CompiledSparseMatrix<T, M, N, CSRIndices_B, CSRPointers_B> &result) {

  Column<T, M, N, CSRIndices_B, CSRPointers_B, M - 1>::compute(
      A, B, division_min, result);
}

} // namespace DiagonalInverseMultiplySparse

/**
 * @brief Performs diagonal inverse multiplication of a sparse matrix.
 *
 * This function takes a diagonal matrix and a sparse matrix, and performs the
 * diagonal inverse multiplication, returning a new sparse matrix with the
 * results.
 *
 * @tparam T            The type of the matrix elements.
 * @tparam M            The number of rows in the matrix.
 * @tparam N            The number of columns in the matrix.
 * @tparam CSRIndices_B The type representing row indices of the sparse matrix
 * B.
 * @tparam CSRPointers_B The type representing row pointers of the sparse matrix
 * B.
 * @param A             The diagonal matrix to multiply with.
 * @param B             The sparse matrix to multiply.
 * @param division_min  Minimum value to avoid division by zero.
 * @return A new sparse matrix resulting from the diagonal inverse
 * multiplication.
 */
template <typename T, std::size_t M, std::size_t N, typename CSRIndices_B,
          typename CSRPointers_B>
inline CompiledSparseMatrix<T, M, N, CSRIndices_B, CSRPointers_B>
diag_inv_multiply_sparse(
    const DiagMatrix<T, M> &A,
    const CompiledSparseMatrix<T, M, N, CSRIndices_B, CSRPointers_B> &B,
    const T &division_min) {

  CompiledSparseMatrix<T, M, N, CSRIndices_B, CSRPointers_B> result = B;

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  for (std::size_t j = 0; j < M; ++j) {
    const std::size_t start = CSRPointers_B::list[j];
    const std::size_t end = CSRPointers_B::list[j + 1];
    if (start != end) {
      const Detail::RepeatedDivision<T> divide_by_diagonal(
          Base::Utility::avoid_zero_divide(A[j], division_min));
      for (std::size_t k = start; k < end; ++k) {
        result.values[k] = divide_by_diagonal.apply(B.values[k]);
      }
    }
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  DiagonalInverseMultiplySparse::compute<T, M, N, CSRIndices_B, CSRPointers_B>(
      A, B, division_min, result);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  return result;
}

/**
 * @brief Performs diagonal inverse multiplication of a sparse matrix with a
 * partitioned approach.
 *
 * This function takes a diagonal matrix and a sparse matrix, and performs the
 * diagonal inverse multiplication, returning a new sparse matrix with the
 * results. It is optimized for partitioned sparse matrices.
 *
 * @tparam T            The type of the matrix elements.
 * @tparam M            The number of rows in the matrix.
 * @tparam N            The number of columns in the matrix.
 * @tparam CSRIndices_B The type representing row indices of the sparse matrix
 * B.
 * @tparam CSRPointers_B The type representing row pointers of the sparse matrix
 * B.
 * @param A             The diagonal matrix to multiply with.
 * @param B             The sparse matrix to multiply.
 * @param division_min  Minimum value to avoid division by zero.
 * @param matrix_size   Size of the matrix for partitioning.
 * @return A new sparse matrix resulting from the diagonal inverse
 * multiplication.
 */
template <typename T, std::size_t M, std::size_t N, typename CSRIndices_B,
          typename CSRPointers_B>
inline CompiledSparseMatrix<T, M, N, CSRIndices_B, CSRPointers_B>
diag_inv_multiply_sparse_partition(
    const DiagMatrix<T, M> &A,
    const CompiledSparseMatrix<T, M, N, CSRIndices_B, CSRPointers_B> &B,
    const T &division_min, const std::size_t &matrix_size) {

  CompiledSparseMatrix<T, M, N, CSRIndices_B, CSRPointers_B> result;

  for (std::size_t j = 0; j < matrix_size; ++j) {
    const std::size_t start = CSRPointers_B::list[j];
    const std::size_t end = CSRPointers_B::list[j + 1];
    if (start != end) {
      const Detail::RepeatedDivision<T> divide_by_diagonal(
          Base::Utility::avoid_zero_divide(A[j], division_min));
      for (std::size_t k = start; k < end; ++k) {
        if (CSRIndices_B::list[k] < matrix_size) {
          result.values[k] = divide_by_diagonal.apply(B.values[k]);
        }
      }
    }
  }

  return result;
}

} // namespace Matrix
} // namespace Base

#endif // BASE_MATRIX_COMPILED_SPARSE_HPP_
