/**
 * @file base_matrix_triangular_sparse.hpp
 * @brief Utilities for handling upper and lower triangular sparse matrices in a
 * compile-time optimized manner.
 *
 * This file provides template metaprogramming utilities and classes for
 * constructing and manipulating upper and lower triangular sparse matrices. The
 * implementation supports both compile-time recursion and runtime for-loop
 * approaches (controlled by the BASE_MATRIX_USE_FOR_LOOP_OPERATION_ macro).
 * The code is designed for high-performance scenarios where matrix dimensions
 * are known at compile time.
 *
 * @note
 * tparam M is the number of rows in the matrix.
 * tparam N is the number of columns in the matrix.
 * Somehow Programming custom is vice versa,
 * but in this project, we use the mathematical custom.
 */
#ifndef BASE_MATRIX_TRIANGULAR_SPARSE_HPP_
#define BASE_MATRIX_TRIANGULAR_SPARSE_HPP_

#include "base_matrix_macros.hpp"

#include "base_matrix_compiled_sparse.hpp"
#include "base_matrix_compiled_sparse_operation.hpp"
#include "base_matrix_diagonal.hpp"
#include "base_matrix_matrix.hpp"
#include "base_matrix_sparse.hpp"
#include "base_matrix_templates.hpp"
#include "base_matrix_vector.hpp"

#include <array>
#include <vector>

namespace Base {
namespace Matrix {

namespace TriangularSparseOperation {
/**
 * @brief Copies a dense matrix into a triangular factor using the original
 * coordinate substitution.
 *
 * The destination sparsity pattern selects the elements that are copied.
 *
 * @tparam Upper True for the upper triangle, false for the lower triangle.
 * @tparam T Scalar type of the matrix or vector elements.
 * @tparam M Number of rows.
 * @tparam N Number of columns.
 * @tparam Indices CSR column-index type.
 * @tparam Pointers CSR row-pointer type.
 * @param out Triangular sparse matrix receiving the stored entries.
 * @param in Dense input matrix with the same shape.
 */
template <bool Upper, typename T, std::size_t M, std::size_t N,
          typename Indices, typename Pointers>
inline void copy(CompiledSparseMatrix<T, M, N, Indices, Pointers> &out,
                 const Matrix<T, M, N> &in, std::false_type) {
  substitute_dense_to_sparse(out, in);
}

/**
 * @brief Copies each stored triangular row directly from a dense matrix.
 *
 * Upper rows start at the diagonal, and lower rows start at column zero. The
 * row pointers determine how many consecutive elements to copy.
 *
 * @tparam Upper True for the upper triangle, false for the lower triangle.
 * @tparam T Scalar type of the matrix or vector elements.
 * @tparam M Number of rows.
 * @tparam N Number of columns.
 * @tparam Indices CSR column-index type.
 * @tparam Pointers CSR row-pointer type.
 * @param out Triangular sparse matrix receiving the stored entries.
 * @param in Dense input matrix with the same shape.
 */
template <bool Upper, typename T, std::size_t M, std::size_t N,
          typename Indices, typename Pointers>
inline void copy(CompiledSparseMatrix<T, M, N, Indices, Pointers> &out,
                 const Matrix<T, M, N> &in, std::true_type) {
  IndexRange::apply<M>([&](std::size_t offset) {
    const std::size_t row = M - 1 - offset;
    const std::size_t first = Pointers::list[row];
    const std::size_t width = Pointers::list[row + 1] - first;
    const std::size_t first_column = Upper ? row : 0;
    IndexRange::apply_span<N>(0, width, [&](std::size_t j) {
      out.values[first + j] = in(row, first_column + j);
    });
  });
}

/**
 * @brief Selects shared triangular copies for large arithmetic matrices.
 *
 * @tparam T Scalar type of the matrix or vector elements.
 * @tparam M Number of rows.
 * @tparam N Number of columns.
 */
template <typename T, std::size_t M, std::size_t N>
using UseSharedCopy =
    std::integral_constant<bool,
                           std::is_arithmetic<T>::value &&
                               IndexRange::UseSharedTraversal<M, N>::value>;
} // namespace TriangularSparseOperation

template <typename T, std::size_t M, std::size_t N>
inline auto create_UpperTriangularSparseMatrix(void)
    -> CompiledSparseMatrix<T, M, N, UpperTriangularCSRIndices<M, N>,
                            UpperTriangularCSRPointers<M, N>> {
  // Currently, only support M >= N.
  static_assert(M >= N, "M must be greater than or equal to N");

  CompiledSparseMatrix<T, M, N, UpperTriangularCSRIndices<M, N>,
                       UpperTriangularCSRPointers<M, N>>
      Y;

  return Y;
}

template <typename T, std::size_t M, std::size_t N>
inline auto create_UpperTriangularSparseMatrix(const Matrix<T, M, N> &A)
    -> CompiledSparseMatrix<T, M, N, UpperTriangularCSRIndices<M, N>,
                            UpperTriangularCSRPointers<M, N>> {
  // Currently, only support M >= N.
  static_assert(M >= N, "M must be greater than or equal to N");

  CompiledSparseMatrix<T, M, N, UpperTriangularCSRIndices<M, N>,
                       UpperTriangularCSRPointers<M, N>>
      Y;

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  std::size_t consecutive_index = 0;

  for (std::size_t i = 0; i < M; i++) {
    for (std::size_t j = i; j < N; j++) {
      Y.values[consecutive_index] = A(i, j);

      consecutive_index++;
    }
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  TriangularSparseOperation::copy<true>(
      Y, A, TriangularSparseOperation::UseSharedCopy<T, M, N>{});

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  return Y;
}

template <typename T, std::size_t M, std::size_t N>
inline void set_values_UpperTriangularSparseMatrix(
    CompiledSparseMatrix<T, M, N, UpperTriangularCSRIndices<M, N>,
                         UpperTriangularCSRPointers<M, N>> &A,
    const Matrix<T, M, N> &B) {
  // Currently, only support M >= N.
  static_assert(M >= N, "M must be greater than or equal to N");

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  std::size_t consecutive_index = 0;

  for (std::size_t i = 0; i < M; i++) {
    for (std::size_t j = i; j < N; j++) {
      A.values[consecutive_index] = B(i, j);
      consecutive_index++;
    }
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  TriangularSparseOperation::copy<true>(
      A, B, TriangularSparseOperation::UseSharedCopy<T, M, N>{});

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_
}

/* Lower */

template <typename T, std::size_t M, std::size_t N>
inline auto create_LowerTriangularSparseMatrix(void)
    -> CompiledSparseMatrix<T, M, N, LowerTriangularCSRIndices<M, N>,
                            LowerTriangularCSRPointers<M, N>> {
  // Currently, only support M <= N.
  static_assert(M <= N, "M must be smaller than or equal to N");

  CompiledSparseMatrix<T, M, N, LowerTriangularCSRIndices<M, N>,
                       LowerTriangularCSRPointers<M, N>>
      Y;

  return Y;
}

template <typename T, std::size_t M, std::size_t N>
inline auto create_LowerTriangularSparseMatrix(const Matrix<T, M, N> &A)
    -> CompiledSparseMatrix<T, M, N, LowerTriangularCSRIndices<M, N>,
                            LowerTriangularCSRPointers<M, N>> {
  // Currently, only support M <= N.
  static_assert(M <= N, "M must be smaller than or equal to N");

  CompiledSparseMatrix<T, M, N, LowerTriangularCSRIndices<M, N>,
                       LowerTriangularCSRPointers<M, N>>
      Y;

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  std::size_t consecutive_index = 0;

  for (std::size_t i = 0; i < M; i++) {
    for (std::size_t j = 0; j < i + 1; j++) {
      Y.values[consecutive_index] = A(i, j);

      consecutive_index++;
    }
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  TriangularSparseOperation::copy<false>(
      Y, A, TriangularSparseOperation::UseSharedCopy<T, M, N>{});

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  return Y;
}

template <typename T, std::size_t M, std::size_t N>
inline void set_values_LowerTriangularSparseMatrix(
    CompiledSparseMatrix<T, M, N, LowerTriangularCSRIndices<M, N>,
                         LowerTriangularCSRPointers<M, N>> &A,
    const Matrix<T, M, N> &B) {
  // Currently, only support M <= N.
  static_assert(M <= N, "M must be smaller than or equal to N");

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  std::size_t consecutive_index = 0;

  for (std::size_t i = 0; i < M; i++) {
    for (std::size_t j = 0; j < i + 1; j++) {
      A.values[consecutive_index] = B(i, j);
      consecutive_index++;
    }
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  TriangularSparseOperation::copy<false>(
      A, B, TriangularSparseOperation::UseSharedCopy<T, M, N>{});

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_
}

} // namespace Matrix
} // namespace Base

#endif // BASE_MATRIX_TRIANGULAR_SPARSE_HPP_
