/**
 * @file python_numpy_base_simplified_action.hpp
 * @brief Provides a set of template-based utilities for matrix manipulation,
 * inspired by Python's NumPy, for C++ static matrices.
 *
 * This header defines the PythonNumpy namespace, which contains a comprehensive
 * suite of template meta-programming utilities for manipulating matrices at
 * compile time. The utilities support dense, diagonal, and sparse matrices, and
 * provide operations such as row extraction, row setting, matrix substitution,
 * block concatenation, tiling, and reshaping. The design is highly generic and
 * leverages C++ templates for static size and type safety, enabling efficient
 * and flexible matrix operations similar to those found in Python's NumPy
 * library, but at compile time.
 *
 * @note
 * tparam M is the number of rows in the matrix.
 * tparam N is the number of columns in the matrix.
 * Somehow Programming custom is vice versa,
 * but in this project, we use the mathematical custom.
 */
#ifndef PYTHON_NUMPY_BASE_SIMPLIFIED_ACTION_HPP_
#define PYTHON_NUMPY_BASE_SIMPLIFIED_ACTION_HPP_

#include "python_math.hpp"
#include "python_numpy_base.hpp"
#include "python_numpy_base_simplification.hpp"
#include "python_numpy_base_substitution.hpp"
#include "python_numpy_complex.hpp"
#include "python_numpy_math.hpp"
#include "python_numpy_templates.hpp"
#include "python_numpy_transpose_operation.hpp"

#include <array>
#include <initializer_list>
#include <tuple>
#include <type_traits>

namespace PythonNumpy {

/* Element wise multiply */

namespace ElementWiseMultiplyOperation {

template <typename Out_Type, typename In_A_Type, typename In_B_Type,
          std::size_t M, std::size_t N, std::size_t I, std::size_t J_idx>
struct Row {
  /**
   * @brief Computes the product of corresponding elements from input matrices A
   * and B at position (I, J_idx), and sets the result in the output matrix Out
   * at the same position.
   *
   * This function recursively processes rows by calling the compute method
   * of the Column class for the previous column index (J_idx - 1).
   *
   * @tparam Out_Type Type of the output matrix.
   * @tparam In_A_Type Type of the first input matrix.
   * @tparam In_B_Type Type of the second input matrix.
   * @tparam M Number of columns in the matrices.
   * @tparam N Number of rows in the matrices.
   * @tparam I Current row index.
   * @tparam J_idx Current column index.
   *
   * @param Out Reference to the output matrix.
   * @param A Reference to the first input matrix.
   * @param B Reference to the second input matrix.
   */
  static void compute(Out_Type &Out, const In_A_Type &A, const In_B_Type &B) {

    Out.template set<I, J_idx>(A.template get<I, J_idx>() *
                               B.template get<I, J_idx>());

    Row<Out_Type, In_A_Type, In_B_Type, M, N, I, (J_idx - 1)>::compute(Out, A,
                                                                       B);
  }
};

template <typename Out_Type, typename In_A_Type, typename In_B_Type,
          std::size_t M, std::size_t N, std::size_t I>
/**
 * @brief Specialization of the Column struct for the case when J (the last
 * template parameter) is 0.
 *
 * This struct provides a static compute function that multiplies elements from
 * two input types (A and B) at position <I, 0> and stores the result in the
 * output type (Out) at the same position.
 *
 * @tparam Out_Type Type of the output container.
 * @tparam In_A_Type Type of the first input container.
 * @tparam In_B_Type Type of the second input container.
 * @tparam M Number of columns (unused in this specialization).
 * @tparam N Number of rows (unused in this specialization).
 * @tparam I Row index for the operation.
 * @tparam 0 Column index (specialized to 0).
 */
struct Row<Out_Type, In_A_Type, In_B_Type, M, N, I, 0> {
  static void compute(Out_Type &Out, const In_A_Type &A, const In_B_Type &B) {

    Out.template set<I, 0>(A.template get<I, 0>() * B.template get<I, 0>());
  }
};

template <typename Out_Type, typename In_A_Type, typename In_B_Type,
          std::size_t M, std::size_t N, std::size_t I_idx>
struct Column {
  /**
   * @brief Performs computation by invoking the compute methods of Column and
   * Row classes.
   *
   * This static function calls the compute method of the Column class with
   * template parameters (Out_Type, In_A_Type, In_B_Type, M, N, I_idx, N - 1)
   * and the compute method of the Row class with template parameters (Out_Type,
   * In_A_Type, In_B_Type, M, N, I_idx - 1).
   *
   * @tparam Out_Type Type of the output.
   * @tparam In_A_Type Type of the first input.
   * @tparam In_B_Type Type of the second input.
   * @tparam M Number of columns.
   * @tparam N Number of rows.
   * @tparam I_idx Current index for computation.
   * @param Out Reference to the output object.
   * @param A Reference to the first input object.
   * @param B Reference to the second input object.
   */
  static void compute(Out_Type &Out, const In_A_Type &A, const In_B_Type &B) {
    Row<Out_Type, In_A_Type, In_B_Type, M, N, I_idx, (N - 1)>::compute(Out, A,
                                                                       B);
    Column<Out_Type, In_A_Type, In_B_Type, M, N, (I_idx - 1)>::compute(Out, A,
                                                                       B);
  }
};

template <typename Out_Type, typename In_A_Type, typename In_B_Type,
          std::size_t M, std::size_t N>
struct Column<Out_Type, In_A_Type, In_B_Type, M, N, 0> {
  static void compute(Out_Type &Out, const In_A_Type &A, const In_B_Type &B) {
    Row<Out_Type, In_A_Type, In_B_Type, M, N, 0, (N - 1)>::compute(Out, A, B);
  }
};

/**
 * @brief Computes the output by processing two input types element-wise.
 *
 * This function template performs a computation on two input objects, `A` and
 * `B`, and stores the result in `Out`. It ensures at compile-time that both
 * input types have the same number of columns and rows using static assertions.
 *
 * @tparam Out_Type Type of the output object.
 * @tparam In_A_Type Type of the first input object.
 * @tparam In_B_Type Type of the second input object.
 * @param[out] Out Reference to the output object where the result will be
 * stored.
 * @param[in] A Constant reference to the first input object.
 * @param[in] B Constant reference to the second input object.
 *
 * @note The function relies on a helper template `Row` to perform the actual
 * computation. The dimensions (cols and rows) are determined at compile-time
 * from `In_A_Type`. Both input types must have matching dimensions.
 */
template <typename Out_Type, typename In_A_Type, typename In_B_Type>
inline void compute(Out_Type &Out, const In_A_Type &A, const In_B_Type &B) {
  static_assert(In_A_Type::ROWS == In_B_Type::ROWS,
                "In_A_Type::ROWS != In_B_Type::ROWS");
  static_assert(In_A_Type::COLS == In_B_Type::COLS,
                "In_A_Type::COLS != In_B_Type::COLS");

  constexpr std::size_t M = In_A_Type::ROWS;
  constexpr std::size_t N = In_A_Type::COLS;

  Column<Out_Type, In_A_Type, In_B_Type, M, N, (M - 1)>::compute(Out, A, B);
}

} // namespace ElementWiseMultiplyOperation

/**
 * @brief Performs element-wise multiplication of two matrices or arrays.
 *
 * This function multiplies each corresponding element of input matrices or
 * arrays `A` and `B`, storing the result in `Out`. The input types must have
 * the same number of columns and rows, enforced at compile time via static
 * assertions.
 *
 * @tparam Out_Type Type of the output matrix or array.
 * @tparam In_A_Type Type of the first input matrix or array.
 * @tparam In_B_Type Type of the second input matrix or array.
 * @param Out Reference to the output matrix or array where the result is
 * stored.
 * @param A Constant reference to the first input matrix or array.
 * @param B Constant reference to the second input matrix or array.
 *
 * @note The actual computation is delegated to
 * ElementWiseMultiplyOperation::compute.
 * @throws static_assert if the dimensions of A and B do not match.
 */
template <typename Out_Type, typename In_A_Type, typename In_B_Type>
inline void element_wise_multiply(Out_Type &Out, const In_A_Type &A,
                                  const In_B_Type &B) {

  static_assert(In_A_Type::ROWS == In_B_Type::ROWS,
                "In_A_Type::ROWS != In_B_Type::ROWS");
  static_assert(In_A_Type::COLS == In_B_Type::COLS,
                "In_A_Type::COLS != In_B_Type::COLS");

  ElementWiseMultiplyOperation::compute(Out, A, B);
}

/* Dot product */

namespace DotOperation {

struct NoTranspose {};
struct TransposeLeft {};
struct TransposeRight {};

template <typename A, typename B> struct Shape {
  static constexpr bool LEFT_VECTOR = A::ROWS == 1 || A::COLS == 1;
  static constexpr bool RIGHT_VECTOR = B::ROWS == 1 || B::COLS == 1;
  static constexpr bool TRANSPOSE_LEFT = LEFT_VECTOR && A::COLS == 1;
  static constexpr bool TRANSPOSE_RIGHT = RIGHT_VECTOR && B::ROWS == 1;
  static constexpr std::size_t INNER = TRANSPOSE_LEFT ? A::ROWS : A::COLS;

  static_assert(std::is_same<typename A::Value_Complex_Type,
                             typename B::Value_Complex_Type>::value,
                "dot requires matching element types.");
  static_assert(INNER == (TRANSPOSE_RIGHT ? B::COLS : B::ROWS),
                "dot requires matching contraction lengths.");

  using Orientation = typename std::conditional<
      TRANSPOSE_LEFT, TransposeLeft,
      typename std::conditional<TRANSPOSE_RIGHT, TransposeRight,
                                NoTranspose>::type>::type;
};

// Use the existing dense, diagonal and sparse kernels, including their
// specialized result types, without materializing a transposed operand.
template <typename A, typename B>
inline auto matrix_product(const A &a, const B &b, NoTranspose)
    -> decltype(a * b) {
  return a * b;
}

template <typename A, typename B>
inline auto matrix_product(const A &a, const B &b, TransposeLeft)
    -> decltype(ATranspose_mul_B(a, b)) {
  return ATranspose_mul_B(a, b);
}

template <typename A, typename B>
inline auto matrix_product(const A &a, const B &b, TransposeRight)
    -> decltype(A_mul_BTranspose(a, b)) {
  return A_mul_BTranspose(a, b);
}

template <typename A, typename B>
inline auto contract(const A &a, const B &b, std::size_t row, std::size_t col)
    -> typename A::Value_Complex_Type {
  using T = typename A::Value_Complex_Type;
  using S = Shape<A, B>;
  T sum{};
  NumpyMathDetail::RowReader<A> left_row(a, S::TRANSPOSE_LEFT ? 0 : row);
  NumpyMathDetail::RowReader<B> right_row(b, S::TRANSPOSE_RIGHT ? col : 0);
  // A diagonal operand contributes just its row or column's diagonal entry.
  const std::size_t begin = Is_Diag_Matrix<A>::value   ? row
                            : Is_Diag_Matrix<B>::value ? col
                                                       : 0;
  const std::size_t end = Is_Diag_Matrix<A>::value || Is_Diag_Matrix<B>::value
                              ? begin + 1
                              : S::INNER;
  for (std::size_t k = begin; k < end; ++k) {
    const T x = S::TRANSPOSE_LEFT ? NumpyMathDetail::value_at(a, k, row)
                                  : left_row.get(k);
    const T y = S::TRANSPOSE_RIGHT ? right_row.get(k)
                                   : NumpyMathDetail::value_at(b, k, col);
    sum = NumpyMathDetail::add(sum, NumpyMathDetail::multiply(x, y));
  }
  return sum;
}

template <typename A, typename B,
          bool Vectors =
              (Shape<A, B>::LEFT_VECTOR && Shape<A, B>::RIGHT_VECTOR)>
struct Product {
  using T = typename A::Value_Complex_Type;
  using Orientation = typename Shape<A, B>::Orientation;
  using Result = decltype(matrix_product(
      std::declval<const A &>(), std::declval<const B &>(), Orientation{}));

  static Result compute(const A &a, const B &b, std::false_type) {
    return matrix_product(a, b, Orientation{});
  }

  // Signed overflow and the integer promotions for short operands require
  // explicit modular arithmetic. Compute only stored output coordinates.
  static Result compute(const A &a, const B &b, std::true_type) {
    Result result;
    NumpyMathDetail::visit_stored(
        result, [&](std::size_t row, std::size_t col, std::size_t index, T) {
          NumpyMathDetail::write_stored(result, row, col, index,
                                        contract(a, b, row, col));
        });
    return result;
  }

  static Result compute(const A &a, const B &b) {
    return compute(a, b, std::is_integral<T>{});
  }
};

template <typename A, typename B> struct Product<A, B, true> {
  using Result = typename A::Value_Complex_Type;

  static Result compute(const A &a, const B &b) { return contract(a, b, 0, 0); }
};

} // namespace DotOperation

/**
 * @brief NumPy dot for row/column vectors and fixed-size matrices.
 * Two vectors produce a scalar without complex conjugation. A matrix on
 * either side contracts its inner dimension and retains its outer dimension.
 */
template <typename A, typename B>
inline auto dot(const A &a, const B &b) ->
    typename DotOperation::Product<A, B>::Result {
  return DotOperation::Product<A, B>::compute(a, b);
}

/** @brief Alias of dot with the same vector and matrix result types. */
template <typename A, typename B>
inline auto inner_product(const A &a, const B &b) -> decltype(dot(a, b)) {
  return dot(a, b);
}

/* Get */
namespace GetDenseMatrixOperation {

template <typename T, std::size_t M, std::size_t N, std::size_t COL,
          std::size_t COL_Index>
struct GetRow_Loop {
  /**
   * @brief Computes a specific operation on the input matrix and stores the
   * result in the provided result vector.
   *
   * This static function extracts a particular column (indexed by COL_Index)
   * from the input matrix and assigns it to the result vector. It then
   * recursively processes the remaining rows by invoking GetRow_Loop with a
   * decremented column index.
   *
   * @tparam T         The data type of the matrix elements.
   * @tparam M         The number of rows in the matrix.
   * @tparam N         The number of columns in the matrix.
   * @tparam COL       The row index to operate on.
   * @tparam COL_Index The current column index being processed.
   * @param matrix     The input dense matrix of type DenseMatrix_Type<T, M, N>.
   * @param result     The output dense matrix (vector) of type
   * DenseMatrix_Type<T, M, 1> to store the computed result.
   */
  static void compute(const DenseMatrix_Type<T, M, N> &matrix,
                      DenseMatrix_Type<T, M, 1> &result) {

    result.template set<COL_Index, 0>(matrix.template get<COL_Index, COL>());
    GetRow_Loop<T, M, N, COL, COL_Index - 1>::compute(matrix, result);
  }
};

template <typename T, std::size_t M, std::size_t N, std::size_t COL>
struct GetRow_Loop<T, M, N, COL, 0> {
  /**
   * @brief Computes a specific operation on the input matrix and stores the
   * result in the provided result vector.
   *
   * This static function extracts the first row (index 0) from the input
   * matrix and assigns it to the result vector. It serves as the base case for
   * the recursive processing of rows.
   *
   * @tparam T   The data type of the matrix elements.
   * @tparam M   The number of rows in the matrix.
   * @tparam N   The number of columns in the matrix.
   * @tparam COL The row index to operate on.
   * @param matrix The input dense matrix of type DenseMatrix_Type<T, M, N>.
   * @param result The output dense matrix (vector) of type
   * DenseMatrix_Type<T, M, 1> to store the computed result.
   */
  static void compute(const DenseMatrix_Type<T, M, N> &matrix,
                      DenseMatrix_Type<T, M, 1> &result) {

    result.template set<0, 0>(matrix.template get<0, COL>());
  }
};

template <typename T, std::size_t M, std::size_t N, std::size_t COL>
using GetRow = GetRow_Loop<T, M, N, COL, M - 1>;

} // namespace GetDenseMatrixOperation

/**
 * @brief Extracts a specific row from a dense matrix.
 *
 * This function template retrieves a specified row from a dense matrix and
 * returns it as a new dense matrix (vector) of size M x 1.
 *
 * @tparam COL The index of the column to extract.
 * @tparam T The data type of the matrix elements.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param matrix The input dense matrix from which to extract the row.
 * @return DenseMatrix_Type<T, M, 1> A dense matrix (vector) containing the
 * extracted row.
 */
template <std::size_t COL, typename T, std::size_t M, std::size_t N>
inline auto get_row(const DenseMatrix_Type<T, M, N> &matrix)
    -> DenseMatrix_Type<T, M, 1> {

  DenseMatrix_Type<T, M, 1> result;

  GetDenseMatrixOperation::GetRow<T, M, N, COL>::compute(matrix, result);

  return result;
}

namespace GetDiagMatrixOperation {

/**
 * @brief Retrieves a specific row from a diagonal matrix.
 *
 * This function template extracts a specified row from a diagonal matrix and
 * returns it as a new sparse matrix (vector) of size M x 1.
 *
 * @tparam M The number of rows in the diagonal matrix.
 * @tparam Index The index of the column to extract.
 * @return SparseAvailableGetRow<M, DiagAvailable<M>, Index> A sparse matrix
 * (vector) containing the extracted row.
 */
template <std::size_t M, std::size_t Index>
using DiagAvailableRow = SparseAvailableGetRow<M, DiagAvailable<M>, Index>;

/**
 * @brief Defines the type of a sparse matrix that can hold a specific row from
 * a diagonal matrix.
 *
 * This type alias creates a sparse matrix type that can hold a specific row
 * from a diagonal matrix, indexed by Index.
 *
 * @tparam T The data type of the matrix elements.
 * @tparam M The number of rows in the diagonal matrix.
 * @tparam Index The index of the column to extract.
 */
template <typename T, std::size_t M, std::size_t Index>
using DiagAvailableRow_Type = SparseMatrix_Type<T, DiagAvailableRow<M, Index>>;

template <typename T, std::size_t M, std::size_t COL, std::size_t COL_Index>
struct GetRow_Loop {
  /**
   * @brief Computes a specific operation on the input diagonal matrix and
   * stores the result in the provided result vector.
   *
   * This static function extracts a particular column (indexed by COL_Index)
   * from the input diagonal matrix and assigns it to the result vector. It then
   * recursively processes the remaining rows by invoking GetRow_Loop with a
   * decremented column index.
   *
   * @tparam T         The data type of the matrix elements.
   * @tparam M         The number of rows in the matrix.
   * @tparam COL       The row index to operate on.
   * @tparam COL_Index The current column index being processed.
   * @param matrix     The input diagonal matrix of type DiagMatrix_Type<T, M>.
   * @param result     The output diagonal matrix (vector) of type
   * DiagAvailableRow_Type<T, M, COL> to store the computed result.
   */
  static void compute(const DiagMatrix_Type<T, M> &matrix,
                      DiagAvailableRow_Type<T, M, COL> &result) {

    result.template set<COL_Index, 0>(matrix.template get<COL_Index, COL>());
    GetRow_Loop<T, M, COL, COL_Index - 1>::compute(matrix, result);
  }
};

template <typename T, std::size_t M, std::size_t COL>
struct GetRow_Loop<T, M, COL, 0> {
  /**
   * @brief Computes a specific operation on the input diagonal matrix and
   * stores the result in the provided result vector.
   *
   * This static function extracts the first row (index 0) from the input
   * diagonal matrix and assigns it to the result vector. It serves as the base
   * case for the recursive processing of rows.
   *
   * @tparam T   The data type of the matrix elements.
   * @tparam M   The number of rows in the matrix.
   * @tparam COL The row index to operate on.
   * @param matrix The input diagonal matrix of type DiagMatrix_Type<T, M>.
   * @param result The output diagonal matrix (vector) of type
   * DiagAvailableRow_Type<T, M, COL> to store the computed result.
   */
  static void compute(const DiagMatrix_Type<T, M> &matrix,
                      DiagAvailableRow_Type<T, M, COL> &result) {

    result.template set<0, 0>(matrix.template get<0, COL>());
  }
};

/**
 * @brief Retrieves a specific row from a diagonal matrix.
 *
 * This function template extracts a specified row from a diagonal matrix and
 * returns it as a new sparse matrix (vector) of size M x 1.
 *
 * @tparam T The data type of the matrix elements.
 * @tparam M The number of rows in the diagonal matrix.
 * @tparam COL The index of the column to extract.
 * @return DiagAvailableRow_Type<T, M, COL> A sparse matrix (vector) containing
 * the extracted row.
 */
template <typename T, std::size_t M, std::size_t COL>
using GetRow = GetRow_Loop<T, M, COL, M - 1>;

} // namespace GetDiagMatrixOperation

/**
 * @brief Extracts a specific row from a diagonal matrix.
 *
 * This function template retrieves a specified row from a diagonal matrix and
 * returns it as a new sparse matrix (vector) of size M x 1.
 *
 * @tparam COL The index of the column to extract.
 * @tparam T The data type of the matrix elements.
 * @tparam M The number of rows in the diagonal matrix.
 * @param matrix The input diagonal matrix from which to extract the row.
 * @return GetDiagMatrixOperation::DiagAvailableRow_Type<T, M, COL> A sparse
 * matrix (vector) containing the extracted row.
 */
template <std::size_t COL, typename T, std::size_t M>
inline auto get_row(const DiagMatrix_Type<T, M> &matrix)
    -> GetDiagMatrixOperation::DiagAvailableRow_Type<T, M, COL> {

  GetDiagMatrixOperation::DiagAvailableRow_Type<T, M, COL> result;

  GetDiagMatrixOperation::GetRow<T, M, COL>::compute(matrix, result);

  return result;
}

namespace GetSparseMatrixOperation {

/**
 * @brief Retrieves a specific row from a sparse matrix.
 *
 * This function template extracts a specified row from a sparse matrix and
 * returns it as a new sparse matrix (vector) of size M x 1.
 *
 * @tparam M The number of rows in the sparse matrix.
 * @tparam Index The index of the column to extract.
 * @return SparseAvailableGetRow<M, SparseAvailable, Index> A sparse matrix
 * (vector) containing the extracted row.
 */
template <std::size_t M, std::size_t Index, typename SparseAvailable>
using SparseAvailableRow = SparseAvailableGetRow<M, SparseAvailable, Index>;

/**
 * @brief Defines the type of a sparse matrix that can hold a specific row from
 * a sparse matrix.
 *
 * This type alias creates a sparse matrix type that can hold a specific row
 * from a sparse matrix, indexed by Index.
 *
 * @tparam T The data type of the matrix elements.
 * @tparam M The number of rows in the sparse matrix.
 * @tparam Index The index of the column to extract.
 * @tparam SparseAvailable The sparse matrix availability type.
 */
template <typename T, std::size_t M, std::size_t Index,
          typename SparseAvailable>
using SparseCol_Type =
    SparseMatrix_Type<T, SparseAvailableRow<M, Index, SparseAvailable>>;

template <typename T, std::size_t M, std::size_t N, typename SparseAvailable,
          std::size_t COL, std::size_t COL_Index>
struct GetRow_Loop {
  /**
   * @brief Computes a specific operation on the input sparse matrix and stores
   * the result in the provided result vector.
   *
   * This static function extracts a particular column (indexed by COL_Index)
   * from the input sparse matrix and assigns it to the result vector. It then
   * recursively processes the remaining rows by invoking GetRow_Loop with a
   * decremented column index.
   *
   * @tparam T         The data type of the matrix elements.
   * @tparam M         The number of rows in the matrix.
   * @tparam N         The number of columns in the matrix.
   * @tparam SparseAvailable The sparse matrix availability type.
   * @tparam COL       The row index to operate on.
   * @tparam COL_Index The current column index being processed.
   * @param matrix     The input sparse matrix of type Matrix<DefSparse, T, M,
   * N, SparseAvailable>.
   * @param result     The output sparse matrix (vector) of type
   * SparseCol_Type<T, M, COL, SparseAvailable> to store the computed result.
   */
  static void compute(const Matrix<DefSparse, T, M, N, SparseAvailable> &matrix,
                      SparseCol_Type<T, M, COL, SparseAvailable> &result) {

    result.template set<COL_Index, 0>(matrix.template get<COL_Index, COL>());
    GetRow_Loop<T, M, N, SparseAvailable, COL, COL_Index - 1>::compute(matrix,
                                                                       result);
  }
};

template <typename T, std::size_t M, std::size_t N, typename SparseAvailable,
          std::size_t COL>
struct GetRow_Loop<T, M, N, SparseAvailable, COL, 0> {
  /**
   * @brief Computes a specific operation on the input sparse matrix and stores
   * the result in the provided result vector.
   *
   * This static function extracts the first row (index 0) from the input
   * sparse matrix and assigns it to the result vector. It serves as the base
   * case for the recursive processing of rows.
   *
   * @tparam T   The data type of the matrix elements.
   * @tparam M   The number of rows in the matrix.
   * @tparam N   The number of columns in the matrix.
   * @tparam SparseAvailable The sparse matrix availability type.
   * @tparam COL The row index to operate on.
   * @param matrix The input sparse matrix of type Matrix<DefSparse, T, M, N,
   * SparseAvailable>.
   * @param result The output sparse matrix (vector) of type
   * SparseCol_Type<T, M, COL, SparseAvailable> to store the computed result.
   */
  static void compute(const Matrix<DefSparse, T, M, N, SparseAvailable> &matrix,
                      SparseCol_Type<T, M, COL, SparseAvailable> &result) {

    result.template set<0, 0>(matrix.template get<0, COL>());
  }
};

/**
 * @brief Retrieves a specific row from a sparse matrix.
 *
 * This function template extracts a specified row from a sparse matrix and
 * returns it as a new sparse matrix (vector) of size M x 1.
 *
 * @tparam T The data type of the matrix elements.
 * @tparam M The number of rows in the sparse matrix.
 * @tparam N The number of columns in the sparse matrix.
 * @tparam SparseAvailable The sparse matrix availability type.
 * @tparam COL The index of the column to extract.
 * @return SparseCol_Type<T, M, COL, SparseAvailable> A sparse matrix (vector)
 * containing the extracted row.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable,
          std::size_t COL>
using GetRow = GetRow_Loop<T, M, N, SparseAvailable, COL, M - 1>;

} // namespace GetSparseMatrixOperation

/**
 * @brief Extracts a specific row from a sparse matrix.
 *
 * This function template retrieves a specified row from a sparse matrix and
 * returns it as a new sparse matrix (vector) of size M x 1.
 *
 * @tparam COL The index of the column to extract.
 * @tparam T The data type of the matrix elements.
 * @tparam M The number of rows in the sparse matrix.
 * @tparam N The number of columns in the sparse matrix.
 * @tparam SparseAvailable The sparse matrix availability type.
 * @param matrix The input sparse matrix from which to extract the row.
 * @return GetSparseMatrixOperation::SparseCol_Type<T, M, COL,
 * SparseAvailable> A sparse matrix (vector) containing the extracted row.
 */
template <std::size_t COL, typename T, std::size_t M, std::size_t N,
          typename SparseAvailable>
inline auto get_row(const Matrix<DefSparse, T, M, N, SparseAvailable> &matrix)
    -> GetSparseMatrixOperation::SparseCol_Type<T, M, COL, SparseAvailable> {

  GetSparseMatrixOperation::SparseCol_Type<T, M, COL, SparseAvailable> result;

  GetSparseMatrixOperation::GetRow<T, M, N, SparseAvailable, COL>::compute(
      matrix, result);

  return result;
}

/* Set */
namespace SetMatrixOperation {

template <typename Matrix_Type, typename RowVector_Type, std::size_t COL,
          std::size_t COL_Index>
struct SetRow_Loop {
  /**
   * @brief Computes a specific operation on the input matrix and sets the
   * corresponding row vector values.
   *
   * This static function assigns a particular column (indexed by COL_Index) of
   * the row vector to the specified row of the matrix. It then recursively
   * processes the remaining rows by invoking SetRow_Loop with a decremented
   * column index.
   *
   * @tparam Matrix_Type The type of the matrix to set values in.
   * @tparam RowVector_Type The type of the row vector containing values to set.
   * @tparam COL The row index to operate on.
   * @tparam COL_Index The current column index being processed.
   * @param matrix The input matrix of type Matrix_Type.
   * @param row_vector The row vector containing values to set in the matrix.
   */
  static void compute(Matrix_Type &matrix, const RowVector_Type &row_vector) {

    matrix.template set<COL_Index, COL>(
        row_vector.template get<COL_Index, 0>());
    SetRow_Loop<Matrix_Type, RowVector_Type, COL, COL_Index - 1>::compute(
        matrix, row_vector);
  }
};

template <typename Matrix_Type, typename RowVector_Type, std::size_t COL>
struct SetRow_Loop<Matrix_Type, RowVector_Type, COL, 0> {
  /**
   * @brief Computes a specific operation on the input matrix and sets the
   * corresponding row vector values.
   *
   * This static function assigns the first row (index 0) of the row vector
   * to the specified row of the matrix. It serves as the base case for the
   * recursive processing of rows.
   *
   * @tparam Matrix_Type The type of the matrix to set values in.
   * @tparam RowVector_Type The type of the row vector containing values to set.
   * @tparam COL The row index to operate on.
   * @param matrix The input matrix of type Matrix_Type.
   * @param row_vector The row vector containing values to set in the matrix.
   */
  static void compute(Matrix_Type &matrix, const RowVector_Type &row_vector) {

    matrix.template set<0, COL>(row_vector.template get<0, 0>());
  }
};

/**
 * @brief Sets a specific row in a matrix with values from a row vector.
 *
 * This type alias defines a loop structure that sets the specified row of the
 * matrix with values from the provided row vector. It processes all rows
 * of the row vector.
 *
 * @tparam Matrix_Type The type of the matrix to set values in.
 * @tparam RowVector_Type The type of the row vector containing values to set.
 * @tparam COL The row index to operate on.
 */
template <typename Matrix_Type, typename RowVector_Type, std::size_t COL>
using SetRow =
    SetRow_Loop<Matrix_Type, RowVector_Type, COL, (Matrix_Type::ROWS - 1)>;

} // namespace SetMatrixOperation

/**
 * @brief Sets a specific row in a matrix with values from a row vector.
 *
 * This function template assigns the values from a row vector to a specified
 * row in the matrix. It processes all rows of the row vector.
 *
 * @tparam COL The index of the column to set in the matrix.
 * @tparam Matrix_Type The type of the matrix to set values in.
 * @tparam RowVector_Type The type of the row vector containing values to set.
 * @param matrix The input matrix where the row will be set.
 * @param row_vector The row vector containing values to set in the matrix.
 */
template <std::size_t COL, typename Matrix_Type, typename RowVector_Type>
inline void set_row(Matrix_Type &matrix, const RowVector_Type &row_vector) {

  SetMatrixOperation::SetRow<Matrix_Type, RowVector_Type, COL>::compute(
      matrix, row_vector);
}

/* Concatenate block, any size */
namespace ConcatenateBlockOperation {

/**
 * @brief Concatenates two matrices horizontally.
 *
 * This type alias defines the type of the resulting matrix when two matrices
 * are concatenated horizontally. The resulting matrix has the same number of
 * rows as the input matrices and a number of columns equal to the sum of the
 * columns of the input matrices.
 *
 * @tparam Left_Type The type of the left matrix to concatenate.
 * @tparam Right_Type The type of the right matrix to concatenate.
 */
template <std::size_t Row_Offset, std::size_t N, typename ArgsTuple_Type,
          std::size_t Col_Index>
struct ConcatenateBlockColumns {

  using Arg_Type = typename std::tuple_element<(Row_Offset + Col_Index),
                                               ArgsTuple_Type>::type;

  using type = ConcatenateHorizontally_Type<
      typename ConcatenateBlockColumns<Row_Offset, N, ArgsTuple_Type,
                                       (Col_Index - 1)>::type,
      Arg_Type>;
};

/**
 * @brief Concatenates two matrices horizontally.
 *
 * This type alias defines the type of the resulting matrix when two matrices
 * are concatenated horizontally. The resulting matrix has the same number of
 * rows as the input matrices and a number of columns equal to the sum of the
 * columns of the input matrices.
 *
 * @tparam Row_Offset The column offset for concatenation.
 * @tparam N The total number of columns to concatenate.
 * @tparam ArgsTuple_Type The type of the tuple containing arguments.
 */
template <std::size_t Row_Offset, std::size_t N, typename ArgsTuple_Type>
struct ConcatenateBlockColumns<Row_Offset, N, ArgsTuple_Type, 0> {

  using type = typename std::tuple_element<Row_Offset, ArgsTuple_Type>::type;
};

/**
 * @brief Concatenates two matrices vertically.
 *
 * This type alias defines the type of the resulting matrix when two matrices
 * are concatenated vertically. The resulting matrix has the same number of
 * columns as the input matrices and a number of rows equal to the sum of the
 * rows of the input matrices.
 *
 * @tparam Top_Type The type of the top matrix to concatenate.
 * @tparam Bottom_Type The type of the bottom matrix to concatenate.
 */
template <std::size_t N, typename ArgsTuple_Type, std::size_t Row_Index>
struct ConcatenateBlockRows {

  using Arg_Type =
      typename ConcatenateBlockColumns<(Row_Index * N), N, ArgsTuple_Type,
                                       (N - 1)>::type;

  using type = ConcatenateVertically_Type<
      typename ConcatenateBlockRows<N, ArgsTuple_Type, (Row_Index - 1)>::type,
      Arg_Type>;
};

/**
 * @brief Concatenates two matrices vertically.
 *
 * This type alias defines the type of the resulting matrix when two matrices
 * are concatenated vertically. The resulting matrix has the same number of
 * columns as the input matrices and a number of rows equal to the sum of the
 * rows of the input matrices.
 *
 * @tparam N The total number of columns to concatenate.
 * @tparam ArgsTuple_Type The type of the tuple containing arguments.
 */
template <std::size_t N, typename ArgsTuple_Type>
struct ConcatenateBlockRows<N, ArgsTuple_Type, 0> {

  using type =
      typename ConcatenateBlockColumns<0, N, ArgsTuple_Type, (N - 1)>::type;
};

/**
 * @brief Concatenates a block of matrices based on the provided arguments.
 *
 * This type alias defines the type of the resulting matrix when a block of
 * matrices is concatenated based on the specified M, N, and ArgsTuple_Type.
 * The resulting matrix has M rows and N columns, where each element is
 * determined by the corresponding argument in the tuple.
 *
 * @tparam M The number of rows in the block.
 * @tparam N The number of columns in the block.
 * @tparam ArgsTuple_Type The type of the tuple containing arguments for
 * concatenation.
 */
template <std::size_t M, std::size_t N, typename ArgsTuple_Type>
struct ConcatenateBlock {

  using type = typename ConcatenateBlockRows<N, ArgsTuple_Type, (M - 1)>::type;
};

/**
 * @brief Concatenates a block of matrices based on the provided arguments.
 *
 * This type alias defines the type of the resulting matrix when a block of
 * matrices is concatenated based on the specified M, N, and ArgsTuple_Type.
 * The resulting matrix has M rows and N columns, where each element is
 * determined by the corresponding argument in the tuple.
 *
 * @tparam M The number of rows in the block.
 * @tparam N The number of columns in the block.
 * @tparam ArgsTuple_Type The type of the tuple containing arguments for
 * concatenation.
 */
template <std::size_t M, std::size_t N, typename Tuple, typename... Args>
struct ConcatenateArgsType {
  using type = typename ConcatenateBlock<
      M, N,
      decltype(std::tuple_cat(std::declval<Tuple>(),
                              std::make_tuple(std::declval<Args>()...)))>::type;
};

/**
 * @brief Type alias for the concatenated arguments type.
 *
 * This type alias defines the type of the concatenated arguments based on the
 * specified M, N, Tuple, and Args.
 *
 * @tparam M The number of rows in the block.
 * @tparam N The number of columns in the block.
 * @tparam Tuple The tuple containing previous arguments.
 * @tparam Args The additional arguments to concatenate.
 */
template <std::size_t M, std::size_t N, typename Tuple, typename... Args>
using ArgsType_t = typename ConcatenateArgsType<M, N, Tuple, Args...>::type;

/**
 * @brief Concatenates arguments into a block matrix.
 *
 * This function template concatenates the provided arguments into a block
 * matrix of size M x N, ensuring that the total number of arguments matches M
 * * N.
 *
 * @tparam M The number of rows in the block.
 * @tparam N The number of columns in the block.
 * @tparam Concatenate_Type The type of the concatenated matrix.
 * @tparam Tuple The tuple containing previous arguments.
 * @param Concatenated The concatenated matrix to update.
 * @param previousArgs The tuple containing previously concatenated arguments.
 */
template <std::size_t M, std::size_t N, typename Concatenate_Type,
          typename Tuple, typename Last>
inline void concatenate_args(Concatenate_Type &Concatenated,
                             const Tuple &previousArgs, Last last) {

  auto all_args = std::tuple_cat(previousArgs, std::make_tuple(last));

  using UpdatedArgsType = decltype(all_args);

  constexpr std::size_t TUPLE_SIZE = std::tuple_size<UpdatedArgsType>::value;

  static_assert(TUPLE_SIZE == (M * N),
                "Number of arguments must be equal to M * N.");

  using ConcatenateMatrix_Type =
      typename ConcatenateBlock<M, N, UpdatedArgsType>::type;

  PartMatrixOperation::TupleRow<M, N, ConcatenateMatrix_Type, UpdatedArgsType,
                                0, M>::substitute(Concatenated, all_args);
}

/**
 * @brief Concatenates multiple arguments into a block matrix.
 *
 * This function template recursively concatenates the provided arguments into
 * a block matrix of size M x N, ensuring that the total number of arguments
 * matches M * N.
 *
 * @tparam M The number of rows in the block.
 * @tparam N The number of columns in the block.
 * @tparam Concatenate_Type The type of the concatenated matrix.
 * @tparam Tuple The tuple containing previous arguments.
 * @tparam First The first argument to concatenate.
 * @tparam Rest The remaining arguments to concatenate.
 */
template <std::size_t M, std::size_t N, typename Concatenate_Type,
          typename Tuple, typename First, typename... Rest>
inline void concatenate_args(Concatenate_Type &Concatenated,
                             const Tuple &previousArgs, First first,
                             Rest... rest) {

  auto updatedArgs = std::tuple_cat(previousArgs, std::make_tuple(first));

  return concatenate_args<M, N>(Concatenated, updatedArgs, rest...);
}

/**
 * @brief Calculates the concatenated block matrix from the provided arguments.
 *
 * This function template initializes the concatenated block matrix and
 * recursively concatenates the provided arguments into it.
 *
 * @tparam M The number of rows in the block.
 * @tparam N The number of columns in the block.
 * @tparam Args The types of the arguments to concatenate.
 * @param Concatenated The concatenated matrix to update.
 * @param args The arguments to concatenate into the block matrix.
 */
template <std::size_t M, std::size_t N, typename... Args>
inline void calculate(ArgsType_t<M, N, std::tuple<>, Args...> &Concatenated,
                      Args... args) {
  static_assert(M > 0, "M must be greater than 0.");
  static_assert(N > 0, "N must be greater than 0.");

  return concatenate_args<M, N>(Concatenated, std::make_tuple(), args...);
}

} // namespace ConcatenateBlockOperation

/**
 * @brief Updates a concatenated block matrix with new arguments.
 *
 * This function template updates the provided concatenated block matrix with
 * the specified arguments, ensuring that the total number of arguments matches
 * M * N.
 *
 * @tparam M The number of rows in the block.
 * @tparam N The number of columns in the block.
 * @tparam Concatenate_Type The type of the concatenated matrix.
 * @tparam Args The types of the arguments to concatenate.
 * @param Concatenated The concatenated matrix to update.
 * @param args The arguments to concatenate into the block matrix.
 */
template <std::size_t M, std::size_t N, typename Concatenate_Type,
          typename... Args>
inline void update_block_concatenated_matrix(Concatenate_Type &Concatenated,
                                             Args... args) {

  static_assert(M > 0, "M must be greater than 0.");
  static_assert(N > 0, "N must be greater than 0.");

  ConcatenateBlockOperation::calculate<M, N>(Concatenated, args...);
}

/**
 * @brief Concatenates multiple arguments into a block matrix.
 *
 * This function template concatenates the provided arguments into a block
 * matrix of size M x N, ensuring that the total number of arguments matches M
 * * N.
 *
 * @tparam M The number of rows in the block.
 * @tparam N The number of columns in the block.
 * @tparam Args The types of the arguments to concatenate.
 * @return ConcatenateBlockOperation::ArgsType_t<M, N, std::tuple<>, Args...>
 * A concatenated block matrix containing the provided arguments.
 */
template <std::size_t M, std::size_t N, typename... Args>
inline auto concatenate_block(Args... args)
    -> ConcatenateBlockOperation::ArgsType_t<M, N, std::tuple<>, Args...> {

  ConcatenateBlockOperation::ArgsType_t<M, N, std::tuple<>, Args...>
      Concatenated;

  ConcatenateBlockOperation::calculate<M, N>(Concatenated, args...);

  return Concatenated;
}

/* Concatenate block Type */
template <std::size_t M, std::size_t N, typename... Args>
using ConcatenateBlock_Type =
    typename ConcatenateBlockOperation::ArgsType_t<M, N, std::tuple<>, Args...>;

/* tile */
namespace TileOperation {

/**
 * @brief Generates tile types for a block of matrices.
 *
 * This struct recursively generates a type that represents a block of
 * matrices (tiles) based on the specified dimensions M and N, and the
 * matrix type. It uses the ConcatenateBlock_Type to create the appropriate
 * tile type.
 *
 * @tparam M The number of rows in the tile.
 * @tparam N The number of columns in the tile.
 * @tparam Count The number of matrices to concatenate (used in recursion).
 * @tparam MATRIX_Type The type of the matrix used in the tile.
 * @tparam Args The types of the arguments to include in the tuple.
 */
template <std::size_t M, std::size_t N, std::size_t Count, typename MATRIX_Type,
          typename... Args>
struct GenerateTileTypes {
  using type = typename GenerateTileTypes<M, N, (Count - 1), MATRIX_Type,
                                          MATRIX_Type, Args...>::type;
};

template <std::size_t M, std::size_t N, typename MATRIX_Type, typename... Args>
struct GenerateTileTypes<M, N, 0, MATRIX_Type, Args...> {
  using type = ConcatenateBlock_Type<M, N, Args...>;
};

} // namespace TileOperation

/**
 * @brief Type alias for a tile type with specified dimensions and matrix type.
 *
 * This type alias defines a tile type based on the specified M, N, and
 * MATRIX_Type. It uses the TileOperation::GenerateTileTypes to generate the
 * appropriate tile type.
 *
 * @tparam M The number of rows in the tile.
 * @tparam N The number of columns in the tile.
 * @tparam MATRIX_Type The type of the matrix used in the tile.
 */
template <std::size_t M, std::size_t N, typename MATRIX_Type>
using Tile_Type =
    typename TileOperation::GenerateTileTypes<M, N, M * N, MATRIX_Type>::type;

namespace TileOperation {

/**
 * @brief Index sequence for tile operations.
 *
 * This struct defines an index sequence for tile operations, allowing for
 * compile-time generation of indices for tile elements.
 *
 * @tparam Indices The indices for the tile elements.
 */
template <std::size_t... Indices> struct index_sequence_for_tile {};

/**
 * @brief Helper struct to generate an index sequence for tile operations.
 *
 * This struct recursively generates an index sequence for tile operations,
 * allowing for compile-time generation of indices based on the specified size
 * N.
 *
 * @tparam N The size of the index sequence to generate.
 * @tparam Indices The indices for the tile elements (used in recursion).
 */
template <std::size_t N, std::size_t... Indices>
struct make_index_sequence_for_tile_impl
    : make_index_sequence_for_tile_impl<N - 1, N - 1, Indices...> {};

/**
 * @brief Specialization of make_index_sequence_for_tile_impl for the base case.
 *
 * This specialization defines the index sequence when N is 0, providing the
 * final type for the index sequence.
 *
 * @tparam Indices The indices for the tile elements (used in recursion).
 */
template <std::size_t... Indices>
struct make_index_sequence_for_tile_impl<0, Indices...> {
  using type = index_sequence_for_tile<Indices...>;
};

/**
 * @brief Generates an index sequence for tile operations.
 *
 * This type alias generates an index sequence for tile operations based on the
 * specified size N. It uses the make_index_sequence_for_tile_impl to create
 * the appropriate index sequence type.
 *
 * @tparam N The size of the index sequence to generate.
 */
template <std::size_t N>
using make_index_sequence_for_tile =
    typename make_index_sequence_for_tile_impl<N>::type;

/**
 * @brief Repeats a matrix type a specified number of times.
 *
 * This struct recursively generates a type that represents a tuple of the
 * specified matrix type repeated a given number of times.
 *
 * @tparam Count The number of times to repeat the matrix type.
 * @tparam MATRIX_Type The type of the matrix to repeat.
 * @tparam Args The types of the arguments to include in the tuple.
 */
template <std::size_t Count, typename MATRIX_Type, typename... Args>
struct RepeatMatrix {
  using type =
      typename RepeatMatrix<Count - 1, MATRIX_Type, MATRIX_Type, Args...>::type;
};

/**
 * @brief Specialization of RepeatMatrix for the base case.
 *
 * This specialization defines the type when Count is 0, providing a tuple of
 * the specified argument types.
 *
 * @tparam MATRIX_Type The type of the matrix to repeat (not used here).
 * @tparam Args The types of the arguments to include in the tuple.
 */
template <typename MATRIX_Type, typename... Args>
struct RepeatMatrix<0, MATRIX_Type, Args...> {
  using type = std::tuple<Args...>;
};

/**
 * @brief Updates a concatenated matrix with multiple matrices.
 *
 * This function template updates the provided concatenated matrix with the
 * specified matrices, ensuring that the total number of matrices matches M * N.
 *
 * @tparam M The number of rows in the tile.
 * @tparam N The number of columns in the tile.
 * @tparam MATRIX_Type The type of the matrices to concatenate.
 * @tparam Indices The indices for the tile elements (used in recursion).
 * @param Concatenated The concatenated matrix to update.
 * @param matrix The matrices to concatenate into the block matrix.
 */
template <std::size_t M, std::size_t N, typename MATRIX_Type,
          std::size_t... Indices>
inline void calculate(Tile_Type<M, N, MATRIX_Type> &Concatenated,
                      const MATRIX_Type &matrix,
                      index_sequence_for_tile<Indices...>) {

  update_block_concatenated_matrix<M, N>(
      Concatenated, (static_cast<void>(Indices), matrix)...);
}

} // namespace TileOperation

/**
 * @brief Updates a concatenated matrix with a single matrix.
 *
 * This function template updates the provided concatenated matrix with the
 * specified matrix, ensuring that the total number of elements matches M * N.
 *
 * @tparam M The number of rows in the tile.
 * @tparam N The number of columns in the tile.
 * @tparam MATRIX_Type The type of the matrix to concatenate.
 * @param Concatenated The concatenated matrix to update.
 * @param matrix The matrix to concatenate into the block matrix.
 */
template <std::size_t M, std::size_t N, typename MATRIX_Type>
inline void
update_tile_concatenated_matrix(Tile_Type<M, N, MATRIX_Type> &Concatenated,
                                const MATRIX_Type &matrix) {

  static_assert(M > 0, "M must be greater than 0.");
  static_assert(N > 0, "N must be greater than 0.");

  constexpr std::size_t TotalCount = M * N;

  TileOperation::calculate<M, N>(
      Concatenated, matrix,
      TileOperation::make_index_sequence_for_tile<TotalCount>{});
}

/**
 * @brief Concatenates a matrix into a tile of specified dimensions.
 *
 * This function template concatenates the provided matrix into a tile of size
 * M x N, ensuring that the total number of elements matches M * N.
 *
 * @tparam M The number of rows in the tile.
 * @tparam N The number of columns in the tile.
 * @tparam MATRIX_Type The type of the matrix to concatenate.
 * @param matrix The matrix to concatenate into the tile.
 * @return Tile_Type<M, N, MATRIX_Type> A tile containing the concatenated
 * matrix.
 */
template <std::size_t M, std::size_t N, typename MATRIX_Type>
inline auto concatenate_tile(const MATRIX_Type &matrix)
    -> Tile_Type<M, N, MATRIX_Type> {

  Tile_Type<M, N, MATRIX_Type> Concatenated;

  update_tile_concatenated_matrix<M, N>(Concatenated, matrix);

  return Concatenated;
}

namespace ReshapeOperation {

// when J_idx < N
template <typename To_Type, typename From_Type, std::size_t I,
          std::size_t J_idx>
struct Row {
  /**
   * @brief Substitutes a specific column of the from_matrix into the to_matrix.
   *
   * This static function substitutes the values from a specific column of the
   * from_matrix (indexed by I and J_idx) into the to_matrix at the
   * corresponding position. It then recursively processes the remaining rows
   * by invoking substitute with a decremented column index.
   *
   * @tparam To_Type The type of the destination matrix.
   * @tparam From_Type The type of the source matrix.
   * @tparam I The current row index being processed.
   * @tparam J_idx The current column index being processed.
   * @param to_matrix The destination matrix where values are substituted.
   * @param from_matrix The source matrix containing values to substitute.
   */
  static void substitute(To_Type &to_matrix, const From_Type &from_matrix) {

    constexpr std::size_t NUMBER_OF_ELEMENT = I * From_Type::COLS + J_idx;

    constexpr std::size_t FROM_MATRIX_ROW_INDEX =
        static_cast<std::size_t>(NUMBER_OF_ELEMENT / From_Type::ROWS);
    constexpr std::size_t FROM_MATRIX_COL_INDEX =
        NUMBER_OF_ELEMENT - FROM_MATRIX_ROW_INDEX * From_Type::ROWS;

    static_assert(FROM_MATRIX_COL_INDEX < From_Type::ROWS,
                  "The column index is out of range for the from_matrix.");
    static_assert(FROM_MATRIX_ROW_INDEX < From_Type::COLS,
                  "The row index is out of range for the from_matrix.");

    constexpr std::size_t TO_MATRIX_ROW_INDEX =
        static_cast<std::size_t>(NUMBER_OF_ELEMENT / To_Type::ROWS);
    constexpr std::size_t TO_MATRIX_COL_INDEX =
        NUMBER_OF_ELEMENT - TO_MATRIX_ROW_INDEX * To_Type::ROWS;

    static_assert(TO_MATRIX_COL_INDEX < To_Type::ROWS,
                  "The column index is out of range for the to_matrix.");
    static_assert(TO_MATRIX_ROW_INDEX < To_Type::COLS,
                  "The row index is out of range for the to_matrix.");

    to_matrix.template set<TO_MATRIX_COL_INDEX, TO_MATRIX_ROW_INDEX>(
        from_matrix
            .template get<FROM_MATRIX_COL_INDEX, FROM_MATRIX_ROW_INDEX>());
    Row<To_Type, From_Type, I, J_idx - 1>::substitute(to_matrix, from_matrix);
  }
};

// column recursion termination
template <typename To_Type, typename From_Type, std::size_t I>
struct Row<To_Type, From_Type, I, 0> {
  /**
   * @brief Substitutes the first row of the from_matrix into the to_matrix.
   *
   * This static function substitutes the values from the first row (index 0)
   * of the from_matrix into the to_matrix at the corresponding position.
   *
   * @tparam To_Type The type of the destination matrix.
   * @tparam From_Type The type of the source matrix.
   * @param to_matrix The destination matrix where values are substituted.
   * @param from_matrix The source matrix containing values to substitute.
   */
  static void substitute(To_Type &to_matrix, const From_Type &from_matrix) {

    constexpr std::size_t NUMBER_OF_ELEMENT = I * From_Type::COLS;

    constexpr std::size_t FROM_MATRIX_ROW_INDEX =
        static_cast<std::size_t>(NUMBER_OF_ELEMENT / From_Type::ROWS);
    constexpr std::size_t FROM_MATRIX_COL_INDEX =
        NUMBER_OF_ELEMENT - FROM_MATRIX_ROW_INDEX * From_Type::ROWS;

    static_assert(FROM_MATRIX_COL_INDEX < From_Type::ROWS,
                  "The column index is out of range for the from_matrix.");
    static_assert(FROM_MATRIX_ROW_INDEX < From_Type::COLS,
                  "The row index is out of range for the from_matrix.");

    constexpr std::size_t TO_MATRIX_ROW_INDEX =
        static_cast<std::size_t>(NUMBER_OF_ELEMENT / To_Type::ROWS);
    constexpr std::size_t TO_MATRIX_COL_INDEX =
        NUMBER_OF_ELEMENT - TO_MATRIX_ROW_INDEX * To_Type::ROWS;

    static_assert(TO_MATRIX_COL_INDEX < To_Type::ROWS,
                  "The column index is out of range for the to_matrix.");
    static_assert(TO_MATRIX_ROW_INDEX < To_Type::COLS,
                  "The row index is out of range for the to_matrix.");

    to_matrix.template set<TO_MATRIX_COL_INDEX, TO_MATRIX_ROW_INDEX>(
        from_matrix
            .template get<FROM_MATRIX_COL_INDEX, FROM_MATRIX_ROW_INDEX>());
  }
};

// when I_idx < M
template <typename To_Type, typename From_Type, std::size_t M, std::size_t N,
          std::size_t I_idx>
struct Column {
  /**
   * @brief Substitutes a specific row of the from_matrix into the to_matrix.
   *
   * This static function substitutes the values from a specific row of the
   * from_matrix (indexed by I_idx) into the to_matrix at the corresponding
   * position. It then recursively processes the remaining cols by invoking
   * substitute with a decremented row index.
   *
   * @tparam To_Type The type of the destination matrix.
   * @tparam From_Type The type of the source matrix.
   * @tparam M The number of rows in the matrices.
   * @tparam N The number of columns in the matrices.
   * @tparam I_idx The current row index being processed.
   * @param to_matrix The destination matrix where values are substituted.
   * @param from_matrix The source matrix containing values to substitute.
   */
  static void substitute(To_Type &to_matrix, const From_Type &from_matrix) {
    Row<To_Type, From_Type, I_idx, N - 1>::substitute(to_matrix, from_matrix);
    Column<To_Type, From_Type, M, N, I_idx - 1>::substitute(to_matrix,
                                                            from_matrix);
  }
};

// row recursion termination
template <typename To_Type, typename From_Type, std::size_t M, std::size_t N>
struct Column<To_Type, From_Type, M, N, 0> {
  /**
   * @brief Substitutes the first column of the from_matrix into the to_matrix.
   *
   * This static function substitutes the values from the first column (index 0)
   * of the from_matrix into the to_matrix at the corresponding position.
   *
   * @tparam To_Type The type of the destination matrix.
   * @tparam From_Type The type of the source matrix.
   * @param to_matrix The destination matrix where values are substituted.
   * @param from_matrix The source matrix containing values to substitute.
   */
  static void substitute(To_Type &to_matrix, const From_Type &from_matrix) {
    Row<To_Type, From_Type, 0, N - 1>::substitute(to_matrix, from_matrix);
  }
};

/**
 * @brief Substitutes values from a source matrix into a destination matrix.
 *
 * This function template substitutes the values from a source matrix into a
 * destination matrix, ensuring that both matrices have the same number of
 * elements.
 *
 * @tparam To_Type The type of the destination matrix.
 * @tparam From_Type The type of the source matrix.
 * @param to_matrix The destination matrix where values are substituted.
 * @param from_matrix The source matrix containing values to substitute.
 */
template <typename To_Type, typename From_Type>
inline void substitute(To_Type &to_matrix, const From_Type &from_matrix) {
  Column<To_Type, From_Type, From_Type::ROWS, From_Type::COLS,
         (From_Type::ROWS - 1)>::substitute(to_matrix, from_matrix);
}

} // namespace ReshapeOperation

/**
 * @brief Updates a reshaped matrix with values from a source matrix.
 *
 * This function template updates the provided reshaped matrix with the values
 * from a source matrix, ensuring that both matrices have the same number of
 * elements.
 *
 * @tparam To_Type The type of the destination matrix.
 * @tparam From_Type The type of the source matrix.
 * @param to_matrix The destination matrix where values are substituted.
 * @param from_matrix The source matrix containing values to substitute.
 */
template <typename To_Type, typename From_Type>
inline void update_reshaped_matrix(To_Type &to_matrix,
                                   const From_Type &from_matrix) {

  static_assert(From_Type::ROWS * From_Type::COLS ==
                    To_Type::ROWS * To_Type::COLS,
                "The number of elements in the source and destination matrices "
                "must be the same.");

  ReshapeOperation::substitute(to_matrix, from_matrix);
}

/* Reshape (So far, it can only outputs Dense Matrix.) */

/**
 * @brief Reshapes a source matrix into a destination matrix of specified size.
 *
 * This function template reshapes the provided source matrix into a new
 * destination matrix of size M x N, ensuring that the total number of elements
 * matches between the source and destination matrices.
 *
 * @tparam M The number of rows in the destination matrix.
 * @tparam N The number of columns in the destination matrix.
 * @tparam From_Type The type of the source matrix.
 * @param from_matrix The source matrix to reshape.
 * @return DenseMatrix_Type<typename From_Type::Value_Complex_Type, M, N>
 * A reshaped matrix containing the values from the source matrix.
 */
template <std::size_t M, std::size_t N, typename From_Type>
inline auto reshape(const From_Type &from_matrix)
    -> DenseMatrix_Type<typename From_Type::Value_Complex_Type, M, N> {

  static_assert(From_Type::ROWS * From_Type::COLS == M * N,
                "The number of elements in the source and destination matrices "
                "must be the same.");

  using To_Type =
      DenseMatrix_Type<typename From_Type::Value_Complex_Type, M, N>;

  To_Type to_matrix;

  ReshapeOperation::substitute(to_matrix, from_matrix);

  return to_matrix;
}

namespace NormalizationOperation {

/* Real value operation */

template <typename T, typename Matrix_Type, std::size_t I, std::size_t J,
          bool Value_Exists>
struct RealSumSquaresTemplate {};

template <typename T, typename Matrix_Type, std::size_t I, std::size_t J>
struct RealSumSquaresTemplate<T, Matrix_Type, I, J, false> {
  /**
   * @brief Adds the square of a non-existent value to the sum of squares.
   *
   * This static function is a specialization for the case when the value at
   * position (I, J) does not exist in the matrix. In this case, it does not
   * contribute to the sum of squares, and the function simply returns without
   * modifying the sum_of_squares variable.
   *
   * @tparam T The type of the sum of squares variable.
   * @tparam Matrix_Type The type of the matrix being processed.
   * @tparam I The row index being processed.
   * @tparam J The column index being processed.
   */
  static void sum_squares(T &sum_of_squares, const Matrix_Type &matrix) {

    static_cast<void>(sum_of_squares);
    static_cast<void>(matrix);
    // Do nothing.
  }
};

template <typename T, typename Matrix_Type, std::size_t I, std::size_t J>
struct RealSumSquaresTemplate<T, Matrix_Type, I, J, true> {
  /**
   * @brief Adds the square of an existing value to the sum of squares.
   *
   * This static function is a specialization for the case when the value at
   * position (I, J) exists in the matrix. It retrieves the value, computes its
   * square, and adds it to the sum_of_squares variable.
   *
   * @tparam T The type of the sum of squares variable.
   * @tparam Matrix_Type The type of the matrix being processed.
   * @tparam I The row index being processed.
   * @tparam J The column index being processed.
   */
  static void sum_squares(T &sum_of_squares, const Matrix_Type &matrix) {

    T value = matrix.template get<I, J>();
    sum_of_squares += value * value;
  }
};

// when J_idx < N
template <typename T, typename Matrix_Type, std::size_t I, std::size_t J_idx>
struct RealColumn {
  /**
   * @brief Recursively sums the squares of values in a specific column of the
   * matrix.
   *
   * This static function recursively processes a specific column of the matrix
   * (indexed by I and J_idx) to compute the sum of squares of its values. It
   * first adds the square of the value at (I, J_idx) to the sum_of_squares
   * variable, and then continues to process the remaining columns by invoking
   * sum_squares with a decremented column index.
   *
   * @tparam T The type of the sum of squares variable.
   * @tparam Matrix_Type The type of the matrix being processed.
   * @tparam I The row index being processed.
   * @tparam J_idx The current column index being processed.
   * @param sum_of_squares The variable that accumulates the sum of squares.
   * @param matrix The matrix being processed to compute the sum of squares.
   */
  static void sum_squares(T &sum_of_squares, const Matrix_Type &matrix) {

    RealSumSquaresTemplate<T, Matrix_Type, I, J_idx,
                           Matrix_Type::SparseAvailable_Type::lists[I][J_idx]>::
        sum_squares(sum_of_squares, matrix);

    RealColumn<T, Matrix_Type, I, J_idx - 1>::sum_squares(sum_of_squares,
                                                          matrix);
  }
};

// column recursion termination
template <typename T, typename Matrix_Type, std::size_t I>
struct RealColumn<T, Matrix_Type, I, 0> {
  /**
   * @brief Sums the square of the value in the first column of the matrix.
   *
   * This static function is a specialization for the case when the column index
   * is 0. It adds the square of the value at (I, 0) to the sum_of_squares
   * variable, and does not continue to process any further columns since this
   * is the base case for the recursion.
   *
   * @tparam T The type of the sum of squares variable.
   * @tparam Matrix_Type The type of the matrix being processed.
   * @tparam I The row index being processed.
   * @param sum_of_squares The variable that accumulates the sum of squares.
   * @param matrix The matrix being processed to compute the sum of squares.
   */
  static void sum_squares(T &sum_of_squares, const Matrix_Type &matrix) {

    RealSumSquaresTemplate<T, Matrix_Type, I, 0,
                           Matrix_Type::SparseAvailable_Type::lists[I][0]>::
        sum_squares(sum_of_squares, matrix);
  }
};

// when I_idx < M
template <typename T, typename Matrix_Type, std::size_t M, std::size_t N,
          std::size_t I_idx>
struct RealRow {
  /**
   * @brief Recursively sums the squares of values in a specific row of the
   * matrix.
   *
   * This static function recursively processes a specific row of the matrix
   * (indexed by I_idx) to compute the sum of squares of its values. It first
   * processes the columns of the current row by invoking RealColumn, and then
   * continues to process the remaining rows by invoking sum_squares with a
   * decremented row index.
   *
   * @tparam T The type of the sum of squares variable.
   * @tparam Matrix_Type The type of the matrix being processed.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam I_idx The current row index being processed.
   * @param sum_of_squares The variable that accumulates the sum of squares.
   * @param matrix The matrix being processed to compute the sum of squares.
   */
  static void sum_squares(T &sum_of_squares, const Matrix_Type &matrix) {

    RealColumn<T, Matrix_Type, I_idx, N - 1>::sum_squares(sum_of_squares,
                                                          matrix);
    RealRow<T, Matrix_Type, M, N, I_idx - 1>::sum_squares(sum_of_squares,
                                                          matrix);
  }
};

// row recursion termination
template <typename T, typename Matrix_Type, std::size_t M, std::size_t N>
struct RealRow<T, Matrix_Type, M, N, 0> {
  /**
   * @brief Sums the squares of values in the first row of the matrix.
   *
   * This static function is a specialization for the case when the row index is
   * 0. It processes the columns of the first row by invoking RealColumn, and
   * does not continue to process any further rows since this is the base case
   * for the recursion.
   *
   * @tparam T The type of the sum of squares variable.
   * @tparam Matrix_Type The type of the matrix being processed.
   * @tparam M The number of rows in the matrix (not used here).
   * @tparam N The number of columns in the matrix.
   * @param sum_of_squares The variable that accumulates the sum of squares.
   * @param matrix The matrix being processed to compute the sum of squares.
   */
  static void sum_squares(T &sum_of_squares, const Matrix_Type &matrix) {

    RealColumn<T, Matrix_Type, 0, N - 1>::sum_squares(sum_of_squares, matrix);
  }
};

/* Complex value operation */

template <typename T, typename Matrix_Type, std::size_t I, std::size_t J,
          bool Value_Exists>
struct ComplexSumSquaresTemplate {};

template <typename T, typename Matrix_Type, std::size_t I, std::size_t J>
struct ComplexSumSquaresTemplate<T, Matrix_Type, I, J, false> {
  /**
   * @brief Adds the square of a non-existent complex value to the sum of
   * squares.
   *
   * This static function is a specialization for the case when the complex
   * value at position (I, J) does not exist in the matrix. In this case, it
   * does not contribute to the sum of squares, and the function simply returns
   * without modifying the sum_of_squares variable.
   *
   * @tparam T The type of the sum of squares variable.
   * @tparam Matrix_Type The type of the matrix being processed.
   * @tparam I The row index being processed.
   * @tparam J The column index being processed.
   */
  static void sum_squares(T &sum_of_squares, const Matrix_Type &matrix) {

    static_cast<void>(sum_of_squares);
    static_cast<void>(matrix);
    // Do nothing.
  }
};

template <typename T, typename Matrix_Type, std::size_t I, std::size_t J>
struct ComplexSumSquaresTemplate<T, Matrix_Type, I, J, true> {
  /**
   * @brief Adds the square of an existing complex value to the sum of squares.
   *
   * This static function is a specialization for the case when the complex
   * value at position (I, J) exists in the matrix. It retrieves the complex
   * value, computes the sum of squares of its real and imaginary parts, and
   * adds it to the sum_of_squares variable.
   *
   * @tparam T The type of the sum of squares variable.
   * @tparam Matrix_Type The type of the matrix being processed.
   * @tparam I The row index being processed.
   * @tparam J The column index being processed.
   */
  static void sum_squares(T &sum_of_squares, const Matrix_Type &matrix) {

    using Value_Complex_Type = typename Matrix_Type::Value_Complex_Type;

    Value_Complex_Type value = matrix.template get<I, J>();
    sum_of_squares += value.real * value.real + value.imag * value.imag;
  }
};

// when J_idx < N
template <typename T, typename Matrix_Type, std::size_t I, std::size_t J_idx>
struct ComplexColumn {
  /**
   * @brief Recursively sums the squares of complex values in a specific column
   * of the matrix.
   *
   * This static function recursively processes a specific column of the matrix
   * (indexed by I and J_idx) to compute the sum of squares of its complex
   * values. It first adds the square of the complex value at (I, J_idx) to
   * the sum_of_squares variable, and then continues to process the remaining
   * columns by invoking sum_squares with a decremented column index.
   *
   * @tparam T The type of the sum of squares variable.
   * @tparam Matrix_Type The type of the matrix being processed.
   * @tparam I The row index being processed.
   * @tparam J_idx The current column index being processed.
   * @param sum_of_squares The variable that accumulates the sum of squares.
   * @param matrix The matrix being processed to compute the sum of squares.
   */
  static void sum_squares(T &sum_of_squares, const Matrix_Type &matrix) {

    ComplexSumSquaresTemplate<T, Matrix_Type, I, J_idx,
                              Matrix_Type::SparseAvailable_Type::lists
                                  [I][J_idx]>::sum_squares(sum_of_squares,
                                                           matrix);

    ComplexColumn<T, Matrix_Type, I, J_idx - 1>::sum_squares(sum_of_squares,
                                                             matrix);
  }
};

// column recursion termination
template <typename T, typename Matrix_Type, std::size_t I>
struct ComplexColumn<T, Matrix_Type, I, 0> {
  /**
   * @brief Sums the squares of complex values in the first column of the
   * matrix.
   *
   * This static function is a specialization for the case when the column index
   * is 0. It adds the square of the complex value at (I, 0) to the
   * sum_of_squares variable, and does not continue to process any further
   * columns since this is the base case for the recursion.
   *
   * @tparam T The type of the sum of squares variable.
   * @tparam Matrix_Type The type of the matrix being processed.
   * @tparam I The row index being processed.
   * @param sum_of_squares The variable that accumulates the sum of squares.
   * @param matrix The matrix being processed to compute the sum of squares.
   */
  static void sum_squares(T &sum_of_squares, const Matrix_Type &matrix) {

    ComplexSumSquaresTemplate<T, Matrix_Type, I, 0,
                              Matrix_Type::SparseAvailable_Type::lists[I][0]>::
        sum_squares(sum_of_squares, matrix);
  }
};

// when I_idx < M
template <typename T, typename Matrix_Type, std::size_t M, std::size_t N,
          std::size_t I_idx>
struct ComplexRow {
  /**
   * @brief Recursively sums the squares of complex values in a specific row of
   * the matrix.
   *
   * This static function recursively processes a specific row of the matrix
   * (indexed by I_idx) to compute the sum of squares of its complex values. It
   * first processes the columns of the current row by invoking ComplexColumn,
   * and then continues to process the remaining rows by invoking sum_squares
   * with a decremented row index.
   *
   * @tparam T The type of the sum of squares variable.
   * @tparam Matrix_Type The type of the matrix being processed.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam I_idx The current row index being processed.
   * @param sum_of_squares The variable that accumulates the sum of squares.
   * @param matrix The matrix being processed to compute the sum of squares.
   */
  static void sum_squares(T &sum_of_squares, const Matrix_Type &matrix) {

    ComplexColumn<T, Matrix_Type, I_idx, N - 1>::sum_squares(sum_of_squares,
                                                             matrix);
    ComplexRow<T, Matrix_Type, M, N, I_idx - 1>::sum_squares(sum_of_squares,
                                                             matrix);
  }
};

// row recursion termination
template <typename T, typename Matrix_Type, std::size_t M, std::size_t N>
struct ComplexRow<T, Matrix_Type, M, N, 0> {
  /**
   * @brief Sums the squares of complex values in the first row of the matrix.
   *
   * This static function is a specialization for the case when the row index is
   * 0. It processes the columns of the first row by invoking ComplexColumn, and
   * does not continue to process any further rows since this is the base case
   * for the recursion.
   *
   * @tparam T The type of the sum of squares variable.
   * @tparam Matrix_Type The type of the matrix being processed.
   * @tparam M The number of rows in the matrix (not used here).
   * @tparam N The number of columns in the matrix.
   * @param sum_of_squares The variable that accumulates the sum of squares.
   * @param matrix The matrix being processed to compute the sum of squares.
   */
  static void sum_squares(T &sum_of_squares, const Matrix_Type &matrix) {

    ComplexColumn<T, Matrix_Type, 0, N - 1>::sum_squares(sum_of_squares,
                                                         matrix);
  }
};

template <typename Matrix_Type, typename isComplex> struct Normalizer {};

template <typename Matrix_Type>
struct Normalizer<Matrix_Type, std::false_type> {
  /**
   * @brief Computes the norm of a matrix with real values.
   *
   * This static function computes the norm of a matrix by calculating the sum
   * of squares of its real values and then taking the square root of that sum.
   *
   * @tparam Matrix_Type The type of the matrix for which to compute the norm.
   * @param matrix The matrix for which to compute the norm.
   * @return typename Matrix_Type::Value_Type The computed norm of the matrix.
   */
  static auto norm(const Matrix_Type &matrix) ->
      typename Matrix_Type::Value_Type {

    using ValueType = typename Matrix_Type::Value_Type;

    ValueType sum_of_squares = static_cast<ValueType>(0);

    RealRow<ValueType, Matrix_Type, Matrix_Type::ROWS, Matrix_Type::COLS,
            (Matrix_Type::ROWS - 1)>::sum_squares(sum_of_squares, matrix);

    return PythonMath::sqrt(sum_of_squares);
  }
};

template <typename Matrix_Type> struct Normalizer<Matrix_Type, std::true_type> {
  /**
   * @brief Computes the norm of a matrix with complex values.
   *
   * This static function computes the norm of a matrix by calculating the sum
   * of squares of its complex values (considering both real and imaginary
   * parts) and then taking the square root of that sum.
   *
   * @tparam Matrix_Type The type of the matrix for which to compute the norm.
   * @param matrix The matrix for which to compute the norm.
   * @return typename Matrix_Type::Value_Type The computed norm of the matrix.
   */
  static auto norm(const Matrix_Type &matrix) ->
      typename Matrix_Type::Value_Type {

    using ValueType = typename Matrix_Type::Value_Type;

    ValueType sum_of_squares = static_cast<ValueType>(0);

    ComplexRow<ValueType, Matrix_Type, Matrix_Type::ROWS, Matrix_Type::COLS,
               (Matrix_Type::ROWS - 1)>::sum_squares(sum_of_squares, matrix);

    return PythonMath::sqrt(sum_of_squares);
  }
};

} // namespace NormalizationOperation

/**
 * @brief Computes the norm of a matrix.
 *
 * This function template computes the norm of a matrix by determining whether
 * the matrix contains complex values or not, and then invoking the appropriate
 * normalization operation to calculate the norm based on the type of values in
 * the matrix.
 *
 * @tparam Matrix_Type The type of the matrix for which to compute the norm.
 * @param matrix The matrix for which to compute the norm.
 * @return typename Matrix_Type::Value_Type The computed norm of the matrix.
 */
template <typename Matrix_Type>
inline auto norm(const Matrix_Type &matrix) ->
    typename Matrix_Type::Value_Type {

  using IsComplexTrait =
      Base::Matrix::Is_Complex_Type<typename Matrix_Type::Value_Complex_Type>;

  using Is_Complex_Type_ =
      typename std::conditional<IsComplexTrait::value, std::true_type,
                                std::false_type>::type;

  return NormalizationOperation::Normalizer<Matrix_Type, Is_Complex_Type_>()
      .norm(matrix);
}

/* Search sorted vectors */

namespace SearchSortedOperation {

template <bool Right, typename T, std::size_t M, std::size_t N>
inline std::size_t search(const Matrix<DefDense, T, M, N> &sorted,
                          const T &value) {
  static_assert(M == 1 || N == 1, "searchsorted requires a sorted vector.");
  static_assert(std::is_arithmetic<T>::value,
                "searchsorted requires real or integer values.");

  const bool value_is_nan = PythonNumpy::isnan(value);
  std::size_t first = 0;
  for (std::size_t last = M * N; first < last;) {
    const std::size_t mid = first + (last - first) / 2;
    const T entry =
        NumpyMathDetail::value_at(sorted, M == 1 ? 0 : mid, M == 1 ? mid : 0);
    // NaNs form one equal group after all numeric values.
    const bool advance =
        PythonNumpy::isnan(entry)
            ? (Right && value_is_nan)
            : (value_is_nan || (Right ? entry <= value : entry < value));
    if (advance) {
      first = mid + 1;
    } else {
      last = mid;
    }
  }
  return first;
}

template <bool Right, typename T, std::size_t M, std::size_t N,
          typename Queries>
inline auto search(const Matrix<DefDense, T, M, N> &sorted, const Queries &v)
    -> DenseMatrix_Type<std::size_t, Queries::ROWS, Queries::COLS> {
  static_assert(std::is_same<T, typename Queries::Value_Complex_Type>::value,
                "searchsorted requires matching element types.");
  return NumpyMathDetail::map_dense<std::size_t>(
      v, [&](const T &value) { return search<Right>(sorted, value); });
}

} // namespace SearchSortedOperation

/** @brief Finds the first insertion position in an ascending dense vector. */
template <typename Sorted, typename Query>
inline auto searchsorted(const Sorted &sorted, const Query &v)
    -> decltype(SearchSortedOperation::search<false>(sorted, v)) {
  return SearchSortedOperation::search<false>(sorted, v);
}

/** @brief Finds the insertion position after the last equal value. */
template <typename Sorted, typename Query>
inline auto searchsorted_right(const Sorted &sorted, const Query &v)
    -> decltype(SearchSortedOperation::search<true>(sorted, v)) {
  return SearchSortedOperation::search<true>(sorted, v);
}

/* Conditional selection */

namespace WhereOperation {

// A scalar supplies the same value at every coordinate of the condition.
template <typename Operand, std::size_t M, std::size_t N> struct OperandRow {
  using Value = Operand;
  OperandRow(const Operand &operand, std::size_t) : scalar(operand) {}
  const Value &get(std::size_t) const { return scalar; }

private:
  const Value &scalar;
};

template <typename C, typename T, std::size_t R, std::size_t K, typename S,
          std::size_t M, std::size_t N>
struct OperandRow<Matrix<C, T, R, K, S>, M, N>
    : NumpyMathDetail::RowReader<Matrix<C, T, R, K, S>> {
  using Input = Matrix<C, T, R, K, S>;
  using Reader = NumpyMathDetail::RowReader<Input>;
  using Value = T;
  static_assert(Input::ROWS == M && Input::COLS == N,
                "where requires arrays with the same shape as the condition.");
  OperandRow(const Input &operand, std::size_t row) : Reader(operand, row) {}
};

} // namespace WhereOperation

/** @brief Selects x or y at each position, broadcasting scalar choices. */
template <typename Condition, typename X, typename Y>
inline auto where(const Condition &condition, const X &x, const Y &y)
    -> DenseMatrix_Type<typename WhereOperation::OperandRow<
                            X, Condition::ROWS, Condition::COLS>::Value,
                        Condition::ROWS, Condition::COLS> {
  using XRow = WhereOperation::OperandRow<X, Condition::ROWS, Condition::COLS>;
  using YRow = WhereOperation::OperandRow<Y, Condition::ROWS, Condition::COLS>;
  using T = typename XRow::Value;
  static_assert(std::is_same<T, typename YRow::Value>::value,
                "where requires matching element types for x and y.");
  DenseMatrix_Type<T, Condition::ROWS, Condition::COLS> result;
  for (std::size_t row = 0; row < Condition::ROWS; ++row) {
    NumpyMathDetail::RowReader<Condition> mask(condition, row);
    XRow x_row(x, row);
    YRow y_row(y, row);
    for (std::size_t col = 0; col < Condition::COLS; ++col) {
      const bool select_x = NumpyMathDetail::nonzero_value(mask.get(col));
      result.matrix.data[col][row] = select_x ? x_row.get(col) : y_row.get(col);
    }
  }
  return result;
}

/* Nonzero coordinates */

/** @brief Nonzero positions of a vector. The first count indices are valid. */
template <std::size_t Capacity> struct NonzeroVectorResult {
  std::array<std::size_t, Capacity> indices;
  std::size_t count;
};

/** @brief Nonzero matrix coordinates in row-major order, valid up to count. */
template <std::size_t Capacity> struct NonzeroMatrixResult {
  std::array<std::size_t, Capacity> rows;
  std::array<std::size_t, Capacity> cols;
  std::size_t count;
};

namespace NonzeroOperation {

template <std::size_t C>
inline void append(NonzeroVectorResult<C> &result, std::size_t row,
                   std::size_t col) {
  // In a row or column vector one of the two coordinates is always zero.
  result.indices[result.count++] = row + col;
}

template <std::size_t C>
inline void append(NonzeroMatrixResult<C> &result, std::size_t row,
                   std::size_t col) {
  result.rows[result.count] = row;
  result.cols[result.count] = col;
  ++result.count;
}

template <typename A, typename Storage = typename A::Matrix_Type>
struct Capacity : std::integral_constant<std::size_t, A::ROWS * A::COLS> {};

template <typename A>
struct Capacity<A, DefDiag> : std::integral_constant<std::size_t, A::ROWS> {};

template <typename A>
struct Capacity<A, DefSparse>
    : std::integral_constant<std::size_t, A::NumberOfValues> {};

template <typename A>
using Result =
    typename std::conditional<A::ROWS == 1 || A::COLS == 1,
                              NonzeroVectorResult<Capacity<A>::value>,
                              NonzeroMatrixResult<Capacity<A>::value>>::type;

} // namespace NonzeroOperation

/** @brief Collects the coordinates of nonzero values in fixed storage. */
template <typename A>
inline auto nonzero(const A &input) -> NonzeroOperation::Result<A> {
  NonzeroOperation::Result<A> result{};
  NumpyMathDetail::visit_stored(
      input, [&](std::size_t row, std::size_t col, std::size_t,
                 const typename A::Value_Complex_Type &value) {
        if (NumpyMathDetail::nonzero_value(value)) {
          NonzeroOperation::append(result, row, col);
        }
      });
  return result;
}

} // namespace PythonNumpy

#endif // PYTHON_NUMPY_BASE_SIMPLIFIED_ACTION_HPP_
