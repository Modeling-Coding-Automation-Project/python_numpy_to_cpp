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
#include <cstddef>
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
 * @brief Multiplies corresponding entries using shared reverse row-major
 * traversal.
 *
 * @tparam Out Output matrix type with room for every input coordinate.
 * @tparam A Left matrix type.
 * @tparam B Right matrix type.
 * @param[out] out Destination for the element-wise products.
 * @param a Left operand.
 * @param b Right operand.
 */
template <class Out, class A, class B>
inline void multiply(Out &out, const A &a, const B &b, std::true_type) {
  static_assert(Out::ROWS >= A::ROWS && Out::COLS >= A::COLS,
                "Output is too small");
  NumpyMathDetail::stored_positions<true>(
      DefDense{}, a, [&](NumpyMathDetail::Position p) {
        MatrixTraversal::write(out, p.row, p.col,
                               MatrixTraversal::read(a, p.row, p.col) *
                                   MatrixTraversal::read(b, p.row, p.col));
      });
}
/**
 * @brief Multiplies corresponding entries using the recursive coordinate
 * templates.
 *
 * @tparam Out Output matrix type with room for every input coordinate.
 * @tparam A Left matrix type.
 * @tparam B Right matrix type.
 * @param[out] out Destination for the element-wise products.
 * @param a Left operand.
 * @param b Right operand.
 */
template <class Out, class A, class B>
inline void multiply(Out &out, const A &a, const B &b, std::false_type) {
  Column<Out, A, B, A::ROWS, A::COLS, A::ROWS - 1>::compute(out, a, b);
}

/**
 * @brief Checks that both inputs have the same shape and computes their
 * element-wise product.
 *
 * @tparam Out_Type Destination matrix type.
 * @tparam In_A_Type First input matrix type.
 * @tparam In_B_Type Second input matrix type.
 * @param[out] Out Matrix receiving the products.
 * @param A First operand.
 * @param B Second operand.
 */
template <typename Out_Type, typename In_A_Type, typename In_B_Type>
inline void compute(Out_Type &Out, const In_A_Type &A, const In_B_Type &B) {
  static_assert(In_A_Type::ROWS == In_B_Type::ROWS,
                "In_A_Type::ROWS != In_B_Type::ROWS");
  static_assert(In_A_Type::COLS == In_B_Type::COLS,
                "In_A_Type::COLS != In_B_Type::COLS");

  constexpr std::size_t M = In_A_Type::ROWS;
  constexpr std::size_t N = In_A_Type::COLS;

  using Shared = std::integral_constant<
      bool, MatrixTraversal::Share<In_A_Type, In_B_Type, M, N>::value &&
                MatrixTraversal::SupportsAccess<Out_Type>::value>;
  multiply(Out, A, B, Shared{});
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

/** @brief Selects matrix multiplication in the given orientations. */
struct NoTranspose {};
/** @brief Selects multiplication by a left column vector treated as a row. */
struct TransposeLeft {};
/** @brief Selects multiplication by a right row vector treated as a column. */
struct TransposeRight {};

/**
 * @brief Determines the contraction length and orientations from the input
 * types.
 * @tparam A Left dense, diagonal, or sparse matrix type.
 * @tparam B Right matrix type with matching elements and contraction length.
 */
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

/**
 * @brief Multiplies operands through their existing matrix product.
 * @param a Left operand.
 * @param b Right operand.
 * @return The product in the storage format selected by operator*.
 */
template <typename A, typename B>
inline auto matrix_product(const A &a, const B &b, NoTranspose)
    -> decltype(a * b) {
  return a * b;
}

/**
 * @brief Computes the product with the transpose of the left operand.
 * @param a Left operand.
 * @param b Right operand.
 * @return The product computed directly by the transpose kernel.
 */
template <typename A, typename B>
inline auto matrix_product(const A &a, const B &b, TransposeLeft)
    -> decltype(ATranspose_mul_B(a, b)) {
  return ATranspose_mul_B(a, b);
}

/**
 * @brief Computes the product with the transpose of the right operand.
 * @param a Left operand.
 * @param b Right operand.
 * @return The product computed directly by the transpose kernel.
 */
template <typename A, typename B>
inline auto matrix_product(const A &a, const B &b, TransposeRight)
    -> decltype(A_mul_BTranspose(a, b)) {
  return A_mul_BTranspose(a, b);
}

/**
 * @brief Computes one dot-product entry by traversing the contracted
 * dimension.
 *
 * Shape determines the orientation of vector operands. A diagonal operand
 * restricts the contraction to the one possible diagonal contribution.
 *
 * @tparam A Left matrix type.
 * @tparam B Right matrix type.
 * @param row Logical output row.
 * @param col Logical output column.
 * @param a Left operand.
 * @param b Right operand.
 * @return Sum of products in ascending inner-index order.
 */
template <class A, class B>
inline typename A::Value_Complex_Type
shared_dot(std::size_t row, std::size_t col, const A &a, const B &b) {
  using S = Shape<A, B>;
  using T = typename A::Value_Complex_Type;
  constexpr bool diagonal =
      Is_Diag_Matrix<A>::value || Is_Diag_Matrix<B>::value;
  const auto start = Is_Diag_Matrix<A>::value   ? row
                     : Is_Diag_Matrix<B>::value ? col
                                                : 0;
  T sum{};
  Base::Matrix::IndexRange::apply<diagonal ? 1 : S::INNER>([&](std::size_t i) {
    const auto k = start + i;
    const T x = MatrixTraversal::read(a, S::TRANSPOSE_LEFT ? k : row,
                                      S::TRANSPOSE_LEFT ? row : k);
    const T y = MatrixTraversal::read(b, S::TRANSPOSE_RIGHT ? col : k,
                                      S::TRANSPOSE_RIGHT ? k : col);
    sum = NumpyMathDetail::add(sum, NumpyMathDetail::multiply(x, y));
  });
  return sum;
}

/**
 * @brief Accumulates a dot product at one compile-time output coordinate.
 *
 * @tparam Row Output row, or zero for a scalar result.
 * @tparam Col Output column, or zero for a scalar result.
 * @tparam A Left matrix type.
 * @tparam B Right matrix type.
 */
template <std::size_t Row, std::size_t Col, typename A, typename B>
struct Contraction {
  using T = typename A::Value_Complex_Type;
  using S = Shape<A, B>;

  // A diagonal operand contributes only the term at its diagonal.
  static constexpr std::size_t START = Is_Diag_Matrix<A>::value   ? Row
                                       : Is_Diag_Matrix<B>::value ? Col
                                                                  : 0;
  static constexpr std::size_t COUNT =
      Is_Diag_Matrix<A>::value || Is_Diag_Matrix<B>::value ? 1 : S::INNER;

  /**
   * @brief Adds one pair of elements using their compile-time coordinates.
   * @tparam I Offset into the contraction, starting at zero.
   * @param a Left operand.
   * @param b Right operand.
   * @param[in,out] sum Sum of the products visited so far.
   */
  template <std::size_t I> static void apply(const A &a, const B &b, T &sum) {
    constexpr std::size_t k = START + I;
    constexpr std::size_t left_row = S::TRANSPOSE_LEFT ? k : Row;
    constexpr std::size_t left_col = S::TRANSPOSE_LEFT ? Row : k;
    constexpr std::size_t right_row = S::TRANSPOSE_RIGHT ? Col : k;
    constexpr std::size_t right_col = S::TRANSPOSE_RIGHT ? k : Col;
    const T x = NumpyMathDetail::value_at<left_row, left_col>(a);
    const T y = NumpyMathDetail::value_at<right_row, right_col>(b);
    sum = NumpyMathDetail::add(sum, NumpyMathDetail::multiply(x, y));
  }

  /**
   * @brief Computes the contraction using shared inner-index traversal.
   *
   * @param a Left operand.
   * @param b Right operand.
   * @return Dot product for (Row, Col), or zero for an empty contraction.
   */
  static T compute(const A &a, const B &b, std::true_type) {
    return shared_dot(Row, Col, a, b);
  }
  /**
   * @brief Selects the contraction traversal for this operand type and length.
   *
   * @param a Left operand.
   * @param b Right operand.
   * @return Dot product for (Row, Col), or zero for an empty contraction.
   */
  static T compute(const A &a, const B &b) {
    return compute(a, b, MatrixTraversal::Share<A, B, COUNT>{});
  }
  /**
   * @brief Computes the contraction by expanding a template for each inner
   * index.
   *
   * @param a Left operand.
   * @param b Right operand.
   * @return Dot product for (Row, Col), or zero for an empty contraction.
   */
  static T compute(const A &a, const B &b, std::false_type) {
    T sum{};
    NumpyMathDetail::for_indices<COUNT, Contraction>(a, b, sum);
    return sum;
  }
};

/**
 * @brief Selects a matrix result and the arithmetic appropriate to its
 * elements.
 * @tparam A Left matrix type.
 * @tparam B Right matrix type.
 * @tparam Vectors True when both operands are vectors.
 */
template <typename A, typename B,
          bool Vectors =
              (Shape<A, B>::LEFT_VECTOR && Shape<A, B>::RIGHT_VECTOR)>
struct Product {
  using T = typename A::Value_Complex_Type;
  using Orientation = typename Shape<A, B>::Orientation;
  using Result = decltype(matrix_product(
      std::declval<const A &>(), std::declval<const B &>(), Orientation{}));

  /**
   * @brief Computes a floating-point or complex product with the existing
   * kernel.
   * @param a Left operand.
   * @param b Right operand.
   * @return Product in the kernel's original storage format.
   */
  static Result compute(const A &a, const B &b, std::false_type) {
    return matrix_product(a, b, Orientation{});
  }

  /**
   * @brief Writes one integer or boolean product directly to its stored
   * position.
   * @tparam Row Logical output row.
   * @tparam Col Logical output column.
   * @tparam Index Position in the stored output values.
   * @param[out] result Matrix receiving this element.
   * @param a Left operand.
   * @param b Right operand.
   */
  template <std::size_t Row, std::size_t Col, std::size_t Index>
  static void apply(Result &result, const A &a, const B &b) {
    NumpyMathDetail::write_stored<Row, Col, Index>(
        result, Contraction<Row, Col, A, B>::compute(a, b));
  }

  /**
   * @brief Writes one dot-product entry at a known output position.
   *
   * @param p Logical row, column, and slot supplied by the traversal.
   * @param[in,out] result Product matrix containing the target entry.
   * @param a Left operand.
   * @param b Right operand.
   */
  static void apply(NumpyMathDetail::Position p, Result &result, const A &a,
                    const B &b) {
    NumpyMathDetail::write_stored(result, p, shared_dot(p.row, p.col, a, b));
  }
  /**
   * @brief Computes stored coordinates with modular integer or boolean
   * arithmetic.
   * @param a Left operand.
   * @param b Right operand.
   * @return Product with the same storage format as the existing matrix kernel.
   */
  static Result compute(const A &a, const B &b, std::true_type) {
    Result result;
    using Shared = MatrixTraversal::Share<A, B, Result::ROWS, Result::COLS>;
    NumpyMathDetail::visit_stored_implement<Product>(Shared{}, result, a, b);
    return result;
  }

  /**
   * @brief Dispatches to the product for the element type.
   * @param a Left operand.
   * @param b Right operand.
   * @return Matrix product.
   */
  static Result compute(const A &a, const B &b) {
    return compute(a, b, std::is_integral<T>{});
  }
};

/**
 * @brief Returns a scalar for two row or column vectors.
 * @tparam A Left vector type.
 * @tparam B Right vector type.
 */
template <typename A, typename B> struct Product<A, B, true> {
  using Result = typename A::Value_Complex_Type;

  /**
   * @brief Contracts two vectors without conjugating complex values.
   * @param a Left vector.
   * @param b Right vector of the same length.
   * @return The scalar sum of products.
   */
  static Result compute(const A &a, const B &b) {
    return Contraction<0, 0, A, B>::compute(a, b);
  }
};

} // namespace DotOperation

/**
 * @brief Computes the NumPy dot product of vectors or two-dimensional matrices.
 * @tparam A Left dense, diagonal, or sparse matrix type.
 * @tparam B Right matrix type with matching element type and contraction
 * length.
 * @param a Left operand.
 * @param b Right operand.
 * @return A scalar for two vectors, a column for matrix-vector, a row for
 * vector-matrix, or the matrix product for two matrices.
 * @note Row and column vectors of equal length can be combined in either
 * orientation. Complex products use both operands without conjugation.
 */
template <typename A, typename B>
inline auto dot(const A &a, const B &b) ->
    typename DotOperation::Product<A, B>::Result {
  return DotOperation::Product<A, B>::compute(a, b);
}

/* Inner product */

namespace InnerProductOperation {

/** @brief Accumulates corresponding elements in reverse row-major order. */
struct Accumulate {
  /** @brief Adds one product using the usual arithmetic promotions. */
  template <std::size_t Row, std::size_t Col, class T, class A, class B>
  static void add(T &sum, const A &a, const B &b) {
    const auto x = NumpyMathDetail::value_at<Row, Col>(a);
    const auto y = NumpyMathDetail::value_at<Row, Col>(b);
    using Product = decltype(x * y);
    const Product term = NumpyMathDetail::multiply(static_cast<Product>(x),
                                                   static_cast<Product>(y));
    sum = static_cast<T>(NumpyMathDetail::add(static_cast<Product>(sum), term));
  }

  /** @brief Tests whether any coordinate is nonzero in both operands. */
  template <std::size_t Row, std::size_t Col, class A, class B>
  static void add(bool &sum, const A &a, const B &b) {
    sum = sum || (static_cast<bool>(NumpyMathDetail::value_at<Row, Col>(a)) &&
                  static_cast<bool>(NumpyMathDetail::value_at<Row, Col>(b)));
  }

  /** @brief Maps the fixed offset from the last element to a row and column. */
  template <std::size_t I, class T, class A, class B>
  static void apply(T &sum, const A &a, const B &b) {
    constexpr std::size_t index = A::ROWS * A::COLS - 1 - I;
    add<index / A::COLS, index % A::COLS>(sum, a, b);
  }
};

/**
 * @brief Accumulates the element-wise products using compile-time coordinates.
 *
 * Visits logical coordinates from the last row and column back to the first,
 * including implicit zeros.
 *
 * @tparam T Accumulator type taken from the left operand.
 * @tparam A Left matrix type.
 * @tparam B Right matrix type.
 * @param[in,out] sum Running inner product.
 * @param a Left operand.
 * @param b Right operand.
 */
template <class T, class A, class B>
inline void accumulate(T &sum, const A &a, const B &b, std::false_type) {
  NumpyMathDetail::for_indices<A::ROWS * A::COLS, Accumulate>(sum, a, b);
}
/**
 * @brief Adds one product using the operands' arithmetic promotion.
 *
 * @tparam T Accumulator type taken from the left operand.
 * @tparam A Left matrix type.
 * @tparam B Right matrix type.
 * @param[in,out] sum Running sum converted back to T after the addition.
 * @param a Left operand.
 * @param b Right operand.
 * @param p Coordinate of the two factors.
 */
template <class T, class A, class B>
inline void add_entry(T &sum, const A &a, const B &b,
                      NumpyMathDetail::Position p) {
  const auto x = MatrixTraversal::read(a, p.row, p.col);
  const auto y = MatrixTraversal::read(b, p.row, p.col);
  using Product = decltype(x * y);
  const auto term = NumpyMathDetail::multiply(static_cast<Product>(x),
                                              static_cast<Product>(y));
  sum = static_cast<T>(NumpyMathDetail::add(static_cast<Product>(sum), term));
}
/**
 * @brief Tests whether the two operands are both nonzero at the selected
 * coordinate.
 *
 * A true running result suppresses further element reads.
 *
 * @tparam A Left matrix type.
 * @tparam B Right matrix type.
 * @param[in,out] sum True once a matching pair has been found.
 * @param a Left operand.
 * @param b Right operand.
 * @param p Coordinate at which to test both operands.
 */
template <class A, class B>
inline void add_entry(bool &sum, const A &a, const B &b,
                      NumpyMathDetail::Position p) {
  sum = sum || (static_cast<bool>(MatrixTraversal::read(a, p.row, p.col)) &&
                static_cast<bool>(MatrixTraversal::read(b, p.row, p.col)));
}
/**
 * @brief Accumulates the element-wise products using shared index traversal.
 *
 * Visits logical coordinates from the last row and column back to the first,
 * including implicit zeros.
 *
 * @tparam T Accumulator type taken from the left operand.
 * @tparam A Left matrix type.
 * @tparam B Right matrix type.
 * @param[in,out] sum Running inner product.
 * @param a Left operand.
 * @param b Right operand.
 */
template <class T, class A, class B>
inline void accumulate(T &sum, const A &a, const B &b, std::true_type) {
  NumpyMathDetail::stored_positions<true>(
      DefDense{}, a,
      [&](NumpyMathDetail::Position p) { add_entry(sum, a, b, p); });
}

} // namespace InnerProductOperation

/**
 * @brief Sums the products of corresponding elements in two matrices.
 * @tparam A Left matrix type, which determines the accumulator type.
 * @tparam B Right matrix type with the same row and column counts as A.
 * @param a Left operand with real, integer, or boolean elements.
 * @param b Right operand with real, integer, or boolean elements.
 * @return A scalar of A::Value_Type. For a boolean left operand, the result
 * is true if both inputs are nonzero at any one coordinate.
 * @note Each sum is stored in the left element type. Traversal starts at the
 * bottom right and proceeds in reverse row-major order. An empty sum is zero.
 */
template <typename A, typename B>
inline auto inner_product(const A &a, const B &b) -> typename A::Value_Type {
  static_assert(A::ROWS == B::ROWS && A::COLS == B::COLS,
                "inner_product requires matching row and column counts.");
  using Left = typename std::decay<decltype(a.template get<0, 0>())>::type;
  using Right = typename std::decay<decltype(b.template get<0, 0>())>::type;
  static_assert(!Base::Matrix::Is_Complex_Type<Left>::value &&
                    !Base::Matrix::Is_Complex_Type<Right>::value,
                "inner_product does not support complex elements.");
  typename A::Value_Type sum{};
  InnerProductOperation::accumulate(
      sum, a, b, MatrixTraversal::Share<A, B, A::ROWS, A::COLS>{});
  return sum;
}

/* Get */
namespace GetDenseMatrixOperation {

/**
 * @brief Extracts one logical matrix column using shared row traversal.
 *
 * @tparam COL Zero-based source column index.
 */
template <std::size_t COL> struct SharedGetRow {
  /**
   * @brief Copies the source column into the destination vector in descending
   * row order.
   *
   * @tparam A Input matrix type.
   * @tparam Y Destination column-vector type.
   * @param a Matrix supplying column COL.
   * @param[out] y Vector receiving the entries in its first column.
   */
  template <typename A, typename Y> static void compute(const A &a, Y &y) {
    static_assert(COL < A::COLS, "Column index out of range");
    Base::Matrix::IndexRange::apply<A::ROWS>([&](std::size_t k) {
      const auto row = A::ROWS - 1 - k;
      MatrixTraversal::write(y, row, 0, MatrixTraversal::read(a, row, COL));
    });
  }
};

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

  using Kernel = typename std::conditional<
      MatrixTraversal::ShareStructural<DenseMatrix_Type<T, M, N>,
                                       decltype(result), M>::value,
      GetDenseMatrixOperation::SharedGetRow<COL>,
      GetDenseMatrixOperation::GetRow<T, M, N, COL>>::type;
  Kernel::compute(matrix, result);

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

  using Kernel = typename std::conditional<
      MatrixTraversal::ShareStructural<DiagMatrix_Type<T, M>, decltype(result),
                                       M>::value,
      GetDenseMatrixOperation::SharedGetRow<COL>,
      GetDiagMatrixOperation::GetRow<T, M, COL>>::type;
  Kernel::compute(matrix, result);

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

  using Kernel = typename std::conditional<
      MatrixTraversal::ShareStructural<
          Matrix<DefSparse, T, M, N, SparseAvailable>, decltype(result),
          M>::value,
      GetDenseMatrixOperation::SharedGetRow<COL>,
      GetSparseMatrixOperation::GetRow<T, M, N, SparseAvailable, COL>>::type;
  Kernel::compute(matrix, result);

  return result;
}

/* Set */
namespace SetMatrixOperation {

/**
 * @brief Assigns a logical matrix column using shared row traversal.
 *
 * @tparam COL Zero-based destination column index.
 */
template <std::size_t COL> struct SharedSetRow {
  /**
   * @brief Copies the first column of a vector into the selected matrix
   * column.
   *
   * @tparam A Destination matrix type.
   * @tparam V Source vector type with at least A::ROWS entries.
   * @param[in,out] a Matrix receiving the values in column COL.
   * @param v Vector supplying its first column.
   */
  template <typename A, typename V> static void compute(A &a, const V &v) {
    static_assert(COL < A::COLS && A::ROWS <= V::ROWS && V::COLS > 0,
                  "Column copy out of range");
    Base::Matrix::IndexRange::apply<A::ROWS>([&](std::size_t k) {
      const auto row = A::ROWS - 1 - k;
      MatrixTraversal::write(a, row, COL, MatrixTraversal::read(v, row, 0));
    });
  }
};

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

  using Kernel = typename std::conditional<
      MatrixTraversal::ShareStructural<Matrix_Type, RowVector_Type,
                                       Matrix_Type::ROWS>::value,
      SetMatrixOperation::SharedSetRow<COL>,
      SetMatrixOperation::SetRow<Matrix_Type, RowVector_Type, COL>>::type;
  Kernel::compute(matrix, row_vector);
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

/** @brief Size cutoffs for sharing the traversal of repeated tiles. */
constexpr std::size_t MIN_SHARED_TILE_EXTENT = 256;
constexpr std::size_t MAX_FIXED_TILE_COUNT = 256;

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

/**
 * @brief Describes one output row of a horizontally repeated availability
 * pattern.
 *
 * @tparam Mask Availability pattern of one source tile.
 * @tparam Row Row index within the source pattern.
 * @tparam Cols Pack of zero-based output column indices.
 */
template <typename Mask, std::size_t Row, typename Cols> struct TileRow;
/**
 * @brief Builds the availability flags for one row across all horizontal
 * repeats.
 *
 * Column C refers to column C modulo the source width.
 *
 * @tparam Mask Availability pattern of one source tile.
 * @tparam Row Row index within the source pattern.
 * @tparam C Zero-based output column indices.
 */
template <typename Mask, std::size_t Row, std::size_t... C>
struct TileRow<
    Mask, Row,
    Base::Matrix::TemplatesOperation::SparseDetail::IndexPack<C...>> {
  using type = ColumnAvailable<Mask::lists[Row][C % Mask::row_size]...>;
};
/**
 * @brief Describes the availability pattern of a rectangular grid of identical
 * tiles.
 *
 * @tparam Mask Availability pattern of one source tile.
 * @tparam Cols Pack of zero-based output column indices.
 * @tparam Rows Pack of zero-based output row indices.
 */
template <typename Mask, typename Cols, typename Rows> struct TileMask;
/**
 * @brief Expands the source row pattern across the full tiled result.
 *
 * Each output row selects a source row modulo the tile height. TileRow expands
 * it to the result width.
 *
 * @tparam Mask Availability pattern of one source tile.
 * @tparam Cols Pack of zero-based output column indices.
 * @tparam R Zero-based output row indices.
 */
template <typename Mask, typename Cols, std::size_t... R>
struct TileMask<
    Mask, Cols,
    Base::Matrix::TemplatesOperation::SparseDetail::IndexPack<R...>> {
  using type = SparseAvailable<
      typename TileRow<Mask, R % Mask::number_of_rows, Cols>::type...>;
};

/**
 * @brief Defines the sparse matrix type produced by repeating a structured
 * tile.
 *
 * The resulting pattern repeats the source availability flags in both
 * dimensions. The element type is inherited from the source.
 *
 * @tparam M Number of vertical repetitions.
 * @tparam N Number of horizontal repetitions.
 * @tparam A Source matrix type.
 * @tparam Storage Storage tag used to select the dense specialization.
 */
template <std::size_t M, std::size_t N, typename A,
          typename Storage = typename A::Matrix_Type>
struct RepeatedTile {
  using Rows =
      typename Base::Matrix::TemplatesOperation::SparseDetail::MakeIndexPack<
          M * A::ROWS>::type;
  using Columns =
      typename Base::Matrix::TemplatesOperation::SparseDetail::MakeIndexPack<
          N * A::COLS>::type;
  using Mask =
      typename TileMask<typename A::SparseAvailable_Type, Columns, Rows>::type;
  using type = SparseMatrix_Type<typename A::Value_Complex_Type, Mask>;
};
/**
 * @brief Defines the dense matrix type produced by tiling a dense source.
 *
 * Its shape is (M * A::ROWS, N * A::COLS).
 *
 * @tparam M Number of vertical repetitions.
 * @tparam N Number of horizontal repetitions.
 * @tparam A Source matrix type.
 */
template <std::size_t M, std::size_t N, typename A>
struct RepeatedTile<M, N, A, DefDense> {
  using type = DenseMatrix_Type<typename A::Value_Complex_Type, M * A::ROWS,
                                N * A::COLS>;
};

/**
 * @brief Selects shared coordinate traversal for a large grid of indexable
 * tiles.
 *
 * @tparam M Number of vertical repetitions.
 * @tparam N Number of horizontal repetitions.
 * @tparam A Source matrix type.
 */
template <std::size_t M, std::size_t N, typename A>
using SharedTile = std::integral_constant<
    bool, MatrixTraversal::SupportsAccess<A>::value &&
              (M >= MIN_SHARED_TILE_EXTENT || N >= MIN_SHARED_TILE_EXTENT ||
               (N != 0 && M > MAX_FIXED_TILE_COUNT / N))>;

} // namespace TileOperation

/**
 * @brief Matrix type formed by repeating an input matrix in a rectangular
 * grid.
 *
 * Large grids with indexed access use RepeatedTile. The coordinate
 * implementation derives the result type from the repeated block types.
 *
 * @tparam M Number of vertical repetitions.
 * @tparam N Number of horizontal repetitions.
 * @tparam MATRIX_Type Source matrix type.
 */
template <std::size_t M, std::size_t N, typename MATRIX_Type>
using Tile_Type = typename std::conditional<
    TileOperation::SharedTile<M, N, MATRIX_Type>::value,
    TileOperation::RepeatedTile<M, N, MATRIX_Type>,
    TileOperation::GenerateTileTypes<M, N, M * N, MATRIX_Type>>::type::type;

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

/**
 * @brief Fills a tiled matrix using the block-concatenation implementation.
 *
 * The index sequence supplies one source block for each of the M * N tile
 * positions.
 *
 * @tparam M Number of vertical repetitions.
 * @tparam N Number of horizontal repetitions.
 * @tparam Out Tiled output matrix type.
 * @tparam A Source matrix type.
 * @param[out] out Destination for all tile copies.
 * @param a Matrix to repeat.
 */
template <std::size_t M, std::size_t N, typename Out, typename A>
inline void update(Out &out, const A &a, std::false_type) {
  calculate<M, N>(out, a, make_index_sequence_for_tile<M * N>{});
}

/**
 * @brief Fills a tiled matrix by mapping output coordinates to the source
 * tile.
 *
 * Row and column indices wrap at the source height and width respectively.
 *
 * @tparam M Number of vertical repetitions.
 * @tparam N Number of horizontal repetitions.
 * @tparam Out Tiled output matrix type.
 * @tparam A Source matrix type.
 * @param[out] out Destination for all tile copies.
 * @param a Matrix to repeat.
 */
template <std::size_t M, std::size_t N, typename Out, typename A>
inline void update(Out &out, const A &a, std::true_type) {
  Base::Matrix::IndexRange::apply<Out::ROWS>([&](std::size_t i) {
    Base::Matrix::IndexRange::apply<Out::COLS>([&](std::size_t j) {
      MatrixTraversal::write(
          out, i, j, MatrixTraversal::read(a, i % A::ROWS, j % A::COLS));
    });
  });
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

  TileOperation::update<M, N>(Concatenated, matrix,
                              TileOperation::SharedTile<M, N, MATRIX_Type>{});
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

/**
 * @brief Reshapes a matrix while preserving its column-major linear index.
 *
 * Source positions are visited from the last column and row back to the first.
 */
struct SharedReshape {
  /**
   * @brief Copies each source entry to its position in the reshaped output.
   *
   * @tparam To Destination matrix type.
   * @tparam From Input matrix type with the same number of entries.
   * @param[out] out Destination with the requested shape.
   * @param in Matrix whose entries are read in column-major order.
   */
  template <typename To, typename From>
  static void substitute(To &out, const From &in) {
    Base::Matrix::IndexRange::apply_matrix_reverse<From::COLS, From::ROWS>(
        [&](std::size_t col, std::size_t row) {
          const auto slot = row + col * From::ROWS;
          MatrixTraversal::write(out, slot % To::ROWS, slot / To::ROWS,
                                 MatrixTraversal::read(in, row, col));
        });
  }
};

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
  using Kernel = typename std::conditional<
      MatrixTraversal::ShareStructural<To_Type, From_Type, From_Type::ROWS,
                                       From_Type::COLS>::value,
      SharedReshape,
      Column<To_Type, From_Type, From_Type::ROWS, From_Type::COLS,
             From_Type::ROWS - 1>>::type;
  Kernel::substitute(to_matrix, from_matrix);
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

/**
 * @brief Squares a real-valued entry for the norm reduction.
 *
 * @tparam T Type of the entry.
 * @param value Entry to square.
 * @return Product of value with itself.
 */
template <class T>
inline auto squared_value(const T &value) -> decltype(value * value) {
  return value * value;
}
/**
 * @brief Computes the squared magnitude of a complex entry for the norm
 * reduction.
 *
 * @tparam T Type of the real and imaginary components.
 * @param value Complex entry.
 * @return Sum of the squared real and imaginary components.
 */
template <class T>
inline auto squared_value(const Complex<T> &value)
    -> decltype(value.real * value.real + value.imag * value.imag) {
  return value.real * value.real + value.imag * value.imag;
}
/**
 * @brief Computes the Frobenius norm from the entries present in storage.
 *
 * The reduction visits stored positions in reverse order. Implicit zeros make
 * no contribution.
 *
 * @tparam A Input matrix type.
 * @tparam ComplexTag Tag indicating whether the element type is complex.
 * @param a Matrix whose norm is requested.
 * @return Square root of the sum of squared magnitudes.
 */
template <class A, class ComplexTag>
inline typename A::Value_Type norm(const A &a, ComplexTag, std::true_type) {
  typename A::Value_Type sum = static_cast<typename A::Value_Type>(0);
  NumpyMathDetail::stored_positions<true>(
      typename A::Matrix_Type{}, a, [&](NumpyMathDetail::Position p) {
        sum += squared_value(NumpyMathDetail::read_stored(a, p));
      });
  return PythonMath::sqrt(sum);
}
/**
 * @brief Computes the Frobenius norm using coordinate templates.
 *
 * @tparam A Input matrix type.
 * @tparam ComplexTag Tag indicating whether the element type is complex.
 * @param a Matrix whose norm is requested.
 * @return Norm returned by the Normalizer specialization for the element type.
 */
template <class A, class ComplexTag>
inline typename A::Value_Type norm(const A &a, ComplexTag, std::false_type) {
  return Normalizer<A, ComplexTag>::norm(a);
}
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

  return NormalizationOperation::norm(
      matrix, Is_Complex_Type_{},
      MatrixTraversal::Share<Matrix_Type, Matrix_Type, Matrix_Type::ROWS,
                             Matrix_Type::COLS>{});
}

/* Search sorted vectors */

namespace SearchSortedOperation {

/**
 * @brief Selects the first possible insertion position among equal entries.
 */
struct Left {
  /**
   * @brief Checks whether an entry is strictly below the query.
   * @tparam T Ordered element or NaN rank type.
   * @param entry Value at the midpoint of the current interval.
   * @param value Query value.
   * @return True if the insertion position follows the midpoint.
   */
  template <typename T> static bool compare(T entry, T value) {
    return entry < value;
  }
};

/** @brief Selects the insertion position immediately after equal entries. */
struct Right {
  /**
   * @brief Checks whether an entry precedes or equals the query.
   * @tparam T Ordered element or NaN rank type.
   * @param entry Value at the midpoint of the current interval.
   * @param value Query value.
   * @return True if the insertion position follows the midpoint.
   */
  template <typename T> static bool compare(T entry, T value) {
    return entry <= value;
  }
};

/**
 * @brief Compares integer entries directly with a single query value.
 * @tparam Side Lower-bound or upper-bound comparison.
 * @tparam T Element type shared by the vector and query.
 * @tparam Floating Selects the NaN-aware specialization for floating point.
 */
template <typename Side, typename T,
          bool Floating = std::is_floating_point<T>::value>
struct QueryOrder {
  T value; ///< Value used in each midpoint comparison.

  /**
   * @brief Tests whether the integer midpoint precedes the insertion index.
   * @param entry Value at the midpoint.
   * @return The comparison selected by Side.
   */
  bool operator()(T entry) const { return Side::compare(entry, value); }
};

/**
 * @brief Ranks NaNs after all numeric values and caches the query's rank.
 * @tparam Side Lower-bound or upper-bound comparison.
 * @tparam T Floating-point element type.
 */
template <typename Side, typename T> struct QueryOrder<Side, T, true> {
  /**
   * @brief Classifies a floating-point query once for the entire search.
   * @param query Value whose insertion index is requested.
   */
  explicit QueryOrder(T query)
      : value(query), value_is_nan(PythonNumpy::isnan(query)) {}

  /**
   * @brief Compares numeric values or their NaN ranks.
   * @param entry Value at the midpoint.
   * @return True when the insertion position follows this entry.
   */
  bool operator()(T entry) const {
    const bool entry_is_nan = PythonNumpy::isnan(entry);
    if (entry_is_nan || value_is_nan) {
      return Side::compare(entry_is_nan, value_is_nan);
    }
    return Side::compare(entry, value);
  }

private:
  T value;
  bool value_is_nan;
};

/**
 * @brief Finds the insertion position of a scalar query.
 * @tparam Side Lower-bound or upper-bound comparison.
 * @tparam T Element type shared by the vector and query.
 * @tparam M Number of rows in the sorted vector.
 * @tparam N Number of columns in the sorted vector.
 * @param sorted Ascending dense vector, with NaNs at the end.
 * @param value Query value.
 * @return An insertion index from zero to the vector length.
 */
template <typename Side, typename T, std::size_t M, std::size_t N>
inline std::size_t search(const Matrix<DefDense, T, M, N> &sorted,
                          const T &value) {
  static_assert(M == 1 || N == 1, "searchsorted requires a sorted vector.");
  static_assert(std::is_arithmetic<T>::value,
                "searchsorted requires real or integer values.");
  return SortedVectorOperation::Interval<M * N>::find(
      sorted, 0, QueryOrder<Side, T>{value});
}

/**
 * @brief Finds the insertion position for each element of a query matrix.
 * @tparam Side Lower-bound or upper-bound comparison.
 * @tparam T Element type shared by the vector and queries.
 * @tparam M Number of rows in the sorted vector.
 * @tparam N Number of columns in the sorted vector.
 * @tparam Queries Dense, diagonal, or sparse query matrix type.
 * @param sorted Ascending dense vector, with NaNs at the end.
 * @param v Matrix of query values.
 * @return A dense index matrix with the shape of v.
 */
template <typename Side, typename T, std::size_t M, std::size_t N,
          typename Queries>
inline auto search(const Matrix<DefDense, T, M, N> &sorted, const Queries &v)
    -> DenseMatrix_Type<std::size_t, Queries::ROWS, Queries::COLS> {
  static_assert(std::is_same<T, typename Queries::Value_Complex_Type>::value,
                "searchsorted requires matching element types.");
  return NumpyMathDetail::map_dense<std::size_t>(
      v, [&](const T &value) { return search<Side>(sorted, value); });
}

} // namespace SearchSortedOperation

/**
 * @brief Finds the first position where each query can be inserted in order.
 * @tparam Sorted Dense row or column vector type.
 * @tparam Query Scalar or matrix of the same element type as Sorted.
 * @param sorted Ascending search values, with NaNs at the end.
 * @param v Query value or matrix of query values.
 * @return A zero-based index or a dense index matrix with the shape of v.
 */
template <typename Sorted, typename Query>
inline auto searchsorted(const Sorted &sorted, const Query &v)
    -> decltype(SearchSortedOperation::search<SearchSortedOperation::Left>(
        sorted, v)) {
  return SearchSortedOperation::search<SearchSortedOperation::Left>(sorted, v);
}

/**
 * @brief Finds the insertion position immediately after equal entries.
 * @tparam Sorted Dense row or column vector type.
 * @tparam Query Scalar or matrix of the same element type as Sorted.
 * @param sorted Ascending search values, with NaNs at the end.
 * @param v Query value or matrix of query values.
 * @return A zero-based index or a dense index matrix with the shape of v.
 */
template <typename Sorted, typename Query>
inline auto searchsorted_right(const Sorted &sorted, const Query &v)
    -> decltype(SearchSortedOperation::search<SearchSortedOperation::Right>(
        sorted, v)) {
  return SearchSortedOperation::search<SearchSortedOperation::Right>(sorted, v);
}

/* Conditional selection */

namespace WhereOperation {

/**
 * @brief Supplies a scalar choice at every coordinate of a condition matrix.
 * @tparam Operand Scalar choice type.
 * @tparam M Number of rows in the condition.
 * @tparam N Number of columns in the condition.
 */
template <typename Operand, std::size_t M, std::size_t N> struct Choice {
  using Value = Operand;

  /**
   * @brief Reads the broadcast scalar at a compile-time coordinate.
   * @tparam Row Logical row.
   * @tparam Col Logical column.
   * @param operand Scalar value shared by all positions.
   * @return The scalar choice.
   */
  template <std::size_t Row, std::size_t Col>
  static const Value &get(const Operand &operand) {
    return operand;
  }
  /**
   * @brief Broadcasts the scalar selection operand to the requested position.
   *
   * @param operand Scalar available at every output coordinate.
   * @return Reference to the scalar operand.
   */
  static const Value &get(const Operand &operand, NumpyMathDetail::Position) {
    return operand;
  }
};

/**
 * @brief Supplies a matrix choice with the same shape as the condition.
 * @tparam C Storage tag of the matrix.
 * @tparam T Matrix element type.
 * @tparam R First dimension of the matrix type.
 * @tparam K Second dimension parameter of the matrix type.
 * @tparam S Sparse pattern, where applicable.
 * @tparam M Number of rows in the condition.
 * @tparam N Number of columns in the condition.
 */
template <typename C, typename T, std::size_t R, std::size_t K, typename S,
          std::size_t M, std::size_t N>
struct Choice<Matrix<C, T, R, K, S>, M, N> {
  using Input = Matrix<C, T, R, K, S>;
  using Value = T;
  static_assert(Input::ROWS == M && Input::COLS == N,
                "where requires arrays with the same shape as the condition.");

  /**
   * @brief Reads the matrix choice at its compile-time coordinate.
   * @tparam Row Logical row.
   * @tparam Col Logical column.
   * @param operand Matrix supplying selected values.
   * @return The stored value or zero for a structurally absent entry.
   */
  template <std::size_t Row, std::size_t Col>
  static Value get(const Input &operand) {
    return NumpyMathDetail::value_at<Row, Col>(operand);
  }
  /**
   * @brief Reads the matrix selection operand at the requested position.
   *
   * @param operand Matrix with the same shape as the condition.
   * @param p Logical row, column, and slot supplied by the traversal.
   * @return Element at the logical coordinates of p, including a structural
   *     zero.
   */
  static Value get(const Input &operand, NumpyMathDetail::Position p) {
    return MatrixTraversal::read(operand, p.row, p.col);
  }
};

/** @brief Writes one selected value when visiting a dense result coordinate. */
struct Select {
  /**
   * @brief Writes the operand selected by the condition at a logical position.
   *
   * @tparam Out Dense output matrix type.
   * @tparam Condition Condition matrix type.
   * @tparam X Scalar or matrix type for the true branch.
   * @tparam Y Scalar or matrix type for the false branch.
   * @param p Logical row, column, and slot supplied by the traversal.
   * @param[in,out] out Matrix receiving the selected value.
   * @param condition Matrix tested for a nonzero value at p.
   * @param x Operand used when the condition is true.
   * @param y Operand used when the condition is false.
   */
  template <class Out, class Condition, class X, class Y>
  static void apply(NumpyMathDetail::Position p, Out &out,
                    const Condition &condition, const X &x, const Y &y) {
    using TrueChoice = Choice<X, Out::ROWS, Out::COLS>;
    using FalseChoice = Choice<Y, Out::ROWS, Out::COLS>;
    const bool selected = NumpyMathDetail::nonzero_value(
        MatrixTraversal::read(condition, p.row, p.col));
    NumpyMathDetail::write_stored(
        out, p, selected ? TrueChoice::get(x, p) : FalseChoice::get(y, p));
  }

  /**
   * @brief Resolves the condition and reads only the chosen operand.
   * @tparam Row Output row.
   * @tparam Col Output column.
   * @tparam Index Stored element index.
   * @tparam Out Dense output matrix type.
   * @tparam Condition Condition matrix type.
   * @tparam X Type of the true choice.
   * @tparam Y Type of the false choice.
   * @param out Matrix receiving the selected value.
   * @param condition Matrix containing the truth values.
   * @param x Scalar or matrix used at nonzero conditions.
   * @param y Scalar or matrix used at zero conditions.
   */
  template <std::size_t Row, std::size_t Col, std::size_t Index, typename Out,
            typename Condition, typename X, typename Y>
  static void apply(Out &out, const Condition &condition, const X &x,
                    const Y &y) {
    using TrueChoice = Choice<X, Out::ROWS, Out::COLS>;
    using FalseChoice = Choice<Y, Out::ROWS, Out::COLS>;
    const bool selected = NumpyMathDetail::nonzero_value(
        NumpyMathDetail::value_at<Row, Col>(condition));
    NumpyMathDetail::write_stored<Row, Col, Index>(
        out, selected ? TrueChoice::template get<Row, Col>(x)
                      : FalseChoice::template get<Row, Col>(y));
  }
};

} // namespace WhereOperation

/**
 * @brief Selects an element from x or y at every coordinate of a condition.
 * @tparam Condition Dense, diagonal, or sparse condition matrix type.
 * @tparam X Scalar or matrix type of the true choice.
 * @tparam Y Scalar or matrix type of the false choice.
 * @param condition Matrix whose nonzero entries select x.
 * @param x Scalar or same-shaped matrix selected at nonzero entries.
 * @param y Scalar or same-shaped matrix selected at zero entries.
 * @return A dense matrix of the same shape as the condition, with the common
 * element type of x and y.
 */
template <typename Condition, typename X, typename Y>
inline auto
where(const Condition &condition, const X &x, const Y &y) -> DenseMatrix_Type<
    typename WhereOperation::Choice<X, Condition::ROWS, Condition::COLS>::Value,
    Condition::ROWS, Condition::COLS> {
  using XChoice = WhereOperation::Choice<X, Condition::ROWS, Condition::COLS>;
  using YChoice = WhereOperation::Choice<Y, Condition::ROWS, Condition::COLS>;
  using T = typename XChoice::Value;
  static_assert(std::is_same<T, typename YChoice::Value>::value,
                "where requires matching element types for x and y.");
  DenseMatrix_Type<T, Condition::ROWS, Condition::COLS> result;
  using Shared = MatrixTraversal::Share<Condition, decltype(result),
                                        Condition::ROWS, Condition::COLS>;
  NumpyMathDetail::visit_stored_implement<WhereOperation::Select>(
      Shared{}, result, condition, x, y);
  return result;
}

/* Indices of extrema */

namespace ArgExtremumOperation {

/** @brief Selects a flat C-order reduction or one of the two matrix axes. */
enum class Axis { flat, axis0, axis1 };

/** @brief Compares two ordered scalar values. */
template <class T> inline bool less(const T &a, const T &b) { return a < b; }

/** @brief Orders complex values by real component, then imaginary component. */
template <class T> inline bool less(const Complex<T> &a, const Complex<T> &b) {
  return a.real < b.real || (a.real == b.real && a.imag < b.imag);
}

/** @brief Uses the library's NaN classification for real and integral values.
 */
template <class T> inline bool is_nan(const T &x) {
  return PythonNumpy::isnan(x);
}

/** @brief Detects a long double NaN independently of its storage format. */
inline bool is_nan(long double x) { return x != x; }

/** @brief A NaN in either complex component takes precedence in a reduction. */
template <class T> inline bool is_nan(const Complex<T> &x) {
  return is_nan(x.real) || is_nan(x.imag);
}

/**
 * @brief Tracks the first extremum of one ordered sequence of stored values.
 * @tparam Maximum True for argmax, false for argmin.
 * @tparam T Element type, including the complex component pair when present.
 * @tparam HasGaps True when the storage can omit logical zeros.
 */
template <bool Maximum, class T, bool HasGaps> struct Slice {
  T best{};
  std::size_t index = 0;

  /** @brief Seeds from position zero, then replaces only on a strict
   * improvement or the first NaN. */
  void add(std::size_t i, const T &value) {
    if (i == 0 ||
        (!is_nan(best) && (is_nan(value) || (Maximum ? less(best, value)
                                                     : less(value, best))))) {
      best = value;
      index = i;
    }
  }

  /** @brief Returns the selected index after visiting every dense entry. */
  std::size_t result(std::size_t) const { return index; }
};

/**
 * @brief Includes the first implicit zero of each gap in a diagonal or CSR
 * slice. Visiting candidates in index order resolves ties with stored zeros.
 */
template <bool Maximum, class T>
struct Slice<Maximum, T, true> : Slice<Maximum, T, false> {
  using DenseSlice = Slice<Maximum, T, false>;
  std::size_t next = 0;

  /** @brief Accounts for any skipped zeros before the next stored value. */
  void add(std::size_t i, const T &value) {
    if (next < i) {
      DenseSlice::add(next, T{});
    }
    DenseSlice::add(i, value);
    next = i + 1;
  }

  /** @brief Includes a trailing gap or an entirely empty storage slice. */
  std::size_t result(std::size_t length) {
    if (next < length) {
      DenseSlice::add(next, T{});
    }
    return this->index;
  }
};

/** @brief Feeds logical coordinates and their stored values to the reduction.
 */
struct Collect {
  /** @brief Uses the stored slot supplied by the shared traversal. */
  template <class A, class Reduction>
  static void apply(NumpyMathDetail::Position p, const A &a, Reduction &out) {
    out.add(p.row, p.col, NumpyMathDetail::read_stored(a, p));
  }

  /** @brief Uses the fixed coordinates and storage slot of the template
   * traversal. */
  template <std::size_t Row, std::size_t Col, std::size_t Slot, class A,
            class Reduction>
  static void apply(const A &a, Reduction &out) {
    out.add(Row, Col, NumpyMathDetail::read_stored<Row, Col, Slot>(a));
  }
};

/**
 * @brief Reduces each slice in a single row-major visit to stored entries.
 * @tparam Direction Axis determining the number and length of the slices.
 * @tparam Maximum True to find maxima, false to find minima.
 * @tparam A Dense, diagonal or sparse input matrix type.
 */
template <Axis Direction, bool Maximum, class A> struct Reduction {
  using T = typename A::Value_Complex_Type;
  static constexpr std::size_t count = Direction == Axis::axis0   ? A::COLS
                                       : Direction == Axis::axis1 ? A::ROWS
                                                                  : 1;
  static constexpr std::size_t length = Direction == Axis::axis0 ? A::ROWS
                                        : Direction == Axis::axis1
                                            ? A::COLS
                                            : A::ROWS * A::COLS;
  static_assert(length > 0,
                "argmax and argmin require a nonempty reduction axis.");
  using SliceType =
      Slice<Maximum, T,
            !std::is_same<typename A::Matrix_Type, DefDense>::value>;
  std::array<SliceType, count> slices{};

  /** @brief Collects one extremum for each output position. */
  explicit Reduction(const A &a) {
    NumpyMathDetail::visit_stored<Collect>(a, *this);
  }

  /** @brief Converts a logical coordinate to its slice and index within it. */
  void add(std::size_t row, std::size_t col, const T &value) {
    const auto slice = Direction == Axis::axis0   ? col
                       : Direction == Axis::axis1 ? row
                                                  : 0;
    const auto i = Direction == Axis::axis0   ? row
                   : Direction == Axis::axis1 ? col
                                              : row * A::COLS + col;
    slices[slice].add(i, value);
  }

  /** @brief Resolves any trailing implicit zeros and returns the slice index.
   */
  std::size_t result(std::size_t slice) { return slices[slice].result(length); }
};

/** @brief Returns the first extremum index in each column or row of the input.
 */
template <Axis Direction, bool Maximum, class A>
inline auto along(const A &a)
    -> DenseMatrix_Type<std::size_t, Direction == Axis::axis0 ? 1 : A::ROWS,
                        Direction == Axis::axis0 ? A::COLS : 1> {
  using Collector = Reduction<Direction, Maximum, A>;
  Collector reduction(a);
  DenseMatrix_Type<std::size_t, Direction == Axis::axis0 ? 1 : A::ROWS,
                   Direction == Axis::axis0 ? A::COLS : 1>
      out;
  Base::Matrix::IndexRange::apply<Collector::count>([&](std::size_t i) {
    out(Direction == Axis::axis0 ? 0 : i, Direction == Axis::axis0 ? i : 0) =
        reduction.result(i);
  });
  return out;
}

} // namespace ArgExtremumOperation

/**
 * @brief Finds the first maximum in logical row-major order, with NaNs first.
 * @param a Nonempty dense, diagonal or sparse vector or matrix.
 * @return Zero-based flat index (row * number of columns + column).
 */
template <class A> inline std::size_t argmax(const A &a) {
  return ArgExtremumOperation::Reduction<ArgExtremumOperation::Axis::flat, true,
                                         A>(a)
      .result(0);
}

/**
 * @brief Finds the first minimum in logical row-major order, with NaNs first.
 * @param a Nonempty dense, diagonal or sparse vector or matrix.
 * @return Zero-based flat index (row * number of columns + column).
 */
template <class A> inline std::size_t argmin(const A &a) {
  return ArgExtremumOperation::Reduction<ArgExtremumOperation::Axis::flat,
                                         false, A>(a)
      .result(0);
}

/**
 * @brief Finds the row index of the first maximum in each column.
 * @param a Input with at least one row.
 * @return A 1-by-COLS dense row vector of zero-based indices.
 */
template <class A>
inline auto argmax_axis0(const A &a)
    -> DenseMatrix_Type<std::size_t, 1, A::COLS> {
  return ArgExtremumOperation::along<ArgExtremumOperation::Axis::axis0, true>(
      a);
}

/**
 * @brief Finds the column index of the first maximum in each row.
 * @param a Input with at least one column.
 * @return A ROWS-by-1 dense column vector of zero-based indices.
 */
template <class A>
inline auto argmax_axis1(const A &a)
    -> DenseMatrix_Type<std::size_t, A::ROWS, 1> {
  return ArgExtremumOperation::along<ArgExtremumOperation::Axis::axis1, true>(
      a);
}

/**
 * @brief Finds the row index of the first minimum in each column.
 * @param a Input with at least one row.
 * @return A 1-by-COLS dense row vector of zero-based indices.
 */
template <class A>
inline auto argmin_axis0(const A &a)
    -> DenseMatrix_Type<std::size_t, 1, A::COLS> {
  return ArgExtremumOperation::along<ArgExtremumOperation::Axis::axis0, false>(
      a);
}

/**
 * @brief Finds the column index of the first minimum in each row.
 * @param a Input with at least one column.
 * @return A ROWS-by-1 dense column vector of zero-based indices.
 */
template <class A>
inline auto argmin_axis1(const A &a)
    -> DenseMatrix_Type<std::size_t, A::ROWS, 1> {
  return ArgExtremumOperation::along<ArgExtremumOperation::Axis::axis1, false>(
      a);
}

/* Nonzero coordinates */

/**
 * @brief Fixed storage for nonzero positions of a row or column vector.
 * @tparam Capacity Maximum number of entries that the input can store.
 */
template <std::size_t Capacity> struct NonzeroVectorResult {
  std::array<std::size_t, Capacity> indices; ///< Indices in ascending order.
  std::size_t count; ///< Number of valid entries at the start of indices.
};

/**
 * @brief Fixed storage for nonzero matrix coordinates in row-major order.
 * @tparam Capacity Maximum number of entries that the input can store.
 */
template <std::size_t Capacity> struct NonzeroMatrixResult {
  std::array<std::size_t, Capacity> rows; ///< Row of each recorded coordinate.
  std::array<std::size_t, Capacity>
      cols;          ///< Column of each recorded coordinate.
  std::size_t count; ///< Number of valid coordinate pairs.
};

namespace NonzeroOperation {

/**
 * @brief Records the nonzero position of a row or column vector.
 * @tparam C Maximum number of indices.
 * @param result Result with space for the current input element.
 * @param row Logical row, zero for a row vector.
 * @param col Logical column, zero for a column vector.
 */
template <std::size_t C>
inline void append(NonzeroVectorResult<C> &result, std::size_t row,
                   std::size_t col) {
  result.indices[result.count++] = row + col;
}

/**
 * @brief Records the row and column of a nonzero matrix element.
 * @tparam C Maximum number of coordinate pairs.
 * @param result Result with space for the current input element.
 * @param row Logical row.
 * @param col Logical column.
 */
template <std::size_t C>
inline void append(NonzeroMatrixResult<C> &result, std::size_t row,
                   std::size_t col) {
  result.rows[result.count] = row;
  result.cols[result.count] = col;
  ++result.count;
}

/**
 * @brief Computes the fixed capacity needed for dense input.
 * @tparam A Input matrix type.
 * @tparam Storage Storage tag selecting the capacity calculation.
 */
template <typename A, typename Storage = typename A::Matrix_Type>
struct Capacity : std::integral_constant<std::size_t, A::ROWS * A::COLS> {};

/**
 * @brief Uses the number of diagonal entries as the result capacity.
 * @tparam A Diagonal input matrix type.
 */
template <typename A>
struct Capacity<A, DefDiag> : std::integral_constant<std::size_t, A::ROWS> {};

/**
 * @brief Uses the number of CSR values as the result capacity.
 * @tparam A Sparse input matrix type.
 */
template <typename A>
struct Capacity<A, DefSparse>
    : std::integral_constant<std::size_t, A::NumberOfValues> {};

/**
 * @brief Selects one vector index or two matrix coordinates per match.
 * @tparam A Input matrix type providing shape and capacity.
 */
template <typename A>
using Result =
    typename std::conditional<A::ROWS == 1 || A::COLS == 1,
                              NonzeroVectorResult<Capacity<A>::value>,
                              NonzeroMatrixResult<Capacity<A>::value>>::type;

/** @brief Tests stored elements and records their nonzero coordinates. */
struct Collect {
  /**
   * @brief Appends the coordinates of a stored entry if its value is nonzero.
   *
   * @tparam A Input matrix type.
   * @param p Logical row, column, and slot supplied by the traversal.
   * @param input Matrix containing the entry.
   * @param[in,out] result Coordinate buffers and count of nonzero entries
   *     found so far.
   */
  template <class A>
  static void apply(NumpyMathDetail::Position p, const A &input,
                    Result<A> &result) {
    if (NumpyMathDetail::nonzero_value(
            NumpyMathDetail::read_stored(input, p))) {
      append(result, p.row, p.col);
    }
  }
  /**
   * @brief Appends one stored coordinate when its actual value is nonzero.
   * @tparam Row Logical row.
   * @tparam Col Logical column.
   * @tparam Index Index in the storage of the input matrix.
   * @tparam A Input matrix type.
   * @param input Matrix supplying the value to test.
   * @param result Fixed-capacity index buffer and its current count.
   */
  template <std::size_t Row, std::size_t Col, std::size_t Index, typename A>
  static void apply(const A &input, Result<A> &result) {
    if (NumpyMathDetail::nonzero_value(
            NumpyMathDetail::read_stored<Row, Col, Index>(input))) {
      append(result, Row, Col);
    }
  }
};

} // namespace NonzeroOperation

/**
 * @brief Collects the coordinates of all nonzero values in row-major order.
 * @tparam A Dense, diagonal, or sparse vector or matrix type.
 * @param input Matrix whose stored values are tested for a nonzero component.
 * @return A fixed-capacity result. Vectors provide indices and matrices provide
 * rows and cols. The first count entries are valid.
 */
template <typename A>
inline auto nonzero(const A &input) -> NonzeroOperation::Result<A> {
  NonzeroOperation::Result<A> result{};
  NumpyMathDetail::visit_stored<NonzeroOperation::Collect>(input, result);
  return result;
}

} // namespace PythonNumpy

#endif // PYTHON_NUMPY_BASE_SIMPLIFIED_ACTION_HPP_
