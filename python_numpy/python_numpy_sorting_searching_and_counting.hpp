/**
 * @file python_numpy_sorting_searching_and_counting.hpp
 * @brief Fixed-size sorting, searching, selection and counting for vectors
 * and matrices. Indices are zero-based and flat positions use C order.
 */
#ifndef PYTHON_NUMPY_SORTING_SEARCHING_AND_COUNTING_HPP_
#define PYTHON_NUMPY_SORTING_SEARCHING_AND_COUNTING_HPP_

#include "base_utility.hpp"
#include "python_numpy_base_simplification.hpp"
#include "python_numpy_math.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>

namespace PythonNumpy {

namespace SortingOperation {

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

/** @brief Selects the unsigned representation of an IEEE binary real. */
template <class T> struct Binary;

/** @brief Converts binary32 values without aliasing their storage. */
template <> struct Binary<float> {
  using Word = std::uint32_t;
  /** @brief Reads the IEEE binary32 representation. */
  static Word bits(float x) { return Base::Math::bitcast_u32(x); }
  /** @brief Restores the float from its original bits. */
  static float value(Word x) { return Base::Math::bitcast_f32(x); }
};

/** @brief Converts binary64 values without aliasing their storage. */
template <> struct Binary<double> {
  using Word = std::uint64_t;
  /** @brief Reads the IEEE binary64 representation. */
  static Word bits(double x) { return Base::Math::bitcast_u64(x); }
  /** @brief Restores the double from its original bits. */
  static double value(Word x) { return Base::Math::bitcast_f64(x); }
};

/**
 * @brief Maps IEEE floating-point encodings to unsigned sort keys.
 *
 * Flip every bit for negatives and only the sign bit for positives. Subtract
 * the number of negative NaN encodings so these wrap to the end, after the
 * positive NaNs. The inverse retains the sign of zero and every NaN payload.
 */
template <class T, bool Descending = false> struct BinaryOrder {
  using Word = typename Binary<T>::Word;
  static_assert(std::numeric_limits<T>::is_iec559 && sizeof(T) == sizeof(Word),
                "Sorting requires IEEE binary32 or binary64.");
  static constexpr unsigned shift = std::numeric_limits<Word>::digits - 1;
  static constexpr Word sign = Word(1) << shift;
  static constexpr Word fraction =
      (Word(1) << (std::numeric_limits<T>::digits - 1)) - 1;

  /** @brief Orders NaNs last and reverses numeric order by flipping the sign.
   */
  static Word encode(T x) {
    const Word bits = Binary<T>::bits(x) ^ (Descending ? sign : 0);
    const Word mask = (Word(0) - (bits >> shift)) | sign;
    return (bits ^ mask) - fraction;
  }

  /** @brief Recovers the original floating-point encoding from its key. */
  static T decode(Word key) {
    const Word ordered = key + fraction;
    const Word mask = ((ordered >> shift) - 1) | sign;
    return Binary<T>::value(ordered ^ mask ^ (Descending ? sign : 0));
  }

  /** @brief Coalesces signed zeros and all NaNs for stable index comparisons.
   */
  // Arm GCC at -Os otherwise spills each float across a call to this helper
  // when searchsorted and the extremum reductions share the same rank.
#if defined(__GNUC__) && defined(__arm__)
  __attribute__((always_inline))
#endif
  static inline Word
  rank(T x) {
    const Word bits = Binary<T>::bits(x);
    const Word magnitude = bits & ~sign;
    if (magnitude > sign - 1 - fraction) {
      return (std::numeric_limits<Word>::max)();
    }
    // Equal distances from the sign bit encode equal absolute values.
    return (bits & sign) == (Descending ? sign : 0) ? sign + magnitude
                                                    : sign - magnitude;
  }
};

/**
 * @brief Compares ordered components, keeping NaNs last in either direction.
 * @return Negative, zero or positive according to the requested order.
 */
template <bool Descending, class T> inline int compare(T a, T b) {
  const bool left_nan = is_nan(a), right_nan = is_nan(b);
  if (left_nan || right_nan) {
    return int(left_nan) - int(right_nan);
  }
  return Descending ? int(a < b) - int(b < a) : int(b < a) - int(a < b);
}

/** @brief Groups complex NaNs by component before comparing ordered parts. */
template <bool Descending, class T>
inline int compare(const Complex<T> &a, const Complex<T> &b) {
  const int left_rank = 2 * int(is_nan(a.real)) + int(is_nan(a.imag));
  const int right_rank = 2 * int(is_nan(b.real)) + int(is_nan(b.imag));
  if (left_rank != right_rank) {
    return left_rank - right_rank;
  }
  const int real = compare<Descending>(a.real, b.real);
  return real == 0 ? compare<Descending>(a.imag, b.imag) : real;
}

/** @brief Preserves exact integer or complex keys for indirect comparison. */
template <bool Descending, class T> inline T index_key(T x) { return x; }

/** @brief Prepares a binary32 comparison key once per position. */
template <bool Descending>
inline typename std::enable_if<!Descending, std::uint32_t>::type
index_key(float x) {
  return BinaryOrder<float, Descending>::rank(x);
}

/** @brief Prepares a binary64 comparison key once per position. */
template <bool Descending>
inline typename std::enable_if<!Descending, std::uint64_t>::type
index_key(double x) {
  return BinaryOrder<double, Descending>::rank(x);
}

} // namespace SortingOperation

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
      : value(SortingOperation::index_key<false>(query)) {}

  /**
   * @brief Compares numeric values or their NaN ranks.
   * @param entry Value at the midpoint.
   * @return True when the insertion position follows this entry.
   */
  bool operator()(T entry) const {
    return Side::compare(SortingOperation::index_key<false>(entry), value);
  }

private:
  decltype(SortingOperation::index_key<false>(T{})) value;
};

/** @brief Compares extended precision directly without assuming an encoding. */
template <class Side> struct QueryOrder<Side, long double, true> {
  long double value;
  /** @brief Applies the selected bound to an extended-precision comparison. */
  bool operator()(long double entry) const {
    return Side::compare(SortingOperation::compare<false>(entry, value), 0);
  }
};

/** @brief Uses the same complex ordering as sort_complex, including NaNs. */
template <class Side, class T> struct QueryOrder<Side, Complex<T>, false> {
  Complex<T> value;

  /** @brief Applies the lower or upper bound rule to a complex comparison. */
  bool operator()(const Complex<T> &entry) const {
    return Side::compare(SortingOperation::compare<false>(entry, value), 0);
  }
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
  static_assert(std::is_arithmetic<T>::value || Is_Complex_Type<T>::value,
                "searchsorted requires numeric values.");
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

using SortingOperation::is_nan;

/**
 * @brief Tracks the first extremum of one ordered sequence of stored values.
 * @tparam Maximum True for argmax, false for argmin.
 * @tparam T Element type, including the complex component pair when present.
 * @tparam HasGaps True when the storage can omit logical zeros.
 * @tparam SkipNaN True to ignore NaNs and report the slice length if empty.
 */
template <bool Maximum, class T, bool HasGaps, bool SkipNaN> struct Slice {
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
 * @brief Tracks a binary extremum with one unsigned comparison per value.
 * Both directions assign NaNs the largest key, preserving the first NaN.
 * Every numeric key, including the lowest infinity, exceeds the initial zero.
 */
template <bool Maximum, class T> struct BinarySlice {
  using Order = SortingOperation::BinaryOrder<T, !Maximum>;
  typename Order::Word best = 0;
  std::size_t index = 0;

  /** @brief Updates the retained position only for a strictly better key. */
  void add(std::size_t i, T value) {
    const auto key = Order::rank(value);
    if (key > best) {
      best = key;
      index = i;
    }
  }

  /** @brief Returns the first matching position. */
  std::size_t result(std::size_t) const { return index; }
};

/** @brief Avoids software binary32 comparisons on targets without an FPU. */
template <bool Maximum>
struct Slice<Maximum, float, false, false> : BinarySlice<Maximum, float> {};

/** @brief Avoids software binary64 comparisons on single-precision targets. */
template <bool Maximum>
struct Slice<Maximum, double, false, false> : BinarySlice<Maximum, double> {};

/** @brief Retains the first ordered value, including either infinity. */
template <bool Maximum, class T> struct Slice<Maximum, T, false, true> {
  T best{};
  std::size_t index = static_cast<std::size_t>(-1);

  /** @brief Ignores NaNs without treating them as a finite value or infinity.
   */
  void add(std::size_t i, const T &value) {
    if (!is_nan(value) && (index == static_cast<std::size_t>(-1) ||
                           (Maximum ? less(best, value) : less(value, best)))) {
      best = value;
      index = i;
    }
  }

  /** @brief Returns the out-of-range sentinel for an all-NaN slice. */
  std::size_t result(std::size_t length) const {
    return index < length ? index : length;
  }
};

/**
 * @brief Includes the first implicit zero of each gap in a diagonal or CSR
 * slice. Visiting candidates in index order resolves ties with stored zeros.
 */
template <bool Maximum, class T, bool SkipNaN>
struct Slice<Maximum, T, true, SkipNaN> : Slice<Maximum, T, false, SkipNaN> {
  using DenseSlice = Slice<Maximum, T, false, SkipNaN>;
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
    return DenseSlice::result(length);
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
template <Axis Direction, bool Maximum, class A, bool SkipNaN = false>
struct Reduction {
  using T = typename A::Value_Complex_Type;
  static constexpr std::size_t count = Direction == Axis::axis0   ? A::COLS
                                       : Direction == Axis::axis1 ? A::ROWS
                                                                  : 1;
  static constexpr std::size_t length = Direction == Axis::axis0 ? A::ROWS
                                        : Direction == Axis::axis1
                                            ? A::COLS
                                            : A::ROWS * A::COLS;
  static_assert(SkipNaN || length > 0,
                "argmax and argmin require a nonempty reduction axis.");
  using SliceType =
      Slice<Maximum, T, !std::is_same<typename A::Matrix_Type, DefDense>::value,
            SkipNaN>;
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
template <Axis Direction, bool Maximum, bool SkipNaN = false, class A>
inline auto along(const A &a)
    -> DenseMatrix_Type<std::size_t, Direction == Axis::axis0 ? 1 : A::ROWS,
                        Direction == Axis::axis0 ? A::COLS : 1> {
  using Collector = Reduction<Direction, Maximum, A, SkipNaN>;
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

/**
 * @brief Finds the first maximum in C order, skipping NaNs.
 * @return Flat index or the element count if no ordered value exists.
 */
template <class A> inline std::size_t nanargmax(const A &a) {
  return ArgExtremumOperation::Reduction<ArgExtremumOperation::Axis::flat, true,
                                         A, true>(a)
      .result(0);
}

/**
 * @brief Finds the first minimum in C order, skipping NaNs.
 * @return Flat index or the element count if no ordered value exists.
 */
template <class A> inline std::size_t nanargmin(const A &a) {
  return ArgExtremumOperation::Reduction<ArgExtremumOperation::Axis::flat,
                                         false, A, true>(a)
      .result(0);
}

/** @brief Finds each column's first maximum row, or ROWS for all NaNs. */
template <class A>
inline auto nanargmax_axis0(const A &a)
    -> DenseMatrix_Type<std::size_t, 1, A::COLS> {
  return ArgExtremumOperation::along<ArgExtremumOperation::Axis::axis0, true,
                                     true>(a);
}

/** @brief Finds each row's first maximum column, or COLS for all NaNs. */
template <class A>
inline auto nanargmax_axis1(const A &a)
    -> DenseMatrix_Type<std::size_t, A::ROWS, 1> {
  return ArgExtremumOperation::along<ArgExtremumOperation::Axis::axis1, true,
                                     true>(a);
}

/** @brief Finds each column's first minimum row, or ROWS for all NaNs. */
template <class A>
inline auto nanargmin_axis0(const A &a)
    -> DenseMatrix_Type<std::size_t, 1, A::COLS> {
  return ArgExtremumOperation::along<ArgExtremumOperation::Axis::axis0, false,
                                     true>(a);
}

/** @brief Finds each row's first minimum column, or COLS for all NaNs. */
template <class A>
inline auto nanargmin_axis1(const A &a)
    -> DenseMatrix_Type<std::size_t, A::ROWS, 1> {
  return ArgExtremumOperation::along<ArgExtremumOperation::Axis::axis1, false,
                                     true>(a);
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

/** @brief Reports each stored coordinate and its truth value to a consumer. */
struct Visit {
  /** @brief Reads a stored slot from the shared traversal. */
  template <class A, class F>
  static void apply(NumpyMathDetail::Position p, const A &input, const F &f) {
    f(p.row, p.col,
      NumpyMathDetail::nonzero_value(NumpyMathDetail::read_stored(input, p)));
  }

  /** @brief Reads a fixed coordinate and storage slot without a lookup. */
  template <std::size_t Row, std::size_t Col, std::size_t Index, class A,
            class F>
  static void apply(const A &input, const F &f) {
    f(Row, Col,
      NumpyMathDetail::nonzero_value(
          NumpyMathDetail::read_stored<Row, Col, Index>(input)));
  }
};

/** @brief Visits just the matching coordinates, in logical row-major order. */
template <class A, class F> inline void matches(const A &a, const F &f) {
  const auto emit = [&](std::size_t row, std::size_t col, bool selected) {
    if (selected) {
      f(row, col);
    }
  };
  NumpyMathDetail::visit_stored<Visit>(a, emit);
}

} // namespace NonzeroOperation

/**
 * @brief Collects the coordinates of all nonzero values in row-major order.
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

/** @brief Returns the nonzero coordinates of the condition, as in nonzero(). */
template <class A>
inline auto where(const A &condition) -> NonzeroOperation::Result<A> {
  return nonzero(condition);
}

/**
 * @brief Groups the indices of each match in a fixed-size coordinate array.
 * @tparam Rank One for a row or column vector, two for a matrix.
 */
template <std::size_t Capacity, std::size_t Rank> struct ArgWhereResult {
  std::array<std::array<std::size_t, Rank>, Capacity> indices;
  std::size_t count; ///< Number of valid coordinates.

  /** @brief Stores a vector match as one logical position. */
  static void store(std::array<std::size_t, 1> &pos, std::size_t row,
                    std::size_t col) {
    pos[0] = row + col;
  }

  /** @brief Stores both coordinates for a matrix match. */
  static void store(std::array<std::size_t, 2> &pos, std::size_t row,
                    std::size_t col) {
    pos[0] = row;
    pos[1] = col;
  }
};

/**
 * @brief Groups nonzero coordinates by element in C order.
 * @return A fixed buffer of [index] or [row, column] entries and their count.
 */
template <class A>
inline auto argwhere(const A &a)
    -> ArgWhereResult<NonzeroOperation::Capacity<A>::value,
                      A::ROWS == 1 || A::COLS == 1 ? 1 : 2> {
  constexpr bool vector = A::ROWS == 1 || A::COLS == 1;
  ArgWhereResult<NonzeroOperation::Capacity<A>::value, vector ? 1 : 2> out{};
  NonzeroOperation::matches(a, [&](std::size_t row, std::size_t col) {
    out.store(out.indices[out.count++], row, col);
  });
  return out;
}

/** @brief Collects zero-based flat indices of nonzero entries in C order. */
template <class A>
inline auto flatnonzero(const A &a)
    -> NonzeroVectorResult<NonzeroOperation::Capacity<A>::value> {
  NonzeroVectorResult<NonzeroOperation::Capacity<A>::value> out{};
  NonzeroOperation::matches(a, [&](std::size_t row, std::size_t col) {
    out.indices[out.count++] = row * A::COLS + col;
  });
  return out;
}

/** @brief Fixed storage for the selected prefix of an extraction result. */
template <class T, std::size_t Capacity> struct ExtractResult {
  std::array<T, Capacity> values;
  std::size_t count; ///< Number of valid values.
};

/**
 * @brief Selects values at true mask positions after flattening both inputs.
 * @param condition Mask covering all or a prefix of the input in C order.
 * @param a Dense, diagonal or sparse array supplying the selected values.
 * @return A fixed buffer with the first count entries filled in C order.
 */
template <class Condition, class A>
inline auto extract(const Condition &condition, const A &a)
    -> ExtractResult<typename A::Value_Complex_Type,
                     NonzeroOperation::Capacity<Condition>::value> {
  static_assert(Condition::ROWS * Condition::COLS <= A::ROWS * A::COLS,
                "extract requires a mask no longer than the input.");
  ExtractResult<typename A::Value_Complex_Type,
                NonzeroOperation::Capacity<Condition>::value>
      out{};
  NonzeroOperation::matches(condition, [&](std::size_t row, std::size_t col) {
    constexpr std::size_t width = A::COLS == 0 ? 1 : A::COLS;
    const std::size_t flat = row * Condition::COLS + col;
    out.values[out.count++] =
        MatrixTraversal::read(a, flat / width, flat % width);
  });
  return out;
}

/** @brief Counts nonzero entries without constructing a coordinate buffer. */
template <class A> inline std::size_t count_nonzero(const A &a) {
  std::size_t count = 0;
  const auto add = [&](std::size_t, std::size_t, bool selected) {
    count += selected;
  };
  NumpyMathDetail::visit_stored<NonzeroOperation::Visit>(a, add);
  return count;
}

/** @brief Counts nonzero values in each column and returns a row vector. */
template <class A>
inline auto count_nonzero_axis0(const A &a)
    -> DenseMatrix_Type<std::size_t, 1, A::COLS> {
  DenseMatrix_Type<std::size_t, 1, A::COLS> counts;
  const auto add = [&](std::size_t, std::size_t col, bool selected) {
    counts.matrix.data[col][0] += selected;
  };
  NumpyMathDetail::visit_stored<NonzeroOperation::Visit>(a, add);
  return counts;
}

/** @brief Counts nonzero values in each row and returns a column vector. */
template <class A>
inline auto count_nonzero_axis1(const A &a)
    -> DenseMatrix_Type<std::size_t, A::ROWS, 1> {
  DenseMatrix_Type<std::size_t, A::ROWS, 1> counts;
  const auto add = [&](std::size_t row, std::size_t, bool selected) {
    counts.matrix.data[0][row] += selected;
  };
  NumpyMathDetail::visit_stored<NonzeroOperation::Visit>(a, add);
  return counts;
}

/* Fixed-size value and index ordering */

namespace SortingOperation {

using Axis = ArgExtremumOperation::Axis;
namespace UtilitySort = Base::Utility::SortDetail;

/**
 * @brief Adapts a complex or descending value to the utility's operator<.
 * @tparam Descending Reverses the order of non-NaN components.
 */
template <class T, bool Descending> struct OrderedValue {
  T value;

  /** @brief Compares values in the selected NumPy order. */
  bool operator<(const OrderedValue &other) const {
    return compare<Descending>(value, other.value) < 0;
  }
};

/**
 * @brief Compares a tuple of keys starting with the last, most significant key.
 * @tparam Count Number of unexamined keys.
 */
template <std::size_t Count> struct Keys {
  /** @brief Consults the next key only for equal values. */
  template <bool Descending, class Tuple>
  static int compare_keys(const Tuple &a, const Tuple &b) {
    const int order =
        compare<Descending>(std::get<Count - 1>(a), std::get<Count - 1>(b));
    return order == 0 ? Keys<Count - 1>::template compare_keys<Descending>(a, b)
                      : order;
  }
};

/** @brief All keys are equivalent once the least significant key is exhausted.
 */
template <> struct Keys<0> {
  /** @brief Signals a tie to the original-position comparison. */
  template <bool Descending, class Tuple>
  static int compare_keys(const Tuple &, const Tuple &) {
    return 0;
  }
};

/**
 * @brief Carries a slice position with its keys for stable indirect sorting.
 * @tparam T Key types in increasing order of significance.
 */
template <bool Descending, class... T> struct Indexed {
  std::tuple<T...> keys;
  std::size_t index;

  /** @brief Breaks ties by the original position even with an unstable kernel.
   */
  bool operator<(const Indexed &other) const {
    const int order =
        Keys<sizeof...(T)>::template compare_keys<Descending>(keys, other.keys);
    return order == 0 ? index < other.index : order < 0;
  }
};

/** @brief Sorts one contiguous slice using the fixed-size utility kernel. */
struct FullSort {
  /** @brief Expands a short comparison network or uses bounded introsort. */
  template <class T, std::size_t N> void run(std::array<T, N> &a) const {
    Base::Utility::sort(a);
  }

  /**
   * @brief Sorts a contiguous float column on a hardware FPU without scratch
   * storage. Only the uncommon NaN case needs to sort a shorter prefix.
   */
  template <std::size_t N> void run(std::array<float, N> &a) const {
    std::size_t first = 0;
    for (; first < N && !is_nan(a[first]); ++first) {
    }
    if (first == N) {
      Base::Utility::sort(a);
      return;
    }
    // Compact ordered values, retaining the original NaN payloads at the end.
    for (std::size_t i = first + 1; i < N; ++i) {
      if (!is_nan(a[i])) {
        std::swap(a[first++], a[i]);
      }
    }
    if (first > 1) {
      sort_prefix(a, first, std::integral_constant<bool, (N <= 8)>{});
    }
  }

private:
  /** @brief Sorts a short numeric prefix without reading trailing NaNs. */
  template <std::size_t N>
  static void sort_prefix(std::array<float, N> &a, std::size_t size,
                          std::true_type) {
    UtilitySort::insertion(a.data(), 1, size, size);
  }

  /** @brief Bounds the introsort work stack by the original column length. */
  template <std::size_t N>
  static void sort_prefix(std::array<float, N> &a, std::size_t size,
                          std::false_type) {
    UtilitySort::bounded_sort<N>(a.data(), size,
                                 2 * UtilitySort::log2_floor(size));
  }
};

/**
 * @brief Selects a single rank, narrowing the active interval at each pivot.
 *
 * A previous lower bound equal to the pivot identifies a run of equal keys.
 * The depth budget limits unbalanced splits and uses heap sort as a fallback.
 */
struct SelectRank {
  std::ptrdiff_t kth;

  /** @brief Uses a small fixed network when it is cheaper than partitioning. */
  template <class T, std::size_t N>
  void select(std::array<T, N> &a, std::true_type) const {
    Base::Utility::sort(a);
  }

  /** @brief Refines the interval containing the requested order statistic. */
  template <class T, std::size_t N>
  void select(std::array<T, N> &a, std::false_type) const {
    const std::size_t k = kth < 0 ? N + static_cast<std::size_t>(kth)
                                  : static_cast<std::size_t>(kth);
    using Scalar = std::is_arithmetic<T>;
    std::size_t lo = 0, hi = N;
    for (unsigned depth = 2 * UtilitySort::log2_floor(N);
         hi - lo > 8 && depth != 0; --depth) {
      T *first = a.data() + lo;
      const std::size_t last = hi - lo - 1;
      T &pivot = UtilitySort::choose_pivot(first, last + 1);
      std::swap(pivot, first[last]);
      if (lo != 0 && !(a[lo - 1] < first[last])) {
        lo += 1 + UtilitySort::split<true>(first, last, Scalar{});
        if (k < lo) {
          return;
        }
      } else {
        const std::size_t cut =
            lo + UtilitySort::split<false>(first, last, Scalar{});
        if (k == cut) {
          return;
        }
        if (k < cut) {
          hi = cut;
        } else {
          lo = cut + 1;
        }
      }
    }
    if (hi - lo <= 8) {
      UtilitySort::short_sort(a.data() + lo, hi - lo, Scalar{});
    } else {
      UtilitySort::heap_sort(a.data() + lo, hi - lo);
    }
  }

  /** @brief Leaves the input in its original order for an invalid rank. */
  template <class T, std::size_t N> void run(std::array<T, N> &a) const {
    const auto length = static_cast<std::ptrdiff_t>(N);
    if (kth >= -length && kth < length) {
      select(a, std::integral_constant<bool, (N <= 8)>{});
    }
  }
};

/** @brief Treats a column vector as one sequence and a matrix as rows. */
template <class A>
using DefaultAxis =
    std::integral_constant<Axis, A::COLS == 1 ? Axis::axis0 : Axis::axis1>;

/**
 * @brief Maps one sort axis to independent fixed-length sequences.
 * @tparam Direction Axis of the elements being compared or C-order flattening.
 * @tparam A Input type defining the common shape of all keys.
 */
template <Axis Direction, class A> struct Layout {
  static constexpr std::size_t count = Direction == Axis::axis0   ? A::COLS
                                       : Direction == Axis::axis1 ? A::ROWS
                                                                  : 1;
  static constexpr std::size_t length = Direction == Axis::axis0 ? A::ROWS
                                        : Direction == Axis::axis1
                                            ? A::COLS
                                            : A::ROWS * A::COLS;
  template <class T>
  using Result = DenseMatrix_Type<T, Direction == Axis::flat ? length : A::ROWS,
                                  Direction == Axis::flat ? 1 : A::COLS>;

  /** @brief Reads a key in the selected direction, including structural zeros.
   */
  template <class Key>
  static typename Key::Value_Complex_Type read(const Key &key, std::size_t line,
                                               std::size_t i) {
    static_assert(Key::ROWS == A::ROWS && Key::COLS == A::COLS,
                  "lexsort requires matching key shapes.");
    constexpr std::size_t width = A::COLS == 0 ? 1 : A::COLS;
    const auto row = Direction == Axis::flat    ? i / width
                     : Direction == Axis::axis0 ? i
                                                : line;
    const auto col = Direction == Axis::flat    ? i % width
                     : Direction == Axis::axis0 ? line
                                                : i;
    return MatrixTraversal::read(key, row, col);
  }

  /** @brief Writes a value or index to the corresponding dense output slot. */
  template <class Out, class T>
  static void write(Out &out, std::size_t line, std::size_t i, const T &value) {
    // sort_complex compares integers at their original precision, then
    // explicitly converts the real component, including 64-bit integers.
    using Value =
        typename std::conditional<Out::IS_COMPLEX && std::is_integral<T>::value,
                                  typename Out::Value_Type, const T &>::type;
    out.matrix.data[Direction == Axis::axis1 ? i : line]
                   [Direction == Axis::axis1 ? line : i] =
        static_cast<Value>(value);
  }
};

/** @brief Decorates complex or descending scalar values for the fixed sort. */
template <class T, bool Descending, class Enable = void> struct ValueOrder {
  using Word = OrderedValue<T, Descending>;
  /** @brief Wraps the value with its comparison rule. */
  static Word encode(const T &x) { return Word{x}; }
  /** @brief Retrieves the stored value after reordering. */
  static const T &decode(const Word &x) { return x.value; }
};

/** @brief Keeps integer arrays in their native representation. */
template <class T>
struct ValueOrder<T, false,
                  typename std::enable_if<std::is_integral<T>::value>::type> {
  using Word = T;
  /** @brief Uses the original integer as its own key. */
  static T encode(T x) { return x; }
  /** @brief Returns the sorted integer without narrowing its type. */
  static T decode(T x) { return x; }
};

/** @brief Encodes binary32 or binary64 once per value before sorting. */
template <class T, bool Descending>
struct ValueOrder<T, Descending,
                  typename std::enable_if<std::is_same<T, float>::value ||
                                          std::is_same<T, double>::value>::type>
    : BinaryOrder<T, Descending> {};

/**
 * @brief Gathers, orders and scatters one slice at a time for strided data
 * and for values that require a comparison wrapper.
 */
template <Axis Direction, bool Descending, class A, class Out, class Operation>
inline void values(const A &a, Out &out, const Operation &operation) {
  using Lines = Layout<Direction, A>;
  using T = typename A::Value_Complex_Type;
  using Order = ValueOrder<T, Descending>;
  std::array<typename Order::Word, Lines::length> items;
  Base::Matrix::IndexRange::apply<Lines::count>([&](std::size_t line) {
    Base::Matrix::IndexRange::apply<Lines::length>([&](std::size_t i) {
      items[i] = Order::encode(Lines::read(a, line, i));
    });
    operation.run(items);
    Base::Matrix::IndexRange::apply<Lines::length>([&](std::size_t i) {
      Lines::write(out, line, i, Order::decode(items[i]));
    });
  });
}

/** @brief Uses integer keys on Arm targets without hardware float comparisons.
 */
#if defined(__arm__) && (!defined(__ARM_FP) || (__ARM_FP & 4) == 0)
constexpr bool native_float_sort = false;
#else
constexpr bool native_float_sort = true;
#endif

/** @brief Determines whether the result columns can serve as sort buffers. */
template <Axis Direction, bool Descending, class A, class Operation = FullSort>
#ifdef BASE_MATRIX_USE_STD_VECTOR_
using DirectColumns = std::false_type;
#else
using DirectColumns = std::integral_constant<
    bool, Direction != Axis::axis1 && !Descending &&
              (std::is_integral<typename A::Value_Complex_Type>::value ||
               (native_float_sort &&
                std::is_same<typename A::Value_Complex_Type, float>::value &&
                std::is_same<Operation, FullSort>::value))>;
#endif

/** @brief Orders contiguous columns without gathering or copying the input. */
template <class A, class Operation>
inline void order_columns(A &out, const Operation &operation) {
  Base::Matrix::IndexRange::apply<A::COLS>(
      [&](std::size_t col) { operation.run(out.matrix.data[col]); });
}

/** @brief Copies dense columns directly into the returned array. */
template <class Lines, class Out, class A>
inline Out copy_columns(const A &a, std::true_type) {
  return a;
}

/** @brief Expands structural zeros or flattens the input in C order. */
template <class Lines, class Out, class A>
inline Out copy_columns(const A &a, std::false_type) {
  Out out;
  Base::Matrix::IndexRange::apply<Lines::count>([&](std::size_t line) {
    Base::Matrix::IndexRange::apply<Lines::length>([&](std::size_t i) {
      out.matrix.data[line][i] = Lines::read(a, line, i);
    });
  });
  return out;
}

/** @brief Sorts the result columns directly without a separate slice buffer. */
template <Axis Direction, bool Descending, class A, class Operation>
inline auto ordered(const A &a, const Operation &operation, std::true_type) ->
    typename Layout<Direction,
                    A>::template Result<typename A::Value_Complex_Type> {
  using Lines = Layout<Direction, A>;
  using Out = typename Lines::template Result<typename A::Value_Complex_Type>;
  Out out = copy_columns<Lines, Out>(a, std::is_same<A, Out>{});
  order_columns(out, operation);
  return out;
}

/** @brief Sorts strided or decorated values using a single slice buffer. */
template <Axis Direction, bool Descending, class A, class Operation>
inline auto ordered(const A &a, const Operation &operation, std::false_type) ->
    typename Layout<Direction,
                    A>::template Result<typename A::Value_Complex_Type> {
  typename Layout<Direction, A>::template Result<typename A::Value_Complex_Type>
      out;
  values<Direction, Descending>(a, out, operation);
  return out;
}

/** @brief Returns a sorted or partitioned copy with the requested shape. */
template <Axis Direction, bool Descending = false, class A, class Operation>
inline auto ordered(const A &a, const Operation &operation) ->
    typename Layout<Direction,
                    A>::template Result<typename A::Value_Complex_Type> {
  return ordered<Direction, Descending>(
      a, operation, DirectColumns<Direction, Descending, A, Operation>{});
}

/** @brief Sorts native columns without copying the matrix onto itself. */
template <Axis Direction, class A> inline void inplace(A &a, std::true_type) {
  order_columns(a, FullSort{});
}

/** @brief Reads each complete slice before writing it back in place. */
template <Axis Direction, class A> inline void inplace(A &a, std::false_type) {
  values<Direction, false>(a, a, FullSort{});
}

/** @brief Selects the in-place implementation at compile time. */
template <Axis Direction, class A> inline void inplace(A &a) {
  inplace<Direction>(a, DirectColumns<Direction, false, A>{});
}

/**
 * @brief Orders original positions using one or more keys per element.
 * Only one slice of decorated indices is live at any time.
 */
template <Axis Direction, bool Descending = false, class Operation, class A,
          class... Others>
inline auto indices(const Operation &operation, const A &a,
                    const Others &...others) ->
    typename Layout<Direction, A>::template Result<std::size_t> {
  using Lines = Layout<Direction, A>;
  using Item =
      Indexed<Descending,
              decltype(index_key<Descending>(typename A::Value_Complex_Type{})),
              decltype(index_key<Descending>(
                  typename Others::Value_Complex_Type{}))...>;
  typename Lines::template Result<std::size_t> out;
  std::array<Item, Lines::length> items;
  // Capture the key pack once, outside the nested index traversals (GCC 7).
  const auto read_item = [&](std::size_t line, std::size_t i) {
    return Item{
        std::make_tuple(index_key<Descending>(Lines::read(a, line, i)),
                        index_key<Descending>(Lines::read(others, line, i))...),
        i};
  };
  Base::Matrix::IndexRange::apply<Lines::count>([&](std::size_t line) {
    Base::Matrix::IndexRange::apply<Lines::length>(
        [&](std::size_t i) { items[i] = read_item(line, i); });
    operation.run(items);
    Base::Matrix::IndexRange::apply<Lines::length>(
        [&](std::size_t i) { Lines::write(out, line, i, items[i].index); });
  });
  return out;
}

} // namespace SortingOperation

/** @brief Sorts a dense vector or each row of a dense matrix in place. */
template <class T, std::size_t M, std::size_t N>
inline void sort_inplace(DenseMatrix_Type<T, M, N> &a) {
  using A = DenseMatrix_Type<T, M, N>;
  SortingOperation::inplace<SortingOperation::DefaultAxis<A>::value>(a);
}

/** @brief Implements the dense array's in-place sort using the default axis. */
template <class T, std::size_t M, std::size_t N>
inline void Matrix<DefDense, T, M, N>::sort() {
  sort_inplace(*this);
}

/** @brief Sorts each column of a dense matrix in place. */
template <class T, std::size_t M, std::size_t N>
inline void sort_inplace_axis0(DenseMatrix_Type<T, M, N> &a) {
  SortingOperation::inplace<SortingOperation::Axis::axis0>(a);
}

/** @brief Sorts each row of a dense matrix in place. */
template <class T, std::size_t M, std::size_t N>
inline void sort_inplace_axis1(DenseMatrix_Type<T, M, N> &a) {
  SortingOperation::inplace<SortingOperation::Axis::axis1>(a);
}

/** @brief Returns a copy of each row or the entire vector sorted in ascending
 * order. */
template <class A>
inline auto sort(const A &a)
    -> DenseMatrix_Type<typename A::Value_Complex_Type, A::ROWS, A::COLS> {
  return SortingOperation::ordered<SortingOperation::DefaultAxis<A>::value>(
      a, SortingOperation::FullSort{});
}

/** @brief Returns a copy of each column sorted in ascending order. */
template <class A>
inline auto sort_axis0(const A &a)
    -> DenseMatrix_Type<typename A::Value_Complex_Type, A::ROWS, A::COLS> {
  return SortingOperation::ordered<SortingOperation::Axis::axis0>(
      a, SortingOperation::FullSort{});
}

/** @brief Returns a copy of each row sorted in ascending order. */
template <class A>
inline auto sort_axis1(const A &a)
    -> DenseMatrix_Type<typename A::Value_Complex_Type, A::ROWS, A::COLS> {
  return SortingOperation::ordered<SortingOperation::Axis::axis1>(
      a, SortingOperation::FullSort{});
}

/** @brief Returns a copy of the flattened input in C order sorted in ascending
 * order. */
template <class A>
inline auto sort_flat(const A &a)
    -> DenseMatrix_Type<typename A::Value_Complex_Type, A::ROWS * A::COLS, 1> {
  return SortingOperation::ordered<SortingOperation::Axis::flat>(
      a, SortingOperation::FullSort{});
}

/** @brief Returns a copy of each row or the entire vector sorted in descending
 * order. */
template <class A>
inline auto sort_descending(const A &a)
    -> DenseMatrix_Type<typename A::Value_Complex_Type, A::ROWS, A::COLS> {
  return SortingOperation::ordered<SortingOperation::DefaultAxis<A>::value,
                                   true>(a, SortingOperation::FullSort{});
}

/** @brief Returns stable ascending indices for each row or the entire vector.
 */
template <class A>
inline auto argsort(const A &a)
    -> DenseMatrix_Type<std::size_t, A::ROWS, A::COLS> {
  return SortingOperation::indices<SortingOperation::DefaultAxis<A>::value>(
      SortingOperation::FullSort{}, a);
}

/** @brief Returns stable ascending indices for each column. */
template <class A>
inline auto argsort_axis0(const A &a)
    -> DenseMatrix_Type<std::size_t, A::ROWS, A::COLS> {
  return SortingOperation::indices<SortingOperation::Axis::axis0>(
      SortingOperation::FullSort{}, a);
}

/** @brief Returns stable ascending indices for each row. */
template <class A>
inline auto argsort_axis1(const A &a)
    -> DenseMatrix_Type<std::size_t, A::ROWS, A::COLS> {
  return SortingOperation::indices<SortingOperation::Axis::axis1>(
      SortingOperation::FullSort{}, a);
}

/** @brief Returns stable ascending indices for the flattened input in C order.
 */
template <class A>
inline auto argsort_flat(const A &a)
    -> DenseMatrix_Type<std::size_t, A::ROWS * A::COLS, 1> {
  return SortingOperation::indices<SortingOperation::Axis::flat>(
      SortingOperation::FullSort{}, a);
}

/** @brief Returns stable descending indices for each row or the entire vector.
 */
template <class A>
inline auto argsort_descending(const A &a)
    -> DenseMatrix_Type<std::size_t, A::ROWS, A::COLS> {
  return SortingOperation::indices<SortingOperation::DefaultAxis<A>::value,
                                   true>(SortingOperation::FullSort{}, a);
}

/** @brief Stably sorts indices of each row or the entire vector using the last
 * key first. */
template <class A, class... Others>
inline auto lexsort(const A &a, const Others &...others)
    -> DenseMatrix_Type<std::size_t, A::ROWS, A::COLS> {
  return SortingOperation::indices<SortingOperation::DefaultAxis<A>::value>(
      SortingOperation::FullSort{}, a, others...);
}

/** @brief Stably sorts indices of each column using the last key first. */
template <class A, class... Others>
inline auto lexsort_axis0(const A &a, const Others &...others)
    -> DenseMatrix_Type<std::size_t, A::ROWS, A::COLS> {
  return SortingOperation::indices<SortingOperation::Axis::axis0>(
      SortingOperation::FullSort{}, a, others...);
}

/** @brief Stably sorts indices of each row using the last key first. */
template <class A, class... Others>
inline auto lexsort_axis1(const A &a, const Others &...others)
    -> DenseMatrix_Type<std::size_t, A::ROWS, A::COLS> {
  return SortingOperation::indices<SortingOperation::Axis::axis1>(
      SortingOperation::FullSort{}, a, others...);
}

/**
 * @brief Partitions each row or the entire vector about a zero-based rank.
 * @param a Vector or matrix of values to compare.
 * @param kth Rank from the front, or from the end when negative.
 * @return A dense copy in partition order. An invalid rank preserves input
 * order.
 */
template <class A>
inline auto partition(const A &a, std::ptrdiff_t kth)
    -> DenseMatrix_Type<typename A::Value_Complex_Type, A::ROWS, A::COLS> {
  return SortingOperation::ordered<SortingOperation::DefaultAxis<A>::value>(
      a, SortingOperation::SelectRank{kth});
}

/** @brief Partitions each column about a zero-based rank. */
template <class A>
inline auto partition_axis0(const A &a, std::ptrdiff_t kth)
    -> DenseMatrix_Type<typename A::Value_Complex_Type, A::ROWS, A::COLS> {
  return SortingOperation::ordered<SortingOperation::Axis::axis0>(
      a, SortingOperation::SelectRank{kth});
}

/** @brief Partitions each row about a zero-based rank. */
template <class A>
inline auto partition_axis1(const A &a, std::ptrdiff_t kth)
    -> DenseMatrix_Type<typename A::Value_Complex_Type, A::ROWS, A::COLS> {
  return SortingOperation::ordered<SortingOperation::Axis::axis1>(
      a, SortingOperation::SelectRank{kth});
}

/**
 * @brief Returns indices partitioning each row or the entire vector about a
 * zero-based rank.
 * @param a Vector or matrix of values to compare.
 * @param kth Rank from the front, or from the end when negative.
 * @return Original positions in partition order. An invalid rank preserves
 * input order.
 */
template <class A>
inline auto argpartition(const A &a, std::ptrdiff_t kth)
    -> DenseMatrix_Type<std::size_t, A::ROWS, A::COLS> {
  return SortingOperation::indices<SortingOperation::DefaultAxis<A>::value>(
      SortingOperation::SelectRank{kth}, a);
}

/** @brief Returns indices partitioning each column about a zero-based rank. */
template <class A>
inline auto argpartition_axis0(const A &a, std::ptrdiff_t kth)
    -> DenseMatrix_Type<std::size_t, A::ROWS, A::COLS> {
  return SortingOperation::indices<SortingOperation::Axis::axis0>(
      SortingOperation::SelectRank{kth}, a);
}

/** @brief Returns indices partitioning each row about a zero-based rank. */
template <class A>
inline auto argpartition_axis1(const A &a, std::ptrdiff_t kth)
    -> DenseMatrix_Type<std::size_t, A::ROWS, A::COLS> {
  return SortingOperation::indices<SortingOperation::Axis::axis1>(
      SortingOperation::SelectRank{kth}, a);
}

/**
 * @brief Sorts by real part and then imaginary part, returning complex values.
 * @param a Vector or matrix of real or complex numbers.
 * @return Complex output with zero imaginary parts for real input.
 */
template <class A>
inline auto sort_complex(const A &a) -> DenseMatrix_Type<
    Complex<typename std::conditional<
        std::is_integral<typename A::Value_Complex_Type>::value, double,
        typename A::Value_Type>::type>,
    A::ROWS, A::COLS> {
  using Real = typename std::conditional<
      std::is_integral<typename A::Value_Complex_Type>::value, double,
      typename A::Value_Type>::type;
  DenseMatrix_Type<Complex<Real>, A::ROWS, A::COLS> out;
  SortingOperation::values<SortingOperation::DefaultAxis<A>::value, false>(
      a, out, SortingOperation::FullSort{});
  return out;
}

} // namespace PythonNumpy

#endif // PYTHON_NUMPY_SORTING_SEARCHING_AND_COUNTING_HPP_
