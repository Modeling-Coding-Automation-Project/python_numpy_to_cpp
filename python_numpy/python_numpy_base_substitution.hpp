/**
 * @file python_numpy_base_substitution.hpp
 *
 * @brief Substitution operations for matrix manipulation in the PythonNumpy C++
 * library.
 * This file defines the substitution operations for matrix manipulation,
 * allowing parts of a matrix to be replaced with values from another matrix.
 *
 * @note
 * tparam M is the number of rows in the matrix.
 * tparam N is the number of columns in the matrix.
 */
#ifndef PYTHON_NUMPY_BASE_SUBSTITUTION_HPP_
#define PYTHON_NUMPY_BASE_SUBSTITUTION_HPP_

#include "python_math.hpp"
#include "python_numpy_complex.hpp"
#include "python_numpy_templates.hpp"

#include <cstddef>
#include <tuple>
#include <type_traits>

namespace PythonNumpy {

/**
 * @brief Declares the fixed-size matrix wrapper used by the coordinate
 * accessors.
 *
 * @tparam C Storage tag for a dense, diagonal or sparse matrix.
 * @tparam T Element type.
 * @tparam M Row extent.
 * @tparam N Column extent of the storage specialization.
 * @tparam S Sparsity descriptor for sparse storage, or void.
 */
template <typename C, typename T, std::size_t M, std::size_t N, typename S>
class Matrix;
/**
 * @brief Identifies dense storage in matrix traversal overloads.
 */
class DefDense;
/**
 * @brief Identifies diagonal storage in matrix traversal overloads.
 */
class DefDiag;
/**
 * @brief Identifies sparse storage in matrix traversal overloads.
 */
class DefSparse;
/**
 * @brief Declares the block matrix accepted by the substitution helpers.
 *
 * @tparam Tuple Tuple of constituent matrix types in block-row order.
 * @tparam R Number of block rows.
 * @tparam C Number of block columns.
 */
template <class Tuple, std::size_t R, std::size_t C> class AugmentedMatrix;

namespace MatrixTraversal {

constexpr std::size_t MIN_SHARED_STRUCTURAL_COPY_EXTENT = 256;

/**
 * @brief Reads an entry using coordinates in the entire block matrix.
 *
 * The block matrix overload is declared here so substitution can use the same
 * accessor for native and block matrices.
 *
 * @tparam Tuple Tuple of constituent matrix types.
 * @tparam R Number of block rows.
 * @tparam C Number of block columns.
 * @param a Source block matrix.
 * @param row Zero-based row in the assembled matrix.
 * @param col Zero-based column in the assembled matrix.
 * @return Value at (row, col).
 */
template <class Tuple, std::size_t R, std::size_t C>
inline typename AugmentedMatrix<Tuple, R, C>::Value_Type
read(const AugmentedMatrix<Tuple, R, C> &a, std::size_t row, std::size_t col);
/**
 * @brief Writes a value using coordinates in the entire block matrix.
 *
 * The owning block determines whether the coordinate has writable storage.
 *
 * @tparam Tuple Tuple of constituent matrix types.
 * @tparam R Number of block rows.
 * @tparam C Number of block columns.
 * @tparam V Type of the value to assign.
 * @param a Destination block matrix.
 * @param row Zero-based row in the assembled matrix.
 * @param col Zero-based column in the assembled matrix.
 * @param value Value to store.
 */
template <class Tuple, std::size_t R, std::size_t C, class V>
inline void write(AugmentedMatrix<Tuple, R, C> &a, std::size_t row,
                  std::size_t col, const V &value);
/**
 * @brief Indicates whether a matrix supports the shared coordinate accessors.
 *
 * The primary template evaluates to false. Supported storage types specialize
 * the trait.
 *
 * @tparam A Matrix type to inspect.
 */
template <typename A> struct SupportsAccess : std::false_type {};
/**
 * @brief Enables shared access for supported dense, diagonal and sparse
 * wrappers.
 *
 * The element type must also permit pack expansion under the active
 * configuration.
 *
 * @tparam C Matrix storage tag.
 * @tparam T Element type.
 * @tparam M Matrix row extent.
 * @tparam N Matrix column extent of the storage specialization.
 * @tparam S Sparsity descriptor or void.
 */
template <typename C, typename T, std::size_t M, std::size_t N, typename S>
struct SupportsAccess<Matrix<C, T, M, N, S>>
    : std::integral_constant<bool,
                             Base::Matrix::IndexRange::UsePack<T>::value &&
                                 (std::is_same<C, DefDense>::value ||
                                  std::is_same<C, DefDiag>::value ||
                                  std::is_same<C, DefSparse>::value)> {};

/**
 * @brief Selects shared traversal for a large pair of indexable matrices.
 *
 * Uses the common work estimate for an M-by-N traversal.
 *
 * @tparam A First matrix type.
 * @tparam B Second matrix type.
 * @tparam M Number of rows to traverse.
 * @tparam N Number of columns to traverse.
 */
template <typename A, typename B, std::size_t M, std::size_t N = 1>
using Share = std::integral_constant<
    bool, SupportsAccess<A>::value && SupportsAccess<B>::value &&
              Base::Matrix::IndexRange::UseSharedTraversal<M, N>::value>;

/**
 * @brief Selects shared traversal for large structural copies.
 *
 * Both matrices must support coordinate access and at least one copied
 * dimension must reach MIN_SHARED_STRUCTURAL_COPY_EXTENT.
 *
 * @tparam A First matrix type.
 * @tparam B Second matrix type.
 * @tparam M Number of rows to traverse.
 * @tparam N Number of columns to traverse.
 */
template <typename A, typename B, std::size_t M, std::size_t N = 1>
using ShareStructural =
    std::integral_constant<bool, SupportsAccess<A>::value &&
                                     SupportsAccess<B>::value &&
                                     (M >= MIN_SHARED_STRUCTURAL_COPY_EXTENT ||
                                      N >= MIN_SHARED_STRUCTURAL_COPY_EXTENT)>;

/**
 * @brief Reads an entry from a dense matrix by logical row and column.
 *
 * The underlying storage indexes the column first.
 *
 * @tparam T Matrix element type.
 * @tparam M Number of matrix rows.
 * @tparam N Number of matrix columns.
 * @param a Source dense matrix.
 * @param i Zero-based row index.
 * @param j Zero-based column index.
 * @return Copy of the entry at (i, j).
 */
template <typename T, std::size_t M, std::size_t N>
inline T read(const Matrix<DefDense, T, M, N, void> &a, std::size_t i,
              std::size_t j) {
  return a.matrix.data[j][i];
}
/**
 * @brief Reads a diagonal matrix at a logical coordinate.
 *
 * @tparam T Element type.
 * @tparam M Order of the diagonal matrix.
 * @param a Source diagonal matrix.
 * @param i Zero-based row index.
 * @param j Zero-based column index.
 * @return Stored diagonal entry if i equals j, or zero otherwise.
 */
template <typename T, std::size_t M>
inline T read(const Matrix<DefDiag, T, M, 1, void> &a, std::size_t i,
              std::size_t j) {
  return i == j ? a.matrix.data[i] : static_cast<T>(0);
}

/**
 * @brief Finds the insertion slot for a column in a sorted CSR row.
 *
 * Binary search operates on the half-open interval [first, last).
 *
 * @tparam I Type containing the CSR column indices.
 * @param first First slot in the search interval.
 * @param last One past the last slot.
 * @param col Column index to find.
 * @return First slot with column at least col, or last if all are smaller.
 */
template <typename I>
inline std::size_t lower_bound_slot(std::size_t first, std::size_t last,
                                    std::size_t col) {
  if (first == last) {
    return first;
  }
  const auto mid = first + (last - first) / 2;
  return I::list[mid] < col ? lower_bound_slot<I>(mid + 1, last, col)
                            : lower_bound_slot<I>(first, mid, col);
}
/**
 * @brief Looks up a coordinate in the CSR metadata of a sparse matrix.
 *
 * Binary search requires column indices sorted in ascending order within each
 * row, as provided by the Python sparse matrix wrapper. The lookup uses only
 * the CSR indices and row offsets.
 *
 * @tparam T Matrix element type.
 * @tparam M Number of matrix rows.
 * @tparam N Number of matrix columns.
 * @tparam I Type containing the CSR column indices.
 * @tparam P Type containing the CSR row offsets.
 * @param i Zero-based row index.
 * @param j Zero-based column index.
 * @return Matching storage slot, or static_cast<std::size_t>(-1) for a
 * structural zero.
 */
template <typename T, std::size_t M, std::size_t N, typename I, typename P>
inline std::size_t
stored_slot(const Base::Matrix::CompiledSparseMatrix<T, M, N, I, P> &,
            std::size_t i, std::size_t j) {
  const auto end = P::list[i + 1];
  const auto slot = lower_bound_slot<I>(P::list[i], end, j);
  return slot < end && I::list[slot] == j ? slot : static_cast<std::size_t>(-1);
}
/**
 * @brief Reads a logical entry of a sparse matrix.
 *
 * @tparam T Matrix element type.
 * @tparam M Number of matrix rows.
 * @tparam N Number of matrix columns.
 * @tparam S Compile-time sparsity pattern.
 * @param a Source sparse matrix.
 * @param i Zero-based row index.
 * @param j Zero-based column index.
 * @return Stored entry at (i, j), or zero if the pattern omits that coordinate.
 */
template <typename T, std::size_t M, std::size_t N, typename S>
inline T read(const Matrix<DefSparse, T, M, N, S> &a, std::size_t i,
              std::size_t j) {
  const auto slot = stored_slot(a.matrix, i, j);
  return slot == static_cast<std::size_t>(-1)
             ? static_cast<T>(0)
             : static_cast<T>(a.matrix.values[slot]);
}

/**
 * @brief Assigns a logical coordinate of a dense matrix.
 *
 * The value is converted to the destination element type.
 *
 * @tparam T Matrix element type.
 * @tparam M Number of matrix rows.
 * @tparam N Number of matrix columns.
 * @tparam V Source value type.
 * @param a Destination dense matrix.
 * @param i Zero-based row index.
 * @param j Zero-based column index.
 * @param v Value to store.
 */
template <typename T, std::size_t M, std::size_t N, typename V>
inline void write(Matrix<DefDense, T, M, N, void> &a, std::size_t i,
                  std::size_t j, const V &v) {
  a.matrix.data[j][i] = static_cast<T>(v);
}
/**
 * @brief Assigns a logical coordinate of a diagonal matrix.
 *
 * An off-diagonal coordinate has no storage and is skipped.
 *
 * @tparam T Element type.
 * @tparam M Order of the diagonal matrix.
 * @tparam V Source value type.
 * @param a Destination diagonal matrix.
 * @param i Zero-based row index.
 * @param j Zero-based column index.
 * @param v Value to store.
 */
template <typename T, std::size_t M, typename V>
inline void write(Matrix<DefDiag, T, M, 1, void> &a, std::size_t i,
                  std::size_t j, const V &v) {
  if (i == j) {
    a.matrix.data[i] = static_cast<T>(v);
  }
}
/**
 * @brief Assigns a logical coordinate of a sparse matrix.
 *
 * Only entries present in the existing CSR pattern can be updated.
 *
 * @tparam T Matrix element type.
 * @tparam M Number of matrix rows.
 * @tparam N Number of matrix columns.
 * @tparam S Compile-time sparsity pattern.
 * @tparam V Source value type.
 * @param a Destination sparse matrix.
 * @param i Zero-based row index.
 * @param j Zero-based column index.
 * @param v Value to store.
 */
template <typename T, std::size_t M, std::size_t N, typename S, typename V>
inline void write(Matrix<DefSparse, T, M, N, S> &a, std::size_t i,
                  std::size_t j, const V &v) {
  const auto slot = stored_slot(a.matrix, i, j);
  if (slot != static_cast<std::size_t>(-1)) {
    a.matrix.values[slot] = static_cast<T>(v);
  }
}
} // namespace MatrixTraversal

/* Part matrix substitute */
namespace PartMatrixOperation {

/**
 * @brief Copies a rectangular submatrix into a fixed destination position.
 *
 * The shared traversal visits rows and columns in descending order, matching
 * the coordinate recursion.
 *
 * @tparam R Starting row in the destination.
 * @tparam C Starting column in the destination.
 */
template <std::size_t R, std::size_t C> struct SubstituteShared {
  /**
   * @brief Copies each source entry to the corresponding offset coordinate.
   *
   * Reads through the source storage accessor and writes through the
   * destination accessor.
   *
   * @tparam All Destination matrix or block matrix type.
   * @tparam Part Type of the submatrix to copy.
   * @param out Destination containing the target rectangle.
   * @param in Source of the entries to copy.
   */
  template <typename All, typename Part>
  static void compute(All &out, const Part &in) {
    Base::Matrix::IndexRange::apply_matrix_reverse<Part::ROWS, Part::COLS>(
        [&](std::size_t row, std::size_t col) {
          MatrixTraversal::write(out, R + row, C + col,
                                 MatrixTraversal::read(in, row, col));
        });
  }
};

// when J_idx < N
template <std::size_t Row_Offset, std::size_t Col_Offset, typename All_Type,
          typename Part_Type, std::size_t M, std::size_t N, std::size_t I,
          std::size_t J_idx>
struct SubstituteColumn {
  /**
   * @brief Computes a specific operation on the input part matrix and
   * substitutes its values into the corresponding position in the All matrix.
   *
   * This static function assigns a particular value from the part matrix
   * (indexed by I and J_idx) to the All matrix at the position (Row_Offset + I,
   * Col_Offset + J_idx). It then recursively processes the remaining rows by
   * invoking SubstituteColumn with a decremented column index.
   *
   * @tparam Row_Offset The column offset for substitution.
   * @tparam Col_Offset The row offset for substitution.
   * @tparam All_Type The type of the All matrix.
   * @tparam Part_Type The type of the part matrix.
   * @tparam M The number of rows in the part matrix.
   * @tparam N The number of columns in the part matrix.
   * @tparam I The current row index being processed.
   * @tparam J_idx The current column index being processed.
   * @param All The All matrix where values are substituted.
   * @param Part The part matrix containing values to substitute.
   */
  static void compute(All_Type &All, const Part_Type &Part) {

    All.template set<(Row_Offset + I), (Col_Offset + J_idx)>(
        Part.template get<I, J_idx>());

    SubstituteColumn<Row_Offset, Col_Offset, All_Type, Part_Type, M, N, I,
                     (J_idx - 1)>::compute(All, Part);
  }
};

// column recursion termination
template <std::size_t Row_Offset, std::size_t Col_Offset, typename All_Type,
          typename Part_Type, std::size_t M, std::size_t N, std::size_t I>
struct SubstituteColumn<Row_Offset, Col_Offset, All_Type, Part_Type, M, N, I,
                        0> {
  /**
   * @brief Computes a specific operation on the input part matrix and
   * substitutes its values into the corresponding position in the All matrix.
   *
   * This static function assigns the first row (index 0) from the part
   * matrix to the All matrix at the position (Row_Offset + I, Col_Offset).
   *
   * @tparam Row_Offset The column offset for substitution.
   * @tparam Col_Offset The row offset for substitution.
   * @tparam All_Type The type of the All matrix.
   * @tparam Part_Type The type of the part matrix.
   * @tparam M The number of rows in the part matrix.
   * @tparam N The number of columns in the part matrix.
   * @tparam I The current row index being processed.
   * @param All The All matrix where values are substituted.
   * @param Part The part matrix containing values to substitute.
   */
  static void compute(All_Type &All, const Part_Type &Part) {

    All.template set<(Row_Offset + I), Col_Offset>(Part.template get<I, 0>());
  }
};

// when I_idx < M
template <std::size_t Row_Offset, std::size_t Col_Offset, typename All_Type,
          typename Part_Type, std::size_t M, std::size_t N, std::size_t I_idx>
struct SubstituteRow {
  /**
   * @brief Computes a specific operation on the input part matrix and
   * substitutes its values into the corresponding position in the All matrix.
   *
   * This static function assigns a particular value from the part matrix
   * (indexed by I_idx and J_idx) to the All matrix at the position (Row_Offset,
   * Col_Offset + I_idx). It then recursively processes the remaining cols by
   * invoking SubstituteRow with a decremented row index.
   *
   * @tparam Row_Offset The column offset for substitution.
   * @tparam Col_Offset The row offset for substitution.
   * @tparam All_Type The type of the All matrix.
   * @tparam Part_Type The type of the part matrix.
   * @tparam M The number of rows in the part matrix.
   * @tparam N The number of columns in the part matrix.
   * @tparam I_idx The current row index being processed.
   * @param All The All matrix where values are substituted.
   * @param Part The part matrix containing values to substitute.
   */
  static void compute(All_Type &All, const Part_Type &Part) {

    SubstituteColumn<Row_Offset, Col_Offset, All_Type, Part_Type, M, N, I_idx,
                     (N - 1)>::compute(All, Part);
    SubstituteRow<Row_Offset, Col_Offset, All_Type, Part_Type, M, N,
                  (I_idx - 1)>::compute(All, Part);
  }
};

// row recursion termination
template <std::size_t Row_Offset, std::size_t Col_Offset, typename All_Type,
          typename Part_Type, std::size_t M, std::size_t N>
struct SubstituteRow<Row_Offset, Col_Offset, All_Type, Part_Type, M, N, 0> {
  /**
   * @brief Computes a specific operation on the input part matrix and
   * substitutes its values into the corresponding position in the All matrix.
   *
   * This static function assigns the first column (index 0) from the part
   * matrix to the All matrix at the position (Row_Offset, Col_Offset).
   *
   * @tparam Row_Offset The column offset for substitution.
   * @tparam Col_Offset The row offset for substitution.
   * @tparam All_Type The type of the All matrix.
   * @tparam Part_Type The type of the part matrix.
   * @tparam M The number of rows in the part matrix.
   * @tparam N The number of columns in the part matrix.
   * @param All The All matrix where values are substituted.
   * @param Part The part matrix containing values to substitute.
   */
  static void compute(All_Type &All, const Part_Type &Part) {

    SubstituteColumn<Row_Offset, Col_Offset, All_Type, Part_Type, M, N, 0,
                     (N - 1)>::compute(All, Part);
  }
};

/**
 * @brief Substitutes a part matrix into a larger matrix at specified offsets.
 *
 * This function template substitutes the values from a part matrix into a
 * larger matrix (All) at specified column and row offsets. It ensures that the
 * All matrix has enough space to accommodate the part matrix.
 *
 * @tparam Row_Offset The column offset for substitution.
 * @tparam Col_Offset The row offset for substitution.
 * @tparam All_Type The type of the All matrix.
 * @tparam Part_Type The type of the part matrix.
 * @param All The All matrix where values are substituted.
 * @param Part The part matrix containing values to substitute.
 */
template <std::size_t Row_Offset, std::size_t Col_Offset, typename All_Type,
          typename Part_Type>
inline void substitute_each(All_Type &All, const Part_Type &Part) {

  static_assert(
      All_Type::ROWS >= (Part_Type::ROWS + Row_Offset),
      "All matrix must have enough rows to substitute the part matrix.");
  static_assert(
      All_Type::COLS >= (Part_Type::COLS + Col_Offset),
      "All matrix must have enough cols to substitute the part matrix.");

  using Kernel = typename std::conditional<
      MatrixTraversal::ShareStructural<All_Type, Part_Type, Part_Type::ROWS,
                                       Part_Type::COLS>::value,
      SubstituteShared<Row_Offset, Col_Offset>,
      SubstituteRow<Row_Offset, Col_Offset, All_Type, Part_Type,
                    Part_Type::ROWS, Part_Type::COLS,
                    Part_Type::ROWS - 1>>::type;
  Kernel::compute(All, Part);
}

template <std::size_t M, std::size_t N, typename All_Type,
          typename ArgsTuple_Type, std::size_t TupleRow_Count,
          std::size_t TupleRow_Offset, std::size_t TupleCol_Offset,
          std::size_t TupleCol_Index>
struct TupleColumn {
  /**
   * @brief Substitutes a specific column of a tuple into the All matrix.
   *
   * This static function substitutes the values from a specific column of the
   * tuple (indexed by THIS_TUPLE_INDEX) into the All matrix at the specified
   * offsets. It then recursively processes the remaining cols by invoking
   * substitute with a decremented row index.
   *
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam All_Type The type of the All matrix.
   * @tparam ArgsTuple_Type The type of the tuple containing arguments.
   * @tparam TupleRow_Count The number of rows in the tuple.
   * @tparam TupleRow_Offset The column offset for substitution.
   * @tparam TupleCol_Offset The row offset for substitution.
   * @tparam TupleCol_Index The current row index being processed.
   * @param All The All matrix where values are substituted.
   * @param args The tuple containing arguments to substitute.
   */
  static void substitute(All_Type &All, const ArgsTuple_Type &args) {

    constexpr std::size_t THIS_TUPLE_INDEX =
        N - TupleCol_Index + (TupleRow_Count * N);

    using ArgType =
        typename std::remove_reference<decltype(std::get<THIS_TUPLE_INDEX>(
            args))>::type;

    constexpr std::size_t EACH_COLUMN_SIZE = ArgType::COLS;

    substitute_each<TupleRow_Offset, TupleCol_Offset>(
        All, std::get<THIS_TUPLE_INDEX>(args));
    TupleColumn<M, N, All_Type, ArgsTuple_Type, TupleRow_Count, TupleRow_Offset,
                (TupleCol_Offset + EACH_COLUMN_SIZE),
                (TupleCol_Index - 1)>::substitute(All, args);
  }
};

template <std::size_t M, std::size_t N, typename All_Type,
          typename ArgsTuple_Type, std::size_t TupleRow_Count,
          std::size_t TupleRow_Offset, std::size_t TupleCol_Offset>
struct TupleColumn<M, N, All_Type, ArgsTuple_Type, TupleRow_Count,
                   TupleRow_Offset, TupleCol_Offset, 0> {
  /**
   * @brief Substitutes a specific column of a tuple into the All matrix.
   *
   * This static function does nothing when the row index is 0, serving as the
   * base case for the recursive processing of cols.
   *
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam All_Type The type of the All matrix.
   * @tparam ArgsTuple_Type The type of the tuple containing arguments.
   * @tparam TupleRow_Count The number of rows in the tuple.
   * @tparam TupleRow_Offset The column offset for substitution.
   * @tparam TupleCol_Offset The row offset for substitution.
   * @param All The All matrix where values would be substituted (not used
   * here).
   * @param args The tuple containing arguments to substitute (not used here).
   */
  static void substitute(All_Type &All, const ArgsTuple_Type &args) {
    // Do Nothing
    static_cast<void>(All);
    static_cast<void>(args);
  }
};

template <std::size_t M, std::size_t N, typename All_Type,
          typename ArgsTuple_Type, std::size_t TupleRow_Offset,
          std::size_t TupleRow_Index>
struct TupleRow {
  /**
   * @brief Substitutes a specific row of a tuple into the All matrix.
   *
   * This static function substitutes the values from a specific row of the
   * tuple (indexed by THIS_TUPLE_INDEX) into the All matrix at the specified
   * offsets. It then recursively processes the remaining rows by invoking
   * substitute with a decremented column index.
   *
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam All_Type The type of the All matrix.
   * @tparam ArgsTuple_Type The type of the tuple containing arguments.
   * @tparam TupleRow_Offset The column offset for substitution.
   * @tparam TupleRow_Index The current column index being processed.
   * @param All The All matrix where values are substituted.
   * @param args The tuple containing arguments to substitute.
   */
  static void substitute(All_Type &All, const ArgsTuple_Type &args) {

    constexpr std::size_t TUPLECOL_COUNT = M - TupleRow_Index;

    constexpr std::size_t THIS_TUPLE_INDEX = TUPLECOL_COUNT * N;

    using ArgType =
        typename std::remove_reference<decltype(std::get<THIS_TUPLE_INDEX>(
            args))>::type;

    constexpr std::size_t EACH_ROW_SIZE = ArgType::ROWS;

    TupleColumn<M, N, All_Type, ArgsTuple_Type, TUPLECOL_COUNT, TupleRow_Offset,
                0, N>::substitute(All, args);

    TupleRow<M, N, All_Type, ArgsTuple_Type, TupleRow_Offset + EACH_ROW_SIZE,
             (TupleRow_Index - 1)>::substitute(All, args);
  }
};

template <std::size_t M, std::size_t N, typename All_Type,
          typename ArgsTuple_Type, std::size_t TupleRow_Offset>
struct TupleRow<M, N, All_Type, ArgsTuple_Type, TupleRow_Offset, 0> {
  /**
   * @brief Substitutes a specific row of a tuple into the All matrix.
   *
   * This static function does nothing when the column index is 0, serving as
   * the base case for the recursive processing of rows.
   *
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam All_Type The type of the All matrix.
   * @tparam ArgsTuple_Type The type of the tuple containing arguments.
   * @tparam TupleRow_Offset The column offset for substitution.
   * @param All The All matrix where values would be substituted (not used
   * here).
   * @param args The tuple containing arguments to substitute (not used here).
   */
  static void substitute(All_Type &All, const ArgsTuple_Type &args) {
    // Do Nothing
    static_cast<void>(All);
    static_cast<void>(args);
  }
};

} // namespace PartMatrixOperation

/* Substitute same size Matrix */

/**
 * @brief Substitutes a source matrix into a destination matrix of the same
 * size.
 *
 * This function template substitutes the values from a source matrix into a
 * destination matrix, ensuring that both matrices have the same number of
 * elements.
 *
 * @tparam From_Type The type of the source matrix.
 * @tparam To_Type The type of the destination matrix.
 * @param to_matrix The destination matrix where values are substituted.
 * @param from_matrix The source matrix containing values to substitute.
 */
template <typename From_Type, typename To_Type>
inline void substitute_matrix(To_Type &to_matrix,
                              const From_Type &from_matrix) {

  static_assert(From_Type::ROWS * From_Type::COLS ==
                    To_Type::ROWS * To_Type::COLS,
                "The number of elements in the source and destination matrices "
                "must be the same.");

  PartMatrixOperation::substitute_each<0, 0>(to_matrix, from_matrix);
}

/* Substitute small size Matrix to large size Matrix */

/**
 * @brief Substitutes a small matrix into a larger matrix at specified offsets.
 *
 * This function template substitutes the values from a small matrix into a
 * larger matrix at specified column and row offsets. It ensures that the large
 * matrix has enough space to accommodate the small matrix.
 *
 * @tparam Row_Offset The column offset for substitution.
 * @tparam Col_Offset The row offset for substitution.
 * @tparam Large_Type The type of the large matrix.
 * @tparam Small_Type The type of the small matrix.
 * @param Large The large matrix where values are substituted.
 * @param Small The small matrix containing values to substitute.
 */
template <std::size_t Row_Offset, std::size_t Col_Offset, typename Large_Type,
          typename Small_Type>
inline void substitute_part_matrix(Large_Type &Large, const Small_Type &Small) {

  static_assert(Large_Type::ROWS >= (Small_Type::ROWS + Row_Offset),
                "Large matrix must have enough rows to substitute the small "
                "matrix.");
  static_assert(Large_Type::COLS >= (Small_Type::COLS + Col_Offset),
                "Large matrix must have enough cols to substitute the small "
                "matrix.");

  PartMatrixOperation::substitute_each<Row_Offset, Col_Offset>(Large, Small);
}

} // namespace PythonNumpy

#endif // PYTHON_NUMPY_BASE_SUBSTITUTION_HPP_
