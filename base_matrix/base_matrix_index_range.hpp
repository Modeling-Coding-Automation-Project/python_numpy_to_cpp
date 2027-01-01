/**
 * @file base_matrix_index_range.hpp
 * @brief Bounded C++11 pack expansion for fixed-size matrix operations.
 */
#ifndef BASE_MATRIX_INDEX_RANGE_HPP_
#define BASE_MATRIX_INDEX_RANGE_HPP_

#include "base_matrix_complex.hpp"
#include "base_matrix_templates.hpp"

#include <cstddef>
#include <type_traits>
#include <utility>

namespace Base {
namespace Matrix {
namespace IndexRange {

/** @brief Maximum number of indices expanded in a single range leaf. */
constexpr std::size_t MAX_LEAF_SIZE = 8;

/** @brief Size cutoffs for shared index traversal. */
constexpr std::size_t MIN_SHARED_TRAVERSAL_EXTENT = 256;
constexpr std::size_t MAX_FIXED_TRAVERSAL_WORK = 4096;

/** @brief Size limits for fixed-coordinate float elementwise operations. */
constexpr std::size_t MAX_FIXED_ELEMENTWISE_VECTOR_LENGTH = 256;
constexpr std::size_t MAX_FIXED_ELEMENTWISE_MATRIX_ELEMENTS = 64;

/**
 * @brief Resolves a CSR slot using the explicit column-index table.
 *
 * The primary template accepts arbitrary column order and repeated columns
 * within a row.
 *
 * @tparam I CSR column-index type.
 * @tparam P CSR row-pointer type.
 */
template <class I, class P> struct SparseColumns {
  static constexpr bool contiguous = false;
  /**
   * @brief Reads the stored column index at a CSR offset.
   *
   * @param slot Absolute offset in the column-index table.
   * @return Zero-based column of the stored value.
   */
  static constexpr std::size_t at(std::size_t, std::size_t slot, std::size_t) {
    return I::list[slot];
  }
};

/**
 * @brief Resolves the stored columns of a compact triangular factor.
 *
 * Canonical row pointers place stored columns consecutively. Other pointer
 * layouts use the explicit triangular index table.
 *
 * @tparam Upper True for the upper triangle, false for the lower triangle.
 * @tparam M Number of rows.
 * @tparam N Number of columns.
 * @tparam P CSR row-pointer type to check against the triangular layout.
 */
template <bool Upper, std::size_t M, std::size_t N, class P>
struct SparseColumns<
    TemplatesOperation::SparseDetail::TriangleIndices<Upper, M, N>, P> {
  using Index = TemplatesOperation::SparseDetail::TriangleIndices<Upper, M, N>;
  using Rows =
      typename TemplatesOperation::SparseDetail::MakeIndexPack<M + 1>::type;
  using Canonical =
      typename TemplatesOperation::SparseDetail::TrianglePointers<Upper, N,
                                                                  Rows>::type;
  static constexpr bool contiguous = std::is_same<P, Canonical>::value;
  /**
   * @brief Finds the column of a stored triangular entry.
   *
   * @param row Zero-based row containing the slot.
   * @param slot Absolute offset of the stored entry.
   * @param start First CSR offset of this row.
   * @return Zero-based column of the entry.
   */
  static constexpr std::size_t at(std::size_t row, std::size_t slot,
                                  std::size_t start) {
    return contiguous ? Index::column(row, slot, start) : Index::list[slot];
  }
};

/**
 * @brief Computes columns directly for full, contiguous CSR rows.
 *
 * @tparam Slots Total number of stored entries.
 * @tparam Width Number of columns per row.
 * @tparam Pointers Number of offsets in the row-pointer table.
 */
template <std::size_t Slots, std::size_t Width, std::size_t Pointers>
struct SparseColumns<
    TemplatesOperation::SparseDetail::UniformCSR<Slots, Width, false>,
    TemplatesOperation::SparseDetail::UniformCSR<Pointers, Width, true>> {
  static constexpr bool contiguous = true;
  /**
   * @brief Maps a storage offset to its position in a full row.
   *
   * @param slot Absolute offset of the stored entry.
   * @param start First CSR offset of its row.
   * @return Zero-based column within the row.
   */
  static constexpr std::size_t at(std::size_t, std::size_t slot,
                                  std::size_t start) {
    return slot - start;
  }
};

/** @brief Selects element types whose independent outputs can be reordered. */
#ifdef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
template <typename T> struct UsePack : std::false_type {};
#else
template <typename T>
using IsBuiltinScalar =
    std::integral_constant<bool, std::is_arithmetic<T>::value &&
                                     !std::is_volatile<T>::value>;

template <typename T> struct UsePack : IsBuiltinScalar<T> {};
template <typename T> struct UsePack<Complex<T>> : IsBuiltinScalar<T> {};
template <typename T> struct UsePack<std::complex<T>> : IsBuiltinScalar<T> {};
#endif

/**
 * @brief Selects a shared index traversal for large fixed dimensions.
 *
 * Conventional-template mode retains the coordinate recursion. Otherwise a
 * nonempty traversal qualifies if an extent reaches MIN_SHARED_TRAVERSAL_EXTENT
 * or the total work exceeds MAX_FIXED_TRAVERSAL_WORK. Division tests the
 * product bound without size_t overflow.
 *
 * @tparam M First traversal extent.
 * @tparam N Second traversal extent, or one for a vector.
 * @tparam K Third extent, such as the inner dimension of a product.
 */
template <std::size_t M, std::size_t N = 1, std::size_t K = 1>
#ifdef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
struct UseSharedTraversal : std::false_type {
};
#else
struct UseSharedTraversal
    : std::integral_constant<bool, M != 0 && N != 0 && K != 0 &&
                                       (M >= MIN_SHARED_TRAVERSAL_EXTENT ||
                                        N >= MIN_SHARED_TRAVERSAL_EXTENT ||
                                        K >= MIN_SHARED_TRAVERSAL_EXTENT ||
                                        M > MAX_FIXED_TRAVERSAL_WORK / N / K)> {
};
#endif

/**
 * @brief Selects the shared kernel for eligible element types and sufficiently
 * large shapes.
 *
 * @tparam T Element type used to select index-pack support.
 * @tparam M First traversal extent.
 * @tparam N Second traversal extent.
 * @tparam K Third traversal extent.
 * @tparam Shared Kernel using shared index ranges.
 * @tparam Conventional Kernel using the original coordinate traversal.
 */
template <typename T, std::size_t M, std::size_t N, std::size_t K,
          typename Shared, typename Conventional>
using SelectTraversal =
    typename std::conditional<UsePack<T>::value &&
                                  UseSharedTraversal<M, N, K>::value,
                              Shared, Conventional>::type;

/** @brief Whether each axis of a float calculation fits in one nonempty leaf.
 */
template <typename T, std::size_t M, std::size_t N, std::size_t K>
struct IsSmallFloatShape
    : std::integral_constant<bool, std::is_same<T, float>::value && M != 0 &&
                                       M <= MAX_LEAF_SIZE && N != 0 &&
                                       N <= MAX_LEAF_SIZE && K != 0 &&
                                       K <= MAX_LEAF_SIZE> {};

/**
 * @brief Selects the bounded pack kernel for a fixed arithmetic shape.
 *
 * For float shapes that fit in one leaf on each axis, the coordinate
 * templates let Arm GCC keep a dot product in a register on Cortex-M4F.
 * Bound each axis separately, including the inner dimension of a product.
 * Empty float shapes use packs since the coordinate kernels start at size - 1.
 */
template <typename T, std::size_t M, std::size_t N = 1, std::size_t K = 1>
struct UseArithmeticPack
    : std::integral_constant<bool, UsePack<T>::value &&
                                       !IsSmallFloatShape<T, M, N, K>::value> {
};

/**
 * @brief Selects shared packs for dense addition, subtraction and negation.
 *
 * Nonempty float shapes within the fixed-coordinate size limits avoid
 * range-call overhead on the Cortex-M4F. The area test uses division to avoid
 * overflow.
 *
 * @tparam T Scalar type of the matrix or vector elements.
 * @tparam M Number of rows.
 * @tparam N Number of columns.
 */
template <typename T, std::size_t M, std::size_t N>
struct UseElementwisePack
    : std::integral_constant<
          bool, UsePack<T>::value &&
                    !(std::is_same<T, float>::value && M != 0 && N != 0 &&
                      ((M == 1 && N <= MAX_FIXED_ELEMENTWISE_VECTOR_LENGTH) ||
                       (N == 1 && M <= MAX_FIXED_ELEMENTWISE_VECTOR_LENGTH) ||
                       M <= MAX_FIXED_ELEMENTWISE_MATRIX_ELEMENTS / N))> {};

/** @brief Adds a product to the accumulator with the element's += operator. */
template <bool ConvertSum> struct Accumulate {
  template <typename T, typename Product>
  static void run(T &sum, Product &&product) {
    sum += std::forward<Product>(product);
  }
};

/** @brief Converts a built-in arithmetic sum back to its storage type. */
template <> struct Accumulate<true> {
  template <typename T, typename Product>
  static void run(T &sum, Product &&product) {
    sum = static_cast<T>(sum + std::forward<Product>(product));
  }
};

/** @brief Visits consecutive indices in order, reusing each pack at any offset.
 */
template <typename Function, std::size_t... I>
inline void visit(std::size_t first, const Function &function,
                  TemplatesOperation::SparseDetail::IndexPack<I...>) {
  const int ordered[] = {0, (static_cast<void>(function(first + I)), 0)...};
  static_cast<void>(ordered);
  static_cast<void>(first); // The pack can be empty.
  static_cast<void>(function);
}

/** @brief Splits a range until each leaf fits in a short parameter pack. */
template <std::size_t Count, bool Leaf = (Count <= MAX_LEAF_SIZE)>
struct Range {
  template <typename Function>
  static inline void run(std::size_t first, const Function &function) {
    Range<Count / 2>::run(first, function);
    Range<Count - Count / 2>::run(first + Count / 2, function);
  }
};

/** @brief Expands up to MAX_LEAF_SIZE consecutive indices at a leaf. */
template <std::size_t Count> struct Range<Count, true> {
  template <typename Function>
  static inline void run(std::size_t first, const Function &function) {
    using Pack =
        typename TemplatesOperation::SparseDetail::MakeIndexPack<Count>::type;
    visit(first, function, Pack{});
  }
};

/** @brief Calls the operation for each index in [0, Count), in ascending order.
 */
template <std::size_t Count, typename Function>
inline void apply(const Function &function) {
  Range<Count>::run(0, function);
}

/**
 * @brief Visits every coordinate in descending row and column order.
 *
 * @tparam Rows Number of rows.
 * @tparam Cols Number of columns.
 * @tparam Function Callable taking a row and a column index.
 * @param function Operation invoked once for each coordinate.
 */
template <std::size_t Rows, std::size_t Cols, typename Function>
inline void apply_matrix_reverse(const Function &function) {
  apply<Rows>([&](std::size_t row) {
    apply<Cols>(
        [&](std::size_t col) { function(Rows - 1 - row, Cols - 1 - col); });
  });
}

/**
 * @brief Reduces indexed terms in the addition order of the coordinate kernel.
 *
 * @tparam T Accumulator and result type.
 * @tparam Count Number of terms, at least one.
 * @tparam Term Callable returning the term for a given index.
 * @param term Operation that produces each value to accumulate.
 * @return The first term followed by successive additions of term(k) to the
 * previous sum.
 */
template <typename T, std::size_t Count, typename Term>
inline T sum_products(const Term &term) {
  T sum = static_cast<T>(term(0));
  Range<Count - 1>::run(
      1, [&](std::size_t k) { sum = static_cast<T>(term(k) + sum); });
  return sum;
}

/**
 * @brief Decomposes a run of indices into descending powers of two.
 *
 * Each fitting block visits its indices in ascending order. Smaller blocks
 * cover the remainder.
 *
 * @tparam Block Largest power-of-two block considered at this step.
 */
template <std::size_t Block> struct Prefix {
  /**
   * @brief Emits the next block when it fits and continues with half-sized
   * blocks.
   *
   * @tparam Function Type of the callable invoked for each index.
   * @param first First index still to visit.
   * @param count Number of indices still to visit.
   * @param f Operation to apply to each emitted index.
   */
  template <class Function>
  static void run(std::size_t first, std::size_t count, const Function &f) {
    if (count >= Block) {
      Range<Block>::run(first, f);
      first += Block;
      count -= Block;
    }
    Prefix<Block / 2>::run(first, count, f);
  }
};

/**
 * @brief Terminates the prefix traversal after the unit block.
 */
template <> struct Prefix<0> {
  /**
   * @brief Completes a prefix traversal without invoking the callback.
   *
   * @tparam Function Type of the callable invoked for each index.
   */
  template <class Function>
  static void run(std::size_t, std::size_t, const Function &) {}
};

/**
 * @brief Finds the largest power of two that fits in the capacity.
 *
 * @param capacity Maximum number of elements a range can contain.
 * @return The power-of-two block size, or zero for an empty capacity.
 */
constexpr std::size_t largest_block(std::size_t capacity) {
  return capacity < 2 ? capacity : 2 * largest_block(capacity / 2);
}

/**
 * @brief Applies a callable to a runtime subrange within a fixed capacity.
 *
 * @tparam Capacity Compile-time upper bound on count.
 * @tparam Function Type of the callable invoked for each index.
 * @param first First index passed to the callable.
 * @param count Number of consecutive indices to visit, at most Capacity.
 * @param f Operation called in ascending index order.
 */
template <std::size_t Capacity, class Function>
inline void apply_span(std::size_t first, std::size_t count,
                       const Function &f) {
  Prefix<largest_block(Capacity)>::run(first, count, f);
}

/**
 * @brief Selects the index traversal used by the LU and Jacobi kernels.
 *
 * @tparam Loop Use ordinary loops for the reference implementation.
 */
template <bool Loop> struct Traversal {
  /** @brief Visit a fixed range in bounded index packs. */
  template <std::size_t Size, class F> static void each(const F &f) {
    apply<Size>(f);
  }

  /** @brief Visit a runtime subrange of at most Size entries. */
  template <std::size_t Size, class F>
  static void span(std::size_t first, std::size_t count, const F &f) {
    apply_span<Size>(first, count, f);
  }
};

/** @brief Visit the same coordinates in the same order with for loops. */
template <> struct Traversal<true> {
  /** @brief Visit all Size entries in ascending order. */
  template <std::size_t Size, class F> static void each(const F &f) {
    for (std::size_t i = 0; i < Size; ++i) {
      f(i);
    }
  }

  /** @brief Visit count consecutive entries starting at first. */
  template <std::size_t Size, class F>
  static void span(std::size_t first, std::size_t count, const F &f) {
    for (std::size_t i = first; i < first + count; ++i) {
      f(i);
    }
  }
};

/**
 * @brief Copies a long column in bounded index packs.
 *
 * @tparam T Element type used for traversal selection.
 * @tparam Count Number of elements to copy.
 * @tparam Source Type of the readable column.
 * @tparam Destination Type of the writable column.
 * @param source Input column containing at least Count entries.
 * @param destination Column receiving the first Count entries.
 */
template <typename T, std::size_t Count, typename Source, typename Destination>
inline typename std::enable_if<UsePack<T>::value &&
                               UseSharedTraversal<Count>::value>::type
copy_column(const Source &source, Destination &destination) {
  apply<Count>([&](std::size_t i) { destination[i] = source[i]; });
}

/**
 * @brief Copies a column with the original fixed-range copy operation.
 *
 * @tparam T Element type used for traversal selection.
 * @tparam Count Number of elements to copy.
 * @tparam Source Type of the readable column.
 * @tparam Destination Type of the writable column.
 * @param source Input column containing at least Count entries.
 * @param destination Column receiving the first Count entries.
 */
template <typename T, std::size_t Count, typename Source, typename Destination>
inline typename std::enable_if<!(UsePack<T>::value &&
                                 UseSharedTraversal<Count>::value)>::type
copy_column(const Source &source, Destination &destination) {
  Base::Utility::copy<T, 0, Count, 0, Count, Count>(source, destination);
}

} // namespace IndexRange
} // namespace Matrix
} // namespace Base

#endif // BASE_MATRIX_INDEX_RANGE_HPP_
