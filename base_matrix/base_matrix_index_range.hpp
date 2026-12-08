/**
 * @file base_matrix_index_range.hpp
 * @brief Bounded C++11 pack expansion for fixed-size matrix operations.
 */
#ifndef BASE_MATRIX_INDEX_RANGE_HPP_
#define BASE_MATRIX_INDEX_RANGE_HPP_

#include "base_matrix_complex.hpp"
#include "base_matrix_templates.hpp"

#include <type_traits>
#include <utility>

namespace Base {
namespace Matrix {
namespace IndexRange {

/** @brief Read a CSR column using its row and stored value offset. */
template <class I, class P> struct SparseColumns {
  static constexpr bool contiguous = false;
  static constexpr std::size_t at(std::size_t, std::size_t slot, std::size_t) {
    return I::list[slot];
  }
};

/** @brief Use direct row-relative columns for canonical triangular storage. */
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
  static constexpr std::size_t at(std::size_t row, std::size_t slot,
                                  std::size_t start) {
    return contiguous ? Index::column(row, slot, start) : Index::list[slot];
  }
};

/** @brief Canonical full rows begin at column zero and contain every column
 * once. */
template <std::size_t Slots, std::size_t Width, std::size_t Pointers>
struct SparseColumns<
    TemplatesOperation::SparseDetail::UniformCSR<Slots, Width, false>,
    TemplatesOperation::SparseDetail::UniformCSR<Pointers, Width, true>> {
  static constexpr bool contiguous = true;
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
#endif

/** @brief Maximum number of indices expanded in a single range leaf. */
constexpr std::size_t MAX_LEAF_SIZE = 8;

/** @brief Share short index packs when coordinate templates grow too large.
 *
 * Conventional mode retains the original coordinate-template traversal.
 * Otherwise limit both recursion depth and the total number of coordinates.
 * Division keeps the work estimate valid even for large size_t arguments.
 */
template <std::size_t M, std::size_t N = 1, std::size_t K = 1>
#ifdef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
struct UseSharedTraversal : std::false_type {
};
#else
struct UseSharedTraversal
    : std::integral_constant<bool, M != 0 && N != 0 && K != 0 &&
                                       (M >= 256 || N >= 256 || K >= 256 ||
                                        M > 4096 / N / K)> {
};
#endif

/** @brief Selects a shared kernel for large arithmetic inputs. */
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
 * Keeping float coordinates fixed for vectors through length 256 and other
 * shapes through 64 elements avoids range-call overhead on the Cortex-M4F.
 * Test the area by division so even very large dimensions cannot overflow.
 */
template <typename T, std::size_t M, std::size_t N>
struct UseElementwisePack
    : std::integral_constant<
          bool, UsePack<T>::value &&
                    !(std::is_same<T, float>::value && M != 0 && N != 0 &&
                      ((M == 1 && N <= 256) || (N == 1 && M <= 256) ||
                       M <= 64 / N))> {};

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

/** @brief Expands at most eight consecutive indices at a leaf. */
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

/** @brief Visits rows and columns in the descending order of coordinate
 * kernels. */
template <std::size_t Rows, std::size_t Cols, typename Function>
inline void apply_matrix_reverse(const Function &function) {
  apply<Rows>([&](std::size_t row) {
    apply<Cols>(
        [&](std::size_t col) { function(Rows - 1 - row, Cols - 1 - col); });
  });
}

/** @brief Rebuilds a coordinate kernel's product[k] + previous reduction. */
template <typename T, std::size_t Count, typename Term>
inline T sum_products(const Term &term) {
  T sum = static_cast<T>(term(0));
  Range<Count - 1>::run(
      1, [&](std::size_t k) { sum = static_cast<T>(term(k) + sum); });
  return sum;
}

/** @brief Expand a variable length as fixed power-of-two blocks, in order. */
template <std::size_t Block> struct Prefix {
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

template <> struct Prefix<0> {
  template <class Function>
  static void run(std::size_t, std::size_t, const Function &) {}
};

constexpr std::size_t largest_block(std::size_t capacity) {
  return capacity < 2 ? capacity : 2 * largest_block(capacity / 2);
}

/** @brief Visit count entries starting at first, where count <= Capacity. */
template <std::size_t Capacity, class Function>
inline void apply_span(std::size_t first, std::size_t count,
                       const Function &f) {
  Prefix<largest_block(Capacity)>::run(first, count, f);
}

/** @brief Copies the first Count elements of a large column in bounded packs.
 */
template <typename T, std::size_t Count, typename Source, typename Destination>
inline typename std::enable_if<UsePack<T>::value &&
                               UseSharedTraversal<Count>::value>::type
copy_column(const Source &source, Destination &destination) {
  apply<Count>([&](std::size_t i) { destination[i] = source[i]; });
}

/** @brief Preserves the original copy operation for short columns. */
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
