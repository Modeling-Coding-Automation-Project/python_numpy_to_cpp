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

} // namespace IndexRange
} // namespace Matrix
} // namespace Base

#endif // BASE_MATRIX_INDEX_RANGE_HPP_
