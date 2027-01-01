/**
 * @file base_matrix_svd_traversal.hpp
 * @brief Column and pair schedules for fixed-size one-sided Jacobi sweeps.
 */
#ifndef BASE_MATRIX_SVD_TRAVERSAL_HPP_
#define BASE_MATRIX_SVD_TRAVERSAL_HPP_

#include "base_matrix_index_range.hpp"

#include <utility>

namespace Base {
namespace Matrix {

/**
 * @brief Selects the Jacobi sweep traversal or the direct diagonal solver.
 *
 * Automatic uses the input shape, storage and build configuration. Fixed
 * expands all column pairs, Pruned excludes structural zeros in fixed CSR,
 * Shared reuses bounded ranges and Loop visits every pair with for loops.
 */
enum class SVDMode { Automatic, Loop, Fixed, Pruned, Shared, Diagonal };

namespace SVDDetail {

namespace Traversal {

using TemplatesOperation::SparseDetail::CSRWord;
using TemplatesOperation::SparseDetail::IndexPack;
using TemplatesOperation::SparseDetail::MakeIndexPack;
using TemplatesOperation::SparseDetail::mask_word_bits;

/** @brief Orient the working matrix with at least as many rows as columns.
 *
 * Test the dimensions before instantiating any bit masks. Automatic mode
 * expands at most 28 column pairs per sweep.
 */
template <std::size_t M, std::size_t N> struct Shape {
  static constexpr std::size_t D = M < N ? N : M;
  static constexpr std::size_t K = M < N ? M : N;
  static constexpr bool small = K <= 8 && D <= 32 && D <= mask_word_bits;
#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_
  static constexpr bool reference = true;
#else
  static constexpr bool reference = false;
#endif

  /** @brief Apply an explicit sweep choice before the build default. */
  static constexpr SVDMode select(SVDMode requested, bool sparse) {
    return requested != SVDMode::Automatic ? requested
           : reference                     ? SVDMode::Loop
           : !small                        ? SVDMode::Shared
           : sparse                        ? SVDMode::Pruned
                                           : SVDMode::Fixed;
  }
};

/** @brief Select a single structural row within a machine word. */
constexpr std::size_t bit(std::size_t j) { return std::size_t(1) << j; }

/** @brief Combine the contributions to one working column, including empty
 * rows. */
constexpr std::size_t merge() { return 0; }

/** @brief Take the union of the masks contributed by successive CSR rows. */
template <class... Rest>
constexpr std::size_t merge(std::size_t first, Rest... rest) {
  return first | merge(rest...);
}

/**
 * @brief Initial column supports of B and the identity factor W.
 *
 * For a wide input, each row of the CSR descriptor is already a column of
 * the transposed working matrix. Otherwise gather the same bit from each row.
 */
template <std::size_t M, std::size_t N, class I, class P> struct Pattern {
  /** @brief Gather the rows containing column j, ignoring duplicate entries. */
  template <std::size_t... R>
  static constexpr std::size_t gather(std::size_t j, IndexPack<R...>) {
    return merge(((CSRWord<I, P, R, 0>::value & bit(j)) ? bit(R) : 0)...);
  }

  /** @brief Support of working column J before the first rotation. */
  template <std::size_t J> struct Column {
    static constexpr std::size_t b =
        M < N ? CSRWord<I, P, J, 0>::value
              : gather(J, typename MakeIndexPack<M>::type{});
    static constexpr std::size_t w = bit(J);
  };
};

/**
 * @brief Propagate possible fill-in through one lexicographic column pair.
 *
 * Both columns may acquire the union of their previous supports. This upper
 * bound is valid even if the numerical test decides to skip the rotation.
 */
template <class Layout, std::size_t K, std::size_t Count> struct Stage {
  using Before = Stage<Layout, K, Count - 1>;
  static constexpr std::size_t p =
      Before::q + 1 == K ? Before::p + 1 : Before::p;
  static constexpr std::size_t q = Before::q + 1 == K ? p + 1 : Before::q + 1;
  using X = typename Before::template Column<Before::p>;
  using Y = typename Before::template Column<Before::q>;

  /** @brief Carry the previous masks through unchanged for unrelated columns.
   */
  template <std::size_t J> struct Column {
    using Old = typename Before::template Column<J>;
    static constexpr bool mix =
        (J == Before::p || J == Before::q) && (X::b & Y::b) != 0;
    static constexpr std::size_t b = mix ? X::b | Y::b : Old::b;
    static constexpr std::size_t w = mix ? X::w | Y::w : Old::w;
  };
};

/** @brief Seed the first sweep with the input masks. */
template <class Layout, std::size_t K> struct Stage<Layout, K, 0> : Layout {
  static constexpr std::size_t p = 0, q = 1;
};

/**
 * @brief Close the overlap graph through the first Count columns.
 *
 * A pivot already includes every earlier component touching it. Propagating
 * its masks to every overlapping column therefore merges those components
 * and all their neighbours. After K pivots each column carries its complete
 * component in W and the corresponding union of rows in B.
 */
template <class Layout, std::size_t Count> struct Closure {
  using Before = Closure<Layout, Count - 1>;
  using Pivot = typename Before::template Column<Count - 1>;

  /** @brief Include the pivot supports only where a shared row is possible. */
  template <std::size_t J> struct Column {
    using Old = typename Before::template Column<J>;
    static constexpr bool adjacent = (Old::b & Pivot::b) != 0;
    static constexpr std::size_t b = adjacent ? Old::b | Pivot::b : Old::b;
    static constexpr std::size_t w = adjacent ? Old::w | Pivot::w : Old::w;
  };
};

/** @brief Start the component closure at the input pattern. */
template <class Layout> struct Closure<Layout, 0> : Layout {};

/** @brief Form an ordered index pack from the nonzero bits of a row mask. */
template <std::size_t Bits, std::size_t Offset = 0, class Pack = IndexPack<>>
struct Selected;

/** @brief Append the current row if its bit is set and inspect the next bit. */
template <std::size_t Bits, std::size_t Offset, std::size_t... J>
struct Selected<Bits, Offset, IndexPack<J...>>
    : Selected<
          (Bits >> 1), Offset + 1,
          typename std::conditional<(Bits & 1) != 0, IndexPack<J..., Offset>,
                                    IndexPack<J...>>::type> {};

/** @brief Finish the pack as soon as no selected rows remain. */
template <std::size_t Offset, std::size_t... J>
struct Selected<0, Offset, IndexPack<J...>> {
  using type = IndexPack<J...>;
};

#ifdef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
/** @brief Visit a fixed set of row coordinates by conventional recursion. */
template <class Pack> struct Visit;

/** @brief Emit one row and recurse into the remaining coordinates. */
template <std::size_t J, std::size_t... Rest>
struct Visit<IndexPack<J, Rest...>> {
  /** @brief Invoke the row callback in ascending order. */
  template <class F> static void run(const F &f) {
    f(J);
    Visit<IndexPack<Rest...>>::run(f);
  }
};

/** @brief End a recursive row traversal. */
template <> struct Visit<IndexPack<>> {
  /** @brief An empty set has no row operations. */
  template <class F> static void run(const F &) {}
};
#endif

/** @brief Apply a row operation only to coordinates present in Bits. */
template <std::size_t Bits, class F> inline void visit(const F &f) {
  using Pack = typename Selected<Bits>::type;
#ifdef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
  Visit<Pack>::run(f);
#else
  IndexRange::visit(0, f, Pack{});
#endif
}

/**
 * @brief Fixed row sets for a single Jacobi rotation.
 *
 * @tparam X Possible nonzeros in the left working column.
 * @tparam Y Possible nonzeros in the right working column.
 * @tparam W Union of the two right-factor column supports.
 */
template <std::size_t X, std::size_t Y, std::size_t W> struct FixedMask {
  /** @brief Only overlapping rows contribute to the dot product. */
  template <class F> void dot(const F &f) const { visit<X & Y>(f); }
  /** @brief Rotate both values where both may be nonzero. */
  template <class F> void both(const F &f) const { dot(f); }
  /** @brief Rotate with a structural zero on the right. */
  template <class F> void left(const F &f) const { visit<X & ~Y>(f); }
  /** @brief Rotate with a structural zero on the left. */
  template <class F> void right(const F &f) const { visit<Y & ~X>(f); }
  /** @brief Include all possible fill-in when recomputing norms. */
  template <class F> void rows(const F &f) const { visit<X | Y>(f); }
  /** @brief Update only the affected rows of the right factor. */
  template <class F> void vectors(const F &f) const { visit<W>(f); }
};

/** @brief Dispatch a structural pair before instantiating numerical code. */
template <bool Overlap> struct PairStep {
  /** @brief Skip both work and factor updates for disjoint columns. */
  template <class Mask, class F>
  static void run(F &, std::size_t, std::size_t) {}
};

/** @brief Forward only column pairs that can require rotation. */
template <> struct PairStep<true> {
  /** @brief Invoke the shared numerical kernel with the selected row masks. */
  template <class Mask, class F>
  static void run(F &f, std::size_t p, std::size_t q) {
    f.pair(p, q, Mask{});
  }
};

/** @brief Select progressive first-sweep masks or the fixed component closure.
 */
template <class Layout, std::size_t K, bool First> struct SparsePair {
  /** @brief Map a lexicographic column pair to its symbolic state. */
  template <std::size_t P, std::size_t Q, class F> static void run(F &f) {
    using State = typename std::conditional<
        First, Stage<Layout, K, P * (2 * K - P - 1) / 2 + Q - P - 1>,
        Closure<Layout, K>>::type;
    using X = typename State::template Column<P>;
    using Y = typename State::template Column<Q>;
    using Mask = FixedMask<X::b, Y::b, X::w | Y::w>;
    PairStep<(X::b & Y::b) != 0>::template run<Mask>(f, P, Q);
  }
};

/** @brief Use every row of B and W for small dense matrices. */
template <std::size_t D, std::size_t K> struct DensePair {
  /** @brief Construct full masks without shifting by a machine word. */
  template <std::size_t P, std::size_t Q, class F> static void run(F &f) {
    constexpr std::size_t b = ~std::size_t(0) >> (mask_word_bits - D);
    constexpr std::size_t w = ~std::size_t(0) >> (mask_word_bits - K);
    f.pair(P, Q, FixedMask<b, b, w>{});
  }
};

#ifdef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
/** @brief Expand the lexicographic sequence of column pairs recursively. */
template <std::size_t K, std::size_t P = 0, std::size_t Q = 1> struct Sequence {
  /** @brief Visit one pair and advance to its successor. */
  template <class Pair, class F> static void sweep(F &f) {
    Pair::template run<P, Q>(f);
    Sequence<K, Q + 1 == K ? P + 1 : P,
             Q + 1 == K ? P + 2 : Q + 1>::template sweep<Pair>(f);
  }
};

/** @brief End the column traversal, including a one-column matrix. */
template <std::size_t K, std::size_t P> struct Sequence<K, P, K> {
  /** @brief No pair remains after the final column. */
  template <class Pair, class F> static void sweep(F &) {}
};
#else
/** @brief Expand the upper triangle in order using two short index packs. */
template <std::size_t K> struct Sequence {
  /** @brief Visit all right columns paired with column P. */
  template <class Pair, std::size_t P, class F, std::size_t... J>
  static void row(F &f, IndexPack<J...>) {
    const int order[] = {0, (Pair::template run<P, P + 1 + J>(f), 0)...};
    static_cast<void>(order);
  }

  /** @brief Sequence the rows so later pairs observe earlier rotations. */
  template <class Pair, class F, std::size_t... P>
  static void triangle(F &f, IndexPack<P...>) {
    const int order[] = {
        0, (row<Pair, P>(f, typename MakeIndexPack<K - P - 1>::type{}), 0)...};
    static_cast<void>(order);
    static_cast<void>(f);
  }

  /** @brief Expand all pairs once per numerical sweep. */
  template <class Pair, class F> static void sweep(F &f) {
    triangle<Pair>(f, typename MakeIndexPack<K - 1>::type{});
  }
};
#endif

/** @brief Stateless schedule for fixed dense or pruned CSR column pairs. */
template <std::size_t K, class First, class Steady = First> struct Fixed {
  /** @brief All row and column coordinates are available at compile time. */
  void initialize() {}
  /** @brief Perform the first sweep using the original matrix structure. */
  template <class F> void first(F &f) const {
    Sequence<K>::template sweep<First>(f);
  }
  /** @brief Reuse the same schedule for subsequent sweeps and convergence
   * checks. */
  template <class F> void steady(F &f) const {
    Sequence<K>::template sweep<Steady>(f);
  }
};

/** @brief Reuse a bounded row traversal when the column supports coincide. */
template <std::size_t D, std::size_t K, bool Loop> struct FullMask {
  using Range = IndexRange::Traversal<Loop>;
  /** @brief Accumulate every row in order. */
  template <class F> void dot(const F &f) const { Range::template each<D>(f); }
  /** @brief Rotate both values at each row. */
  template <class F> void both(const F &f) const { dot(f); }
  /** @brief No row is known to have a zero right entry. */
  template <class F> void left(const F &) const {}
  /** @brief No row is known to have a zero left entry. */
  template <class F> void right(const F &) const {}
  /** @brief Include the entire column in the norm. */
  template <class F> void rows(const F &f) const { dot(f); }
  /** @brief Visit the complete right factor. */
  template <class F> void vectors(const F &f) const {
    Range::template each<K>(f);
  }
};

/** @brief Shared dense sweep that avoids a separate kernel per column pair. */
template <std::size_t D, std::size_t K, bool Loop> struct Dense {
  /** @brief No shape-dependent tables are required. */
  void initialize() {}
  /** @brief A dense matrix uses the same structure on every sweep. */
  template <class F> void first(F &f) const { steady(f); }
  /** @brief Visit the strict upper triangle in lexicographic order. */
  template <class F> void steady(F &f) const {
    using Range = IndexRange::Traversal<Loop>;
    const FullMask<D, K, Loop> mask{};
    Range::template each<K - 1>([&](std::size_t p) {
      Range::template span<K - 1>(p + 1, K - 1 - p,
                                  [&](std::size_t q) { f.pair(p, q, mask); });
    });
  }
};

/** @brief Shared row and vector index lists for a single connected component.
 */
template <std::size_t D, std::size_t K> struct ComponentMask {
  const std::size_t *row, *column;
  std::size_t height, width;

  /** @brief Visit rows in the component in their original order. */
  template <class F> void rows(const F &f) const {
    IndexRange::apply_span<D>(0, height, [&](std::size_t i) { f(row[i]); });
  }
  /** @brief Restrict inner products to the component's rows. */
  template <class F> void dot(const F &f) const { rows(f); }
  /** @brief Rotate both entries at every candidate row. */
  template <class F> void both(const F &f) const { rows(f); }
  /** @brief Both columns have the same conservative support. */
  template <class F> void left(const F &) const {}
  /** @brief Both columns have the same conservative support. */
  template <class F> void right(const F &) const {}
  /** @brief Limit factor updates to the columns in this component. */
  template <class F> void vectors(const F &f) const {
    IndexRange::apply_span<K>(0, width, [&](std::size_t i) { f(column[i]); });
  }
};

/**
 * @brief Build fixed-capacity lists of component rows and columns.
 *
 * Each working row joins all columns present in it. Union by size bounds
 * the depth of the parent forest by floor(log2(K)). The lists are sorted
 * by original coordinate so every arithmetic reduction retains its order.
 */
template <std::size_t D, std::size_t K> class Components {
  std::size_t parent[K]{}, next[K]{};
  std::size_t rows[D]{}, columns[K]{};
  std::size_t row_start[K + 1]{}, col_start[K + 1]{};

  /** @brief Follow the bounded chain of parent links to the group root. */
  std::size_t root(std::size_t j) const {
    for (std::size_t n = K; n > 1 && parent[j] != j; n /= 2) {
      j = parent[j];
    }
    return j;
  }

  /** @brief Attach the smaller group to the larger, using columns as scratch.
   */
  void join(std::size_t a, std::size_t b) {
    a = root(a);
    b = root(b);
    if (a == b) {
      return;
    }
    if (columns[a] < columns[b]) {
      std::swap(a, b);
    }
    parent[b] = a;
    columns[a] += columns[b];
  }

protected:
  /** @brief Collect the support of B from the stored slots, transposing if
   * wide. */
  template <std::size_t M, class I, class P> void build() {
    std::size_t owner[D];
    IndexRange::apply<D>([&](std::size_t i) { owner[i] = K; });
    IndexRange::apply<K>([&](std::size_t j) {
      parent[j] = j;
      columns[j] = 1;
      row_start[j] = col_start[j] = 0;
    });
    row_start[K] = col_start[K] = 0;
    IndexRange::apply<M>([&](std::size_t i) {
      const std::size_t start = P::list[i];
      IndexRange::apply_span<P::list[M]>(
          start, P::list[i + 1] - start, [&](std::size_t slot) {
            const std::size_t j =
                IndexRange::SparseColumns<I, P>::at(i, slot, start);
            const std::size_t r = M == D ? i : j;
            const std::size_t c = M == D ? j : i;
            if (owner[r] == K) {
              owner[r] = c;
            } else {
              join(owner[r], c);
            }
          });
    });

    // Inclusive counts become start offsets after filling the lists backwards.
    IndexRange::apply<K>([&](std::size_t j) {
      parent[j] = root(j);
      ++col_start[parent[j]];
    });
    IndexRange::apply<D>([&](std::size_t i) {
      if (owner[i] != K) {
        ++row_start[parent[owner[i]]];
      }
    });
    IndexRange::apply<K>([&](std::size_t i) {
      row_start[i + 1] += row_start[i];
      col_start[i + 1] += col_start[i];
    });
    IndexRange::apply<D>([&](std::size_t i) {
      const std::size_t r = D - 1 - i;
      if (owner[r] != K) {
        rows[--row_start[parent[owner[r]]]] = r;
      }
    });
    IndexRange::apply<K>([&](std::size_t i) {
      const std::size_t p = K - 1 - i;
      next[p] = col_start[parent[p]];
      columns[--col_start[parent[p]]] = p;
    });
  }

public:
  /** @brief Component boundaries are valid even before the first rotation. */
  template <class F> void first(F &f) const { steady(f); }

  /** @brief Visit only larger column indices belonging to the same group. */
  template <class F> void steady(F &f) const {
    IndexRange::apply<K - 1>([&](std::size_t p) {
      const std::size_t group = parent[p], end = col_start[group + 1];
      const ComponentMask<D, K> mask{
          rows + row_start[group], columns + col_start[group],
          row_start[group + 1] - row_start[group], end - col_start[group]};
      IndexRange::apply_span<K - 1>(next[p], end - next[p], [&](std::size_t j) {
        f.pair(p, columns[j], mask);
      });
    });
  }
};

/** @brief Detect disjoint input columns without materializing the overlap
 * graph. */
template <class P>
constexpr bool singletons(std::size_t first, std::size_t end) {
  return end - first == 1 ? P::list[end] - P::list[first] <= 1
                          : singletons<P>(first, first + (end - first) / 2) &&
                                singletons<P>(first + (end - first) / 2, end);
}

/** @brief Select the shared sparse traversal without forming any bit masks. */
template <std::size_t M, std::size_t N, class I, class P,
          bool Disjoint = (P::list[M] == 0 || (M >= N && singletons<P>(0, M)))>
struct Shared : Components<Shape<M, N>::D, Shape<M, N>::K> {
  /** @brief Construct the component lists for this CSR descriptor. */
  void initialize() { this->template build<M, I, P>(); }
};

/** @brief Omit all pair kernels and storage for provably disjoint columns. */
template <std::size_t M, std::size_t N, class I, class P>
struct Shared<M, N, I, P, true> {
  /** @brief There are no component tables to initialize. */
  void initialize() {}
  /** @brief Every column pair already has a zero dot product. */
  template <class F> void first(F &) const {}
  /** @brief The disjoint supports cannot change in later sweeps. */
  template <class F> void steady(F &) const {}
};

/** @brief Visit all pairs using the selected dense sweep implementation. */
template <std::size_t D, std::size_t K, SVDMode Mode>
struct DenseSweep
    : std::conditional<Mode == SVDMode::Fixed, Fixed<K, DensePair<D, K>>,
                       Dense<D, K, Mode == SVDMode::Loop>>::type {
  static_assert(Mode == SVDMode::Fixed || Mode == SVDMode::Shared ||
                    Mode == SVDMode::Loop,
                "SVD supports Pruned only for fixed CSR matrices and "
                "Diagonal only for diagonal matrices.");
  static_assert(Mode != SVDMode::Fixed || D <= mask_word_bits,
                "Fixed SVD requires one bit per working row. Use Shared mode.");
  static constexpr SVDMode mode = Mode;
};

/** @brief Fixed and Loop visit every pair after loading the CSR entries. */
template <std::size_t M, std::size_t N, class I, class P, SVDMode Mode>
struct SparseSweep : DenseSweep<Shape<M, N>::D, Shape<M, N>::K, Mode> {};

/** @brief Share a pair kernel within each connected CSR component. */
template <std::size_t M, std::size_t N, class I, class P>
struct SparseSweep<M, N, I, P, SVDMode::Shared> : Shared<M, N, I, P> {
  static constexpr SVDMode mode = SVDMode::Shared;
};

/** @brief Expand CSR sweeps using distinct initial and steady masks. */
template <std::size_t M, std::size_t N, class I, class P>
struct SparseSweep<M, N, I, P, SVDMode::Pruned>
    : Fixed<Shape<M, N>::K,
            SparsePair<Pattern<M, N, I, P>, Shape<M, N>::K, true>,
            SparsePair<Pattern<M, N, I, P>, Shape<M, N>::K, false>> {
  static_assert(
      Shape<M, N>::D <= mask_word_bits,
      "Pruned SVD requires one bit per working row. Use Shared mode.");
  static constexpr SVDMode mode = SVDMode::Pruned;
};

} // namespace Traversal

/** @brief Resolve the dense sweep before instantiating the Jacobi kernel. */
template <std::size_t M, std::size_t N, SVDMode Mode = SVDMode::Automatic>
using DensePlan =
    Traversal::DenseSweep<Traversal::Shape<M, N>::D, Traversal::Shape<M, N>::K,
                          Traversal::Shape<M, N>::select(Mode, false)>;

/** @brief Resolve the CSR sweep while retaining the original descriptor. */
template <std::size_t M, std::size_t N, class I, class P,
          SVDMode Mode = SVDMode::Automatic>
using SparsePlan =
    Traversal::SparseSweep<M, N, I, P,
                           Traversal::Shape<M, N>::select(Mode, true)>;

/**
 * @brief Traverses the initial or final column supports outside the sweeps.
 * Dense and shared plans reuse the same operation for every column.
 */
template <class Plan, std::size_t D, std::size_t K> struct Columns {
  /** @brief Pass a full row mask to the norm or normalization operation. */
  template <bool Initial, class F> static void apply(F &f) {
    using Mask = Traversal::FullMask<D, K, Plan::mode == SVDMode::Loop>;
    IndexRange::apply<K>([&](std::size_t j) { f.column(j, Mask{}); });
  }
};

/** @brief Prunes fixed CSR norms before rotation and normalization after
 * fill-in. */
template <std::size_t M, std::size_t N, class I, class P, std::size_t D,
          std::size_t K>
struct Columns<Traversal::SparseSweep<M, N, I, P, SVDMode::Pruned>, D, K> {
  using Input = Traversal::Pattern<M, N, I, P>;

  /** @brief Expand the column masks in original index order. */
  template <class Layout, class F, std::size_t... J>
  static void visit(F &f, Traversal::IndexPack<J...>) {
    const int order[] = {
        0, (f.column(
                J, Traversal::FixedMask<Layout::template Column<J>::b, 0, 0>{}),
            0)...};
    static_cast<void>(order);
  }

  /** @brief Use the original supports initially and component bounds at the
   * end. */
  template <bool Initial, class F> static void apply(F &f) {
    using Layout =
        typename std::conditional<Initial, Input,
                                  Traversal::Closure<Input, K>>::type;
    visit<Layout>(f, typename Traversal::MakeIndexPack<K>::type{});
  }
};

} // namespace SVDDetail
} // namespace Matrix
} // namespace Base

#endif // BASE_MATRIX_SVD_TRAVERSAL_HPP_
