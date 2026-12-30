/**
 * @file base_matrix_singular_value_decomposition.hpp
 * @brief Reduced real SVD for fixed-size dense, diagonal and CSR matrices.
 *
 * One-sided Jacobi rotations operate on the taller orientation of the input.
 * The solver owns all work arrays. A diagonal input only needs a permutation
 * and signs. No normal equations or dynamically sized workspaces are formed.
 */
#ifndef BASE_MATRIX_SINGULAR_VALUE_DECOMPOSITION_HPP_
#define BASE_MATRIX_SINGULAR_VALUE_DECOMPOSITION_HPP_

#include "base_math.hpp"
#include "base_matrix_compiled_sparse.hpp"
#include "base_matrix_diagonal.hpp"
#include "base_matrix_index_range.hpp"
#include "base_matrix_matrix.hpp"
#include "base_matrix_svd_traversal.hpp"

#include <array>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace Base {
namespace Matrix {

/** @brief Outcome of the most recent factorization, including the initial
 * state. */
enum class SVDStatus {
  NotComputed,
  Success,
  NonFiniteInput,
  RangeLoss,
  NoConvergence,
  BasisFailure
};

namespace SVDDetail {

/** @brief Default extraction count before correcting the low bits. */
template <typename W>
struct DefaultBits
    : std::integral_constant<int, std::is_same<W, double>::value ? 7 : 4> {};

/**
 * @brief Computes a positive, normalized square root at working precision.
 *
 * Extraction rounds the leading bits. Each correction approximately doubles
 * their number. Full extraction bypasses correction. All callers first scale
 * their arguments into [1, max(2, D)].
 *
 * @tparam W Working precision, float or double.
 * @tparam Bits Repeat count passed directly to sqrt_extraction.
 * @param x Positive squared length or rotation denominator.
 */
template <typename W, int Bits> inline W root(W x) {
  constexpr bool wide = std::is_same<W, double>::value;
  constexpr int corrections = Bits == (wide ? 52 : 24)   ? 0
                              : Bits >= (wide ? 27 : 13) ? 1
                              : Bits >= (wide ? 14 : 7)  ? 2
                                                         : 3;
  if (x == W(1)) {
    return W(1);
  }
  W y = Base::Math::sqrt_extraction<W, Bits>(x);
  IndexRange::apply<corrections>(
      [&](std::size_t) { y = (y + x / y) * W(0.5); });
  return y;
}

/** @brief Tests the binary32 exponent before converting or using the value. */
inline bool finite(float x) {
  return (Base::Math::bitcast_u32(x) & 0x7f800000U) != 0x7f800000U;
}

/** @brief Tests the binary64 exponent without floating-point arithmetic. */
inline bool finite(double x) {
  return (Base::Math::bitcast_u64(x) & 0x7ff0000000000000ULL) !=
         0x7ff0000000000000ULL;
}

/** @brief Returns the absolute value of a finite number, including positive
 * zero. */
template <typename W> inline W magnitude(W x) {
  return x == W(0) ? W(0) : (x < W(0) ? -x : x);
}

/** @brief Accumulates products in row order with Kahan compensation. */
template <typename W> struct Sum {
  W value = W(0);
  W correction = W(0);

  /** @brief Skips exact zero terms in both dense and structurally pruned sums.
   */
  inline void add(W term) {
    if (term != W(0)) {
      const W adjusted = term - correction;
      const W next = value + adjusted;
      correction = (next - value) - adjusted;
      value = next;
    }
  }
};

/**
 * @brief Common status, singular values and reduced factor access.
 *
 * Derived provides left(i,j) and right(i,j) for the original column j.
 * Sorting only the indices keeps the working columns in place. Output
 * references allow the caller to reuse preallocated matrix storage.
 *
 * @tparam T Input and output element type.
 * @tparam M Number of rows.
 * @tparam N Number of columns.
 * @tparam Vectors Enable both singular vector matrices.
 * @tparam MaxSweeps Positive upper bound on the number of Jacobi sweeps.
 * @tparam W Working precision, at least as wide as T.
 * @tparam Bits Number of square root extraction steps.
 */
template <class Derived, typename T, std::size_t M, std::size_t N, bool Vectors,
          std::size_t MaxSweeps, typename W, int Bits>
class Results {
  static_assert(M && N && MaxSweeps,
                "SVD requires positive dimensions and sweep budget");
  static_assert(
      (std::is_same<T, float>::value || std::is_same<T, double>::value) &&
          (std::is_same<W, float>::value || std::is_same<W, double>::value) &&
          sizeof(W) >= sizeof(T),
      "SVD requires float or double without narrowing the workspace");
  static_assert(std::is_same<W, double>::value ? (7 <= Bits && Bits <= 52)
                                               : (4 <= Bits && Bits <= 24),
                "SVD extraction count out of range");

protected:
  static constexpr std::size_t K = M < N ? M : N;
  static constexpr std::size_t D = M < N ? N : M;
  std::array<W, K> length_{};
  std::array<std::size_t, K> order_{};
  SVDStatus status_ = SVDStatus::NotComputed;
  std::size_t sweeps_ = 0;

  /** @brief Starts a fresh solve and invalidates all previously exposed
   * factors. */
  void reset() {
    status_ = SVDStatus::NotComputed;
    sweeps_ = 0;
  }

  /** @brief Sorts a permutation by decreasing length, breaking ties by column.
   */
  void sort_columns() {
    IndexRange::apply<K>([&](std::size_t j) { order_[j] = j; });
    IndexRange::apply<K - 1>([&](std::size_t i) {
      std::size_t best = i;
      IndexRange::apply_span<K - 1>(i + 1, K - 1 - i, [&](std::size_t j) {
        const std::size_t a = order_[j], b = order_[best];
        if (length_[a] > length_[b] || (length_[a] == length_[b] && a < b)) {
          best = j;
        }
      });
      const std::size_t tmp = order_[i];
      order_[i] = order_[best];
      order_[best] = tmp;
    });
  }

  /** @brief Returns one sorted value, or zero for an incomplete factorization.
   */
  T singular_value(std::size_t j) const {
    return is_valid() ? static_cast<T>(length_[order_[j]]) : T(0);
  }

public:
  /** @brief True only after a successful solve, including rank-deficient input.
   */
  bool is_valid() const { return status_ == SVDStatus::Success; }

  /** @brief Reports the termination reason without throwing an exception. */
  SVDStatus status() const { return status_; }

  /** @brief Returns completed sweeps, excluding the read-only convergence
   * check. */
  std::size_t sweeps() const { return sweeps_; }

  /** @brief Counts values above D * epsilon(T) * sigma_max without truncating
   * S. */
  std::size_t numerical_rank() const {
    if (!is_valid() || length_[order_[0]] == W(0)) {
      return 0;
    }
    const W threshold = W(D) * std::numeric_limits<T>::epsilon();
    std::size_t count = 0;
    IndexRange::apply<K>([&](std::size_t j) {
      count += length_[j] / length_[order_[0]] > threshold;
    });
    return count;
  }

  /** @brief Writes the M by K left factor, or all zeros on failure. */
  template <bool Enabled = Vectors>
  typename std::enable_if<Enabled && Vectors>::type
  get_U(Matrix<T, M, K> &out) const {
    const Derived &source = static_cast<const Derived &>(*this);
    IndexRange::apply<K>([&](std::size_t j) {
      IndexRange::apply<M>([&](std::size_t i) {
        out.data[j][i] =
            is_valid() ? static_cast<T>(source.left(i, order_[j])) : T(0);
      });
    });
  }

  /** @brief Returns the reduced left singular vectors as columns. */
  template <bool Enabled = Vectors>
  typename std::enable_if<Enabled && Vectors, Matrix<T, M, K>>::type
  get_U() const {
    Matrix<T, M, K> out;
    get_U(out);
    return out;
  }

  /** @brief Writes the K by N transposed right factor, or all zeros on failure.
   */
  template <bool Enabled = Vectors>
  typename std::enable_if<Enabled && Vectors>::type
  get_Vt(Matrix<T, K, N> &out) const {
    const Derived &source = static_cast<const Derived &>(*this);
    IndexRange::apply<N>([&](std::size_t i) {
      IndexRange::apply<K>([&](std::size_t j) {
        out.data[i][j] =
            is_valid() ? static_cast<T>(source.right(i, order_[j])) : T(0);
      });
    });
  }

  /** @brief Returns the right singular vectors as rows. */
  template <bool Enabled = Vectors>
  typename std::enable_if<Enabled && Vectors, Matrix<T, K, N>>::type
  get_Vt() const {
    Matrix<T, K, N> out;
    get_Vt(out);
    return out;
  }

  /** @brief Writes the sorted values to a compact diagonal matrix. */
  void get_S(DiagMatrix<T, K> &out) const {
    IndexRange::apply<K>(
        [&](std::size_t j) { out.data[j] = singular_value(j); });
  }

  /** @brief Returns the diagonal factor for U * S * Vt. */
  DiagMatrix<T, K> get_S() const {
    DiagMatrix<T, K> out;
    get_S(out);
    return out;
  }

  /** @brief Writes the singular values in descending order into a caller-owned
   * column. */
  void get_singular_values(Matrix<T, K, 1> &out) const {
    IndexRange::apply<K>(
        [&](std::size_t j) { out.data[0][j] = singular_value(j); });
  }

  /** @brief Writes the sorted spectrum without constructing a matrix. */
  void get_singular_values(std::array<T, K> &out) const {
    IndexRange::apply<K>([&](std::size_t j) { out[j] = singular_value(j); });
  }

  /** @brief Returns all K singular values, including zeros. */
  Matrix<T, K, 1> get_singular_values() const {
    Matrix<T, K, 1> out;
    get_singular_values(out);
    return out;
  }
};

/** @brief Smallest power of two at least as large as the supplied extent. */
constexpr std::size_t power_of_two(std::size_t extent) {
  return extent <= 1 ? 1 : 2 * power_of_two((extent + 1) / 2);
}

/**
 * @brief One-sided cyclic Jacobi iteration on B = X W, X = A or transpose(A).
 *
 * B is overwritten with the normalized columns Q. W accumulates the same
 * rotations only when vectors are requested. For a wide matrix the roles
 * of Q and W are exchanged on output. Plan supplies the eligible column
 * pairs and row sets, independently of the numerical convergence test.
 *
 * @tparam Plan Dense or CSR traversal in the taller orientation.
 */
template <typename T, std::size_t M, std::size_t N, bool Vectors,
          std::size_t MaxSweeps, typename W, int Bits, class Plan>
class Jacobi
    : public Results<Jacobi<T, M, N, Vectors, MaxSweeps, W, Bits, Plan>, T, M,
                     N, Vectors, MaxSweeps, W, Bits> {
  using BaseType = Results<Jacobi, T, M, N, Vectors, MaxSweeps, W, Bits>;
  friend BaseType;
  using BaseType::D;
  using BaseType::K;
  using BaseType::length_;
  using BaseType::order_;
  using BaseType::status_;
  using BaseType::sweeps_;

  using Column = std::array<W, D>;
  using ColumnTraversal = Columns<Plan, D, K>;
  std::array<Column, K> b_{};
  std::array<std::array<W, K>, Vectors ? K : 0> w_{};
  std::array<W, K> scale_{}, norm_{};
  Plan plan_{};
  W largest_ = W(0);
  W null_limit_ = W(0);
  W support_limit_ = W(0);
  W tolerance_ = W(0);

  /** @brief Reads column j of Q for tall inputs and of W for wide inputs. */
  W left(std::size_t i, std::size_t j) const {
    return M >= N ? b_[j][i] : w_[j][i];
  }

  /** @brief Reads column j of W for tall inputs and of Q for wide inputs. */
  W right(std::size_t i, std::size_t j) const {
    return M >= N ? w_[j][i] : b_[j][i];
  }

  /**
   * @brief Moves extreme inputs by a common power of two, preserving ratios.
   *
   * The Frobenius norm is at most D times the largest absolute entry.
   * Small subnormal matrices are scaled up before forming any rotations.
   * @return Factor by which computed lengths must be multiplied.
   */
  W rescale() {
    constexpr W headroom = W(4) * W(power_of_two(D));
    const W minimum = (std::numeric_limits<W>::min)();
    W restore = W(1);
    if (largest_ > (std::numeric_limits<W>::max)() / headroom) {
      restore = headroom;
    } else if (largest_ < minimum / std::numeric_limits<W>::epsilon()) {
      restore = minimum;
    } else {
      return restore;
    }
    IndexRange::apply<K>([&](std::size_t j) {
      IndexRange::apply<D>([&](std::size_t i) {
        const W x = b_[j][i];
        b_[j][i] = x / restore;
        if (x != W(0) && b_[j][i] == W(0)) {
          status_ = SVDStatus::RangeLoss;
        }
      });
    });
    return restore;
  }

  /** @brief Collects column norms and input grid spacings in one traversal. */
  struct InitialNorms {
    Jacobi &solver;
    W smallest_scale, smallest, bound;

    /** @brief Ignore empty columns when bounding nonzero minors. */
    template <class Mask> void column(std::size_t j, const Mask &mask) {
      const W minimum = solver.template measure<true>(j, mask);
      const W f = solver.scale_[j];
      if (f > W(0)) {
        if (minimum < smallest) {
          smallest = minimum;
        }
        if (f < smallest_scale) {
          smallest_scale = f;
        }
        const W step = W(std::numeric_limits<T>::epsilon()) / (W(2) * W(D));
        bound *= (minimum / f) * step;
      }
    }
  };

  /**
   * @brief Bounds residuals from repeated cancellation in dependent columns.
   *
   * Divide column j by its maximum c_j for the bound only. Its binary
   * grid spacing is at least min_nonzero_j * epsilon(T) / (2 c_j).
   * A nonzero minor of order r is bounded below by a product of r
   * such spacings. The other r-1 singular values are bounded by D.
   * Including all nonzero columns and a safety factor weakens this
   * lower bound. If it underflows, a separate support test is still possible.
   *
   * @param restore Factor converting workspace lengths back to input units.
   */
  void initial_norms(W restore) {
    const W largest = largest_ / restore;
    InitialNorms input{*this, largest, largest, largest / W(8)};
    ColumnTraversal::template apply<true>(input);
    null_limit_ = input.bound * (input.smallest_scale / largest);
    const W eps = std::numeric_limits<W>::epsilon();
    support_limit_ = input.smallest * (eps * eps);
  }

  /**
   * @brief Recomputes a column norm from the actual rotated values.
   *
   * @param j Column index in B.
   * @param mask Rows possibly nonzero after the rotation.
   * @return Smallest nonzero input magnitude for the initial bound only.
   */
  template <bool Initial = false, class Mask>
  W measure(std::size_t j, const Mask &mask) {
    const Column &x = b_[j];
    W f = W(0);
    W minimum = (std::numeric_limits<W>::max)();
    mask.rows([&](std::size_t i) {
      const W a = magnitude(x[i]);
      if (a > f) {
        f = a;
      }
      if (Initial && a > W(0) && a < minimum) {
        minimum = a;
      }
    });
    scale_[j] = f;
    if (f == W(0)) {
      norm_[j] = length_[j] = W(0);
      return W(0);
    }
    Sum<W> sum;
    mask.rows([&](std::size_t i) {
      const W a = x[i] / f;
      sum.add(a * a);
    });
    norm_[j] = root<W, Bits>(sum.value);
    length_[j] = f * norm_[j];
    return minimum;
  }

  /**
   * @brief Forms a bounded Jacobi tangent without squaring the column lengths.
   *
   * @param a Length of the first column.
   * @param b Length of the second column.
   * @param rho Normalized dot product of the two columns.
   * @return Tangent in [-1,1], or zero on loss of the rotation.
   */
  static W tangent(W a, W b, W rho) {
    if (a == b) {
      return rho < W(0) ? W(-1) : W(1);
    }
    const W largest = a > b ? a : b;
    const W r = (a > b ? b : a) / largest;
    const W d = ((b - a) / largest) * (W(1) + r);
    const W g = W(2) * rho * r;
    const W ad = magnitude(d), ag = magnitude(g);
    const W u = ad > ag ? ad : ag;
    if (g == W(0)) {
      return W(0);
    }
    const W z = (ad > ag ? ag : ad) / u;
    return (d < W(0) ? -g : g) / (ad + u * root<W, Bits>(W(1) + z * z));
  }

  /** @brief Applies a rotation to a pair using both original components. */
  static void rotate(W &x, W &y, W c, W s) {
    const W old = x;
    x = c * old - s * y;
    y = s * old + c * y;
  }

  /**
   * @brief Tests whether larger independent columns fill a residual's row
   * space.
   *
   * For wide blocks the grid bound may underflow. Collect columns touching
   * the residual, using the permutation array as scratch before sorting.
   * A normalized Gram matrix with off-diagonals below 1/K is strictly
   * diagonally dominant. If these columns occupy exactly as many rows as
   * there are columns, they span every vector supported on those rows.
   * No Gram matrix is stored. This test only runs for unresolved residues.
   *
   * @param j Index of a still-correlated, severely diminished column.
   */
  bool covered(std::size_t j) {
    std::size_t count = 0;
    const W eps = std::numeric_limits<W>::epsilon();
    IndexRange::apply<K>([&](std::size_t k) {
      if (length_[j] >= length_[k] * (eps * eps)) {
        return;
      }
      bool touches = false;
      IndexRange::apply<D>([&](std::size_t i) {
        touches = touches || (b_[j][i] != W(0) && b_[k][i] != W(0));
      });
      if (touches) {
        order_[count++] = k;
      }
    });
    std::size_t rows = 0;
    IndexRange::apply<D>([&](std::size_t i) {
      bool used = b_[j][i] != W(0);
      IndexRange::apply<K>([&](std::size_t k) {
        used = used || (k < count && b_[order_[k]][i] != W(0));
      });
      rows += used;
    });
    if (rows != count || !count) {
      return false;
    }
    bool independent = true;
    IndexRange::apply<K>([&](std::size_t k) {
      if (k >= count || !independent) {
        return;
      }
      const std::size_t p = order_[k];
      IndexRange::apply<K>([&](std::size_t l) {
        if (l >= k) {
          return;
        }
        const std::size_t q = order_[l];
        Sum<W> sum;
        IndexRange::apply<D>([&](std::size_t i) {
          sum.add((b_[p][i] / scale_[p]) * (b_[q][i] / scale_[q]));
        });
        if (magnitude(sum.value) * W(K) >= norm_[p] * norm_[q]) {
          independent = false;
        }
      });
    });
    return independent;
  }

  /** @brief Accumulates the rotation in W for the vector-producing solver. */
  template <class Mask>
  void accumulate(std::size_t p, std::size_t q, const Mask &mask, W c, W s,
                  std::true_type) {
    mask.vectors([&](std::size_t i) { rotate(w_[p][i], w_[q][i], c, s); });
  }

  /** @brief Eliminates W and all of its updates for a values-only solve. */
  template <class Mask>
  void accumulate(std::size_t, std::size_t, const Mask &, W, W,
                  std::false_type) {}

  /**
   * @brief Performs one sweep or the final read-only correlation check.
   * A skipped rotation leaves the conservative structural masks valid.
   */
  struct Sweep {
    Jacobi &solver;
    bool check_only;
    bool changed;

    /** @brief Evaluates one eligible pair of nonzero columns in traversal
     * order. */
    template <class Mask>
    void pair(std::size_t p, std::size_t q, const Mask &mask) {
      if (solver.status_ != SVDStatus::NotComputed || (check_only && changed)) {
        return;
      }
      const W a = solver.length_[p], b = solver.length_[q];
      if (a == W(0) || b == W(0)) {
        return;
      }
      Column &x = solver.b_[p], &y = solver.b_[q];
      const W fx = solver.scale_[p], fy = solver.scale_[q];
      Sum<W> sum;
      mask.dot([&](std::size_t i) { sum.add((x[i] / fx) * (y[i] / fy)); });
      const W rho = sum.value / (solver.norm_[p] * solver.norm_[q]);
      if (magnitude(rho) <= solver.tolerance_) {
        return;
      }
      changed = true;
      if (check_only) {
        return;
      }
      // A still-correlated residue below the input grid bound cannot
      // represent a resolved singular direction. Keep W for that column.
      const W smaller = a < b ? a : b;
      if (smaller < solver.null_limit_ ||
          (smaller < solver.support_limit_ && solver.covered(a < b ? p : q))) {
        solver.length_[a < b ? p : q] = W(0);
        return;
      }
      const W t = tangent(a, b, rho);
      const W c = W(1) / root<W, Bits>(W(1) + t * t);
      const W s = t * c;
      if (s == W(0)) {
        solver.status_ = SVDStatus::RangeLoss;
        return;
      }
      mask.both([&](std::size_t i) { rotate(x[i], y[i], c, s); });
      mask.left([&](std::size_t i) {
        y[i] = s * x[i];
        x[i] *= c;
      });
      mask.right([&](std::size_t i) {
        x[i] = -s * y[i];
        y[i] *= c;
      });
      solver.accumulate(p, q, mask, c, s,
                        std::integral_constant<bool, Vectors>{});
      solver.measure(p, mask);
      solver.measure(q, mask);
    }
  };

  /** @brief Stops after a quiet sweep or verifies the last allowed update. */
  void iterate() {
    tolerance_ = W(8) * std::numeric_limits<W>::epsilon() * root<W, Bits>(W(D));
    plan_.initialize();
    Sweep pass{*this, false, false};
    plan_.first(pass);
    ++sweeps_;
    IndexRange::apply<MaxSweeps - 1>([&](std::size_t) {
      if (pass.changed && status_ == SVDStatus::NotComputed) {
        pass.changed = false;
        plan_.steady(pass);
        ++sweeps_;
      }
    });
    if (pass.changed && status_ == SVDStatus::NotComputed) {
      Sweep check{*this, true, false};
      plan_.steady(check);
      if (check.changed) {
        status_ = SVDStatus::NoConvergence;
      }
    }
  }

  /** @brief Normalizes a nonzero column without forming its reciprocal norm. */
  template <class Mask> void normalize(std::size_t j, const Mask &mask) {
    mask.rows(
        [&](std::size_t i) { b_[j][i] = (b_[j][i] / scale_[j]) / norm_[j]; });
  }

  /**
   * @brief Tries a coordinate vector in the orthogonal complement of Q.
   *
   * @param count Number of previously accepted columns in sorted order.
   * @param row Coordinate of the candidate vector.
   * @return True if two modified Gram-Schmidt passes leave a usable direction.
   */
  bool try_basis(std::size_t count, std::size_t row) {
    const std::size_t j = order_[count];
    Column &x = b_[j];
    IndexRange::apply<D>([&](std::size_t i) { x[i] = W(i == row); });
    IndexRange::apply<2>([&](std::size_t) {
      IndexRange::apply_span<K>(0, count, [&](std::size_t k) {
        const Column &q = b_[order_[k]];
        Sum<W> dot;
        IndexRange::apply<D>([&](std::size_t i) { dot.add(x[i] * q[i]); });
        IndexRange::apply<D>([&](std::size_t i) { x[i] -= dot.value * q[i]; });
      });
    });
    const Traversal::FullMask<D, K> full{};
    measure(j, full);
    const bool enough = length_[j] > W(8) * std::numeric_limits<W>::epsilon();
    length_[j] = W(0);
    if (enough) {
      normalize(j, full);
    }
    return enough;
  }

  /** @brief Selects the coordinate with largest projected length, then tries
   * alternatives. */
  void complete(std::size_t count) {
    W best = W(-1);
    std::size_t row = 0;
    IndexRange::apply<D>([&](std::size_t i) {
      Sum<W> sum;
      IndexRange::apply_span<K>(0, count, [&](std::size_t k) {
        const W q = b_[order_[k]][i];
        sum.add(q * q);
      });
      const W score = W(1) - sum.value;
      if (score > best) {
        best = score;
        row = i;
      }
    });
    if (try_basis(count, row)) {
      return;
    }
    bool found = false;
    IndexRange::apply<D>([&](std::size_t i) {
      if (!found && i != row) {
        found = try_basis(count, i);
      }
    });
    if (!found) {
      status_ = SVDStatus::BasisFailure;
    }
  }

  /** @brief Converts the nonzero columns of B to the corresponding columns of
   * Q. */
  struct Normalize {
    Jacobi &solver;
    /** @brief Normalizes only rows that can be nonzero after the last sweep. */
    template <class Mask> void column(std::size_t j, const Mask &mask) {
      if (solver.length_[j] != W(0)) {
        solver.normalize(j, mask);
      }
    }
  };

  /** @brief Completes zero singular columns in the full ambient space.
   */
  void finish_vectors(std::true_type) {
    Normalize op{*this};
    ColumnTraversal::template apply<false>(op);
    IndexRange::apply<K>([&](std::size_t k) {
      const std::size_t j = order_[k];
      if (length_[j] == W(0) && status_ == SVDStatus::NotComputed) {
        complete(k);
      }
    });
  }

  /** @brief Avoids normalization and basis completion for singular values
   * alone. */
  void finish_vectors(std::false_type) {}

  /** @brief Initializes the rotation matrix and the thin identity of a zero
   * input. */
  void start_vectors(std::true_type) {
    IndexRange::apply<K>([&](std::size_t j) {
      IndexRange::apply<K>([&](std::size_t i) { w_[j][i] = W(i == j); });
      if (largest_ == W(0)) {
        b_[j][j] = W(1);
      }
    });
  }

  /** @brief No identity storage is needed in values-only mode. */
  void start_vectors(std::false_type) {}

  /** @brief Restores input units and checks the range before conversion to T.
   */
  void restore_lengths(W restore) {
    const W limit = W((std::numeric_limits<T>::max)());
    IndexRange::apply<K>([&](std::size_t j) {
      const W scaled = length_[j];
      if (restore > W(1) && scaled > limit / restore) {
        status_ = SVDStatus::RangeLoss;
        return;
      }
      const W value = scaled * restore;
      if (value > limit || (scaled != W(0) && static_cast<T>(value) == T(0))) {
        status_ = SVDStatus::RangeLoss;
        return;
      }
      length_[j] = value;
    });
  }

protected:
  /** @brief Resets status and input scale before loading a new matrix. */
  void begin() {
    this->reset();
    largest_ = W(0);
  }

  /** @brief Clears unstored positions before scattering a new CSR input. */
  void clear_columns() {
    IndexRange::apply<K>([&](std::size_t j) {
      IndexRange::apply<D>([&](std::size_t i) { b_[j][i] = W(0); });
    });
  }

  /** @brief Checks a stored input and copies it directly to the taller
   * orientation. */
  void load(std::size_t i, std::size_t j, T value) {
    if (!finite(value)) {
      status_ = SVDStatus::NonFiniteInput;
      return;
    }
    b_[M >= N ? j : i][M >= N ? i : j] = W(value);
    const W a = magnitude(W(value));
    if (a > largest_) {
      largest_ = a;
    }
  }

  /** @brief Factors the loaded columns and exposes results only after all
   * checks. */
  void factor() {
    if (status_ != SVDStatus::NotComputed) {
      return;
    }
    using WantVectors = std::integral_constant<bool, Vectors>;
    start_vectors(WantVectors{});
    if (largest_ == W(0)) {
      IndexRange::apply<K>([&](std::size_t j) {
        length_[j] = W(0);
        order_[j] = j;
      });
      status_ = SVDStatus::Success;
      return;
    }
    const W restore = rescale();
    if (status_ != SVDStatus::NotComputed) {
      return;
    }
    initial_norms(restore);
    if (K > 1) {
      iterate();
    }
    if (status_ != SVDStatus::NotComputed) {
      return;
    }
    restore_lengths(restore);
    if (status_ != SVDStatus::NotComputed) {
      return;
    }
    this->sort_columns();
    finish_vectors(WantVectors{});
    if (status_ == SVDStatus::NotComputed) {
      status_ = SVDStatus::Success;
    }
  }
};

} // namespace SVDDetail

/**
 * @brief Reduced SVD of a fixed M by N dense matrix.
 *
 * @tparam T Input and result type, float or double.
 * @tparam M Number of rows.
 * @tparam N Number of columns.
 * @tparam ComputeVectors Store U and Vt in addition to the singular values.
 * @tparam MaxSweeps Positive upper bound on Jacobi sweeps.
 * @tparam WorkT Precision used for all rotations and reductions.
 * @tparam Bits Extraction repeat count used for normalized square roots.
 */
template <typename T, std::size_t M, std::size_t N, bool ComputeVectors = true,
          std::size_t MaxSweeps = 32, typename WorkT = double,
          int Bits = SVDDetail::DefaultBits<WorkT>::value>
class SingularValueDecomposition
    : public SVDDetail::Jacobi<T, M, N, ComputeVectors, MaxSweeps, WorkT, Bits,
                               SVDDetail::DensePlan<M, N>> {
public:
  /** @brief Copies the input into the workspace and factors it without
   * modifying A. */
  void solve(const Matrix<T, M, N> &a) {
    this->begin();
    IndexRange::apply<N>([&](std::size_t j) {
      IndexRange::apply<M>(
          [&](std::size_t i) { this->load(i, j, a.data[j][i]); });
    });
    this->factor();
  }
};

/**
 * @brief Reduced SVD with a traversal specialized on the fixed CSR descriptor.
 *
 * @tparam Input CompiledSparseMatrix including its column and row tables.
 * @tparam ComputeVectors Enable the two reduced singular vector factors.
 * @tparam MaxSweeps Maximum number of cyclic sweeps.
 * @tparam WorkT Rotation and accumulation precision.
 * @tparam Bits Extraction repeat count.
 */
template <class Input, bool ComputeVectors = true, std::size_t MaxSweeps = 32,
          typename WorkT = double,
          int Bits = SVDDetail::DefaultBits<WorkT>::value>
class CompiledSparseSVD;

/** @brief Loads only stored entries and selects the matching sparse plan. */
template <typename T, std::size_t M, std::size_t N, class I, class P,
          bool ComputeVectors, std::size_t MaxSweeps, typename WorkT, int Bits>
class CompiledSparseSVD<CompiledSparseMatrix<T, M, N, I, P>, ComputeVectors,
                        MaxSweeps, WorkT, Bits>
    : public SVDDetail::Jacobi<T, M, N, ComputeVectors, MaxSweeps, WorkT, Bits,
                               SVDDetail::SparsePlan<M, N, I, P>> {
public:
  /** @brief Clears old fill-in and scatters the new CSR values in row order. */
  void solve(const CompiledSparseMatrix<T, M, N, I, P> &a) {
    this->begin();
    this->clear_columns();
    IndexRange::apply<M>([&](std::size_t i) {
      const std::size_t first = P::list[i];
      IndexRange::apply_span<P::list[M]>(
          first, P::list[i + 1] - first, [&](std::size_t slot) {
            const std::size_t j =
                IndexRange::SparseColumns<I, P>::at(i, slot, first);
            this->load(i, j, a.values[slot]);
          });
    });
    this->factor();
  }
};

/**
 * @brief Direct diagonal SVD using absolute values and signed permutations.
 *
 * @tparam T Input and output type.
 * @tparam M Order of the diagonal matrix.
 * @tparam ComputeVectors Retain the diagonal signs for U.
 * @tparam MaxSweeps Common solver setting. This path needs no sweeps.
 * @tparam WorkT Precision of the stored lengths.
 * @tparam Bits Common solver setting. This path needs no square roots.
 */
template <typename T, std::size_t M, bool ComputeVectors = true,
          std::size_t MaxSweeps = 32, typename WorkT = double,
          int Bits = SVDDetail::DefaultBits<WorkT>::value>
class DiagonalSVD
    : public SVDDetail::Results<
          DiagonalSVD<T, M, ComputeVectors, MaxSweeps, WorkT, Bits>, T, M, M,
          ComputeVectors, MaxSweeps, WorkT, Bits> {
  friend class SVDDetail::Results<DiagonalSVD, T, M, M, ComputeVectors,
                                  MaxSweeps, WorkT, Bits>;
  std::array<bool, ComputeVectors ? M : 0> negative_{};

  /** @brief Reads a signed coordinate vector, choosing positive sign for zero.
   */
  T left(std::size_t i, std::size_t j) const {
    return i == j ? (negative_[j] ? T(-1) : T(1)) : T(0);
  }

  /** @brief Reads the corresponding unsigned coordinate vector. */
  T right(std::size_t i, std::size_t j) const { return T(i == j); }

public:
  /** @brief Sorts magnitudes without constructing a dense matrix or rotating
   * columns. */
  void solve(const DiagMatrix<T, M> &a) {
    this->reset();
    IndexRange::apply<M>([&](std::size_t j) {
      const T x = a.data[j];
      if (!SVDDetail::finite(x)) {
        this->status_ = SVDStatus::NonFiniteInput;
        return;
      }
      if (ComputeVectors) {
        negative_[j] = x < T(0);
      }
      this->length_[j] = SVDDetail::magnitude(x);
    });
    if (this->status_ == SVDStatus::NotComputed) {
      this->sort_columns();
      this->status_ = SVDStatus::Success;
    }
  }
};

} // namespace Matrix
} // namespace Base

#endif // BASE_MATRIX_SINGULAR_VALUE_DECOMPOSITION_HPP_
