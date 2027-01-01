/**
 * @file base_matrix_singular_value_decomposition.hpp
 * @brief Reduced real and complex SVD for fixed-size dense, diagonal and CSR
 * matrices.
 *
 * One-sided Jacobi rotations operate on the taller orientation of the input.
 * The solver owns all work arrays. A diagonal input only needs a permutation
 * and phases. No normal equations or dynamically sized workspaces are formed.
 */
#ifndef BASE_MATRIX_SINGULAR_VALUE_DECOMPOSITION_HPP_
#define BASE_MATRIX_SINGULAR_VALUE_DECOMPOSITION_HPP_

#include "base_math.hpp"
#include "base_matrix_compiled_sparse.hpp"
#include "base_matrix_complex.hpp"
#include "base_matrix_diagonal.hpp"
#include "base_matrix_index_range.hpp"
#include "base_matrix_matrix.hpp"
#include "base_matrix_svd_traversal.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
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
 * their arguments into [1, max(2, 2D)].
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

/** @brief Returns the absolute value of a finite number, including positive
 * zero. */
template <typename W> inline W magnitude(W x) {
  return x == W(0) ? W(0) : (x < W(0) ? -x : x);
}

/** @brief Returns the binary32 fraction and its implicit leading bit. */
inline std::uint32_t significand(float x) {
  const std::uint32_t bits = Base::Math::bitcast_u32(x);
  return (bits & 0x007fffffU) | ((bits & 0x7f800000U) ? 0x00800000U : 0U);
}

/** @brief Returns the binary64 significand, including subnormal values. */
inline std::uint64_t significand(double x) {
  const std::uint64_t bits = Base::Math::bitcast_u64(x);
  return (bits & 0x000fffffffffffffULL) |
         ((bits & 0x7ff0000000000000ULL) ? 0x0010000000000000ULL : 0ULL);
}

/**
 * @brief Updates the common power-of-two spacing of nonzero components.
 *
 * For x = m * 2^e, the least set bit of the integer m gives the largest
 * power of two dividing x, in units of 2^e. The division is exact, even
 * for subnormal x. Zero places no restriction on the grid.
 */
template <class W> inline void update_grid(W x, W &step) {
  if (x != W(0)) {
    const auto m = significand(x);
    const auto bit = m & (~m + 1U);
    const W spacing = (magnitude(x) / W(m)) * W(bit);
    if (spacing < step) {
      step = spacing;
    }
  }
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
 * @brief Real Jacobi operations, retaining signed correlations and scalar sums.
 *
 * @tparam W Working precision of one component.
 * @tparam Bits Number of square root extraction steps.
 * @tparam IsComplex Select unitary rotations for complex input.
 */
template <typename W, int Bits, bool IsComplex> struct Arithmetic {
  using Scalar = W;

  /** @brief Accumulates an ordinary real dot product in traversal order. */
  struct Dot {
    Sum<W> sum;
    void add(W x, W y) { sum.add(x * y); }
    W value() const { return sum.value; }
  };

  static W scale(W x) { return magnitude(x); }
  static bool nonzero(W x) { return x != W(0); }
  static bool lost(W x, W y) { return nonzero(x) && !nonzero(y); }
  static W correlation(W x) { return x; }
  static W sine(W s, W, W) { return s; }
  static void square(Sum<W> &sum, W x) { sum.add(x * x); }

  /** @brief Updates the smallest nonzero component for the input grid. */
  static void minimum(W x, W &bound) {
    const W a = magnitude(x);
    if (a > W(0) && a < bound) {
      bound = a;
    }
  }
};

/**
 * @brief Complex Jacobi operations in a pair of working-precision components.
 *
 * Both input representations use the same arithmetic. Norms and dot products
 * use bounded components, and only a nonzero correlation needs a phase.
 */
template <typename W, int Bits> struct Arithmetic<W, Bits, true> {
  using Scalar = Complex<W>;
  using RealOps = Arithmetic<W, Bits, false>;

  /** @brief Compensates the real and imaginary parts of x^H y separately. */
  struct Dot {
    Sum<W> re, im;
    void add(const Scalar &x, const Scalar &y) {
      re.add(x.real * y.real + x.imag * y.imag);
      im.add(x.real * y.imag - x.imag * y.real);
    }
    Scalar value() const { return Scalar(re.value, im.value); }
  };

  /** @brief Bounds either component without squaring unscaled input. */
  static W scale(const Scalar &x) {
    const W a = magnitude(x.real), b = magnitude(x.imag);
    return a > b ? a : b;
  }

  static bool nonzero(const Scalar &x) {
    return x.real != W(0) || x.imag != W(0);
  }

  /** @brief Rejects rescaling that erases even one nonzero component. */
  static bool lost(const Scalar &x, const Scalar &y) {
    return RealOps::lost(x.real, y.real) || RealOps::lost(x.imag, y.imag);
  }

  /** @brief Returns the modulus of a normalized complex correlation. */
  static W correlation(const Scalar &x) {
    const W a = magnitude(x.real), b = magnitude(x.imag);
    const W hi = a > b ? a : b;
    const W lo = a > b ? b : a;
    if (lo == W(0)) {
      return hi;
    }
    const W ratio = lo / hi;
    return hi * root<W, Bits>(W(1) + ratio * ratio);
  }

  /** @brief Transfers the phase of x^H y to the sine of a unitary rotation. */
  static Scalar sine(W s, const Scalar &dot, W modulus) {
    return dot * (s / modulus);
  }

  /** @brief Adds the squared modulus of a bounded component pair. */
  static void square(Sum<W> &sum, const Scalar &x) {
    sum.add(x.real * x.real);
    sum.add(x.imag * x.imag);
  }

  /** @brief Also preserves tiny imaginary components in the input grid. */
  static void minimum(const Scalar &x, W &bound) {
    RealOps::minimum(x.real, bound);
    RealOps::minimum(x.imag, bound);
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
  using Real = typename ComplexTraits<T>::Real;
  static_assert(M && N && MaxSweeps,
                "SVD requires positive dimensions and sweep budget");
  static_assert(
      (std::is_same<Real, float>::value || std::is_same<Real, double>::value) &&
          (std::is_same<W, float>::value || std::is_same<W, double>::value) &&
          sizeof(W) >= sizeof(Real),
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
  Real singular_value(std::size_t j) const {
    return is_valid() ? static_cast<Real>(length_[order_[j]]) : Real(0);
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
    const W threshold = W(D) * std::numeric_limits<Real>::epsilon();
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
            is_valid() ? complex_cast<T>(source.left(i, order_[j])) : T(0);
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

  /** @brief Writes the K by N adjoint right factor, or all zeros on failure.
   */
  template <bool Enabled = Vectors>
  typename std::enable_if<Enabled && Vectors>::type
  get_Vt(Matrix<T, K, N> &out) const {
    const Derived &source = static_cast<const Derived &>(*this);
    IndexRange::apply<N>([&](std::size_t i) {
      IndexRange::apply<K>([&](std::size_t j) {
        out.data[i][j] = is_valid() ? ComplexTraits<T>::conj(complex_cast<T>(
                                          source.right(i, order_[j])))
                                    : T(0);
      });
    });
  }

  /** @brief Returns the conjugated right singular vectors as rows. */
  template <bool Enabled = Vectors>
  typename std::enable_if<Enabled && Vectors, Matrix<T, K, N>>::type
  get_Vt() const {
    Matrix<T, K, N> out;
    get_Vt(out);
    return out;
  }

  /** @brief Writes the conjugate transpose of the right singular vectors. */
  template <bool Enabled = Vectors>
  typename std::enable_if<Enabled && Vectors>::type
  get_Vh(Matrix<T, K, N> &out) const {
    get_Vt(out);
  }

  /** @brief Returns V^H, equal to V^T for real data. */
  template <bool Enabled = Vectors>
  typename std::enable_if<Enabled && Vectors, Matrix<T, K, N>>::type
  get_Vh() const {
    return get_Vt();
  }

  /** @brief Writes the sorted values to a compact diagonal matrix. */
  void get_S(DiagMatrix<Real, K> &out) const {
    IndexRange::apply<K>(
        [&](std::size_t j) { out.data[j] = singular_value(j); });
  }

  /** @brief Returns the diagonal factor for U * S * Vt. */
  DiagMatrix<Real, K> get_S() const {
    DiagMatrix<Real, K> out;
    get_S(out);
    return out;
  }

  /** @brief Writes the singular values in descending order into a caller-owned
   * column. */
  void get_singular_values(Matrix<Real, K, 1> &out) const {
    IndexRange::apply<K>(
        [&](std::size_t j) { out.data[0][j] = singular_value(j); });
  }

  /** @brief Writes the sorted spectrum without constructing a matrix. */
  void get_singular_values(std::array<Real, K> &out) const {
    IndexRange::apply<K>([&](std::size_t j) { out[j] = singular_value(j); });
  }

  /** @brief Returns all K singular values, including zeros. */
  Matrix<Real, K, 1> get_singular_values() const {
    Matrix<Real, K, 1> out;
    get_singular_values(out);
    return out;
  }
};

/** @brief Smallest power of two at least as large as the supplied extent. */
constexpr std::size_t power_of_two(std::size_t extent) {
  return extent <= 1 ? 1 : 2 * power_of_two((extent + 1) / 2);
}

/**
 * @brief One-sided cyclic Jacobi iteration on B = X W, X = A or A^H.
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

  using Real = typename ComplexTraits<T>::Real;
  using Ops = Arithmetic<W, Bits, Is_Complex_Type<T>::value>;
  using Scalar = typename Ops::Scalar;
  using Parts = ComplexTraits<Scalar>;
  using Column = std::array<Scalar, D>;
  using ColumnTraversal = Columns<Plan, D, K>;
  std::array<Column, K> b_{};
  std::array<std::array<Scalar, K>, Vectors ? K : 0> w_{};
  std::array<W, K> scale_{}, norm_{};
  Plan plan_{};
  W largest_ = W(0);
  W null_limit_ = W(0);
  W support_limit_ = W(0);
  W tolerance_ = W(0);

  /** @brief Reads column j of Q for tall inputs and of W for wide inputs. */
  Scalar left(std::size_t i, std::size_t j) const {
    return M >= N ? b_[j][i] : w_[j][i];
  }

  /** @brief Reads column j of W for tall inputs and of Q for wide inputs. */
  Scalar right(std::size_t i, std::size_t j) const {
    return M >= N ? w_[j][i] : b_[j][i];
  }

  /**
   * @brief Moves extreme inputs by a common power of two, preserving ratios.
   *
   * The Frobenius norm is at most 2D times the largest component.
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
        const Scalar x = b_[j][i];
        b_[j][i] = x / restore;
        if (Ops::lost(x, b_[j][i])) {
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
        // A normalized complex entry has modulus at most sqrt(2).
        constexpr W divisor = Is_Complex_Type<T>::value ? W(4) : W(2);
        const W step =
            W(std::numeric_limits<Real>::epsilon()) / (divisor * W(D));
        bound *= (minimum / f) * step;
      }
    }
  };

  /**
   * @brief Recomputes a tighter minor bound if the rough product underflows.
   *
   * Both components of each column share a binary grid. For complex columns
   * scaled by the component maximum, the spectral norm is bounded by 2D.
   * Keep the common grid as a second check for low-rank input.
   */
  struct GridBound {
    const Jacobi &solver;
    W bound, common, min_step;

    /** @brief Stops scanning when neither grid test can still succeed. */
    template <class Mask> void column(std::size_t j, const Mask &mask) {
      const W f = solver.scale_[j];
      if (f == W(0) || (bound == W(0) && common < min_step)) {
        return;
      }
      W step = (std::numeric_limits<W>::max)();
      mask.rows([&](std::size_t i) {
        const Scalar &x = solver.b_[j][i];
        update_grid(Parts::real(x), step);
        update_grid(Parts::imag(x), step);
      });
      bound *= (step / f) / (W(2) * W(D));
      if (step < common) {
        common = step;
      }
    }
  };

  /**
   * @brief Bounds residuals from repeated cancellation in dependent columns.
   *
   * Divide column j by its maximum c_j for the bound only. Its binary
   * grid spacing is at least min_nonzero_j * epsilon(T) / (2 c_j).
   * A nonzero minor of order r is bounded below by a product of r
   * such spacings (also for Gaussian integer minors). The other r-1
   * singular values are bounded by D for real and 2D for complex input.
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
    if (Is_Complex_Type<T>::value && null_limit_ == W(0) &&
        support_limit_ > W(0)) {
      constexpr int bits = (std::numeric_limits<W>::digits - 1) / 2;
      GridBound grid{*this, input.smallest_scale / W(8), largest,
                     largest / W(1UL << bits)};
      ColumnTraversal::template apply<true>(grid);
      null_limit_ = grid.bound < support_limit_ ? grid.bound : support_limit_;
      if (grid.bound == W(0) && grid.common >= grid.min_step &&
          exact_rank_one(largest, grid.common)) {
        null_limit_ = support_limit_;
      }
    }
  }

  /**
   * @brief Certifies rank one from vanishing two-by-two minors on a coarse
   * grid.
   *
   * Only used when the bound for all columns has underflowed. Dividing by the
   * common power of two gives integers. With p significand bits, a component
   * bounded by 2^floor((p-1)/2) keeps both products and their sum exact.
   * Comparing against a single nonzero pivot suffices to check proportionality
   * of every column. Skip the test entirely if exact products are unavailable.
   */
  bool exact_rank_one(W largest, W step) const {
    std::size_t p = 0, r = 0;
    IndexRange::apply<K>([&](std::size_t j) {
      if (scale_[j] == largest) {
        p = j;
      }
    });
    IndexRange::apply<D>([&](std::size_t i) {
      if (Ops::scale(b_[p][i]) == largest) {
        r = i;
      }
    });
    const Scalar pivot = b_[p][r] / step;
    bool proportional = true;
    IndexRange::apply<K>([&](std::size_t j) {
      if (proportional && p != j && scale_[j] != W(0)) {
        const Scalar factor = b_[j][r] / step;
        IndexRange::apply<D>([&](std::size_t i) {
          const Scalar a = pivot * (b_[j][i] / step);
          const Scalar b = factor * (b_[p][i] / step);
          proportional = proportional && !Ops::nonzero(a - b);
        });
      }
    });
    return proportional;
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
      const W a = Ops::scale(x[i]);
      if (a > f) {
        f = a;
      }
      if (Initial) {
        Ops::minimum(x[i], minimum);
      }
    });
    scale_[j] = f;
    if (f == W(0)) {
      norm_[j] = length_[j] = W(0);
      return W(0);
    }
    Sum<W> sum;
    mask.rows([&](std::size_t i) { Ops::square(sum, x[i] / f); });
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
  static void rotate(Scalar &x, Scalar &y, W c, Scalar s) {
    const Scalar old = x;
    x = c * old - Parts::conj(s) * y;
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
        touches = touches || (Ops::nonzero(b_[j][i]) && Ops::nonzero(b_[k][i]));
      });
      if (touches) {
        order_[count++] = k;
      }
    });
    std::size_t rows = 0;
    IndexRange::apply<D>([&](std::size_t i) {
      bool used = Ops::nonzero(b_[j][i]);
      IndexRange::apply<K>([&](std::size_t k) {
        used = used || (k < count && Ops::nonzero(b_[order_[k]][i]));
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
        typename Ops::Dot sum;
        IndexRange::apply<D>([&](std::size_t i) {
          sum.add(b_[p][i] / scale_[p], b_[q][i] / scale_[q]);
        });
        if (magnitude(Ops::correlation(sum.value())) * W(K) >=
            norm_[p] * norm_[q]) {
          independent = false;
        }
      });
    });
    return independent;
  }

  /** @brief Accumulates the rotation in W for the vector-producing solver. */
  template <class Mask>
  void accumulate(std::size_t p, std::size_t q, const Mask &mask, W c, Scalar s,
                  std::true_type) {
    mask.vectors([&](std::size_t i) { rotate(w_[p][i], w_[q][i], c, s); });
  }

  /** @brief Eliminates W and all of its updates for a values-only solve. */
  template <class Mask>
  void accumulate(std::size_t, std::size_t, const Mask &, W, Scalar,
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
      typename Ops::Dot sum;
      mask.dot([&](std::size_t i) { sum.add(x[i] / fx, y[i] / fy); });
      const Scalar dot = sum.value() / (solver.norm_[p] * solver.norm_[q]);
      const W rho = Ops::correlation(dot);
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
      const Scalar s = Ops::sine(t * c, dot, rho);
      if (!Ops::nonzero(s)) {
        solver.status_ = SVDStatus::RangeLoss;
        return;
      }
      mask.both([&](std::size_t i) { rotate(x[i], y[i], c, s); });
      mask.left([&](std::size_t i) {
        y[i] = s * x[i];
        x[i] *= c;
      });
      mask.right([&](std::size_t i) {
        x[i] = -Parts::conj(s) * y[i];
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
        typename Ops::Dot dot;
        IndexRange::apply<D>([&](std::size_t i) { dot.add(q[i], x[i]); });
        const Scalar projection = dot.value();
        IndexRange::apply<D>([&](std::size_t i) { x[i] -= projection * q[i]; });
      });
    });
    const Traversal::FullMask<D, K, Plan::mode == SVDMode::Loop> full{};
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
      IndexRange::apply_span<K>(
          0, count, [&](std::size_t k) { Ops::square(sum, b_[order_[k]][i]); });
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
    const W limit = W((std::numeric_limits<Real>::max)());
    IndexRange::apply<K>([&](std::size_t j) {
      const W scaled = length_[j];
      if (restore > W(1) && scaled > limit / restore) {
        status_ = SVDStatus::RangeLoss;
        return;
      }
      const W value = scaled * restore;
      if (value > limit ||
          (scaled != W(0) && static_cast<Real>(value) == Real(0))) {
        status_ = SVDStatus::RangeLoss;
        return;
      }
      length_[j] = value;
    });
  }

public:
  /** @brief Actual sweep traversal after resolving Automatic. */
  static constexpr SVDMode mode = Plan::mode;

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
    if (!finite_scalar(value)) {
      status_ = SVDStatus::NonFiniteInput;
      return;
    }
    const Scalar x = complex_cast<Scalar>(value);
    b_[M >= N ? j : i][M >= N ? i : j] = M >= N ? x : Parts::conj(x);
    const W a = Ops::scale(x);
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
 * @tparam T Real or complex input with float or double components.
 * @tparam M Number of rows.
 * @tparam N Number of columns.
 * @tparam ComputeVectors Store U and Vt in addition to the singular values.
 * @tparam MaxSweeps Positive upper bound on Jacobi sweeps.
 * @tparam WorkT Precision used for all rotations and reductions.
 * @tparam Bits Extraction repeat count used for normalized square roots.
 * @tparam Mode Dense sweep traversal, selected from the shape by default.
 */
template <typename T, std::size_t M, std::size_t N, bool ComputeVectors = true,
          std::size_t MaxSweeps = 32, typename WorkT = double,
          int Bits = SVDDetail::DefaultBits<WorkT>::value,
          SVDMode Mode = SVDMode::Automatic>
class SingularValueDecomposition
    : public SVDDetail::Jacobi<T, M, N, ComputeVectors, MaxSweeps, WorkT, Bits,
                               SVDDetail::DensePlan<M, N, Mode>> {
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
 * @tparam Mode CSR sweep traversal, selected from the shape by default.
 */
template <class Input, bool ComputeVectors = true, std::size_t MaxSweeps = 32,
          typename WorkT = double,
          int Bits = SVDDetail::DefaultBits<WorkT>::value,
          SVDMode Mode = SVDMode::Automatic>
class CompiledSparseSVD;

/** @brief Loads only stored entries and selects the matching sparse plan. */
template <typename T, std::size_t M, std::size_t N, class I, class P,
          bool ComputeVectors, std::size_t MaxSweeps, typename WorkT, int Bits,
          SVDMode Mode>
class CompiledSparseSVD<CompiledSparseMatrix<T, M, N, I, P>, ComputeVectors,
                        MaxSweeps, WorkT, Bits, Mode>
    : public SVDDetail::Jacobi<T, M, N, ComputeVectors, MaxSweeps, WorkT, Bits,
                               SVDDetail::SparsePlan<M, N, I, P, Mode>> {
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
 * @brief Direct diagonal SVD using absolute values and phased permutations.
 *
 * @tparam T Input and output type.
 * @tparam M Order of the diagonal matrix.
 * @tparam ComputeVectors Retain the diagonal signs or unit phases for U.
 * @tparam MaxSweeps Common solver setting. This path needs no sweeps.
 * @tparam WorkT Precision of the stored lengths.
 * @tparam Bits Extraction count for the moduli of complex entries.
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
  using IsComplex = Is_Complex_Type<T>;
  using Phase = typename std::conditional<IsComplex::value, T, bool>::type;
  std::array<Phase, ComputeVectors ? M : 0> phase_{};

  /** @brief Stores only a sign bit for a real diagonal entry. */
  void assign(T x, std::size_t j, std::false_type) {
    if (ComputeVectors) {
      phase_[j] = x < T(0);
    }
    this->length_[j] = SVDDetail::magnitude(x);
  }

  /**
   * @brief Splits a complex diagonal entry into modulus and unit phase.
   *
   * Divide by the largest component first so subnormal entries retain their
   * direction. Check the output range before restoring the input scale.
   */
  void assign(T x, std::size_t j, std::true_type) {
    using Real = typename ComplexTraits<T>::Real;
    using Ops = SVDDetail::Arithmetic<WorkT, Bits, true>;
    const auto value = complex_cast<Complex<WorkT>>(x);
    const WorkT f = Ops::scale(value);
    if (f == WorkT(0)) {
      this->length_[j] = WorkT(0);
      if (ComputeVectors) {
        phase_[j] = T(1);
      }
      return;
    }
    const auto unit = value / f;
    const WorkT norm = SVDDetail::root<WorkT, Bits>(unit.real * unit.real +
                                                    unit.imag * unit.imag);
    if (f > WorkT((std::numeric_limits<Real>::max)()) / norm) {
      this->status_ = SVDStatus::RangeLoss;
      return;
    }
    this->length_[j] = f * norm;
    if (ComputeVectors) {
      phase_[j] = complex_cast<T>(unit / norm);
    }
  }

  /** @brief Restores the sign of a real coordinate vector. */
  T phase(std::size_t j, std::false_type) const {
    return phase_[j] ? T(-1) : T(1);
  }

  /** @brief Restores the unit phase of a complex coordinate vector. */
  T phase(std::size_t j, std::true_type) const { return phase_[j]; }

  /** @brief Reads a phased coordinate vector, taking phase one for zero. */
  T left(std::size_t i, std::size_t j) const {
    return i == j ? phase(j, IsComplex{}) : T(0);
  }

  /** @brief Reads the corresponding unsigned coordinate vector. */
  T right(std::size_t i, std::size_t j) const { return T(i == j); }

public:
  /** @brief A diagonal input always uses the direct factorization. */
  static constexpr SVDMode mode = SVDMode::Diagonal;

  /** @brief Sorts magnitudes without constructing a dense matrix or rotating
   * columns. */
  void solve(const DiagMatrix<T, M> &a) {
    this->reset();
    IndexRange::apply<M>([&](std::size_t j) {
      const T x = a.data[j];
      if (!finite_scalar(x)) {
        this->status_ = SVDStatus::NonFiniteInput;
        return;
      }
      assign(x, j, IsComplex{});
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
