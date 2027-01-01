/**
 * @file base_matrix_lu_decomposition.hpp
 * @brief Provides LU decomposition functionality for square matrices.
 *
 * This file defines LUDecomposition and CompiledSparseLU in the Base::Matrix
 * namespace. The two solvers implement LU decomposition for square
 * matrices of fixed size using compact partial-pivoted factors. They support
 * repeated right-hand sides, determinant calculation, optional reciprocal
 * caching, scaled pivot selection, and a fixed number of refinement steps.
 * Factorization and solve status are reported without exceptions.
 */
#ifndef BASE_MATRIX_LU_DECOMPOSITION_HPP_
#define BASE_MATRIX_LU_DECOMPOSITION_HPP_

#include "base_matrix_macros.hpp"

#include "base_math.hpp"
#include "base_matrix_complex.hpp"
#include "base_matrix_diagonal.hpp"
#include "base_matrix_index_range.hpp"
#include "base_matrix_matrix.hpp"
#include "base_matrix_triangular_sparse.hpp"
#include "base_matrix_vector.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <type_traits>

namespace Base {
namespace Matrix {

constexpr double DEFAULT_DIVISION_MIN_LU_DECOMPOSITION = 1.0e-10;
// Below this magnitude, divide directly instead of caching a reciprocal.
// This does not change the pivot acceptance threshold (division_min).
constexpr double RECIPROCAL_MIN_LU_DECOMPOSITION = 1.0e-30;
// Validate the shared float/double setting using the narrower type.
static_assert(static_cast<float>(RECIPROCAL_MIN_LU_DECOMPOSITION) > 0.0f &&
                  1.0f / static_cast<float>(RECIPROCAL_MIN_LU_DECOMPOSITION) >
                      0.0f,
              "The LU reciprocal threshold must have a positive, "
              "representable float reciprocal.");

namespace LUDetail {

/**
 * @brief Keeps real pivot scores, comparisons and division in the input type.
 * @tparam T Scalar stored in the factors.
 */
template <typename T, bool ComplexInput = Is_Complex_Type<T>::value>
struct Scalar {
  using Real = T;
  using Magnitude = T;

  /** @brief Real LU retains its finite-input precondition. */
  static bool valid(T) { return true; }
  /** @brief Returns the absolute value used by real pivot selection. */
  static T magnitude(T x) { return Base::Math::abs(x); }
  /** @brief Divides directly when a cached reciprocal cannot be used. */
  static T divide(T x, T pivot) { return x / pivot; }
  /** @brief Checks the zero sentinel for an unavailable reciprocal. */
  static bool zero(T x) { return x == T(0); }
  /** @brief Tests the reciprocal cutoff independently of division_min. */
  static T inverse(T pivot) {
    return magnitude(pivot) >= T(RECIPROCAL_MIN_LU_DECOMPOSITION) ? T(1) / pivot
                                                                  : T(0);
  }
};

/**
 * @brief Compares Euclidean moduli and divides by accepted complex pivots.
 *
 * The pivot phase stays in U. Neither the trailing update nor the triangular
 * solves conjugate a factor. Only the division by the complex pivot needs its
 * conjugate, evaluated with a component ratio to avoid squaring the pivot.
 * @tparam T Either complex representation supported by ComplexTraits.
 */
template <typename T> struct Scalar<T, true> {
  using Parts = ComplexTraits<T>;
  using Real = typename Parts::Real;

  /** @brief Rejects infinities and NaNs in either component before division. */
  static bool valid(const T &x) { return finite_scalar(x); }

  /** @brief Tests both components exactly, including signed zeros. */
  static bool zero(const T &x) {
    return Parts::real(x) == Real(0) && Parts::imag(x) == Real(0);
  }

  /**
   * @brief Divides by a nonzero pivot using its larger signed component.
   *
   * The ratio has modulus at most one. For a tiny numerator, dividing by
   * the pivot first preserves a representable ratio of two subnormals.
   */
  static T divide(const T &x, const T &pivot) {
    const Real c = Parts::real(pivot), d = Parts::imag(pivot);
    const bool swap = Base::Math::abs(d) > Base::Math::abs(c);
    const Real h = swap ? d : c;
    const Real r = (swap ? c : d) / h;
    const Real w = Real(1) / (Real(1) + r * r);
    const auto scaled = [=](Real a) {
      return Base::Math::abs(a) < (std::numeric_limits<Real>::min)() * Real(2)
                 ? (a / h) * w
                 : (a * w) / h;
    };
    const Real a = scaled(Parts::real(x)), b = scaled(Parts::imag(x));
    return swap ? T(b + a * r, b * r - a) : T(a + b * r, b - a * r);
  }

  /**
   * @brief Stores the absolute components in descending order for pivoting.
   *
   * Ordinary comparisons need only sums of squares. Outside a safe range
   * for binary32 and binary64, both operands share the same divisor before
   * squaring. A scalar threshold follows the same comparison path.
   */
  struct Magnitude {
    Real high, low;

    /** @brief Orders the two nonnegative components for cheap comparisons. */
    Magnitude(Real x = Real(0), Real y = Real(0))
        : high(x > y ? x : y), low(x > y ? y : x) {}

    /** @brief Keeps the first row when the two moduli are equal. */
    bool operator>(const Magnitude &other) const {
      if (high == other.high) {
        return low > other.low;
      }
      if ((high > other.high && low >= other.low) ||
          (high < other.high && low <= other.low)) {
        return high > other.high;
      }
      const Real h = high > other.high ? high : other.high;
      if (h < Real(1e-18) || h > Real(1e18)) {
        const Real a = high / h, b = low / h;
        const Real c = other.high / h, d = other.low / h;
        return a * a + b * b > c * c + d * d;
      }
      return high * high + low * low >
             other.high * other.high + other.low * other.low;
    }

    /** @brief Tests a real pivot threshold without discarding the phase. */
    bool operator<(Real threshold) const {
      return threshold > (std::numeric_limits<Real>::max)() ||
             Magnitude(threshold) > *this;
    }

    /** @brief Computes a row-relative score using |z / s| = |z| / |s|. */
    Magnitude operator/(const Magnitude &scale) const {
      if (high == scale.high && low == scale.low) {
        return Magnitude(Real(1));
      }
      return magnitude(divide(T(high, low), T(scale.high, scale.low)));
    }
  };

  /** @brief Extracts absolute components without assuming a storage layout. */
  static Magnitude magnitude(const T &x) {
    return Magnitude(Base::Math::abs(Parts::real(x)),
                     Base::Math::abs(Parts::imag(x)));
  }

  /** @brief Bypasses reciprocals with an overflowing or subnormal component. */
  static T inverse(const T &pivot) {
    const Magnitude m = magnitude(pivot);
    if (m < Real(RECIPROCAL_MIN_LU_DECOMPOSITION) ||
        m.high > Real(0.5) / (std::numeric_limits<Real>::min)()) {
      return T(0);
    }
    const Real c = Parts::real(pivot), d = Parts::imag(pivot);
    const bool swap = Base::Math::abs(d) > Base::Math::abs(c);
    const Real h = swap ? d : c;
    const Real r = (swap ? c : d) / h;
    const Real v = Real(1) / (h + r * (swap ? c : d));
    const Real u = v * r;
    if (m.low != Real(0) &&
        Base::Math::abs(u) < (std::numeric_limits<Real>::min)()) {
      return T(0);
    }
    return swap ? T(u, -v) : T(v, -u);
  }
};

} // namespace LUDetail

namespace LUExtraction {

/**
 * @brief Expand fixed column ranges and diagonal positions at compile time.
 *
 * Constant offsets avoid per-element calls on Cortex-M when optimizing for
 * size. Each column stores U through the diagonal and L strictly below it.
 */
template <std::size_t Count> struct Fixed {
  static constexpr std::size_t I = Count - 1;

  /** @brief Reuse each column prefix (U) or suffix (L) in the next length. */
  template <bool Upper, std::size_t M, class Column>
  static void copy_column(const Column &source, Column &destination) {
    Fixed<I>::template copy_column<Upper, M>(source, destination);
    constexpr std::size_t row = Upper ? I : M - Count;
    destination[row] = source[row];
  }

  /** @brief Copy one contiguous part of each column, expanding L's diagonal. */
  template <bool Upper, typename T, std::size_t M>
  static void triangle(const Matrix<T, M, M> &lu, Matrix<T, M, M> &out) {
    Fixed<I>::template triangle<Upper>(lu, out);
    constexpr std::size_t j = Upper ? I : M - Count;
    if (!Upper) {
      out(j, j) = static_cast<T>(1);
    }
    Fixed<Upper ? Count : I>::template copy_column<Upper, M>(lu.data[j],
                                                             out.data[j]);
  }

  /** @brief Set the single nonzero entry in each permutation row. */
  template <typename T, std::size_t M>
  static void permutation(const Vector<std::size_t, M> &p,
                          Matrix<T, M, M> &out) {
    Fixed<I>::permutation(p, out);
    out(I, p[I]) = static_cast<T>(1);
  }

  /** @brief Multiply the remaining pivots into the signed first pivot. */
  template <typename T, std::size_t M>
  static void multiply_tail(const Matrix<T, M, M> &lu, T &product) {
    if (I > 0) {
      Fixed<I>::multiply_tail(lu, product);
      product *= lu(I, I);
    }
  }
};

/** @brief Terminate the fixed traversal without accessing an empty matrix. */
template <> struct Fixed<0> {
  template <bool Upper, std::size_t M, class Column>
  static void copy_column(const Column &, Column &) {}
  template <bool Upper, typename T, std::size_t M>
  static void triangle(const Matrix<T, M, M> &, Matrix<T, M, M> &) {}
  template <typename T, std::size_t M>
  static void permutation(const Vector<std::size_t, M> &, Matrix<T, M, M> &) {}
  template <typename T, std::size_t M>
  static void multiply_tail(const Matrix<T, M, M> &, T &) {}
};

/** @brief Reuse bounded index packs across columns of large matrices. */
struct Shared {
  /** @brief Visit only the contiguous triangle span in each column. */
  template <bool Upper, typename T, std::size_t M>
  static void triangle(const Matrix<T, M, M> &lu, Matrix<T, M, M> &out) {
    IndexRange::apply<M>([&](std::size_t j) {
      const std::size_t first = Upper ? 0 : j + 1;
      const std::size_t size = Upper ? j + 1 : M - first;
      if (!Upper) {
        out(j, j) = static_cast<T>(1);
      }
      const auto &source = lu.data[j];
      auto &destination = out.data[j];
      IndexRange::apply_span<M>(
          first, size, [&](std::size_t i) { destination[i] = source[i]; });
    });
  }

  /** @brief Expand the row indices while retaining runtime pivot columns. */
  template <typename T, std::size_t M>
  static void permutation(const Vector<std::size_t, M> &p,
                          Matrix<T, M, M> &out) {
    IndexRange::apply<M>(
        [&](std::size_t i) { out(i, p[i]) = static_cast<T>(1); });
  }

  /** @brief Keep the original left-to-right multiplication order. */
  template <typename T, std::size_t M>
  static void multiply_tail(const Matrix<T, M, M> &lu, T &product) {
    IndexRange::Range<M - 1>::run(1,
                                  [&](std::size_t i) { product *= lu(i, i); });
  }
};

} // namespace LUExtraction

namespace SparseLUDetail {

template <bool Loop> struct Traversal;

/** @brief Visits the original CSR slots in storage order. */
template <class Range, typename T, std::size_t M, class I, class R, class F>
void visit_row(const CompiledSparseMatrix<T, M, M, I, R> &A, std::size_t i,
               const F &visit) {
  const std::size_t first = R::list[i];
  Range::template span<R::list[M]>(
      first, R::list[i + 1] - first, [&](std::size_t slot) {
        visit(IndexRange::SparseColumns<I, R>::at(i, slot, first),
              A.values[slot]);
      });
}

} // namespace SparseLUDetail

namespace LURefinement {

/**
 * @brief Widens both components when a real residual precision is requested.
 *
 * An explicitly complex accumulator selects its own precision and storage.
 * Real systems retain their original accumulator and arithmetic order.
 */
template <typename T, typename ResidualT>
using Accumulator =
    typename std::conditional<Is_Complex_Type<T>::value &&
                                  !Is_Complex_Type<ResidualT>::value,
                              Complex<ResidualT>, ResidualT>::type;

// The traversal policy controls row operations independently of the pass count.
#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_
using DefaultRange = SparseLUDetail::Traversal<true>;
#else
using DefaultRange = SparseLUDetail::Traversal<false>;
#endif

/** @brief Fixed counts expand to consecutive calls, including an empty pack. */
template <std::size_t CORRECTIONS, class F>
void repeat(std::integral_constant<std::size_t, CORRECTIONS>, const F &pass) {
  IndexRange::apply<CORRECTIONS>([&](std::size_t) { pass(); });
}

/** @brief Keeps the loop for counts supplied at runtime. */
template <class F> void repeat(std::size_t corrections, const F &pass) {
  for (std::size_t i = 0; i < corrections; ++i) {
    pass();
  }
}

/** @brief Accumulates one row of b - A x in the requested precision. */
template <typename ResidualT, class Range, typename T, std::size_t M>
T residual(const Matrix<T, M, M> &A, std::size_t i, T rhs,
           const Vector<T, M> &x) {
  using W = Accumulator<T, ResidualT>;
  W value = complex_cast<W>(rhs);
  Range::template each<M>([&](std::size_t j) {
    value -= complex_cast<W>(A(i, j)) * complex_cast<W>(x[j]);
  });
  return complex_cast<T>(value);
}

/** @brief Uses the original diagonal directly without a dense conversion. */
template <typename ResidualT, class Range, typename T, std::size_t M>
T residual(const DiagMatrix<T, M> &A, std::size_t i, T rhs,
           const Vector<T, M> &x) {
  using W = Accumulator<T, ResidualT>;
  return complex_cast<T>(complex_cast<W>(rhs) -
                         complex_cast<W>(A[i]) * complex_cast<W>(x[i]));
}

/** @brief Preserves column order and the last value of repeated CSR slots. */
template <typename ResidualT, class Range, typename T, std::size_t M, class I,
          class R>
T residual(const CompiledSparseMatrix<T, M, M, I, R> &A, std::size_t i, T rhs,
           const Vector<T, M> &x) {
  std::array<T, M> row{};
  SparseLUDetail::visit_row<Range>(
      A, i, [&](std::size_t j, T value) { row[j] = value; });
  using W = Accumulator<T, ResidualT>;
  W value = complex_cast<W>(rhs);
  Range::template each<M>([&](std::size_t j) {
    value -= complex_cast<W>(row[j]) * complex_cast<W>(x[j]);
  });
  return complex_cast<T>(value);
}

/** @brief Each pass solves the new residual with the same LU factors. */
template <typename ResidualT, class Range = DefaultRange, class Solver,
          class Input, typename T, std::size_t M, class Count>
void apply(const Solver &lu, const Input &A, const Vector<T, M> &b,
           Vector<T, M> &x, Count corrections) {
  if (!lu.is_valid()) {
    return;
  }
  repeat(corrections, [&]() {
    Vector<T, M> r;
    Range::template each<M>([&](std::size_t i) {
      r[i] = residual<ResidualT, Range>(A, i, b[i], x);
    });
    const auto correction = lu.solve_rhs(r);
    Range::template each<M>([&](std::size_t i) { x[i] += correction[i]; });
  });
}

} // namespace LURefinement

/**
 * @brief Compact partial-pivoted LU, with the convention P A = L U.
 *
 * L has an implicit unit diagonal. A successful solve(A) keeps its factors for
 * solve_rhs(b). Modifying A does not update those factors. CACHE_INVERSE adds M
 * reciprocals for applications that solve many right-hand sides.
 * Inputs and arithmetic results must be finite and representable in T.
 * A pivot below division_min invalidates the factorization, and solve_rhs()
 * returns a zero vector for invalid factors.
 *
 * @tparam T The real or complex scalar type of the matrix and stored factors.
 * @tparam M The number of rows and columns in the square matrix.
 * @tparam CACHE_INVERSE Whether to retain usable U-diagonal reciprocals for
 * repeated solves; very small pivots continue to use direct division.
 */
template <typename T, std::size_t M, bool CACHE_INVERSE = false>
class LUDecomposition {
  using Scalar = LUDetail::Scalar<T>;
  using Real = typename Scalar::Real;
  using Magnitude = typename Scalar::Magnitude;

  // Reusing each length across columns needs only M fixed specializations.
  // Conventional-template mode keeps them even for large matrices.
  using Extraction =
      IndexRange::SelectTraversal<T, M, 1, 1, LUExtraction::Shared,
                                  LUExtraction::Fixed<M>>;

public:
  /**
   * @brief Initializes the default threshold with no valid factorization.
   */
  LUDecomposition()
      : division_min(static_cast<Real>(DEFAULT_DIVISION_MIN_LU_DECOMPOSITION)),
        factor_valid_(false), singular_(false), threshold_adjusted_(false),
        odd_permutation_(false) {}

  /**
   * @brief Initializes compact factors directly from a diagonal matrix.
   *
   * The permutation and L are identity. Diagonal magnitudes below the default
   * division_min mark the factors invalid. When caching is enabled, usable
   * diagonal reciprocals are retained for subsequent right-hand sides.
   *
   * @param matrix The finite diagonal matrix supplying U.
   */
  LUDecomposition(const DiagMatrix<T, M> &matrix) : LUDecomposition() {
    this->factor_valid_ = true;
    for (std::size_t i = 0; i < M; ++i) {
      this->pivot_index_[i] = i;
      this->LU_(i, i) = matrix[i];
      if (!Scalar::valid(matrix[i])) {
        this->factor_valid_ = false;
      } else if (Scalar::magnitude(matrix[i]) < this->division_min) {
        this->factor_valid_ = false;
        this->singular_ = true;
      } else if (CACHE_INVERSE) {
        this->inverse_diagonal_[i] = Scalar::inverse(matrix[i]);
      }
    }
  }

  /* Copy and move preserve the compact factors and their validity. */
  /* Copy Constructor */
  /** @brief Copies the factors, permutation, threshold, cache, and status. */
  LUDecomposition(const LUDecomposition &) = default;
  /**
   * @brief Copies the factors, permutation, threshold, cache, and status.
   * @return A reference to this solver.
   */
  LUDecomposition &operator=(const LUDecomposition &) = default;
  /* Move Constructor */
  /** @brief Moves the factors and preserves their permutation and status. */
  LUDecomposition(LUDecomposition &&) noexcept = default;
  /**
   * @brief Moves the factors and preserves their permutation and status.
   * @return A reference to this solver.
   */
  LUDecomposition &operator=(LUDecomposition &&) noexcept = default;

  /* Get */
  /**
   * @brief Expands the unit lower triangular factor from compact storage.
   * @return L with an explicit unit diagonal and zero upper triangle.
   */
  inline Matrix<T, M, M> get_L() const {
    Matrix<T, M, M> result;
    Extraction::template triangle<false>(this->LU_, result);
    return result;
  }

  /**
   * @brief Expands the upper triangular factor from compact storage.
   * @return U with zero entries below its diagonal.
   */
  inline Matrix<T, M, M> get_U() const {
    Matrix<T, M, M> result;
    Extraction::template triangle<true>(this->LU_, result);
    return result;
  }

  /**
   * @brief Returns the row permutation accumulated during factorization.
   * @return Indices mapping each factor row to its original input row.
   */
  inline Vector<std::size_t, M> get_pivot_indices() const {
    return this->pivot_index_;
  }

  /**
   * @brief Expands the stored row permutation as a matrix.
   * @return P with P(i, pivot_index[i]) = 1, so valid factors satisfy P A = L
   * U.
   */
  inline Matrix<T, M, M> get_P() const {
    Matrix<T, M, M> result;
    Extraction::permutation(this->pivot_index_, result);
    return result;
  }

  /**
   * @brief Reports whether the retained factors can be used by solve_rhs().
   * @return True after a factorization that accepted every pivot.
   */
  inline bool is_valid() const { return this->factor_valid_; }
  /**
   * @brief Reports whether a pivot was rejected by the absolute threshold.
   * @return True if a pivot magnitude was below division_min.
   */
  inline bool is_singular() const { return this->singular_; }
  /**
   * @brief Reports whether dense factorization corrected division_min.
   * @return True if a nonpositive requested threshold was replaced.
   */
  inline bool threshold_was_adjusted() const {
    return this->threshold_adjusted_;
  }

  /**
   * @brief Computes the determinant from U and the row-swap parity.
   * @return The signed product of U's diagonal, or zero for invalid factors.
   */
  inline T get_determinant() const {
    if (!this->factor_valid_) {
      return static_cast<T>(0);
    }
    // Seed with the signed first pivot to avoid a software multiply by +/-1.
    T result = M == 0 ? static_cast<T>(1) : this->LU_(0, 0);
    if (this->odd_permutation_) {
      result = -result;
    }
    Extraction::multiply_tail(this->LU_, result);
    return result;
  }

  /* Solve */
  /**
   * @brief Factors a dense matrix using partial pivoting.
   *
   * New factors, permutation, and status replace the previous factorization.
   * A nonpositive division_min is replaced by the default before pivot checks.
   *
   * @param A The finite square input matrix to factor without modifying it.
   */
  inline void solve(const Matrix<T, M, M> &A) { this->_decompose<false>(A); }

  // Row scales affect pivot comparison only; neither A nor b is rescaled.
  /**
   * @brief Factors a dense matrix using row-scaled partial pivot selection.
   *
   * Each pivot candidate is scored relative to its input row's largest
   * magnitude. Acceptance still uses the absolute division_min threshold.
   *
   * @param A The finite square input matrix to factor without modifying it.
   */
  inline void solve_scaled(const Matrix<T, M, M> &A) {
    this->_decompose<true>(A);
  }

  /**
   * @brief Factors A and solves one right-hand side with the retained factors.
   * @param A The finite square coefficient matrix.
   * @param b The right-hand side in the original row order.
   * @return The solution of A x = b, or a zero vector if factorization failed.
   */
  inline Vector<T, M> solve(const Matrix<T, M, M> &A, const Vector<T, M> &b) {
    this->solve(A);
    return this->solve_rhs(b);
  }

  /**
   * @brief Solves a right-hand side using the current compact LU factors.
   *
   * The stored permutation is applied before forward and backward
   * substitution. Cached reciprocals are used when available; otherwise each
   * accepted diagonal is divided directly. Changing division_min after
   * factorization does not change this solve's denominators.
   *
   * @param b The right-hand side in the original row order.
   * @return The solution from retained factors, or zero if they are invalid.
   */
  inline Vector<T, M> solve_rhs(const Vector<T, M> &b) const {
    Vector<T, M> result;
    if (this->factor_valid_) {
      for (std::size_t i = 0; i < M; ++i) {
        T value = b[this->pivot_index_[i]];
        for (std::size_t j = 0; j < i; ++j) {
          value -= this->LU_(i, j) * result[j];
        }
        result[i] = value;
      }
      for (std::size_t offset = 0; offset < M; ++offset) {
        std::size_t i = M - 1 - offset;
        T value = result[i];
        for (std::size_t j = i + 1; j < M; ++j) {
          value -= this->LU_(i, j) * result[j];
        }
        // Successful factorization guarantees a nonzero diagonal. Reapplying
        // a user-modified threshold here would change the stored factorization.
        if (CACHE_INVERSE && !Scalar::zero(this->inverse_diagonal_[i])) {
          result[i] = value * this->inverse_diagonal_[i];
        } else {
          result[i] = Scalar::divide(value, this->LU_(i, i));
        }
      }
    }
    return result;
  }

  /**
   * @brief Applies a fixed number of residual-based solution corrections.
   *
   * The original A is borrowed, never copied. Residuals are accumulated in
   * ResidualT and converted to T before solving with the retained factors.
   * The factors must correspond to A; invalid factors leave x unchanged.
   *
   * @tparam ResidualT The scalar type used to accumulate each residual.
   * @param A The original coefficient matrix matching the retained factors.
   * @param b The original right-hand side.
   * @param x The initial solution estimate, updated in a local copy.
   * @param corrections The fixed number of correction passes to perform.
   * @return The estimate after the requested correction passes.
   */
  template <typename ResidualT = T>
  inline Vector<T, M> refine(const Matrix<T, M, M> &A, const Vector<T, M> &b,
                             Vector<T, M> x, std::size_t corrections) const {
    LURefinement::apply<ResidualT>(*this, A, b, x, corrections);
    return x;
  }

  /**
   * @brief Expands consecutive corrections in order using fixed index packs.
   *
   * @tparam CORRECTIONS Number of passes. Zero leaves the estimate unchanged.
   * @tparam ResidualT Scalar type used to accumulate each residual.
   * @param A Original coefficient matrix matching the retained factors.
   * @param b Original right-hand side.
   * @param x Initial solution estimate.
   * @return The refined estimate, or x if the factors are invalid.
   */
  template <std::size_t CORRECTIONS, typename ResidualT = T>
  inline Vector<T, M> refine(const Matrix<T, M, M> &A, const Vector<T, M> &b,
                             const Vector<T, M> &x) const {
    Vector<T, M> result = x;
    LURefinement::apply<ResidualT>(
        *this, A, b, result,
        std::integral_constant<std::size_t, CORRECTIONS>{});
    return result;
  }

  /**
   * @brief Factors A, solves for b, and performs fixed-budget refinement.
   *
   * This uses partial pivoting for the initial factorization and retains the
   * same factors for every correction pass.
   *
   * @tparam ResidualT The scalar type used to accumulate refinement residuals.
   * @param A The finite square coefficient matrix.
   * @param b The right-hand side in the original row order.
   * @param corrections The fixed number of correction passes to perform.
   * @return The refined solution, or a zero vector if factorization failed.
   */
  template <typename ResidualT = T>
  inline Vector<T, M> solve_refined(const Matrix<T, M, M> &A,
                                    const Vector<T, M> &b,
                                    std::size_t corrections) {
    Vector<T, M> x = this->solve(A, b);
    return this->template refine<ResidualT>(A, b, x, corrections);
  }

public:
  Real division_min;

protected:
  Matrix<T, M, M> LU_;
  Vector<std::size_t, M> pivot_index_;
  std::array<T, CACHE_INVERSE ? M : 0> inverse_diagonal_{};
  bool factor_valid_;
  bool singular_;
  bool threshold_adjusted_;
  bool odd_permutation_;

  /**
   * @brief Builds compact LU factors and records row permutations and status.
   *
   * Each pivot step selects and swaps a row before eliminating the trailing
   * submatrix. A rejected pivot disables the remaining fixed pivot slots.
   * Reciprocal sharing is used only above its configured magnitude limit;
   * smaller accepted pivots retain direct division.
   *
   * @tparam SCALED Whether row maxima scale the pivot-comparison scores.
   * @param A The finite square matrix copied into compact factor storage.
   */
  template <bool SCALED> inline void _decompose(const Matrix<T, M, M> &A) {
    if (!Is_Complex_Type<T>::value) {
      this->LU_ = A;
    }
    this->threshold_adjusted_ = !(this->division_min > Real(0));
    if (this->threshold_adjusted_) {
      this->division_min =
          static_cast<Real>(DEFAULT_DIVISION_MIN_LU_DECOMPOSITION);
    }
    this->factor_valid_ = true;
    this->singular_ = false;
    this->odd_permutation_ = false;
    std::array<Magnitude, SCALED ? M : 0> row_scale{};
    for (std::size_t i = 0; i < M; ++i) {
      this->pivot_index_[i] = i;
      if (SCALED || Is_Complex_Type<T>::value) {
        for (std::size_t j = 0; j < M; ++j) {
          if (!Scalar::valid(A(i, j))) {
            this->factor_valid_ = false;
            return;
          }
          if (Is_Complex_Type<T>::value) {
            this->LU_(i, j) = A(i, j);
          }
          if (SCALED) {
            const Magnitude value = Scalar::magnitude(A(i, j));
            if (value > row_scale[i]) {
              row_scale[i] = value;
            }
          }
        }
      }
    }

    for (std::size_t k = 0; k < M; ++k) {
      if (this->factor_valid_) {
        std::size_t pivot = k;
        Magnitude best{};
        for (std::size_t i = k; i < M; ++i) {
          if (!Scalar::valid(this->LU_(i, k))) {
            this->factor_valid_ = false;
            return;
          }
          Magnitude candidate = Scalar::magnitude(this->LU_(i, k));
          if (SCALED) {
            // A zero row has comparison score zero, without division.
            candidate = row_scale[i] > Magnitude{} ? candidate / row_scale[i]
                                                   : Magnitude{};
          }
          if (candidate > best) {
            best = candidate;
            pivot = i;
          }
        }
        if (Scalar::magnitude(this->LU_(pivot, k)) < this->division_min) {
          this->factor_valid_ = false;
          this->singular_ = true;
        } else {
          if (pivot != k) {
            // Swapping the entire compact row also moves established L entries.
            for (std::size_t j = 0; j < M; ++j) {
              Base::Utility::swap_value(this->LU_(k, j), this->LU_(pivot, j));
            }
            Base::Utility::swap_value(this->pivot_index_[k],
                                      this->pivot_index_[pivot]);
            if (SCALED) {
              Base::Utility::swap_value(row_scale[k], row_scale[pivot]);
            }
            this->odd_permutation_ = !this->odd_permutation_;
          }
          // Small pivots can have finite ratios although their reciprocal
          // would overflow. Below the configured limit, divide directly.
          const T inverse_pivot = Scalar::inverse(this->LU_(k, k));
          const bool use_reciprocal = !Scalar::zero(inverse_pivot);
          if (CACHE_INVERSE) {
            this->inverse_diagonal_[k] = inverse_pivot;
          }
          for (std::size_t i = k + 1; i < M; ++i) {
            if (use_reciprocal) {
              this->LU_(i, k) *= inverse_pivot;
            } else {
              this->LU_(i, k) =
                  Scalar::divide(this->LU_(i, k), this->LU_(k, k));
            }
            if (!Scalar::valid(this->LU_(i, k))) {
              this->factor_valid_ = false;
              return;
            }
          }
          // Column-major trailing update: the inner index is contiguous.
          for (std::size_t j = k + 1; j < M; ++j) {
            T upper = this->LU_(k, j);
            if (!Scalar::valid(upper)) {
              this->factor_valid_ = false;
              return;
            }
            for (std::size_t i = k + 1; i < M; ++i) {
              this->LU_(i, j) -= this->LU_(i, k) * upper;
            }
          }
        }
      }
    }
  }
};

/**
 * @brief Selects the traversal used by CompiledSparseLU.
 *
 * Automatic follows the matrix configuration. Explicit modes allow the same
 * input to be measured with loops, fixed coordinates, structural pruning, or
 * bounded packs without changing the global configuration.
 */
enum class SparseLUMode { Automatic, Loop, Fixed, Pruned, Shared };

namespace SparseLUDetail {

using TemplatesOperation::SparseDetail::IndexPack;
using TemplatesOperation::SparseDetail::MakeIndexPack;
using TemplatesOperation::SparseDetail::mask_word_bits;

/** @brief Visit runtime spans with reusable, bounded packs. */
template <bool Loop> struct Traversal {
  template <std::size_t Size, class F> static void each(const F &f) {
    IndexRange::apply<Size>(f);
  }

  template <std::size_t Size, class F>
  static void span(std::size_t first, std::size_t count, const F &f) {
    IndexRange::apply_span<Size>(first, count, f);
  }
};

/** @brief Conventional loops for the reference implementation. */
template <> struct Traversal<true> {
  template <std::size_t Size, class F> static void each(const F &f) {
    for (std::size_t i = 0; i < Size; ++i) {
      f(i);
    }
  }

  template <std::size_t Size, class F>
  static void span(std::size_t first, std::size_t count, const F &f) {
    for (std::size_t i = first; i < first + count; ++i) {
      f(i);
    }
  }
};

/** @brief One bit per row or column in the fixed-coordinate kernel. */
constexpr std::size_t row_bit(std::size_t i) { return std::size_t(1) << i; }

/** @brief Bits for [0, count), including the full word when count is its width.
 */
constexpr std::size_t prefix(std::size_t count) {
  return count >= mask_word_bits ? ~std::size_t(0) : row_bit(count) - 1;
}

/** @brief Reduce the masks of all possible pivot rows, including an empty set.
 */
constexpr std::size_t merge() { return 0; }

template <class... Rest>
constexpr std::size_t merge(std::size_t first, Rest... rest) {
  return first | merge(rest...);
}

/** @brief Convert the set bits of Mask into an ascending index pack. */
template <std::size_t Mask, std::size_t Offset = 0, class Pack = IndexPack<>>
struct Indices;

template <std::size_t Mask, std::size_t Offset, std::size_t... J>
struct Indices<Mask, Offset, IndexPack<J...>>
    : Indices<
          (Mask >> 1), Offset + 1,
          typename std::conditional<(Mask & 1) != 0, IndexPack<J..., Offset>,
                                    IndexPack<J...>>::type> {};

template <std::size_t Offset, std::size_t... J>
struct Indices<0, Offset, IndexPack<J...>> {
  using type = IndexPack<J...>;
};

/**
 * @brief Initial structural nonzeros. Fixed mode treats every entry as present.
 *
 * Repeated and unordered column indices set the same bit as a single entry.
 * The actual value copied to that position is the last one in the row.
 */
template <std::size_t M, class I, class R, bool Prune> struct Pattern {
  using Rows = typename MakeIndexPack<M>::type;
  template <std::size_t Row> struct Mask {
    static constexpr std::size_t value =
        Prune ? TemplatesOperation::SparseDetail::CSRWord<I, R, Row, 0>::value
              : prefix(M);
  };
};

/**
 * @brief Merge all possible row interchanges at step K before adding fill-in.
 *
 * The pivot row can come from any candidate. A displaced candidate receives
 * row K, and can also retain its old contents if another row wins. With only
 * one candidate the exchange is mandatory on success. Previous multipliers
 * move with the row, but only columns after K can receive fill-in.
 */
template <class Before, std::size_t K, class Rows> struct Advance;

template <class Before, std::size_t K, std::size_t... Rows>
struct Advance<Before, K, IndexPack<Rows...>> {
  template <std::size_t I> using Old = typename Before::template Mask<I>;
  static constexpr std::size_t candidates = merge(
      (Rows >= K && (Old<Rows>::value & row_bit(K)) ? row_bit(Rows) : 0)...);
  static constexpr std::size_t pivot =
      merge(((candidates & row_bit(Rows)) ? Old<Rows>::value : 0)...);
  static constexpr bool multiple = (candidates & (candidates - 1)) != 0;
  static constexpr std::size_t updates = pivot & ~prefix(K + 1);
  static constexpr std::size_t targets =
      multiple ? candidates & ~row_bit(K) : 0;

  template <std::size_t I> struct Mask {
    static constexpr std::size_t exchanged =
        I == K ? pivot
        : (candidates & row_bit(I))
            ? Old<K>::value | (multiple ? Old<I>::value : 0)
            : Old<I>::value;
    static constexpr std::size_t value =
        exchanged | ((targets & row_bit(I)) ? updates : 0);
  };
};

/** @brief Cache one symbolic state per step, independent of pivot history. */
template <class Layout, std::size_t Count>
struct Stage
    : Advance<Stage<Layout, Count - 1>, Count - 1, typename Layout::Rows> {};

template <class Layout> struct Stage<Layout, 0> : Layout {};

/** @brief Count positions in a compile-time row or column mask. */
constexpr std::size_t count_bits(std::size_t mask) {
  return mask == 0 ? 0 : 1 + count_bits(mask & (mask - 1));
}

/**
 * @brief Estimate fixed work using all possible swaps and trailing products.
 * A narrow band can stay small even when the dense cubic bound is exceeded.
 */
template <class Layout, std::size_t M, std::size_t Count> struct Work {
  using Step = Stage<Layout, Count>;
  static constexpr std::size_t value =
      Work<Layout, M, Count - 1>::value +
      M * count_bits(Step::candidates & ~row_bit(Count - 1)) +
      count_bits(Step::targets) * count_bits(Step::updates);
};

template <class Layout, std::size_t M> struct Work<Layout, M, 0> {
  static constexpr std::size_t value = 0;
};

/**
 * @brief Stop before instantiating any masks for large matrices.
 *
 * Limit the automatic analysis to 32 rows on both hosts and Cortex-M.
 * Conventional mode keeps coordinate recursion up to the native word width.
 */
template <std::size_t M, class I, class R,
          bool Analyze =
              (M <= mask_word_bits &&
               (M <= 32 || !IndexRange::UseSharedTraversal<M, M, M>::value))>
struct DefaultMode {
  static constexpr SparseLUMode value = SparseLUMode::Shared;
};

template <std::size_t M, class I, class R> struct DefaultMode<M, I, R, true> {
  using Layout = Pattern<M, I, R, true>;
  static constexpr SparseLUMode value =
      IndexRange::UseSharedTraversal<M, M, M>::value &&
              Work<Layout, M, M>::value > IndexRange::MAX_FIXED_TRAVERSAL_WORK
          ? SparseLUMode::Shared
          : SparseLUMode::Pruned;
};

template <SparseLUMode Mode, std::size_t M, class I, class R>
struct SelectMode {
  static constexpr SparseLUMode value = Mode;
};

template <std::size_t M, class I, class R>
struct SelectMode<SparseLUMode::Automatic, M, I, R> {
#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_
  static constexpr SparseLUMode value = SparseLUMode::Loop;
#else
  static constexpr SparseLUMode value = DefaultMode<M, I, R>::value;
#endif
};

/** @brief Invoke pack expressions in increasing index order in C++11. */
inline void ordered(std::initializer_list<int>) {}

/** @brief Both triangular layouts include their diagonals. */
template <typename T, std::size_t M> struct Triangles {
  using Lower = decltype(create_LowerTriangularSparseMatrix<T, M, M>());
  using Upper = decltype(create_UpperTriangularSparseMatrix<T, M, M>());
  using LP = LowerTriangularCSRPointers<M, M>;
  using UP = UpperTriangularCSRPointers<M, M>;
};

/** @brief Avoid the nonempty triangular index generators for order zero. */
template <typename T> struct Triangles<T, 0> {
  using LP = CSRPointers<0>;
  using UP = LP;
  using Lower = CompiledSparseMatrix<T, 0, 0, CSRIndices<0>, LP>;
  using Upper = Lower;
};

} // namespace SparseLUDetail

/**
 * @brief Partial-pivoted LU for a real or complex square CompiledSparseMatrix.
 *
 * The two triangular CSR factors together store all entries of the working
 * matrix. L's unit diagonal is never exchanged. The input pattern is used to
 * remove impossible products, not to restrict where fill-in can be stored.
 * As with LUDecomposition, inputs and intermediate results must be finite.
 *
 * @tparam Input Square compiled CSR matrix, including its column and row types.
 * @tparam CACHE_INVERSE Retain safe diagonal reciprocals for repeated solves.
 * @tparam Mode Optional override of the configured traversal for comparisons.
 */
template <class Input, bool CACHE_INVERSE = false,
          SparseLUMode Mode = SparseLUMode::Automatic>
class CompiledSparseLU;

template <typename T, std::size_t M, class I, class R, bool CACHE_INVERSE,
          SparseLUMode Mode>
class CompiledSparseLU<CompiledSparseMatrix<T, M, M, I, R>, CACHE_INVERSE,
                       Mode> {
  using Triangles = SparseLUDetail::Triangles<T, M>;
  using Scalar = LUDetail::Scalar<T>;
  using Real = typename Scalar::Real;
  using Magnitude = typename Scalar::Magnitude;

public:
  /* Type */
  using Input = CompiledSparseMatrix<T, M, M, I, R>;
  using LType = typename Triangles::Lower;
  using UType = typename Triangles::Upper;

  static constexpr SparseLUMode mode =
      SparseLUDetail::SelectMode<Mode, M, I, R>::value;

private:
  using LP = typename Triangles::LP;
  using UP = typename Triangles::UP;
  using Range = SparseLUDetail::Traversal<mode == SparseLUMode::Loop>;
  using Fixed = std::integral_constant<bool, mode == SparseLUMode::Pruned ||
                                                 mode == SparseLUMode::Fixed>;
  static_assert(
      !Fixed::value || M <= SparseLUDetail::mask_word_bits,
      "Fixed sparse LU requires one bit per column. Use Shared mode.");
  using Layout = SparseLUDetail::Pattern<M, I, R, mode == SparseLUMode::Pruned>;
  template <std::size_t K> using Stage = SparseLUDetail::Stage<Layout, K>;
  template <std::size_t Mask>
  using Selected = typename SparseLUDetail::Indices<Mask>::type;
  template <std::size_t... J> using Pack = SparseLUDetail::IndexPack<J...>;
  template <bool Scaled> using Scales = std::array<Magnitude, Scaled ? M : 0>;

public:
  /* Constructor */
  /** @brief Starts with no valid factors and the default pivot threshold. */
  CompiledSparseLU() = default;

  /** @brief Initializes the triangular factors of a diagonal input. */
  CompiledSparseLU(const DiagMatrix<T, M> &A) { this->solve(A); }

  /* Get */
  /** @brief Borrows L until the next factorization or destruction. */
  const LType &get_L() const & { return this->L_; }
  const LType &get_L() const && = delete;

  /** @brief Borrows U until the next factorization or destruction. */
  const UType &get_U() const & { return this->U_; }
  const UType &get_U() const && = delete;

  /** @brief Returns the original row at each position in the factors. */
  Vector<std::size_t, M> get_pivot_indices() const {
    return this->pivot_index_;
  }

  /** @brief Returns the permutation matrix satisfying P A = L U. */
  Matrix<T, M, M> get_P() const {
    Matrix<T, M, M> result;
    Range::template each<M>(
        [&](std::size_t i) { result(i, this->pivot_index_[i]) = T(1); });
    return result;
  }

  /** @brief Reports whether the current factors are usable. */
  bool is_valid() const { return this->factor_valid_; }

  /** @brief Reports whether a pivot failed the magnitude test. */
  bool is_singular() const { return this->singular_; }

  /** @brief Reports replacement of a nonpositive division_min. */
  bool threshold_was_adjusted() const { return this->threshold_adjusted_; }

  /** @brief Returns the signed diagonal product, or zero on failure. */
  T get_determinant() const {
    if (!this->factor_valid_) {
      return T(0);
    }
    T product = this->odd_permutation_ ? T(-1) : T(1);
    Range::template each<M>(
        [&](std::size_t i) { product *= this->U_.values[UP::list[i]]; });
    return product;
  }

  /* Solve */
  /**
   * @brief Factors A directly from its CSR values using partial pivoting.
   * Only a previous factor passed back as input needs to be saved before reset.
   */
  void solve(const Input &A) {
    if (this->_aliases_factor(A)) {
      this->_factor<false>(Input(A));
    } else {
      this->_factor<false>(A);
    }
  }

  /** @brief Scores each pivot relative to its original row maximum. */
  void solve_scaled(const Input &A) {
    if (this->_aliases_factor(A)) {
      this->_factor<true>(Input(A));
    } else {
      this->_factor<true>(A);
    }
  }

  /**
   * @brief Accepts a dense input without applying the sparse input mask.
   * @param A Dense matrix supplied to a sparse-typed PythonNumpy solver.
   */
  void solve(const Matrix<T, M, M> &A) {
    this->_reset(false);
    Range::template each<M>([&](std::size_t i) {
      Range::template each<M>(
          [&](std::size_t j) { this->_store(i, j, A(i, j)); });
    });
    Scales<false> scales{};
    this->_runtime<false>(scales);
  }

  /** @brief Sets L and P to identity and checks each diagonal of U. */
  void solve(const DiagMatrix<T, M> &A) {
    this->_reset(false);
    Range::template each<M>([&](std::size_t i) {
      this->U_.values[UP::list[i]] = A[i];
      if (!Scalar::valid(A[i])) {
        this->factor_valid_ = false;
      } else if (Scalar::magnitude(A[i]) < this->division_min) {
        this->_reject();
      } else if (CACHE_INVERSE) {
        this->inverse_diagonal_[i] = Scalar::inverse(A[i]);
      }
    });
  }

  /** @brief Factors A and solves A x = b, returning zero on failure. */
  Vector<T, M> solve(const Input &A, const Vector<T, M> &b) {
    this->solve(A);
    return this->solve_rhs(b);
  }

  /** @brief Applies the retained row permutation and triangular factors. */
  Vector<T, M> solve_rhs(const Vector<T, M> &b) const {
    Vector<T, M> result;
    if (this->factor_valid_) {
      this->_substitute(b, result, Fixed{});
    }
    return result;
  }

  /**
   * @brief Corrects a solution using residuals from the original CSR input.
   *
   * A single row of scratch space preserves the dense summation order and
   * last-entry semantics for unsorted and repeated column indices.
   *
   * @tparam ResidualT Type used to accumulate each residual.
   * @param A Original matrix corresponding to the retained factors.
   * @param b Original right-hand side.
   * @param x Initial estimate, unchanged if the factorization is invalid.
   * @param corrections Number of correction passes.
   */
  template <typename ResidualT = T>
  Vector<T, M> refine(const Input &A, const Vector<T, M> &b, Vector<T, M> x,
                      std::size_t corrections) const {
    if (A.values.size() >= R::list[M]) {
      LURefinement::apply<ResidualT, Range>(*this, A, b, x, corrections);
    }
    return x;
  }

  /** @brief Expands consecutive corrections in order using fixed index packs.
   */
  template <std::size_t CORRECTIONS, typename ResidualT = T>
  Vector<T, M> refine(const Input &A, const Vector<T, M> &b,
                      const Vector<T, M> &x) const {
    Vector<T, M> result = x;
    if (A.values.size() >= R::list[M]) {
      LURefinement::apply<ResidualT, Range>(
          *this, A, b, result,
          std::integral_constant<std::size_t, CORRECTIONS>{});
    }
    return result;
  }

  /** @brief Factors, solves and performs the requested number of corrections.
   */
  template <typename ResidualT = T>
  Vector<T, M> solve_refined(const Input &A, const Vector<T, M> &b,
                             std::size_t corrections) {
    // Residuals must still see the original input after factorization.
    if (this->_aliases_factor(A)) {
      const Input saved(A);
      const auto x = this->solve(saved, b);
      return this->template refine<ResidualT>(saved, b, x, corrections);
    }
    const auto x = this->solve(A, b);
    return this->template refine<ResidualT>(A, b, x, corrections);
  }

  /** @brief Absolute pivot acceptance threshold, applied at factorization. */
  Real division_min = static_cast<Real>(DEFAULT_DIVISION_MIN_LU_DECOMPOSITION);

private:
  LType L_;
  UType U_;
  Vector<std::size_t, M> pivot_index_;
  std::array<T, CACHE_INVERSE ? M : 0> inverse_diagonal_{};
  bool factor_valid_ = false;
  bool singular_ = false;
  bool threshold_adjusted_ = false;
  bool odd_permutation_ = false;
  bool sparse_input_ = false;

  /** @brief Accesses a coordinate in the two triangular CSR value arrays. */
  T &_entry(std::size_t i, std::size_t j) {
    return i > j ? this->L_.values[LP::list[i] + j]
                 : this->U_.values[UP::list[i] + (j - i)];
  }

  /** @brief Checks inputs and factors outside the trailing products. */
  bool _check_factor(const T &value) {
    if (!Scalar::valid(value)) {
      this->factor_valid_ = false;
      return false;
    }
    return true;
  }

  /** @brief Rejects non-finite complex input, including non-pivot entries. */
  void _store(std::size_t i, std::size_t j, const T &value) {
    if (this->_check_factor(value)) {
      this->_entry(i, j) = value;
    }
  }

  /** @brief Rejects an out-of-range result before using it as a pivot. */
  Magnitude _candidate(const T &value) {
    return this->_check_factor(value) ? Scalar::magnitude(value) : Magnitude{};
  }

  /** @brief Clears every possible fill position before reusing the solver. */
  void _reset(bool sparse) {
    this->sparse_input_ = sparse;
    this->threshold_adjusted_ = !(this->division_min > Real(0));
    if (this->threshold_adjusted_) {
      this->division_min =
          static_cast<Real>(DEFAULT_DIVISION_MIN_LU_DECOMPOSITION);
    }
    this->factor_valid_ = true;
    this->singular_ = false;
    this->odd_permutation_ = false;
    std::fill(this->L_.values.begin(), this->L_.values.end(), T(0));
    std::fill(this->U_.values.begin(), this->U_.values.end(), T(0));
    Range::template each<M>([&](std::size_t i) {
      this->pivot_index_[i] = i;
      this->L_.values[LP::list[i] + i] = T(1);
    });
  }

  /** @brief Rejects the pivot without dividing by it. */
  void _reject() {
    this->singular_ = true;
    this->factor_valid_ = false;
  }

  /** @brief Detects a previous factor passed back as a triangular input. */
  bool _aliases_factor(const Input &A) const {
    return (std::is_same<Input, LType>::value &&
            static_cast<const void *>(&A) == &this->L_) ||
           (std::is_same<Input, UType>::value &&
            static_cast<const void *>(&A) == &this->U_);
  }

  /** @brief Initializes the selected factorization kernel from CSR storage. */
  template <bool Scaled> void _factor(const Input &A) {
    this->_reset(true);
    if (A.values.size() < R::list[M]) {
      this->factor_valid_ = false;
      return;
    }
    Scales<Scaled> scales{};
    this->_load<Scaled>(A, scales, Fixed{});
    this->_decompose<Scaled>(scales, Fixed{});
  }

  /** @brief Computes scores only after repeated coordinates have been resolved.
   */
  template <bool Scaled> void _scale(std::size_t i, Scales<Scaled> &scales) {
    if (Scaled) {
      Range::template each<M>([&](std::size_t j) {
        const Magnitude value = Scalar::magnitude(this->_entry(i, j));
        if (value > scales[i]) {
          scales[i] = value;
        }
      });
    }
  }

  /** @brief Copies CSR values to the work rows without a dense intermediate. */
  template <bool Scaled>
  void _load(const Input &A, Scales<Scaled> &scales, std::false_type) {
    Range::template each<M>([&](std::size_t i) {
      SparseLUDetail::visit_row<Range>(
          A, i, [&](std::size_t j, T v) { this->_store(i, j, v); });
      this->_scale<Scaled>(i, scales);
    });
  }

  /** @brief Scores one candidate, retaining the first row on ties. */
  template <bool Scaled>
  static Magnitude _score(Magnitude magnitude, std::size_t i,
                          const Scales<Scaled> &scales) {
    return Scaled
               ? (scales[i] > Magnitude{} ? magnitude / scales[i] : Magnitude{})
               : magnitude;
  }

  /** @brief Moves all row metadata once for an accepted exchange. */
  template <bool Scaled>
  void _exchange(std::size_t k, std::size_t p, Scales<Scaled> &scales) {
    Base::Utility::swap_value(this->pivot_index_[k], this->pivot_index_[p]);
    if (Scaled) {
      Base::Utility::swap_value(scales[k], scales[p]);
    }
    this->odd_permutation_ = !this->odd_permutation_;
  }

  /* Shared and loop traversals */
  /** @brief Exchanges the two lower prefixes, crossing span and upper tails. */
  void _swap_rows(std::size_t k, std::size_t p) {
    auto &l = this->L_.values;
    auto &u = this->U_.values;
    using Base::Utility::swap_value;
    Range::template span<M>(0, k, [&](std::size_t j) {
      swap_value(l[LP::list[k] + j], l[LP::list[p] + j]);
    });
    Range::template span<M>(k, p - k, [&](std::size_t j) {
      swap_value(u[UP::list[k] + (j - k)], l[LP::list[p] + j]);
    });
    Range::template span<M>(p, M - p, [&](std::size_t j) {
      swap_value(u[UP::list[k] + (j - k)], u[UP::list[p] + (j - p)]);
    });
  }

  /** @brief Updates one trailing row in two contiguous triangular spans. */
  void _update(std::size_t k, std::size_t i, T pivot, T inverse) {
    auto &l = this->L_.values;
    auto &u = this->U_.values;
    T &multiplier = l[LP::list[i] + k];
    if (mode != SparseLUMode::Loop && Scalar::zero(multiplier)) {
      return;
    }
    multiplier = Scalar::zero(inverse) ? Scalar::divide(multiplier, pivot)
                                       : multiplier * inverse;
    if (!this->_check_factor(multiplier)) {
      return;
    }
    const T factor = multiplier;
    Range::template span<M>(k + 1, i - k - 1, [&](std::size_t j) {
      l[LP::list[i] + j] -= factor * u[UP::list[k] + (j - k)];
    });
    Range::template span<M>(i, M - i, [&](std::size_t j) {
      u[UP::list[i] + (j - i)] -= factor * u[UP::list[k] + (j - k)];
    });
  }

  /** @brief Factors a general pattern using a bounded amount of template work.
   */
  template <bool Scaled> void _runtime(Scales<Scaled> &scales) {
    Range::template each<M>([&](std::size_t k) {
      if (!this->factor_valid_) {
        return;
      }
      std::size_t p = k;
      Magnitude magnitude = this->_candidate(this->U_.values[UP::list[k]]);
      Magnitude best = _score<Scaled>(magnitude, k, scales);
      Range::template span<M>(k + 1, M - k - 1, [&](std::size_t i) {
        const Magnitude value =
            this->_candidate(this->L_.values[LP::list[i] + k]);
        const Magnitude score = _score<Scaled>(value, i, scales);
        if (score > best) {
          p = i;
          best = score;
          magnitude = value;
        }
      });
      if (!this->factor_valid_) {
        return;
      }
      if (magnitude < this->division_min) {
        this->_reject();
        return;
      }
      if (p != k) {
        this->_swap_rows(k, p);
        this->_exchange<Scaled>(k, p, scales);
      }
      if (Is_Complex_Type<T>::value) {
        Range::template span<M>(1, M - k - 1, [&](std::size_t j) {
          this->_check_factor(this->U_.values[UP::list[k] + j]);
        });
        if (!this->factor_valid_) {
          return;
        }
      }
      const T pivot = this->U_.values[UP::list[k]];
      const T inverse = Scalar::inverse(pivot);
      if (CACHE_INVERSE) {
        this->inverse_diagonal_[k] = inverse;
      }
      if (M > 1) {
        Range::template span<M>(k + 1, M - k - 1, [&](std::size_t i) {
          this->_update(k, i, pivot, inverse);
        });
      }
    });
  }

  template <bool Scaled>
  void _decompose(Scales<Scaled> &scales, std::false_type) {
    this->_runtime<Scaled>(scales);
  }

  /* Fixed-coordinate traversal */
  /** @brief Resolves each input slot to one fixed lower or upper offset. */
  template <std::size_t Row, std::size_t... J>
  void _copy_row(const Input &A, Pack<J...>) {
    constexpr std::size_t first = R::list[Row];
    SparseLUDetail::ordered(
        {(this->_store(Row, I::list[first + J], A.values[first + J]), 0)...});
    static_cast<void>(first);
  }

  template <bool Scaled, std::size_t... Rows>
  void _copy(const Input &A, Scales<Scaled> &scales, Pack<Rows...>) {
    SparseLUDetail::ordered(
        {(this->_copy_row<Rows>(
              A, typename SparseLUDetail::MakeIndexPack<R::list[Rows + 1] -
                                                        R::list[Rows]>::type{}),
          this->_scale<Scaled>(Rows, scales), 0)...});
  }

  template <bool Scaled>
  void _load(const Input &A, Scales<Scaled> &scales, std::true_type) {
    this->_copy<Scaled>(A, scales, typename Layout::Rows{});
  }

  /** @brief The score is relative only for scaled pivot selection. */
  struct Pivot {
    std::size_t row;
    Magnitude magnitude;
    Magnitude score;
  };

  template <bool Scaled, std::size_t K, std::size_t Row>
  void _consider(Pivot &best, const Scales<Scaled> &scales) {
    const Magnitude magnitude =
        this->_candidate(this->L_.values[LP::list[Row] + K]);
    const Magnitude score = _score<Scaled>(magnitude, Row, scales);
    if (score > best.score) {
      best = Pivot{Row, magnitude, score};
    }
  }

  /** @brief Swaps only coordinates which may be occupied in either row. */
  template <std::size_t K, std::size_t P, std::size_t... J>
  void _swap_fixed(Pack<J...>) {
    SparseLUDetail::ordered(
        {(Base::Utility::swap_value(this->_entry(K, J), this->_entry(P, J)),
          0)...});
  }

  /** @brief Dispatches the runtime winner to its fixed-coordinate exchange. */
  template <bool Scaled, std::size_t K, std::size_t P>
  void _swap_if(std::size_t winner, Scales<Scaled> &scales) {
    if (winner == P) {
      constexpr std::size_t columns =
          Stage<K>::template Mask<K>::value | Stage<K>::template Mask<P>::value;
      this->_swap_fixed<K, P>(Selected<columns>{});
      this->_exchange<Scaled>(K, P, scales);
    }
  }

  /**
   * @brief Compares possible pivots in order, retaining row K on a zero tie.
   * A scaled score can underflow to zero even for a nonzero input.
   */
  template <bool Scaled, std::size_t K, std::size_t... Candidates>
  bool _pivot(Scales<Scaled> &scales, Pack<Candidates...>, std::false_type) {
    const Magnitude first = this->_candidate(this->U_.values[UP::list[K]]);
    Pivot best{K, first, _score<Scaled>(first, K, scales)};
    SparseLUDetail::ordered(
        {(this->_consider<Scaled, K, Candidates>(best, scales), 0)...});
    if (!this->factor_valid_) {
      return false;
    }
    if (best.magnitude < this->division_min) {
      this->_reject();
      return false;
    }
    SparseLUDetail::ordered(
        {(this->_swap_if<Scaled, K, Candidates>(best.row, scales), 0)...});
    return true;
  }

  /** @brief A single unscaled candidate requires only the acceptance test. */
  template <bool Scaled, std::size_t K, std::size_t P>
  bool _pivot(Scales<Scaled> &scales, Pack<P>, std::true_type) {
    const Magnitude value = this->_candidate(this->L_.values[LP::list[P] + K]);
    if (!this->factor_valid_) {
      return false;
    }
    if (value < this->division_min) {
      this->_reject();
      return false;
    }
    this->_swap_if<Scaled, K, P>(P, scales);
    return true;
  }

  /** @brief Expands the possible products of one multiplier and the pivot row.
   */
  template <std::size_t K, std::size_t Row, std::size_t... J>
  void _eliminate(T pivot, T inverse, Pack<J...>) {
    T &entry = this->L_.values[LP::list[Row] + K];
    entry =
        Scalar::zero(inverse) ? Scalar::divide(entry, pivot) : entry * inverse;
    if (!this->_check_factor(entry)) {
      return;
    }
    const T factor = entry;
    SparseLUDetail::ordered(
        {(this->_entry(Row, J) -= factor * this->U_.values[UP::list[K] + J - K],
          0)...});
    static_cast<void>(factor);
  }

  /** @brief Checks only the structurally possible entries above this pivot. */
  template <std::size_t K, std::size_t... J> void _check_upper(Pack<J...>) {
    SparseLUDetail::ordered(
        {(this->_check_factor(this->U_.values[UP::list[K] + J - K]), 0)...});
  }

  /** @brief Reuses the reciprocal across all structurally possible rows. */
  template <std::size_t K, std::size_t... Rows>
  void _eliminate_rows(Pack<Rows...>) {
    using Columns = Selected<Stage<K + 1>::updates>;
    if (Is_Complex_Type<T>::value) {
      this->_check_upper<K>(Columns{});
      if (!this->factor_valid_) {
        return;
      }
    }
    if (sizeof...(Rows) != 0 || CACHE_INVERSE) {
      const T pivot = this->U_.values[UP::list[K]];
      const T inverse = Scalar::inverse(pivot);
      if (CACHE_INVERSE) {
        this->inverse_diagonal_[K] = inverse;
      }
      SparseLUDetail::ordered(
          {(this->_eliminate<K, Rows>(pivot, inverse, Columns{}), 0)...});
    }
  }

  /** @brief Rejoins all accepted pivot paths before the trailing update. */
  template <bool Scaled, std::size_t K> void _step(Scales<Scaled> &scales) {
    using Next = Stage<K + 1>;
    constexpr std::size_t below =
        Next::candidates & ~SparseLUDetail::row_bit(K);
    using ForcedSwap =
        std::integral_constant<bool, !Scaled && below != 0 && !Next::multiple>;
    if (this->factor_valid_ &&
        this->_pivot<Scaled, K>(scales, Selected<below>{}, ForcedSwap{})) {
      this->_eliminate_rows<K>(Selected<Next::targets>{});
    }
  }

  /** @brief Visit fixed steps in order without duplicating later pivot paths.
   */
#ifdef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
  template <bool Scaled> void _steps(Scales<Scaled> &, Pack<>) {}

  template <bool Scaled, std::size_t K, std::size_t... Rest>
  void _steps(Scales<Scaled> &scales, Pack<K, Rest...>) {
    this->_step<Scaled, K>(scales);
    if (this->factor_valid_) {
      this->_steps<Scaled>(scales, Pack<Rest...>{});
    }
  }
#else
  template <bool Scaled, std::size_t... K>
  void _steps(Scales<Scaled> &scales, Pack<K...>) {
    SparseLUDetail::ordered({(this->_step<Scaled, K>(scales), 0)...});
  }
#endif

  template <bool Scaled>
  void _decompose(Scales<Scaled> &scales, std::true_type) {
    this->_steps<Scaled>(scales, typename Layout::Rows{});
  }

  /* Triangular substitution */
  /** @brief Uses a cached reciprocal only if safe when the factors were built.
   */
  T _divide(T value, std::size_t i) const {
    if (CACHE_INVERSE && !Scalar::zero(this->inverse_diagonal_[i])) {
      return value * this->inverse_diagonal_[i];
    }
    return Scalar::divide(value, this->U_.values[UP::list[i]]);
  }

  /** @brief Applies full triangular spans to large or dense inputs. */
  void _substitute(const Vector<T, M> &b, Vector<T, M> &x,
                   std::false_type) const {
    Range::template each<M>([&](std::size_t i) {
      T value = b[this->pivot_index_[i]];
      Range::template span<M>(0, i, [&](std::size_t j) {
        value -= this->L_.values[LP::list[i] + j] * x[j];
      });
      x[i] = value;
    });
    Range::template each<M>([&](std::size_t offset) {
      const std::size_t i = M - 1 - offset;
      T value = x[i];
      Range::template span<M>(i + 1, M - i - 1, [&](std::size_t j) {
        value -= this->U_.values[UP::list[i] + (j - i)] * x[j];
      });
      x[i] = this->_divide(value, i);
    });
  }

  /** @brief Forward substitution with the possible lower entries of row Row. */
  template <std::size_t Row, std::size_t... J>
  void _forward(const Vector<T, M> &b, Vector<T, M> &x, Pack<J...>) const {
    T value = b[this->pivot_index_[Row]];
    SparseLUDetail::ordered(
        {(value -= this->L_.values[LP::list[Row] + J] * x[J], 0)...});
    x[Row] = value;
  }

  /** @brief Back substitution with the possible upper entries of row Row. */
  template <std::size_t Row, std::size_t... J>
  void _backward(Vector<T, M> &x, Pack<J...>) const {
    T value = x[Row];
    SparseLUDetail::ordered(
        {(value -= this->U_.values[UP::list[Row] + (J - Row)] * x[J], 0)...});
    x[Row] = this->_divide(value, Row);
  }

  template <std::size_t... Rows>
  void _solve_rows(const Vector<T, M> &b, Vector<T, M> &x,
                   Pack<Rows...>) const {
    using Final = Stage<M>;
    SparseLUDetail::ordered(
        {(this->_forward<Rows>(b, x,
                               Selected<Final::template Mask<Rows>::value &
                                        SparseLUDetail::prefix(Rows)>{}),
          0)...});
    SparseLUDetail::ordered(
        {(this->_backward<M - 1 - Rows>(
              x, Selected<Final::template Mask<M - 1 - Rows>::value &
                          ~SparseLUDetail::prefix(M - Rows)>{}),
          0)...});
  }

  void _substitute(const Vector<T, M> &b, Vector<T, M> &x,
                   std::true_type) const {
    if (this->sparse_input_) {
      this->_solve_rows(b, x, typename Layout::Rows{});
    } else {
      this->_substitute(b, x, std::false_type{});
    }
  }
};

} // namespace Matrix
} // namespace Base

#endif // BASE_MATRIX_LU_DECOMPOSITION_HPP_
