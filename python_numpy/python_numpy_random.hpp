/**
 * @file python_numpy_random.hpp
 * @brief Reproducible scalar and fixed-shape random sampling for C++11.
 */
#ifndef PYTHON_NUMPY_RANDOM_HPP_
#define PYTHON_NUMPY_RANDOM_HPP_

#include "python_numpy_base_simplification.hpp"
#include "python_numpy_math.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

namespace PythonNumpy {

namespace RandomDetail {

/**
 * @brief Selects the requested sample precision independently of parameter
 * types, so integer distribution parameters also use the default double.
 */
template <class T> struct Real {
  static_assert(std::is_same<T, float>::value || std::is_same<T, double>::value,
                "random floating-point samples require float or double.");
  using type = T;
};

/** @brief Returns the largest binary32 value strictly below a finite bound. */
inline float predecessor(float x) {
  if (x == 0.0f) {
    return -std::numeric_limits<float>::denorm_min();
  }
  const auto bits = Base::Math::bitcast_u32(x);
  return Base::Math::bitcast_f32(x > 0.0f ? bits - 1u : bits + 1u);
}

/** @brief Returns the largest binary64 value strictly below a finite bound. */
inline double predecessor(double x) {
  if (x == 0.0) {
    return -std::numeric_limits<double>::denorm_min();
  }
  const auto bits = Base::Math::bitcast_u64(x);
  return Base::Math::bitcast_f64(x > 0.0 ? bits - 1u : bits + 1u);
}

} // namespace RandomDetail

/**
 * @brief NumPy-style generator using a fixed-stream PCG-XSH-RR 64/32 engine.
 *
 * Each object owns its state and its two cached normal samples. Copying a
 * generator copies its position in the stream. Matrix draws consume samples
 * in row-major order.
 */
class Random_Generator {
  static constexpr std::uint64_t multiplier = UINT64_C(6364136223846793005);
  static constexpr std::uint64_t increment = 109u; // PCG stream selector 54.
  std::uint64_t state_;
  double spare_double_ = 0.0;
  float spare_float_ = 0.0f;
  bool has_double_ = false;
  bool has_float_ = false;

  /** @brief Advances the 64-bit LCG and permutes the old state to 32 bits. */
  std::uint32_t next32() {
    const std::uint64_t old = state_;
    state_ = old * multiplier + increment;
    const auto bits = static_cast<std::uint32_t>(((old >> 18u) ^ old) >> 27u);
    const auto turn = static_cast<std::uint32_t>(old >> 59u);
    return (bits >> turn) | (bits << ((32u - turn) & 31u));
  }

  /**
   * @brief Draws an unbiased offset in [0, bound) using multiply and reject.
   * @param bound Interval width. Zero encodes the full 32-bit range.
   * @return Zero without consuming a word for a singleton interval.
   */
  std::uint32_t bounded(std::uint32_t bound) {
    if (bound == 0u) {
      return next32();
    }
    if (bound == 1u) {
      return 0u;
    }
    std::uint64_t product = static_cast<std::uint64_t>(next32()) * bound;
    if (static_cast<std::uint32_t>(product) < bound) {
      const auto threshold = (std::uint32_t(0) - bound) % bound;
      for (; static_cast<std::uint32_t>(product) < threshold;) {
        product = static_cast<std::uint64_t>(next32()) * bound;
      }
    }
    return static_cast<std::uint32_t>(product >> 32u);
  }

  /** @brief Uses one random word to select one of 2^24 binary32 fractions. */
  float unit(float) { return static_cast<float>(next32() >> 8u) / 16777216.0f; }

  /** @brief Combines 27 and 26 random bits into one binary64 fraction. */
  double unit(double) {
    const auto high = next32() >> 5u;
    const auto low = next32() >> 6u;
    return (static_cast<double>(high) * 67108864.0 + static_cast<double>(low)) /
           9007199254740992.0;
  }

  /**
   * @brief Draws two independent standard normals using Marsaglia's polar
   * transform. The second sample is saved for the next draw of this type.
   */
  template <class T> T polar(T &spare, bool &available) {
    if (available) {
      available = false;
      return spare;
    }
    // Each trial advances the full-period 64-bit PCG state by two words for
    // float or four for double. This bounds the number of distinct trial
    // starts.
    constexpr std::uint64_t max_trials =
        std::uint64_t{1} << (std::is_same<T, float>::value ? 63 : 62);
    for (std::uint64_t trial = 0; trial < max_trials; ++trial) {
      const T x = 2 * unit(T{}) - 1;
      const T y = 2 * unit(T{}) - 1;
      const T radius = x * x + y * y;
      if (radius > 0 && radius < 1) {
        const T factor = Base::Math::sqrt(
            -2 * Base::Math::log_maclaurin_expansion_with_table(radius) /
                radius,
            T(0));
        spare = y * factor;
        available = true;
        return x * factor;
      }
    }
    // Unreachable for this PCG stream: every trial-start cycle accepts a pair.
    return std::numeric_limits<T>::quiet_NaN();
  }

  /** @brief Uses the single-precision polar transform and cache. */
  float gaussian(float) { return polar(spare_float_, has_float_); }
  /** @brief Uses the double-precision polar transform and cache. */
  double gaussian(double) { return polar(spare_double_, has_double_); }

  /** @brief Fills an existing matrix in C order using bounded index packs. */
  template <class T, std::size_t Rows, std::size_t Cols, class Draw>
  static void fill(DenseMatrix_Type<T, Rows, Cols> &out, const Draw &draw) {
    Base::Matrix::IndexRange::apply<Rows>([&](std::size_t row) {
      Base::Matrix::IndexRange::apply<Cols>(
          [&](std::size_t col) { out.matrix.data[col][row] = draw(); });
    });
  }

  /** @brief Creates a fixed-shape result from the same draws as scalar calls.
   */
  template <class T, std::size_t Rows, std::size_t Cols, class Draw>
  static DenseMatrix_Type<T, Rows, Cols> generate(const Draw &draw) {
    DenseMatrix_Type<T, Rows, Cols> out;
    fill(out, draw);
    return out;
  }

public:
  /**
   * @brief Initializes PCG32 with the supplied 64-bit seed and stream 54.
   * @param seed Seed zero by default for reproducible startup on a target
   * without an entropy source.
   */
  explicit Random_Generator(std::uint64_t seed = 0)
      : state_((seed + increment) * multiplier + increment) {}

  /** @brief Returns a uniform float or double in [0, 1). */
  template <class T = double> T random() {
    return unit(typename RandomDetail::Real<T>::type{});
  }

  /** @brief Returns independent uniform draws of shape Rows by Cols. */
  template <std::size_t Rows, std::size_t Cols = 1, class T = double>
  DenseMatrix_Type<T, Rows, Cols> random() {
    return generate<T, Rows, Cols>([this]() { return random<T>(); });
  }

  /** @brief Writes uniform draws into an existing dense result buffer. */
  template <class T, std::size_t Rows, std::size_t Cols>
  void random(DenseMatrix_Type<T, Rows, Cols> &out) {
    fill(out, [this]() { return random<T>(); });
  }

  /**
   * @brief Draws uniformly from the half-open interval [low, high).
   * @return The bound for a singleton interval, or NaN for reversed or
   * nonfinite bounds. These cases do not consume a random word.
   */
  template <class T = double>
  T uniform(typename RandomDetail::Real<T>::type low = 0,
            typename RandomDetail::Real<T>::type high = 1) {
    if (!PythonNumpy::isfinite(low) || !PythonNumpy::isfinite(high) ||
        high < low) {
      return std::numeric_limits<T>::quiet_NaN();
    }
    if (low == high) {
      return low;
    }
    const T u = random<T>();
    // Opposite signs can make high-low overflow for finite endpoints.
    const T value =
        low < 0 && high > 0 ? low * (1 - u) + high * u : low + (high - low) * u;
    return value < high ? value : RandomDetail::predecessor(high);
  }

  /** @brief Returns independent uniform draws in [low, high) in C order. */
  template <std::size_t Rows, std::size_t Cols = 1, class T = double>
  DenseMatrix_Type<T, Rows, Cols>
  uniform(typename RandomDetail::Real<T>::type low = 0,
          typename RandomDetail::Real<T>::type high = 1) {
    return generate<T, Rows, Cols>([&]() { return uniform<T>(low, high); });
  }

  /** @brief Draws an integer in [0, high), or returns zero if high <= 0. */
  std::int32_t integers(std::int32_t high) { return integers(0, high); }

  /**
   * @brief Draws an unbiased signed 32-bit integer between two bounds.
   * @param low Inclusive lower bound.
   * @param high Exclusive upper bound, or inclusive if endpoint is true.
   * @param endpoint Whether to include high.
   * @return The draw, or low without consuming state for an empty or
   * singleton interval.
   */
  std::int32_t integers(std::int32_t low, std::int32_t high,
                        bool endpoint = false) {
    if (high <= low) {
      return low;
    }
    const std::uint32_t width = static_cast<std::uint32_t>(high) -
                                static_cast<std::uint32_t>(low) +
                                static_cast<std::uint32_t>(endpoint);
    return static_cast<std::int32_t>(static_cast<std::int64_t>(low) +
                                     bounded(width));
  }

  /** @brief Returns a fixed matrix of integer draws in [0, high). */
  template <std::size_t Rows, std::size_t Cols = 1>
  DenseMatrix_Type<std::int32_t, Rows, Cols> integers(std::int32_t high) {
    return integers<Rows, Cols>(0, high);
  }

  /** @brief Returns a fixed matrix of integer draws with optional closed end.
   */
  template <std::size_t Rows, std::size_t Cols = 1>
  DenseMatrix_Type<std::int32_t, Rows, Cols>
  integers(std::int32_t low, std::int32_t high, bool endpoint = false) {
    return generate<std::int32_t, Rows, Cols>(
        [&]() { return integers(low, high, endpoint); });
  }

  /** @brief Draws a normal variate with mean zero and standard deviation one.
   */
  template <class T = double> T standard_normal() {
    return gaussian(typename RandomDetail::Real<T>::type{});
  }

  /** @brief Returns a matrix of standard normal draws in row-major order. */
  template <std::size_t Rows, std::size_t Cols = 1, class T = double>
  DenseMatrix_Type<T, Rows, Cols> standard_normal() {
    return generate<T, Rows, Cols>([this]() { return standard_normal<T>(); });
  }

  /** @brief Writes standard normals into an existing dense result buffer. */
  template <class T, std::size_t Rows, std::size_t Cols>
  void standard_normal(DenseMatrix_Type<T, Rows, Cols> &out) {
    fill(out, [this]() { return standard_normal<T>(); });
  }

  /**
   * @brief Draws a normal variate of mean loc and standard deviation scale.
   * @return loc for scale zero, or NaN for negative scale or nonfinite
   * parameters. These cases leave the stream and cached normals untouched.
   */
  template <class T = double>
  T normal(typename RandomDetail::Real<T>::type loc = 0,
           typename RandomDetail::Real<T>::type scale = 1) {
    if (!PythonNumpy::isfinite(loc) || !PythonNumpy::isfinite(scale) ||
        scale < 0) {
      return std::numeric_limits<T>::quiet_NaN();
    }
    return scale == 0 ? loc : loc + scale * standard_normal<T>();
  }

  /** @brief Returns a matrix of independent normal draws in C order. */
  template <std::size_t Rows, std::size_t Cols = 1, class T = double>
  DenseMatrix_Type<T, Rows, Cols>
  normal(typename RandomDetail::Real<T>::type loc = 0,
         typename RandomDetail::Real<T>::type scale = 1) {
    return generate<T, Rows, Cols>([&]() { return normal<T>(loc, scale); });
  }

  /** @brief Draws a unit-scale exponential variate by inverse transformation.
   */
  template <class T = double> T standard_exponential() {
    const T u = random<T>();
    return u == 0 ? T(0)
                  : -Base::Math::log_maclaurin_expansion_with_table(1 - u);
  }

  /** @brief Returns a matrix of unit-scale exponential draws in C order. */
  template <std::size_t Rows, std::size_t Cols = 1, class T = double>
  DenseMatrix_Type<T, Rows, Cols> standard_exponential() {
    return generate<T, Rows, Cols>(
        [this]() { return standard_exponential<T>(); });
  }

  /**
   * @brief Draws an exponential variate with the given mean (scale).
   * @return Zero for scale zero, or NaN for negative or nonfinite scale.
   * These cases do not consume state.
   */
  template <class T = double>
  T exponential(typename RandomDetail::Real<T>::type scale = 1) {
    if (!PythonNumpy::isfinite(scale) || scale < 0) {
      return std::numeric_limits<T>::quiet_NaN();
    }
    return scale == 0 ? T(0) : scale * standard_exponential<T>();
  }

  /** @brief Returns a matrix of exponential draws with the given scale. */
  template <std::size_t Rows, std::size_t Cols = 1, class T = double>
  DenseMatrix_Type<T, Rows, Cols>
  exponential(typename RandomDetail::Real<T>::type scale = 1) {
    return generate<T, Rows, Cols>([&]() { return exponential<T>(scale); });
  }

  /**
   * @brief Draws uniform bytes, consuming each 32-bit word least-significant
   * byte first. A partial final word is discarded.
   * @tparam N Number of bytes in the returned fixed array.
   */
  template <std::size_t N> std::array<std::uint8_t, N> bytes() {
    std::array<std::uint8_t, N> out{};
    Base::Matrix::IndexRange::apply<N / 4>(
        [&](std::size_t block) { byte_block<4>(out.data() + 4 * block); });
    Base::Matrix::IndexRange::apply<(N % 4 != 0 ? 1 : 0)>(
        [&](std::size_t) { byte_block<N % 4>(out.data() + (N - N % 4)); });
    return out;
  }

  /** @brief Selects a uniform integer from [0, high), as in choice(high). */
  std::int32_t choice(std::int32_t high) { return integers(high); }

  /** @brief Samples integer population indices with replacement in row-major
   * order. */
  template <std::size_t Rows, std::size_t Cols = 1>
  DenseMatrix_Type<std::int32_t, Rows, Cols> choice(std::int32_t high) {
    return integers<Rows, Cols>(high);
  }

  /** @brief Selects one equally likely element of a nonempty fixed array. */
  template <class T, std::size_t N> T choice(const std::array<T, N> &a) {
    static_assert(N > 0, "choice requires a nonempty population");
    return a[population_index<N>()];
  }

  /** @brief Samples a fixed array with replacement into a dense matrix. */
  template <std::size_t Rows, std::size_t Cols = 1, class T, std::size_t N>
  DenseMatrix_Type<T, Rows, Cols> choice(const std::array<T, N> &a) {
    static_assert(N > 0 || Rows == 0 || Cols == 0,
                  "choice requires a population for a nonempty result");
    return generate<T, Rows, Cols>([&]() { return a[population_index<N>()]; });
  }

  /**
   * @brief Samples complete rows of a dense matrix with replacement (axis 0).
   * @tparam Count Number of independently selected rows; defaults to one.
   * @return Dense matrix with Count rows and the original number of columns.
   */
  template <std::size_t Count = 1, class T, std::size_t Rows, std::size_t Cols>
  DenseMatrix_Type<T, Count, Cols>
  choice(const Matrix<DefDense, T, Rows, Cols> &a) {
    static_assert(Rows > 0 || Count == 0,
                  "choice requires a nonempty row axis");
    DenseMatrix_Type<T, Count, Cols> out;
    Base::Matrix::IndexRange::apply<Count>([&](std::size_t i) {
      const std::size_t row = population_index<Rows>();
      Base::Matrix::IndexRange::apply<Cols>([&](std::size_t j) {
        out.matrix.data[j][i] = a.matrix.data[j][row];
      });
    });
    return out;
  }

  /**
   * @brief Samples Count distinct positions of a fixed array in random order.
   * The reservoir occupies only the result array. Equal input values can
   * occur more than once if they came from different positions.
   */
  template <std::size_t Count, class T, std::size_t N>
  std::array<T, Count> choice_without_replacement(const std::array<T, N> &a) {
    static_assert(Count <= N,
                  "sample exceeds the population without replacement");
    static_assert(N <= (std::numeric_limits<std::uint32_t>::max)(),
                  "population exceeds the generator's 32-bit index range");
    std::array<T, Count> out{};
    Base::Matrix::IndexRange::apply<Count>(
        [&](std::size_t i) { out[i] = a[i]; });
    Base::Matrix::IndexRange::apply<(Count > 0 && Count < N ? N - Count : 0)>(
        [&](std::size_t offset) {
          const std::size_t i = Count + offset;
          const auto j = bounded(static_cast<std::uint32_t>(i + 1));
          if (j < Count) {
            out[j] = a[i];
          }
        });
    shuffle(out);
    return out;
  }

  /** @brief Shuffles a fixed array in place with the Fisher-Yates algorithm. */
  template <class T, std::size_t N> void shuffle(std::array<T, N> &a) {
    shuffle_positions<N>(
        [&](std::size_t i, std::size_t j) { std::swap(a[i], a[j]); });
  }

  /** @brief Shuffles the rows of a dense matrix together, matching axis 0. */
  template <class T, std::size_t Rows, std::size_t Cols>
  void shuffle(Matrix<DefDense, T, Rows, Cols> &a) {
    shuffle_positions<Rows>([&](std::size_t i, std::size_t j) {
      Base::Matrix::IndexRange::apply<Cols>([&](std::size_t col) {
        auto &column = a.matrix.data[col];
        const T saved = column[i];
        column[i] = column[j];
        column[j] = saved;
      });
    });
  }

  /** @brief Returns the elements of a fixed array in a random order. */
  template <class T, std::size_t N>
  std::array<T, N> permutation(std::array<T, N> a) {
    shuffle(a);
    return a;
  }

  /** @brief Returns a copy of a dense matrix with its rows in random order. */
  template <class T, std::size_t Rows, std::size_t Cols>
  DenseMatrix_Type<T, Rows, Cols>
  permutation(Matrix<DefDense, T, Rows, Cols> a) {
    shuffle(a);
    return a;
  }

  /** @brief Returns a uniformly shuffled sequence of indices from zero to N-1.
   */
  template <std::size_t N> std::array<std::size_t, N> permutation() {
    std::array<std::size_t, N> indices{};
    Base::Matrix::IndexRange::apply<N>([&](std::size_t i) { indices[i] = i; });
    shuffle(indices);
    return indices;
  }

  /** @brief Draws a Laplace variate with location loc and nonnegative scale. */
  template <class T = double>
  T laplace(typename RandomDetail::Real<T>::type loc = 0,
            typename RandomDetail::Real<T>::type scale = 1) {
    if (!PythonNumpy::isfinite(loc) || !PythonNumpy::isfinite(scale) ||
        scale < T(0)) {
      return std::numeric_limits<T>::quiet_NaN();
    }
    if (scale == T(0)) {
      return loc;
    }
    const T magnitude = scale * standard_exponential<T>();
    return (next32() & 1u) ? loc + magnitude : loc - magnitude;
  }

  /** @brief Fills a fixed-size matrix with independent Laplace variates. */
  template <std::size_t Rows, std::size_t Cols = 1, class T = double>
  DenseMatrix_Type<T, Rows, Cols>
  laplace(typename RandomDetail::Real<T>::type loc = 0,
          typename RandomDetail::Real<T>::type scale = 1) {
    return generate<T, Rows, Cols>([&]() { return laplace<T>(loc, scale); });
  }

  /** @brief Draws a Rayleigh variate with nonnegative scale. */
  template <class T = double>
  T rayleigh(typename RandomDetail::Real<T>::type scale = 1) {
    if (!PythonNumpy::isfinite(scale) || scale < T(0)) {
      return std::numeric_limits<T>::quiet_NaN();
    }
    if (scale == T(0)) {
      return T(0);
    }
    const T e = standard_exponential<T>();
    return e == T(0) ? T(0) : scale * Base::Math::sqrt(T(2) * e, T(0));
  }

  /** @brief Fills a fixed-size matrix with independent Rayleigh variates. */
  template <std::size_t Rows, std::size_t Cols = 1, class T = double>
  DenseMatrix_Type<T, Rows, Cols>
  rayleigh(typename RandomDetail::Real<T>::type scale = 1) {
    return generate<T, Rows, Cols>([&]() { return rayleigh<T>(scale); });
  }

  /**
   * @brief Draws from a triangular distribution on [left, right] with its
   * peak at mode. Requires finite left <= mode <= right and left < right.
   */
  template <class T = double>
  T triangular(typename RandomDetail::Real<T>::type left,
               typename RandomDetail::Real<T>::type mode,
               typename RandomDetail::Real<T>::type right) {
    if (!PythonNumpy::isfinite(left) || !PythonNumpy::isfinite(mode) ||
        !PythonNumpy::isfinite(right) || !(left < right) || mode < left ||
        right < mode) {
      return std::numeric_limits<T>::quiet_NaN();
    }
    // Half-scale only when the full interval would overflow.
    const bool wide =
        left < T(0) && right >= (std::numeric_limits<T>::max)() + left;
    const T split =
        wide ? (mode / T(2) - left / T(2)) / (right / T(2) - left / T(2))
             : (mode - left) / (right - left);
    const T u = random<T>();
    if (u == T(0)) {
      return left;
    }
    if (u < split) {
      return interpolate(left, mode, Base::Math::sqrt(u / split, T(0)));
    }
    return interpolate(right, mode,
                       Base::Math::sqrt((T(1) - u) / (T(1) - split), T(0)));
  }

  /** @brief Fills a fixed-size matrix with independent triangular variates. */
  template <std::size_t Rows, std::size_t Cols = 1, class T = double>
  DenseMatrix_Type<T, Rows, Cols>
  triangular(typename RandomDetail::Real<T>::type left,
             typename RandomDetail::Real<T>::type mode,
             typename RandomDetail::Real<T>::type right) {
    return generate<T, Rows, Cols>(
        [&]() { return triangular<T>(left, mode, right); });
  }

private:
  /** @brief Writes up to four low bytes of one PCG word to the output. */
  template <std::size_t Count> void byte_block(std::uint8_t *out) {
    const auto word = next32();
    Base::Matrix::IndexRange::apply<Count>([&](std::size_t i) {
      out[i] = static_cast<std::uint8_t>(word >> (8 * i));
    });
  }

  /** @brief Draws a valid population index, preserving the stream for a
   * singleton. */
  template <std::size_t N> std::size_t population_index() {
    static_assert(N <= (std::numeric_limits<std::uint32_t>::max)(),
                  "population exceeds the generator's 32-bit index range");
    return N <= 1 ? 0 : bounded(static_cast<std::uint32_t>(N));
  }

  /** @brief Generates the swaps of a Fisher-Yates permutation in descending
   * order. */
  template <std::size_t N, class Swap>
  void shuffle_positions(const Swap &swap) {
    static_assert(N <= (std::numeric_limits<std::uint32_t>::max)(),
                  "population exceeds the generator's 32-bit index range");
    Base::Matrix::IndexRange::apply<(N > 1 ? N - 1 : 0)>(
        [&](std::size_t offset) {
          const std::size_t i = N - 1 - offset;
          const auto j = bounded(static_cast<std::uint32_t>(i + 1));
          if (i != j) {
            swap(i, j);
          }
        });
  }

  /** @brief Interpolates finite endpoints without overflowing their difference.
   */
  template <class T> static T interpolate(T a, T b, T t) {
    if (t <= T(0)) {
      return a;
    }
    if (t >= T(1)) {
      return b;
    }
    if ((a < T(0)) != (b < T(0))) {
      return (T(1) - t) * a + t * b;
    }
    return t < T(0.5) ? a + t * (b - a) : b + (T(1) - t) * (a - b);
  }
};

/** @brief Constructs an independent generator with an explicit or default seed.
 */
inline Random_Generator default_rng(std::uint64_t seed = 0) {
  return Random_Generator(seed);
}

} // namespace PythonNumpy

#endif // PYTHON_NUMPY_RANDOM_HPP_
