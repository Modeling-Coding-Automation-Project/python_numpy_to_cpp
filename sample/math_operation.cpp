/**
 * @file math_operation.cpp
 * @brief Demonstrates element-wise math, differences, cumulative sums, extrema
 * indices, linear interpolation and convolution. The inputs match the Python sample.
 */
#include <iomanip>
#include <iostream>
#include <limits>

#include "python_numpy.hpp"

using namespace PythonNumpy;

template <typename MatrixType>
void print_matrix(const char *label, const MatrixType &matrix) {
  std::cout << label << " =\n";
  for (std::size_t i = 0; i < matrix.rows(); ++i) {
    for (std::size_t j = 0; j < matrix.cols(); ++j) {
      if (j > 0) {
        std::cout << " ";
      }
      // Promote byte-valued masks so they display as 0 or 1.
      std::cout << +matrix(i, j);
    }
    std::cout << "\n";
  }
}

int main() {
  std::cout << std::fixed << std::setprecision(5);

  /* Element-wise functions */
  const auto x = make_DenseMatrix<1, 3>(-0.5, 0.0, 0.5);
  const auto positive = make_DenseMatrix<1, 3>(0.25, 0.5, 1.0);
  print_matrix("abs", abs(x));
  print_matrix("fmod", fmod(x, 0.375));
  print_matrix("sqrt", sqrt(positive));
  print_matrix("pow", pow(positive, 2.0));
  print_matrix("exp", exp(x));
  print_matrix("exp2", exp2(x));
  print_matrix("log", log(positive));
  print_matrix("log2", log2(positive));
  print_matrix("log10", log10(positive));

  /* Trigonometric and hyperbolic functions */
  print_matrix("sin", sin(x));
  print_matrix("cos", cos(x));
  print_matrix("tan", tan(x));
  print_matrix("asin", asin(x));
  print_matrix("acos", acos(x));
  print_matrix("atan", atan(x));
  print_matrix("atan2", atan2(x, positive));
  print_matrix("sinh", sinh(x));
  print_matrix("cosh", cosh(x));
  print_matrix("tanh", tanh(x));

  /* Classify finite values, infinities and NaN */
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const auto readings = make_DenseMatrix<1, 4>(0.5, inf, -inf, nan);
  print_matrix("isfinite", isfinite(readings));
  print_matrix("isinf", isinf(readings));
  print_matrix("isnan", isnan(readings));

  /* Clip values and compute differences and sums along each axis */
  const auto data = make_DenseMatrix<2, 3>(-1, 1, 3, 2, 6, 9);
  print_matrix("data", data);
  print_matrix("clip", clip(data, 0, 5));
  print_matrix("diff", diff(data));
  print_matrix("diff_axis0", diff_axis0(data));
  // cumsum reads rows in order and returns a column vector.
  print_matrix("cumsum", cumsum(data));
  print_matrix("cumsum_axis0", cumsum_axis0(data));
  print_matrix("cumsum_axis1", cumsum_axis1(data));

  /* Find the first maximum and minimum in row-major order and along each axis. */
  const auto scores = make_DenseMatrix<2, 3>(4, 9, -2, 9, -2, 9);
  print_matrix("scores", scores);
  std::cout << "argmax = " << argmax(scores) << "\n";
  std::cout << "argmin = " << argmin(scores) << "\n";
  print_matrix("argmax_axis0", argmax_axis0(scores));
  print_matrix("argmin_axis0", argmin_axis0(scores));
  print_matrix("argmax_axis1", argmax_axis1(scores));
  print_matrix("argmin_axis1", argmin_axis1(scores));

  /* Linear interpolation on unevenly spaced sample points */
  const auto xp = make_DenseMatrix<1, 3>(0.0, 2.0, 5.0);
  const auto fp = make_DenseMatrix<1, 3>(10.0, 14.0, 8.0);
  const auto query = make_DenseMatrix<2, 3>(-1.0, 1.0, 2.0, 3.5, 5.0, 6.0);
  print_matrix("interp", interp(query, xp, fp));

  /* One-dimensional convolution */
  const auto signal = make_DenseMatrix<1, 5>(1.0, 2.0, 3.0, 4.0, 5.0);
  const auto kernel = make_DenseMatrix<1, 3>(1.0, 1.0, 1.0);
  print_matrix("convolve_full", convolve_full(signal, kernel));
  print_matrix("convolve_same", convolve_same(signal, kernel));
  print_matrix("convolve_valid", convolve_valid(signal, kernel));

  return 0;
}
