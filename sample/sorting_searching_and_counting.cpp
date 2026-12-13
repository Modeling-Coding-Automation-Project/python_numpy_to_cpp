/**
 * @file sorting_searching_and_counting.cpp
 * @brief Sorts fixed-size data and finds, selects and counts matching entries.
 */
#include "python_numpy.hpp"

#include <cstddef>
#include <iostream>
#include <limits>

using namespace PythonNumpy;

/** @brief Prints a matrix in the same row order as the NumPy sample. */
template <class MatrixType>
void print_matrix(const char *label, const MatrixType &matrix) {
  std::cout << label << " =\n";
  for (std::size_t i = 0; i < matrix.rows(); ++i) {
    for (std::size_t j = 0; j < matrix.cols(); ++j) {
      if (j > 0) {
        std::cout << ' ';
      }
      std::cout << matrix(i, j);
    }
    std::cout << '\n';
  }
}

/** @brief Prints only the valid entries in a fixed-capacity result. */
template <class Array>
void print_entries(const char *label, const Array &entries, std::size_t count) {
  std::cout << label << " =";
  for (std::size_t i = 0; i < count; ++i) {
    std::cout << ' ' << entries[i];
  }
  std::cout << '\n';
}

int main() {
  // Sort each row, keeping the original positions of tied values in argsort.
  const auto a = make_DenseMatrix<2, 4>(3, 0, 2, 3, 0, -1, 4, 0);
  print_matrix("a", a);
  print_matrix("sort", sort(a));
  print_matrix("argsort", argsort(a));
  print_matrix("sort_axis0", sort_axis0(a));
  auto ordered = a;
  ordered.sort();
  print_matrix("in place", ordered);

  // The last key is primary. Break ties within each group using the score.
  const auto score = make_DenseMatrix<1, 4>(8, 4, 3, 4);
  const auto group = make_DenseMatrix<1, 4>(2, 1, 2, 1);
  print_matrix("lexsort", lexsort(score, group));
  using Z = Complex<double>;
  const auto z = make_DenseMatrix<1, 3>(Z(2, 1), Z(1, 3), Z(1, -2));
  const auto ordered_z = sort_complex(z);
  print_matrix("sort_complex real", ordered_z.real());
  print_matrix("sort_complex imag", ordered_z.imag());

  // Only the kth position is fixed. The order on either side can vary.
  const auto v = make_DenseMatrix<1, 5>(30, 10, 50, 20, 40);
  constexpr int k = 2;
  std::cout << "third smallest = " << partition(v, k)(0, k) << '\n';
  std::cout << "original index = " << argpartition(v, k)(0, k) << '\n';

  // Whole-matrix indices follow row-major order. Keep one result per column.
  std::cout << "argmax = " << argmax(a) << '\n';
  std::cout << "argmin = " << argmin(a) << '\n';
  print_matrix("argmax_axis0", argmax_axis0(a));
  const double missing = std::numeric_limits<double>::quiet_NaN();
  const auto readings = make_DenseMatrix<1, 4>(missing, 3.0, -2.0, 4.0);
  std::cout << "nanargmax = " << nanargmax(readings) << '\n';
  std::cout << "nanargmin = " << nanargmin(readings) << '\n';

  // The two insertion points enclose all occurrences of 3.
  const auto values = make_DenseMatrix<1, 4>(1, 3, 3, 7);
  std::cout << "left = " << searchsorted(values, 3) << '\n';
  std::cout << "right = " << searchsorted_right(values, 3) << '\n';

  // A nonzero entry selects the corresponding element.
  const auto positions = nonzero(a);
  print_entries("nonzero rows", positions.rows, positions.count);
  print_entries("nonzero cols", positions.cols, positions.count);
  const auto pairs = argwhere(a);
  std::cout << "argwhere =\n";
  for (std::size_t i = 0; i < pairs.count; ++i) {
    std::cout << pairs.indices[i][0] << ' ' << pairs.indices[i][1] << '\n';
  }
  const auto flat = flatnonzero(a);
  print_entries("flatnonzero", flat.indices, flat.count);
  print_matrix("where", where(a, a, -9));
  const auto selected = extract(a, a);
  print_entries("extract", selected.values, selected.count);
  std::cout << "count_nonzero = " << count_nonzero(a) << '\n';
  print_matrix("count_nonzero_axis1", count_nonzero_axis1(a));
  return 0;
}
