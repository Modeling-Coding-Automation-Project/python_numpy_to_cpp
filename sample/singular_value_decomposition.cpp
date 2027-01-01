/**
 * @file singular_value_decomposition.cpp
 * @brief Computes the reduced SVD of a real 3 by 2 matrix.
 *
 * Reconstructs A from U, S and Vt, then computes just the singular values
 * without storing the singular vectors.
 */
#include <iomanip>
#include <iostream>

#include "python_numpy.hpp"

using namespace PythonNumpy;

/** @brief Prints matrix rows in the same format as the NumPy example. */
template <typename MatrixType>
void print_matrix(const char *label, const MatrixType &matrix) {
  std::cout << label << " =\n";
  for (std::size_t i = 0; i < matrix.rows(); ++i) {
    for (std::size_t j = 0; j < matrix.cols(); ++j) {
      if (j > 0) {
        std::cout << " ";
      }
      std::cout << matrix(i, j) + 0.0; // Display negative zero as zero.
    }
    std::cout << "\n";
  }
}

int main() {
  std::cout << std::fixed << std::setprecision(5);
  const auto A = make_DenseMatrix<3, 2>(3.0, 1.0, 1.0, 3.0, 0.0, 0.0);

  // Equivalent to np.linalg.svd(A, full_matrices=False). Choose the traversal
  // automatically from the matrix type and dimensions.
  auto solver = make_LinalgSolverSVD<decltype(A)>();
  solver.solve(A);
  if (!solver.is_valid()) {
    std::cerr << "SVD failed\n";
    return 1;
  }
  auto U = solver.get_U();
  const auto S = solver.get_S();
  auto Vt = solver.get_Vt();

  // A pair of singular vectors can change sign together. For comparison
  // with NumPy, make the first entry of each column of U nonnegative.
  for (std::size_t k = 0; k < U.cols(); ++k) {
    if (U(0, k) < 0.0) {
      for (std::size_t i = 0; i < U.rows(); ++i) {
        U(i, k) = -U(i, k);
      }
      for (std::size_t j = 0; j < Vt.cols(); ++j) {
        Vt(k, j) = -Vt(k, j);
      }
    }
  }

  const auto restored = U * S * Vt;
  print_matrix("A", A);
  print_matrix("U", U);
  print_matrix("S", S.create_dense());
  print_matrix("Vt", Vt);
  print_matrix("U * S * Vt", restored);
  print_matrix("abs(A - U * S * Vt)", abs(A - restored));

  // Use the shared traversal for np.linalg.svd(A, compute_uv=False).
  auto values_only =
      make_LinalgSolverSVD<decltype(A), SVDMode::Shared, false>();
  values_only.solve(A);
  if (!values_only.is_valid()) {
    std::cerr << "Singular value computation failed\n";
    return 1;
  }
  print_matrix("singular values", values_only.get_singular_values());

  return 0;
}
