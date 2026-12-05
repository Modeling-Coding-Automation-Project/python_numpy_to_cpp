/**
 * @file matrix_action.cpp
 * @brief Demonstrates various matrix operations including reshaping, updating,
 * and substitution using dense and sparse matrices.
 *
 * This program showcases the following functionalities:
 * - Creation and reshaping of dense matrices.
 * - Updating a reshaped matrix with new values.
 * - Substituting values from a dense matrix into a sparse matrix.
 * - Creating a dense matrix from a sparse matrix.
 * - Substituting a smaller matrix into a larger matrix at a specified position.
 * - Finding insertion positions, selecting elements, and listing coordinates.
 * - Computing vector and matrix products.
 */
#include <iostream>

#include "python_numpy.hpp"

using namespace PythonNumpy;

int main() {

  /* Reshape */
  auto A = make_DenseMatrix<4, 4>(16, 2, 3, 13, 5, 11, 10, 8, 9, 7, 6, 12, 4,
                                  14, 15, 1);

  auto B = reshape<8, 2>(A);

  std::cout << "B = " << std::endl;
  for (size_t i = 0; i < B.rows(); ++i) {
    for (size_t j = 0; j < B.cols(); ++j) {
      std::cout << B(i, j) << " ";
    }
    std::cout << std::endl;
  }
  std::cout << std::endl;

  /* Update reshaped matrix */
  A = make_DenseMatrix<4, 4>(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
  update_reshaped_matrix(B, A);

  std::cout << "B = " << std::endl;
  for (size_t i = 0; i < B.rows(); ++i) {
    for (size_t j = 0; j < B.cols(); ++j) {
      std::cout << B(i, j) << " ";
    }
    std::cout << std::endl;
  }
  std::cout << std::endl;

  /* Substitute */
  auto A_s = make_DenseMatrix<3, 3>(10.0, 20.0, 30.0, 50.0, 40.0, 60.0, 90.0,
                                    80.0, 70.0);

  using SparseAvailable_C = SparseAvailable<ColumnAvailable<true, false, false>,
                                            ColumnAvailable<true, false, true>,
                                            ColumnAvailable<false, true, true>>;

  auto C = make_SparseMatrix<SparseAvailable_C>(1.0, 3.0, 8.0, 2.0, 4.0);

  substitute_matrix(C, A_s);
  auto C_dense = C.create_dense();

  std::cout << "C = " << std::endl;
  for (size_t i = 0; i < C_dense.rows(); ++i) {
    for (size_t j = 0; j < C_dense.cols(); ++j) {
      std::cout << C_dense(i, j) << " ";
    }
    std::cout << std::endl;
  }
  std::cout << std::endl;

  /* Substitute small matrix to large matrix */
  substitute_part_matrix<1, 1>(A, C);

  std::cout << "A = " << std::endl;
  for (size_t i = 0; i < A.rows(); ++i) {
    for (size_t j = 0; j < A.cols(); ++j) {
      std::cout << A(i, j) << " ";
    }
    std::cout << std::endl;
  }
  std::cout << std::endl;

  /* Norm */
  auto C_norm = norm(C);
  std::cout << "Norm of C = " << C_norm << std::endl;

  /* element-wise multiplication */
  auto D = make_DenseMatrix<3, 3>(1, 2, 3, 4, 5, 6, 7, 8, 9);
  auto E = make_DenseMatrixZeros<double, 3, 3>();

  element_wise_multiply(E, C_dense, D);

  std::cout << "E = " << std::endl;
  for (size_t i = 0; i < E.rows(); ++i) {
    for (size_t j = 0; j < E.cols(); ++j) {
      std::cout << E(i, j) << " ";
    }
    std::cout << std::endl;
  }
  std::cout << std::endl;

  /* Insertion positions before and after equal values */
  const auto sorted_values = make_DenseMatrix<1, 4>(1, 3, 3, 7);
  std::cout << "Left insertion index = " << searchsorted(sorted_values, 3)
            << std::endl;
  std::cout << "Right insertion index = "
            << searchsorted_right(sorted_values, 3) << std::endl;

  /* Replace zeros in C with -1 */
  const auto filled = where(C, C, -1.0);
  std::cout << "Filled C = " << std::endl;
  for (size_t i = 0; i < filled.rows(); ++i) {
    for (size_t j = 0; j < filled.cols(); ++j) {
      std::cout << filled(i, j) << " ";
    }
    std::cout << std::endl;
  }

  /* Nonzero coordinates of C in row-major order */
  const auto positions = nonzero(C);
  std::cout << "Nonzero coordinates of C = " << std::endl;
  for (size_t i = 0; i < positions.count; ++i) {
    std::cout << "(" << positions.rows[i] << ", " << positions.cols[i] << ")"
              << std::endl;
  }

  /* Vector dot product and matrix-vector product */
  const auto weights = make_DenseMatrix<3, 1>(1.0, 2.0, 3.0);
  std::cout << "Squared length of weights = " << dot(weights, weights)
            << std::endl;

  // inner_product(C, weights) is equivalent to dot(C, weights).
  const auto weighted = inner_product(C, weights);
  std::cout << "C dot weights = " << std::endl;
  for (size_t i = 0; i < weighted.rows(); ++i) {
    std::cout << weighted(i, 0) << std::endl;
  }

  return 0;
}
