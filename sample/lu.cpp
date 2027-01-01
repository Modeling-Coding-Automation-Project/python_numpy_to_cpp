/**
 * @file lu.cpp
 * @brief Demonstrates LU decomposition using custom matrix and solver classes.
 *
 * This example constructs dense, diagonal, and sparse matrices, computes
 * their LU decompositions, prints the lower and upper triangular factors,
 * and selects two different sparse traversals for the same CSR input.
 */
#include <iostream>

#include "python_numpy.hpp"

using namespace PythonNumpy;

template <typename SolverType, typename MatrixType>
void print_lu_decomposition(const char *name, SolverType &solver,
                            const MatrixType &matrix) {
  solver.solve(matrix);
  auto L = solver.get_L().create_dense();
  auto U = solver.get_U().create_dense();

  std::cout << "LU decomposition of " << name << ":" << std::endl;
  std::cout << "L:" << std::endl;
  for (size_t j = 0; j < L.rows(); ++j) {
    for (size_t i = 0; i < L.cols(); ++i) {
      std::cout << L(j, i) << " ";
    }
    std::cout << std::endl;
  }

  std::cout << "U:" << std::endl;
  for (size_t j = 0; j < U.rows(); ++j) {
    for (size_t i = 0; i < U.cols(); ++i) {
      std::cout << U(j, i) << " ";
    }
    std::cout << std::endl;
  }
}

int main() {
  auto A = make_DenseMatrix<3, 3>(1.0, 2.0, 3.0, 5.0, 4.0, 6.0, 9.0, 8.0, 7.0);
  auto B = make_DiagMatrix<3>(1.0, 2.0, 3.0);
  auto C =
      make_SparseMatrix<SparseAvailable<ColumnAvailable<true, false, false>,
                                        ColumnAvailable<true, false, true>,
                                        ColumnAvailable<false, true, true>>>(
          1.0, 3.0, 8.0, 2.0, 4.0);

  auto solver_A = make_LinalgSolverLU<decltype(A)>();
  print_lu_decomposition("A", solver_A, A);

  auto solver_B = make_LinalgSolverLU<decltype(B)>();
  print_lu_decomposition("B", solver_B, B);

  // Omit the second template argument to select the traversal automatically.
  auto solver_C = make_LinalgSolverLU<decltype(C), SparseLUMode::Pruned>();
  print_lu_decomposition("C", solver_C, C);

  // The type alias accepts the same mode argument as the factory.
  LinalgSolverLU_Type<decltype(C), SparseLUMode::Shared> shared;
  auto D = make_DenseMatrix<3, 2>(2.0, 10.0, 1.0, -5.0, 0.0, 7.0);
  auto x = shared.solve_refined<0>(C, D);
  if (!shared.is_valid()) {
    std::cerr << "LU decomposition of C failed." << std::endl;
    return 1;
  }

  std::cout << "Solution x for Cx = D:" << std::endl;
  for (size_t j = 0; j < x.rows(); ++j) {
    for (size_t i = 0; i < x.cols(); ++i) {
      std::cout << x(j, i) << " ";
    }
    std::cout << std::endl;
  }

  return 0;
}
