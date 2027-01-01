/**
 * @file complex_decompositions.cpp
 * @brief Checks three decompositions of the same complex matrix.
 */
#include "python_numpy.hpp"

#include <complex>
#include <iomanip>
#include <iostream>

using namespace PythonNumpy;

int main() {
  // Replace this alias with PythonNumpy::Complex<double> for the library type.
  using C = std::complex<double>;
  const auto a = make_DenseMatrix<2, 2>(C(1, 1), C(0, 2), C(0, -2), C(4, 1));
  auto lu = make_LinalgSolverLU<decltype(a)>();
  auto eig = make_LinalgSolverEig<decltype(a)>();
  auto svd = make_LinalgSolverSVD<decltype(a)>();

  lu.solve(a);
  eig.solve_eigen_values_and_vectors(a);
  svd.solve(a);
  if (!lu.is_valid() || !eig.eigen_values_converged() ||
      !eig.eigen_vectors_converged() || !svd.is_valid()) {
    return 1;
  }

  const auto pa = lu.get_P() * a;
  const auto factors = (lu.get_L() * lu.get_U()).create_dense();
  const auto lambda = eig.get_eigen_values();
  const auto v = eig.get_eigen_vectors();
  const DiagMatrix_Type<C, 2> d(lambda);
  const auto sigma = svd.get_singular_values();
  const auto restored = svd.get_U() * svd.get_S() * svd.get_Vh();

  std::cout << std::fixed << std::setprecision(5);
  std::cout << "||PA - LU|| = " << norm(pa - factors) << '\n';
  std::cout << "||AV - VD|| = " << norm(a * v - v * d) << '\n';
  std::cout << "singular values = " << sigma(0) << " " << sigma(1) << '\n';
  std::cout << "||A - U S Vh|| = " << norm(a - restored) << '\n';
  return 0;
}
