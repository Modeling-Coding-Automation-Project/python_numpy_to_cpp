/**
 * @file check_complex_eigen.hpp
 * @brief Complex eigenvalue and right-eigenvector tests for both scalar APIs.
 */
#ifndef CHECK_COMPLEX_EIGEN_HPP_
#define CHECK_COMPLEX_EIGEN_HPP_

#include "MCAP_tester.hpp"
#include "python_numpy.hpp"

#include <complex>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace ComplexEigenTests {
using namespace PythonNumpy;
using Tester::MCAPTester;
using Base::Matrix::EigenSolverStatus;

/** @brief Accumulates independent residuals in double precision. */
template <typename C>
std::complex<double> as_double(const C &value) {
    using Parts = Base::Matrix::ComplexTraits<C>;
    return std::complex<double>(Parts::real(value), Parts::imag(value));
}

/**
 * @brief Verifies AV = V diag(lambda), unit column lengths and the trace.
 *
 * A common scale prevents overflow in extreme cases. Eigenvectors are not
 * compared elementwise because their complex phases are arbitrary.
 */
template <typename C, typename A, typename Solver>
void check_pairs(MCAPTester<double> &tester, const A &a, const Solver &solver,
                 double scale, const char *message) {
    constexpr std::size_t n = A::ROWS;
    constexpr bool wide = std::is_same<typename A::Value_Type, double>::value;
    const double tolerance = wide ? 2e-10 : 1e-5;
    const auto values = solver.get_eigen_values();
    const auto vectors = solver.get_eigen_vectors();
    const auto residual = solver.check_validity(a);
    static_assert(std::is_same<decltype(values), const DenseMatrix_Type<C, n, 1>>::value &&
        std::is_same<decltype(vectors), const DenseMatrix_Type<C, n, n>>::value &&
        std::is_same<decltype(residual), decltype(vectors)>::value,
        "Eigenvalues, eigenvectors and residuals must use the selected representation.");
    tester.expect_near(solver.eigen_values_converged() && solver.eigen_vectors_converged() &&
        solver.get_status() == EigenSolverStatus::converged, true, 0, message);
    std::complex<double> trace, sum;
    for (std::size_t j = 0; j < n; ++j) {
        trace += as_double(a(j, j)) / scale;
        const auto lambda = as_double(values(j)) / scale;
        sum += lambda;
        double norm = 0, error = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const auto v = as_double(vectors(i, j));
            norm += std::norm(v);
            auto r = -lambda * v;
            for (std::size_t k = 0; k < n; ++k) {
                r += (as_double(a(i, k)) / scale) * as_double(vectors(k, j));
            }
            error += std::norm(r);
            tester.expect_near(std::abs(as_double(residual(i, j)) / scale - r), 0, tolerance, message);
        }
        tester.expect_near(norm, 1, tolerance, message);
        tester.expect_near(error, 0, tolerance * tolerance, message);
    }
    tester.expect_near(std::abs(trace - sum), 0, tolerance, message);
}

/** @brief Exercises nonnormal input with a non-real leading reflector entry. */
template <typename C>
void check_general(MCAPTester<double> &tester) {
    const auto a = make_DenseMatrix<3, 3>(C(1, 2), C(-1, 1), C(1, 4),
        C(0, 2), C(3, -2), C(1, -1), C(1, -3), C(3, 1), C(2, -2));
    auto solver = make_LinalgSolverEig<decltype(a)>();
    const auto budget = solver.get_iteration_max();
    solver.set_iteration_max(0);
    solver.solve_eigen_values(a);
    tester.expect_near(!solver.eigen_values_converged(), true, 0, "complex QR respects zero sweep budget");
    solver.set_iteration_max(budget);
    solver.continue_solving_eigen_values();
    LinalgSolverEig_Type<decltype(a)> copy = solver;
    copy.solve_eigen_vectors(a);
    check_pairs<C>(tester, a, copy, 4, "complex Hessenberg, QR continuation and inverse iteration");

    // The leading element in the first Householder column is exactly zero.
    using Pattern = SparseAvailable<ColumnAvailable<true, true, false>,
        ColumnAvailable<false, true, true>, ColumnAvailable<true, false, true>>;
    const auto sparse = make_SparseMatrix<Pattern>(C(1, 1), C(0, 2), C(-1, 2),
        C(3, -1), C(2, -1), C(0, -3));
    auto sparse_solver = make_LinalgSolverEig<decltype(sparse)>();
    sparse_solver.solve_eigen_values_and_vectors(sparse);
    check_pairs<C>(tester, sparse, sparse_solver, 3, "fixed CSR and zero leading Householder entry");

    const auto diag = make_DiagMatrix<3>(C(0, -2), C(1, 4), C(0, -2));
    auto diagonal = make_LinalgSolverEig<decltype(diag)>();
    diagonal.solve_eigen_values_and_vectors(diag);
    const auto basis = diagonal.get_eigen_vectors();
    static_assert(std::is_same<decltype(basis), const DiagMatrix_Type<C, 3>>::value,
        "The eigenvector basis must retain diagonal storage.");
    for (std::size_t j = 0; j < 3; ++j) {
        tester.expect_near(std::abs(as_double(diagonal.get_eigen_values()(j)) - as_double(diag(j))),
            0, 0, "repeated complex diagonal entries in input order");
        tester.expect_near(std::abs(as_double(basis(j)) - 1.0), 0, 0, "diagonal canonical basis");
    }
}

/** @brief Checks extreme scales, rejection of non-finite input and reuse. */
template <typename C> void check_scale(MCAPTester<double> &tester) {
    using R = typename UnderlyingType<C>::Type;
    auto a = make_DenseMatrix<2, 2>(C(), C(), C(), C());
    auto solver = make_LinalgSolverEig<decltype(a)>();
    const R large = (std::numeric_limits<R>::max)() / R(16);
    const R small = (std::numeric_limits<R>::min)();
    for (R scale : { large, small }) {
        a(0, 0) = C(scale, scale);
        a(0, 1) = C(0, -scale);
        a(1, 0) = C(scale, 0);
        a(1, 1) = C(-scale, scale);
        solver.solve_eigen_values_and_vectors(a);
        check_pairs<C>(tester, a, solver, scale, "common scaling for QR and inverse iteration");
    }
    a(1, 0) = C(1, std::numeric_limits<R>::quiet_NaN());
    solver.solve_eigen_values_and_vectors(a);
    solver.continue_solving_eigen_values();
    tester.expect_near(solver.get_status() == EigenSolverStatus::non_finite_input &&
        !solver.eigen_values_converged() && !solver.eigen_vectors_converged() &&
        as_double(solver.get_eigen_values()(0)) == std::complex<double>(),
        true, 0, "invalid imaginary part clears the previous solution");
    a = make_DenseMatrix<2, 2>(C(large, 0), C(), C(), C(0, small));
    solver.solve_eigen_values(a);
    tester.expect_near(solver.get_status() == EigenSolverStatus::range_loss, true, 0,
        "common scaling cannot silently erase a nonzero component");
    a = make_DenseMatrix<2, 2>(C(1, 0), C(0, 1), C(0, 1), C(1, 0));
    solver.solve_eigen_values_and_vectors(a);
    check_pairs<C>(tester, a, solver, 1, "complex eigensolver reuse");
    const auto values = solver.get_eigen_values();
    for (std::size_t i = 0; i < 2; ++i) {
        const auto lambda = as_double(values(i));
        tester.expect_near(lambda.real(), 1, 2e-6, "real part of 1 +/- i");
        tester.expect_near(std::abs(lambda.imag()), 1, 2e-6, "imaginary part of 1 +/- i");
    }
}

/** @brief Checks explicitly selected std::complex output with a real input. */
template <typename T> void check_real_input(MCAPTester<double> &tester) {
    using C = std::complex<T>;
    const auto a = make_DenseMatrix<2, 2>(T(0), T(-1), T(1), T(0));
    LinalgSolverEig_Type<decltype(a), C> solver = make_LinalgSolverEig<decltype(a), C>();
    solver.solve_eigen_values_and_vectors(a);
    check_pairs<C>(tester, a, solver, 1, "real rotation with standard complex output");
    tester.expect_near(std::abs(solver.get_eigen_values()(0).imag()), 1, 2e-6,
        "eigenvalues of a quarter-turn rotation");
    Base::Matrix::EigenSolverComplex<C, 2> direct;
    direct.solve_eigen_values_and_vectors(a.matrix);
    tester.expect_near(std::abs(direct.get_eigen_values()[0] - solver.get_eigen_values()(0)),
        0, 2e-6, "base and NumPy solvers use matching complex output");
    const auto other = make_DenseMatrix<2, 2>(C(0, 1), C(), C(), C(0, -1));
    direct.solve_eigen_vectors(other.matrix);
    tester.expect_near(direct.get_status() == EigenSolverStatus::inconsistent_input, true, 0,
        "the two solve stages require matching input types");

    const auto b = make_DenseMatrix<3, 3>(T(1), T(2), T(3), T(3), T(1), T(2), T(2), T(3), T(1));
    auto rotation = make_LinalgSolverEig<decltype(b), C>();
    rotation.solve_eigen_values_and_vectors(b);
    check_pairs<C>(tester, b, rotation, 3, "real Householder reduction with standard complex output");
}

/** @brief Exercises accumulated single-precision drift across many QR rotations. */
inline void check_qr_drift(MCAPTester<double> &tester) {
    using C = std::complex<float>;
    DenseMatrix_Type<C, 12, 12> a;
    for (int i = 0; i < 12; ++i) {
        for (int j = 0; j < 12; ++j) {
            const int re = (2 * (i + 1) * (j + 3) + i * 17 + j * 13) % 31 - 15;
            const int im = (8 * (j + 3) * (i + 4) + j * 11 + i * 7) % 29 - 14;
            a(i, j) = C(static_cast<float>(re), static_cast<float>(im));
        }
    }
    auto solver = make_LinalgSolverEig<decltype(a)>();
    solver.solve_eigen_values_and_vectors(a);
    check_pairs<C>(tester, a, solver, 15, "float QR rotation drift in a 12-by-12 matrix");
}

/** @brief Runs both precisions with both complex representations. */
inline void run_all() {
    MCAPTester<double> tester;
    check_general<Complex<float>>(tester);
    check_general<Complex<double>>(tester);
    check_general<std::complex<float>>(tester);
    check_general<std::complex<double>>(tester);
    check_scale<Complex<float>>(tester);
    check_scale<Complex<double>>(tester);
    check_scale<std::complex<float>>(tester);
    check_scale<std::complex<double>>(tester);
    check_real_input<float>(tester);
    check_real_input<double>(tester);
    check_qr_drift(tester);
    tester.throw_error_if_test_failed();
}
} // namespace ComplexEigenTests

#endif // CHECK_COMPLEX_EIGEN_HPP_
