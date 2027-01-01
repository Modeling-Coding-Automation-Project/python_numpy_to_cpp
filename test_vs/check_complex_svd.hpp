/**
 * @file check_complex_svd.hpp
 * @brief Reduced SVD tests for PythonNumpy::Complex and std::complex inputs.
 */
#ifndef CHECK_COMPLEX_SVD_HPP_
#define CHECK_COMPLEX_SVD_HPP_

#include "MCAP_tester.hpp"
#include "python_numpy.hpp"

#include <array>
#include <complex>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace ComplexSVDTests {

using namespace PythonNumpy;
using Tester::MCAPTester;
using Reference = std::complex<double>;

/** @brief Reads the two library components independently of the solver's scalar traits. */
template <class T> Reference read(const Complex<T> &z) {
    return Reference(z.real, z.imag);
}

/** @brief Widens a standard complex value for the reference products. */
template <class T> Reference read(const std::complex<T> &z) {
    return Reference(z.real(), z.imag());
}

/**
 * @brief Checks A = U S Vh, U^H U = I and Vh Vh^H = I using double precision.
 *
 * Scaling before squaring keeps the reference errors in range. These products
 * permit arbitrary complex phases and changes of basis at repeated values.
 */
template <class A, class Solver>
void check_factors(MCAPTester<double> &tester, const A &a, const Solver &solver,
                   std::size_t rank, const char *message) {
    using T = typename A::Value_Type;
    using C = typename A::Value_Complex_Type;
    constexpr std::size_t k = A::ROWS < A::COLS ? A::ROWS : A::COLS;
    constexpr std::size_t d = A::ROWS > A::COLS ? A::ROWS : A::COLS;
    const double tolerance = 64.0 * d * std::numeric_limits<T>::epsilon();
    const auto u = solver.get_U();
    const auto vh = solver.get_Vh();
    const auto vt = solver.get_Vt();
    const auto diagonal = solver.get_S();
    const auto s = solver.get_singular_values();
    static_assert(Solver::IS_COMPLEX && std::is_floating_point<T>::value &&
        std::is_same<decltype(u), const DenseMatrix_Type<C, A::ROWS, k>>::value &&
        std::is_same<decltype(vh), const DenseMatrix_Type<C, k, A::COLS>>::value &&
        std::is_same<decltype(vt), decltype(vh)>::value &&
        std::is_same<decltype(diagonal), const DiagMatrix_Type<T, k>>::value &&
        std::is_same<decltype(s), const DenseMatrix_Type<T, k, 1>>::value,
        "A complex SVD preserves the vector type and returns real singular values.");
    tester.expect_near(solver.is_valid() && solver.status() == SVDStatus::Success &&
        solver.numerical_rank() == rank, true, 0, message);

    double scale = 0;
    for (std::size_t i = 0; i < A::ROWS; ++i) {
        for (std::size_t j = 0; j < A::COLS; ++j) {
            const double x = std::abs(read(a(i, j)));
            if (x > scale) {
                scale = x;
            }
        }
    }
    if (scale == 0) {
        scale = 1;
    }
    double error = 0, norm = 0;
    for (std::size_t i = 0; i < A::ROWS; ++i) {
        for (std::size_t j = 0; j < A::COLS; ++j) {
            Reference value;
            for (std::size_t p = 0; p < k; ++p) {
                value += read(u(i, p)) * (s(p) / scale) * read(vh(p, j));
            }
            const auto expected = read(a(i, j)) / scale;
            error += std::norm(value - expected);
            norm += std::norm(expected);
        }
    }
    tester.expect_near(error, 0, tolerance * tolerance * (norm == 0 ? 1 : norm), message);

    double error_u = 0, error_v = 0;
    for (std::size_t p = 0; p < k; ++p) {
        tester.expect_near(s(p) >= 0 && s(p) == diagonal(p) && (!p || s(p - 1) >= s(p)),
            true, 0, "Both getters return a nonnegative descending spectrum");
        for (std::size_t j = 0; j < A::COLS; ++j) {
            tester.expect_near(read(vh(p, j)) == read(vt(p, j)), true, 0,
                "The right factor uses the conjugate transpose for both getters");
        }
        for (std::size_t q = 0; q < k; ++q) {
            Reference du = p == q ? -1.0 : 0.0;
            Reference dv = du;
            for (std::size_t i = 0; i < A::ROWS; ++i) {
                du += std::conj(read(u(i, p))) * read(u(i, q));
            }
            for (std::size_t j = 0; j < A::COLS; ++j) {
                dv += read(vh(p, j)) * std::conj(read(vh(q, j)));
            }
            error_u += std::norm(du);
            error_v += std::norm(dv);
        }
    }
    tester.expect_near(error_u, 0, tolerance * tolerance, message);
    tester.expect_near(error_v, 0, tolerance * tolerance, message);
}

/** @brief Solves a matrix and checks the public complex-real-complex product. */
template <class A>
void check_product(MCAPTester<double> &tester, const A &a, const char *message) {
    auto solver = make_LinalgSolverSVD<A>();
    solver.solve(a);
    check_factors(tester, a, solver, 2, message);
    const auto restored = solver.get_U() * solver.get_S() * solver.get_Vh();
    const auto scaled_rows = solver.get_U() * (solver.get_S() * solver.get_Vh());
    const double tolerance = 64.0 * std::numeric_limits<typename A::Value_Type>::epsilon();
    tester.expect_near(PythonNumpy::norm(a - restored), 0, tolerance,
        "The public complex norm resolves a small SVD residual");
    const auto real = restored.real();
    const auto imag = restored.imag();
    for (std::size_t i = 0; i < A::ROWS; ++i) {
        for (std::size_t j = 0; j < A::COLS; ++j) {
            tester.expect_near(real(i, j), read(a(i, j)).real(), tolerance, message);
            tester.expect_near(imag(i, j), read(a(i, j)).imag(), tolerance, message);
            tester.expect_near(std::abs(read(scaled_rows(i, j)) - read(a(i, j))), 0, tolerance, message);
        }
    }
}

/** @brief Exercises imaginary correlations, transposition and complex null-space completion. */
template <class C> void check_dense(MCAPTester<double> &tester) {
    // Applying unit phases to the rows and columns of [[3, 1], [1, 3]]
    // preserves its singular values 4 and 2. The new inner product is 6i.
    const auto a = make_DenseMatrix<3, 2>(C(3), C(0, 1), C(0, 1), C(-3), C(), C());
    check_product(tester, a, "Tall complex SVD with purely imaginary correlation");
    check_product(tester, a.transpose(), "Wide complex SVD needs the adjoint");
    using A = decltype(a);
    using T = typename A::Value_Type;
    auto values = make_LinalgSolverSVD<A, false, 32, T>();
    static_assert(sizeof(values) < sizeof(LinalgSolverSVD_Type<A, true, 32, T>),
        "Values-only SVD omits the complex right factor.");
    values.solve(a);
    std::array<T, 2> out{};
    values.get_singular_values(out);
    const double tolerance = 64.0 * std::numeric_limits<T>::epsilon();
    tester.expect_near(values.is_valid() && values.numerical_rank() == 2, true, 0,
        "Complex values-only solve succeeds in the input precision");
    tester.expect_near(out[0], 4, tolerance, "Largest singular value");
    tester.expect_near(out[1], 2, tolerance, "Smallest singular value");

    auto solver = make_LinalgSolverSVD<A>();
    const auto dependent = make_DenseMatrix<3, 2>(C(1, -1), C(1, 1), C(2, 1), C(-1, 2), C(0, 1), C(-1));
    solver.solve(dependent);
    check_factors(tester, dependent, solver, 1, "Second column equals i times the first");
    const auto zero = make_DenseMatrixZeros<C, 3, 2>();
    solver.solve(zero);
    check_factors(tester, zero, solver, 0, "Both bases remain orthonormal for zero input");
}

/** @brief Checks phase retention on the diagonal and first-sweep fill-in in a rectangular CSR. */
template <class C> void check_storage(MCAPTester<double> &tester) {
    const auto diagonal = make_DiagMatrix<4>(C(), C(3, 4), C(0, -5), C(-5, 12));
    auto direct = make_LinalgSolverSVD<decltype(diagonal)>();
    direct.solve(diagonal);
    check_factors(tester, diagonal, direct, 3, "Complex diagonal with repeated magnitudes");
    tester.expect_near(direct.sweeps() == 0, true, 0, "Diagonal SVD skips Jacobi sweeps");
    const auto largest = (std::numeric_limits<typename UnderlyingType<C>::Type>::max)();
    auto overflow = diagonal;
    overflow(0) = C(largest, largest);
    direct.solve(overflow);
    tester.expect_near(direct.status() == SVDStatus::RangeLoss && direct.get_S()(0) == 0,
        true, 0, "A complex diagonal magnitude must fit the output type");

    using Band = SparseAvailable<ColumnAvailable<true, true, false>,
        ColumnAvailable<false, true, true>, ColumnAvailable<false, false, true>,
        ColumnAvailable<false, false, true>>;
    auto a = make_SparseMatrix<Band>(C(1, 2), C(2, 3), C(-1, 1), C(0, 2), C(1), C(2, -1));
    auto sparse = make_LinalgSolverSVD<decltype(a)>();
    sparse.solve(a);
    check_factors(tester, a, sparse, 3, "Complex CSR rotation propagates fill-in");
    const auto wide = a.transpose();
    auto transposed = make_LinalgSolverSVD<decltype(wide)>();
    transposed.solve(wide);
    check_factors(tester, wide, transposed, 3, "Wide complex CSR preserves phase");
    auto shared = make_LinalgSolverSVD<decltype(wide), SVDMode::Shared>();
    shared.solve(wide);
    check_factors(tester, wide, shared, 3, "Explicit shared traversal preserves wide complex CSR phases");
    a(0, 1) = a(1, 1) = C();
    sparse.solve(a);
    check_factors(tester, a, sparse, 2, "Reusing CSR workspace clears old fill-in");
}

/** @brief Tests scale protection and a tiny independent imaginary component. */
template <class C> void check_scale(MCAPTester<double> &tester) {
    using T = typename UnderlyingType<C>::Type;
    const bool single = std::is_same<T, float>::value;
    const T small = static_cast<T>(single ? 1e-30 : 1e-200);
    const T large = static_cast<T>(single ? 1e30 : 1e200);
    const double tolerance = 64.0 * std::numeric_limits<T>::epsilon();
    auto solver = make_LinalgSolverSVD<DenseMatrix_Type<C, 2, 2>>();
    for (const T f : std::array<T, 2>{{small, large}}) {
        const auto a = make_DenseMatrix<2, 2>(C(3 * f), C(0, f), C(0, f), C(-3 * f));
        solver.solve(a);
        check_factors(tester, a, solver, 2, "Complex SVD scales before squaring");
        const auto s = solver.get_singular_values();
        tester.expect_near(s(0) / static_cast<double>(f), 4, tolerance, "Scaled largest singular value");
        tester.expect_near(s(1) / static_cast<double>(f), 2, tolerance, "Scaled smallest singular value");
    }
    // The determinant is i*small and the largest singular value rounds to 2.
    const auto close = make_DenseMatrix<2, 2>(C(1), C(1), C(1), C(1, small));
    solver.solve(close);
    check_factors(tester, close, solver, 1, "A tiny imaginary component survives the rank cutoff");
    tester.expect_near(solver.get_singular_values()(1) / static_cast<double>(small), 0.5,
        tolerance, "The small singular value survives even if its square underflows");
}

/** @brief Checks failure reporting and reuse after a non-finite component or excessive magnitude. */
template <class C> void check_status(MCAPTester<double> &tester) {
    using T = typename UnderlyingType<C>::Type;
    auto a = make_DenseMatrix<1, 1>(C(-3, 4));
    auto solver = make_LinalgSolverSVD<decltype(a)>();
    solver.solve(a);
    check_factors(tester, a, solver, 1, "Complex scalar retains its phase");
    a(0) = C(1, std::numeric_limits<T>::quiet_NaN());
    solver.solve(a);
    tester.expect_near(!solver.is_valid() && solver.status() == SVDStatus::NonFiniteInput &&
        solver.numerical_rank() == 0 && solver.get_S()(0) == 0 &&
        read(solver.get_U()(0)) == Reference() && read(solver.get_Vh()(0)) == Reference(),
        true, 0, "NaN in the imaginary component invalidates all previous factors");
    a(0) = C(std::numeric_limits<T>::infinity(), 1);
    solver.solve(a);
    tester.expect_near(solver.status() == SVDStatus::NonFiniteInput, true, 0,
        "Infinite real component is rejected");
    const T largest = (std::numeric_limits<T>::max)();
    a(0) = C(largest, largest);
    solver.solve(a);
    tester.expect_near(solver.status() == SVDStatus::RangeLoss, true, 0,
        "Finite components can produce an unrepresentable singular value");
    a(0) = C(0, -1);
    solver.solve(a);
    check_factors(tester, a, solver, 1, "Complex scalar solver recovers after failure");
}

/** @brief Retains a rank-one solution when a single-precision grid bound underflows. */
inline void check_single_precision_rank_one(MCAPTester<double> &tester) {
    using C = Complex<float>;
    const auto a = make_DenseMatrixFull<9, 9>(C(1, 1));
    auto solver = make_LinalgSolverSVD<decltype(a), true, 32, float>();
    solver.solve(a);
    check_factors(tester, a, solver, 1, "Rank-one complex input in single-precision workspace");

    // Even the product of exact grid spacings underflows for this outer product.
    DenseMatrix_Type<C, 20, 20> product;
    for (std::size_t i = 0; i < product.rows(); ++i) {
        for (std::size_t j = 0; j < product.cols(); ++j) {
            product(i, j) = C(float(i + 1), float(i % 3)) * C(1, float(j + 1));
        }
    }
    auto large = make_LinalgSolverSVD<decltype(product), true, 32, float>();
    large.solve(product);
    check_factors(tester, product, large, 1, "Complex rank one verified by exact minors");
}

/** @brief Runs the same cases for each scalar representation and precision. */
template <class C> void check_type(MCAPTester<double> &tester) {
    check_dense<C>(tester);
    check_storage<C>(tester);
    check_scale<C>(tester);
    check_status<C>(tester);
}

/** @brief Runs all public complex SVD tests. */
inline void run_all() {
    MCAPTester<double> tester;
    check_type<Complex<float>>(tester);
    check_type<Complex<double>>(tester);
    check_type<std::complex<float>>(tester);
    check_type<std::complex<double>>(tester);
    check_single_precision_rank_one(tester);
    tester.throw_error_if_test_failed();
}

} // namespace ComplexSVDTests

#endif // CHECK_COMPLEX_SVD_HPP_
