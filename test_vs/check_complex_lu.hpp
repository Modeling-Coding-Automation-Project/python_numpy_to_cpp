/**
 * @file check_complex_lu.hpp
 * @brief Complex partial pivoting, triangular solves and residual precision.
 */
#ifndef CHECK_COMPLEX_LU_HPP_
#define CHECK_COMPLEX_LU_HPP_

#include "MCAP_tester.hpp"
#include "python_numpy.hpp"

#include <complex>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace ComplexLUTests {

using namespace PythonNumpy;
using Tester::MCAPTester;

/** @brief Checks both components, including the sign of the imaginary part. */
template <class C>
void check_value(MCAPTester<double> &tester, C actual, C expected,
                 const char *message) {
    using Parts = Base::Matrix::ComplexTraits<C>;
    const double tolerance = 64.0 * std::numeric_limits<typename Parts::Real>::epsilon();
    tester.expect_near(Parts::real(actual), Parts::real(expected), tolerance, message);
    tester.expect_near(Parts::imag(actual), Parts::imag(expected), tolerance, message);
}

/** @brief Checks complex factors and two right-hand sides under the selected LU policy. */
template <SparseLUMode Mode = SparseLUMode::Automatic, class A, class C>
void check_system(MCAPTester<double> &tester, const A &a, C determinant,
                  std::size_t pivot, const DenseMatrix_Type<C, 3, 2> &rhs) {
    auto lu = make_LinalgSolverLU<A, Mode>();
    static_assert(decltype(lu)::IS_COMPLEX &&
        std::is_same<decltype(lu.get_det()), C>::value,
        "Complex determinants must preserve the input representation.");
    lu.solve(a);
    tester.expect_near(lu.is_valid() && lu.get_pivot_indices()[0] == pivot,
        true, 0, "Complex LU uses the Euclidean modulus for partial pivoting.");
    check_value(tester, lu.get_det(), determinant, "Complex LU signed determinant.");
    const auto pa = lu.get_P() * a;
    const auto product = (lu.get_L() * lu.get_U()).create_dense();
    const auto l = lu.get_L().create_dense();
    for (std::size_t i = 0; i < 3; ++i) {
        check_value(tester, l(i, i), C(1), "Complex LU has a unit lower diagonal.");
        for (std::size_t j = 0; j < 3; ++j) {
            check_value(tester, product(i, j), pa(i, j), "Complex LU satisfies PA = LU.");
        }
    }
    const auto expected = make_DenseMatrix<3, 2>(
        C(0, 1), C(1, -1), C(2, -1), C(0, -1), C(1, 1), C(-1, 2));
    const auto initial = lu.template solve_refined<0>(a, rhs);
    const auto defaults = lu.solve_refined(a, rhs);
    const auto refined = lu.template solve_refined<2, double>(a, rhs);
    const auto runtime = lu.template solve_refined<std::complex<double>>(a, rhs, 2);
    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
            check_value(tester, initial(i, j), expected(i, j), "Complex triangular solve.");
            check_value(tester, defaults(i, j), expected(i, j), "Default complex residuals.");
            check_value(tester, refined(i, j), expected(i, j), "Double component residuals.");
            check_value(tester, runtime(i, j), expected(i, j), "Explicit complex residuals.");
        }
    }
}

/** @brief Exercises scaled pivots and the cached inverse in both LU layouts. */
template <class C, class Solver, class Input>
void check_scaled(MCAPTester<double> &tester, Solver &lu, const Input &a) {
    lu.solve_scaled(a);
    tester.expect_near(lu.is_valid() && lu.get_pivot_indices()[0] == 0,
        true, 0, "Row scaling changes the winning complex pivot.");
    const Base::Matrix::Vector<C, 2> b{C(4, 4), C(100, -6)};
    const auto x = lu.solve_rhs(b);
    check_value(tester, x[0], C(1), "Cached complex inverse, first entry.");
    check_value(tester, x[1], C(1), "Cached complex inverse, second entry.");
}

/** @brief Checks accepted pivots whose unscaled squared norms leave the real range. */
template <class C, class Solver, class Input>
void check_range(MCAPTester<double> &tester, Solver &lu, Input &a, C &value) {
    using R = typename Base::Matrix::ComplexTraits<C>::Real;
    const R tiny = (std::numeric_limits<R>::min)();
    const R huge = (std::numeric_limits<R>::max)();
    lu.division_min = tiny;
    for (R scale : {tiny, huge}) {
        value = C(scale, -scale);
        const auto x = lu.solve(a, Base::Matrix::Vector<C, 1>{value});
        tester.expect_near(lu.is_valid(), true, 0, "Finite extreme pivot accepted.");
        check_value(tester, x[0], C(1), "Extreme complex division keeps a finite ratio.");
    }
    value = C(3, 4);
    lu.division_min = R(5);
    lu.solve(a);
    tester.expect_near(lu.is_valid(), true, 0, "The pivot can equal the threshold.");
    lu.division_min = R(6);
    lu.solve(a);
    tester.expect_near(lu.is_singular() && !lu.is_valid(), true, 0,
        "A modulus below the threshold invalidates prior factors.");
    check_value(tester, lu.get_determinant(), C(0), "Invalid determinant.");
    check_value(tester, lu.solve_rhs(Base::Matrix::Vector<C, 1>{C(0, 1)})[0],
        C(0), "Invalid factors return zeros on a new right-hand side.");
    lu.division_min = R(-1);
    value = C(0);
    lu.solve(a);
    tester.expect_near(lu.is_singular() && lu.threshold_was_adjusted(),
        true, 0, "Zero pivot and invalid threshold.");
    value = C(1, std::numeric_limits<R>::quiet_NaN());
    lu.solve(a);
    tester.expect_near(!lu.is_valid(), true, 0, "NaN in the imaginary component.");
    value = C(0, -2);
    lu.solve(a);
    tester.expect_near(lu.is_valid(), true, 0, "Solver recovery after rejection.");
}

/** @brief Verifies rejection of a non-finite entry and an overflowing Schur complement. */
template <class C> void check_rejection(MCAPTester<double> &tester) {
    using R = typename Base::Matrix::ComplexTraits<C>::Real;
    const R largest = (std::numeric_limits<R>::max)();
    auto input = make_SparseMatrix<DenseAvailable<2, 2>>(
        C(1), C(0, largest), C(1), C(0, -largest));
    auto sparse = make_LinalgSolverLU<decltype(input)>();
    auto dense = make_LinalgSolverLU<DenseMatrix_Type<C, 2, 2>>();
    for (R component : {largest, std::numeric_limits<R>::infinity()}) {
        input.matrix.values[1] = C(0, component);
        dense.solve(input.create_dense());
        sparse.solve(input);
        tester.expect_near(!dense.is_valid() && !sparse.is_valid(), true, 0,
            "Invalid complex inputs and non-finite updates cannot yield valid factors.");
    }
    input.matrix.values[1] = C(0, 1);
    input.matrix.values[3] = C(0, 1);
    const auto b = make_DenseMatrix<2, 1>(C(1), C(1));
    const auto x = sparse.solve_refined(input, b);
    tester.expect_near(sparse.is_singular(), true, 0,
        "A singular complex matrix rejects the final pivot.");
    check_value(tester, x(0), C(0), "Singular complex refinement leaves a zero result.");
    check_value(tester, x(1), C(0), "Singular complex refinement leaves a zero result.");
}

/** @brief Checks dense, diagonal, pruned CSR and shared CSR kernels. */
template <class C> void check_type(MCAPTester<double> &tester) {
    const auto rhs = make_DenseMatrix<3, 2>(
        C(-4, -2), C(5), C(7, 3), C(-10, -3), C(0), C(-6, -1));
    const auto dense = make_DenseMatrix<3, 3>(C(3, 4), C(1, -2), C(0),
        C(0, -6), C(0), C(2, 1), C(0), C(1, -1), C(1, 2));
    using Pattern = SparseAvailable<ColumnAvailable<true, true, false>,
        ColumnAvailable<true, false, true>, ColumnAvailable<false, true, true>>;
    const auto sparse = make_SparseMatrix<Pattern>(
        C(3, 4), C(1, -2), C(0, -6), C(2, 1), C(1, -1), C(1, 2));
    check_system(tester, dense, C(-13, 21), 1, rhs);
    check_system(tester, sparse, C(-13, 21), 1, rhs);
    check_system<SparseLUMode::Shared>(tester, sparse, C(-13, 21), 1, rhs);
    check_system(tester, make_DiagMatrix<3>(C(3, 4), C(0, 2), C(-1)), C(8, -6), 0,
        make_DenseMatrix<3, 2>(C(-4, 3), C(7, 1), C(2, 4), C(2), C(-1, -1), C(1, -2)));

    const auto scaled = make_SparseMatrix<DenseAvailable<2, 2>>(
        C(3, 4), C(1), C(0, -6), C(100));
    Base::Matrix::LUDecomposition<C, 2, true> dense_solver;
    Base::Matrix::CompiledSparseLU<decltype(scaled.matrix), true,
        Base::Matrix::SparseLUMode::Shared> shared_solver;
    check_scaled<C>(tester, dense_solver, scaled.create_dense().matrix);
    check_scaled<C>(tester, shared_solver, scaled.matrix);
    auto scalar = make_DenseMatrix<1, 1>(C(0));
    auto slot = make_SparseMatrix<DenseAvailable<1, 1>>(C(0));
    Base::Matrix::LUDecomposition<C, 1, true> scalar_solver;
    Base::Matrix::CompiledSparseLU<decltype(slot.matrix), true> slot_solver;
    check_range<C>(tester, scalar_solver, scalar.matrix, scalar.matrix(0, 0));
    check_range<C>(tester, slot_solver, slot.matrix, slot.matrix.values[0]);
    check_rejection<C>(tester);
}

/** @brief Runs both complex implementations in single and double precision. */
inline void run_all() {
    MCAPTester<double> tester;
    check_type<Complex<float>>(tester);
    check_type<Complex<double>>(tester);
    check_type<std::complex<float>>(tester);
    check_type<std::complex<double>>(tester);
    tester.throw_error_if_test_failed();
}

} // namespace ComplexLUTests

#endif // CHECK_COMPLEX_LU_HPP_
