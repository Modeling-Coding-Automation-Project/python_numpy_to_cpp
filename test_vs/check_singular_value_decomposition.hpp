/**
 * @file check_singular_value_decomposition.hpp
 * @brief Regression tests for reduced real SVD and singular values only.
 */
#ifndef CHECK_SINGULAR_VALUE_DECOMPOSITION_HPP_
#define CHECK_SINGULAR_VALUE_DECOMPOSITION_HPP_

#include "MCAP_tester.hpp"
#include "python_numpy.hpp"

#include <array>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <type_traits>
#include <utility>

namespace SingularValueDecompositionTests {

using namespace PythonNumpy;
using Tester::MCAPTester;
namespace Traversal = Base::Matrix::SVDDetail::Traversal;

/** @brief Detects whether a solver exposes each set of singular vectors. */
template <class Solver> struct VectorAccess {
    template <class S>
    static auto left(int) -> decltype(std::declval<S &>().get_U(), std::true_type());
    template <class S> static std::false_type left(...);
    template <class S>
    static auto right(int) -> decltype(std::declval<S &>().get_Vt(), std::true_type());
    template <class S> static std::false_type right(...);

    static constexpr bool has_u = decltype(left<Solver>(0))::value;
    static constexpr bool has_vt = decltype(right<Solver>(0))::value;
};

/**
 * @brief Checks the squared Frobenius errors of U*S*Vt, U^T*U and Vt*V.
 *
 * A common input/output scale keeps both tiny and huge test cases in range.
 * Comparing factors by their products allows either sign and any orthonormal
 * basis for a repeated singular value.
 */
template <class A, class Solver>
void check_factors(MCAPTester<double> &tester, const A &a, const Solver &solver,
                   std::size_t rank, const char *message) {
    using T = typename A::Value_Type;
    constexpr std::size_t k = A::ROWS < A::COLS ? A::ROWS : A::COLS;
    constexpr std::size_t d = A::ROWS > A::COLS ? A::ROWS : A::COLS;
    const double tolerance = 64.0 * d * std::numeric_limits<T>::epsilon();
    const auto u = solver.get_U();
    const auto s = solver.get_singular_values();
    const auto diagonal = solver.get_S();
    const auto vt = solver.get_Vt();
    static_assert(std::is_same<decltype(u), const DenseMatrix_Type<T, A::ROWS, k>>::value &&
        std::is_same<decltype(s), const DenseMatrix_Type<T, k, 1>>::value &&
        std::is_same<decltype(diagonal), const DiagMatrix_Type<T, k>>::value &&
        std::is_same<decltype(vt), const DenseMatrix_Type<T, k, A::COLS>>::value,
        "Reduced SVD returns the input scalar type and K = min(M, N) vectors.");
    tester.expect_near(solver.is_valid() && solver.status() == SVDStatus::Success &&
        solver.numerical_rank() == rank, true, 0, message);

    double scale = 0;
    for (std::size_t i = 0; i < a.rows(); ++i) {
        for (std::size_t j = 0; j < a.cols(); ++j) {
            const double x = a(i, j);
            const double magnitude = x < 0 ? -x : x;
            if (magnitude > scale) {
                scale = magnitude;
            }
        }
    }
    if (scale == 0) {
        scale = 1;
    }
    double error = 0, norm = 0;
    for (std::size_t i = 0; i < a.rows(); ++i) {
        for (std::size_t j = 0; j < a.cols(); ++j) {
            const double expected = a(i, j) / scale;
            double actual = 0;
            for (std::size_t r = 0; r < k; ++r) {
                actual += u(i, r) * (s(r) / scale) * vt(r, j);
            }
            error += (actual - expected) * (actual - expected);
            norm += expected * expected;
        }
    }
    tester.expect_near(error, 0, tolerance * tolerance * (norm == 0 ? 1 : norm), message);

    double error_u = 0, error_v = 0;
    for (std::size_t p = 0; p < k; ++p) {
        tester.expect_near(s(p) >= 0 && diagonal(p) == s(p) && (!p || s(p - 1) >= s(p)),
            true, 0, "SVD returns the same nonnegative, descending spectrum through both getters");
        for (std::size_t q = 0; q < k; ++q) {
            double du = p == q ? -1 : 0;
            double dv = du;
            for (std::size_t i = 0; i < a.rows(); ++i) {
                du += static_cast<double>(u(i, p)) * u(i, q);
            }
            for (std::size_t j = 0; j < a.cols(); ++j) {
                dv += static_cast<double>(vt(p, j)) * vt(q, j);
            }
            error_u += du * du;
            error_v += dv * dv;
        }
    }
    tester.expect_near(error_u, 0, tolerance * tolerance, message);
    tester.expect_near(error_v, 0, tolerance * tolerance, message);
}

/** @brief Checks the selected traversal, reduced factors and numerical rank. */
template <SVDMode Mode = SVDMode::Automatic, class A>
void check_svd(MCAPTester<double> &tester, const A &a, std::size_t rank, const char *message) {
    auto solver = make_LinalgSolverSVD<A, Mode>();
    using Decomposition = typename decltype(solver)::Decomposition_Type;
    static_assert(Mode == SVDMode::Automatic || Decomposition::mode == Mode,
        "Explicit SVD traversal takes precedence over automatic selection.");
    solver.solve(a);
    check_factors(tester, a, solver, rank, message);
}

/** @brief Exercises singleton dimensions, transpose handling and null-space completion. */
template <class T> void check_shapes(MCAPTester<double> &tester) {
    check_svd(tester, make_DenseMatrix<1, 1>(T(-3)), 1, "negative scalar");
    const auto row = make_DenseMatrix<1, 3>(T(0), T(3), T(-4));
    check_svd(tester, row, 1, "row vector");
    check_svd(tester, row.transpose(), 1, "column vector");
    const auto tall = make_DenseMatrix<3, 2>(T(1), T(2), T(-3), T(4), T(5), T(1));
    check_svd(tester, tall, 2, "tall full rank");
    check_svd(tester, tall.transpose(), 2, "wide full rank");
    check_svd(tester, make_DenseMatrixZeros<T, 2, 3>(), 0, "wide zero matrix");
    check_svd(tester, make_DenseMatrix<3, 2>(T(1), T(1), T(2), T(2), T(-3), T(-3)),
        1, "identical columns need an orthogonal complement");
    check_svd(tester, make_DenseMatrix<3, 2>(T(1), T(-2), T(0), T(0), T(2), T(-4)),
        1, "proportional columns");
    check_svd(tester, make_DenseMatrix<3, 3>(T(1), T(0), T(1), T(0), T(1), T(1), T(0), T(0), T(0)),
        2, "dependent columns with a zero row");
    check_svd(tester, make_DenseMatrix<3, 3>(T(-3), T(-3), T(-6), T(-3), T(-2), T(-5), T(0), T(0), T(0)),
        2, "exact dependence must not underflow a rotation");
    check_svd(tester, make_DenseMatrix<3, 3>(T(-3), T(0), T(-3), T(-3), T(3), T(0), T(0), T(0), T(0)),
        2, "cancellation in the null direction must converge within the default sweep budget");
    check_svd(tester, make_DenseMatrix<3, 3>(T(-3), T(-3), T(-6), T(-3), T(-3), T(-6), T(-6), T(-6), T(-12)),
        1, "rank-one input with no structural zeros");
    const auto diag = make_DiagMatrix<4>(T(0), T(-2), T(2), T(-7));
    auto direct = make_LinalgSolverSVD<decltype(diag)>();
    using Direct = typename decltype(direct)::Decomposition_Type;
    static_assert(Direct::mode == SVDMode::Diagonal, "Automatic diagonal SVD bypasses Jacobi sweeps.");
    direct.solve(diag);
    check_factors(tester, diag, direct, 3, "signed diagonal with a repeated singular value");
    tester.expect_near(direct.sweeps() == 0, true, 0, "diagonal SVD needs no Jacobi sweeps");
    check_svd<SVDMode::Diagonal>(tester, diag, 3, "explicit diagonal SVD");
}

/** @brief Checks tiny singular values separately from the overall reconstruction error. */
template <class T> void check_scale(MCAPTester<double> &tester) {
    const bool single = std::is_same<T, float>::value;
    const double tolerance = 64.0 * std::numeric_limits<T>::epsilon();
    const T delta = single ? T(1) / T(4096) : T(1) / T(268435456);
    const auto close = make_DenseMatrix<2, 2>(T(1), T(1), T(0), delta);
    auto solver = make_LinalgSolverSVD<decltype(close)>();
    solver.solve(close);
    check_factors(tester, close, solver, 2, "nearly parallel columns");
    const auto s = solver.get_singular_values();
    tester.expect_near(s(1) / static_cast<double>(delta), 0.70710678118654752, tolerance,
        "small singular value lost by explicitly forming the Gram matrix");

    const T small = static_cast<T>(single ? 1e-30 : 1e-200);
    const T large = static_cast<T>(single ? 1e30 : 1e200);
    for (const T f : {small, large}) {
        const auto a = make_DenseMatrix<2, 2>(T(3) * f, f, f, T(3) * f);
        solver.solve(a);
        check_factors(tester, a, solver, 2, "scaled symmetric matrix");
        const auto values = solver.get_singular_values();
        tester.expect_near(values(0) / static_cast<double>(f), 4, tolerance, "largest scaled singular value");
        tester.expect_near(values(1) / static_cast<double>(f), 2, tolerance, "smallest scaled singular value");
    }
    const auto graded = make_DenseMatrix<2, 2>(T(1), T(0), T(0), small);
    solver.solve(graded);
    check_factors(tester, graded, solver, 1, "numerical rank is independent of stored singular values");
    tester.expect_near(solver.get_singular_values()(1) / static_cast<double>(small), 1, tolerance,
        "a representable value below the rank cutoff must survive");
    const T subnormal = (std::numeric_limits<T>::denorm_min)();
    const auto tiny = make_DenseMatrix<2, 2>(T(0), subnormal, T(0), T(0));
    solver.solve(tiny);
    check_factors(tester, tiny, solver, 1, "subnormal input preserves its only nonzero singular value");
}

/** @brief Counts product terms in one generated sparse inner product. */
template <std::size_t... Rows>
constexpr std::size_t term_count(Traversal::IndexPack<Rows...>) {
    return sizeof...(Rows);
}

/** @brief Counts nonempty pairs and rows selected by the sparse sweep masks. */
template <class Layout, std::size_t K, std::size_t Count, bool First> struct SparseWork {
    using Previous = SparseWork<Layout, K, Count - 1, First>;
    using Pair = Traversal::Stage<Layout, K, Count - 1>;
    using Support = typename std::conditional<First, Pair, Traversal::Closure<Layout, K>>::type;
    using Left = typename Support::template Column<Pair::p>;
    using Right = typename Support::template Column<Pair::q>;
    using Rows = typename Traversal::Selected<Left::b & Right::b>::type;
    static constexpr std::size_t pairs = Previous::pairs + (term_count(Rows{}) != 0);
    static constexpr std::size_t terms = Previous::terms + term_count(Rows{});
};

/** @brief The empty prefix contains neither column pairs nor multiplications. */
template <class Layout, std::size_t K, bool First> struct SparseWork<Layout, K, 0, First> {
    static constexpr std::size_t pairs = 0, terms = 0;
};

/** @brief Exercises every Jacobi traversal on the same small matrix with fill-in. */
inline void check_modes(MCAPTester<double> &tester) {
    using Band = SparseAvailable<ColumnAvailable<true, true, false>,
        ColumnAvailable<false, true, true>, ColumnAvailable<false, false, true>>;
    const auto a = make_SparseMatrixOnes<double, Band>();
    const auto dense = a.create_dense();
    using Sparse = LinalgSolverSVD_Type<decltype(a)>;
    using Dense = LinalgSolverSVD_Type<decltype(dense)>;
    using Upper = SparseMatrix_Type<float, Base::Matrix::UpperTriangularAvailable<9, 9>>;
    using Large = LinalgSolverSVD_Type<Upper>;
    using Tall = LinalgSolverSVD_Type<DenseMatrix_Type<double, 33, 2>>;
    static_assert(std::is_same<Sparse, decltype(make_LinalgSolverSVD<decltype(a), SVDMode::Automatic>())>::value,
        "Omitting the SVD mode is equivalent to Automatic.");
#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_
    static_assert(Sparse::Decomposition_Type::mode == SVDMode::Loop &&
        Dense::Decomposition_Type::mode == SVDMode::Loop &&
        Large::Decomposition_Type::mode == SVDMode::Loop &&
        Tall::Decomposition_Type::mode == SVDMode::Loop, "Automatic SVD follows the loop setting.");
#else
    static_assert(Sparse::Decomposition_Type::mode == SVDMode::Pruned &&
        Dense::Decomposition_Type::mode == SVDMode::Fixed, "Small SVD uses fixed column pairs.");
    static_assert(Large::Decomposition_Type::mode == SVDMode::Shared &&
        Tall::Decomposition_Type::mode == SVDMode::Shared, "Either dimension limit selects shared traversal.");
#endif
    check_svd(tester, a, 3, "first-sweep fill-in reaches pair (0, 2)");
    check_svd<SVDMode::Pruned>(tester, a, 3, "pruned CSR sweep");
    check_svd<SVDMode::Fixed>(tester, a, 3, "unpruned fixed CSR sweep");
    check_svd<SVDMode::Shared>(tester, a, 3, "shared CSR sweep");
    check_svd<SVDMode::Loop>(tester, a, 3, "reference CSR sweep");
    check_svd<SVDMode::Fixed>(tester, dense, 3, "fixed dense sweep");
    check_svd<SVDMode::Shared>(tester, dense, 3, "shared dense sweep");
    check_svd<SVDMode::Loop>(tester, dense, 3, "reference dense sweep");
}

/** @brief Checks fill-in during the first sweep and new overlaps on later sweeps. */
inline void check_sparse(MCAPTester<double> &tester) {
    using Arrow = SparseAvailable<ColumnAvailable<true, false, true>,
        ColumnAvailable<false, true, true>, ColumnAvailable<false, false, true>>;
    auto arrow = make_SparseMatrixOnes<double, Arrow>();
    auto solver = make_LinalgSolverSVD<decltype(arrow)>();
    solver.solve(arrow);
    check_factors(tester, arrow, solver, 3, "pair (0, 1) must return on later sweeps");
    arrow(0, 2) = 0;
    arrow(1, 2) = 0;
    arrow(2, 2) = 0;
    solver.solve(arrow);
    check_factors(tester, arrow, solver, 2, "stored zeros do not retain fill-in after reuse");
    check_svd(tester, make_SparseMatrixEmpty<double, 2, 3>(), 0, "empty CSR sentinel is not a stored value");

    using Blocks = SparseAvailable<ColumnAvailable<true, false, false, false, false, false>,
        ColumnAvailable<true, true, false, false, false, false>,
        ColumnAvailable<false, true, true, false, false, false>,
        ColumnAvailable<false, false, true, false, false, false>,
        ColumnAvailable<false, false, false, true, false, false>,
        ColumnAvailable<false, false, false, true, true, false>,
        ColumnAvailable<false, false, false, false, true, false>,
        ColumnAvailable<false, false, false, false, false, true>>;
    using Layout = Traversal::Pattern<8, 6, Base::Matrix::CSRIndicesFromSparseAvailable<Blocks>,
        Base::Matrix::CSRPointersFromSparseAvailable<Blocks>>;
    using Initial = SparseWork<Layout, 6, 15, true>;
    using Later = SparseWork<Layout, 6, 15, false>;
    static_assert(Initial::pairs == 4 && Initial::terms == 6, "First sweep propagates fill-in pair by pair.");
    static_assert(Later::pairs == 4 && Later::terms == 15, "Subsequent sweeps stay within each component.");
    const auto blocks = make_SparseMatrixOnes<double, Blocks>();
    check_svd(tester, blocks, 6, "three independent rectangular CSR blocks");
    check_svd(tester, blocks.transpose(), 6, "wide CSR matrix with independent blocks");
    auto dense = make_LinalgSolverSVD<decltype(blocks.create_dense()), false>();
    auto sparse = make_LinalgSolverSVD<decltype(blocks), false>();
    dense.solve(blocks.create_dense());
    sparse.solve(blocks);
    tester.expect_near(dense.is_valid() && sparse.is_valid() && sparse.numerical_rank() == 6,
        true, 0, "values-only dense and sparse decompositions converge");
    const auto reference = dense.get_singular_values();
    const auto values = sparse.get_singular_values();
    for (std::size_t i = 0; i < values.rows(); ++i) {
        tester.expect_near(values(i), reference(i), 1e-13, "dense and CSR spectra agree");
    }

    // Nine columns exceed the automatic fixed-pair threshold.
    using Upper = Base::Matrix::UpperTriangularAvailable<9, 9>;
    const auto upper = make_SparseMatrixOnes<float, Upper>();
    check_svd(tester, upper, 9, "shared sparse traversal");
    check_svd<SVDMode::Pruned>(tester, upper, 9, "pruning above the automatic column threshold");
    check_svd(tester, upper.create_dense(), 9, "shared dense traversal");

    // Repeated coordinates can occupy more slots than the width of a row.
    using Repeated = Base::Matrix::CompiledSparseMatrix<double, 2, 2,
        Base::Matrix::CSRIndices<0, 0, 0, 0, 1>, Base::Matrix::CSRPointers<0, 4, 5>>;
    Repeated repeated;
    repeated.values = {9., 8., 7., 2., 1.};
    Base::Matrix::CompiledSparseSVD<Repeated> last;
    last.solve(repeated);
    tester.expect_near(last.is_valid() && last.get_S().data[0] == 2., true, 0,
        "the last stored value of a repeated CSR coordinate wins");
}

/** @brief Exercises a wide dependent block when a product of grid spacings underflows. */
inline void check_null_space(MCAPTester<double> &tester) {
    auto a = make_DenseMatrixZeros<double, 21, 20>();
    a(0, 0) = a(0, 1) = a(0, 2) = a(1, 1) = a(1, 2) = 1.;
    for (std::size_t i = 3; i < 20; ++i) {
        a(i - 1, i) = 1.;
    }
    check_svd(tester, a, 19, "dependent local block in a tall matrix");

    // The tiny column has an independent row. Rank estimation may omit it,
    // but the solver must not replace its positive length by a zero.
    a(19, 2) = 1e-100;
    auto solver = make_LinalgSolverSVD<decltype(a)>();
    solver.solve(a);
    check_factors(tester, a, solver, 19, "independent direction below the rank cutoff");
    tester.expect_near(solver.get_singular_values()(19) / 1e-100, 0.70710678118654752,
        1e-13, "a small independent component must survive basis completion");
}

/** @brief Checks the values-only interface and explicitly selected single-precision work. */
inline void check_options(MCAPTester<double> &tester) {
    using A = DenseMatrix_Type<float, 3, 2>;
    using Full = LinalgSolverSVD_Type<A>;
    using Values = LinalgSolverSVD_Type<A, false>;
    static_assert(std::is_same<Full, decltype(make_LinalgSolverSVD<A>())>::value &&
        VectorAccess<Full>::has_u && VectorAccess<Full>::has_vt, "The default SVD returns both bases.");
    static_assert(!VectorAccess<Values>::has_u && !VectorAccess<Values>::has_vt,
        "The values-only API must not expose singular vectors.");
    static_assert(sizeof(Values) < sizeof(Full), "Omitting vectors must also reduce workspace.");
    const auto a = make_DenseMatrix<3, 2>(1.f, 2.f, -3.f, 4.f, 5.f, 1.f);
    auto single = make_LinalgSolverSVD<A, true, 32, float>();
    single.solve(a);
    check_factors(tester, a, single, 2, "single-precision working columns");
    Values values;
    values.solve(a);
    tester.expect_near(values.is_valid() && values.numerical_rank() == 2, true, 0, "values-only rank");
    const auto spectrum = values.get_S();
    const auto expected = single.get_singular_values();
    for (std::size_t i = 0; i < expected.rows(); ++i) {
        tester.expect_near(spectrum(i), expected(i), 1e-5, "values-only and full decompositions agree");
    }

    const auto pair = make_DenseMatrix<2, 2>(3.0, 1.0, 1.0, 3.0);
    auto full_bits = make_LinalgSolverSVD<decltype(pair), false, 32, double, 52>();
    full_bits.solve(pair);
    DenseMatrix_Type<double, 2, 1> out;
    full_bits.get_singular_values(out);
    std::array<double, 2> buffer{};
    full_bits.get_singular_values(buffer);
    tester.expect_near(buffer[0] == out(0) && buffer[1] == out(1), true, 0,
        "fixed array and matrix outputs agree");
    tester.expect_near(full_bits.is_valid(), true, 0, "explicit full extraction count");
    tester.expect_near(out(0), 4, 1e-14, "largest singular value in caller-owned buffer");
    tester.expect_near(out(1), 2, 1e-14, "smallest singular value in caller-owned buffer");

    using Pair = decltype(pair);
    using Shared = LinalgSolverSVD_Type<Pair, false, 32, double, 52, SVDMode::Shared>;
    auto shared = make_LinalgSolverSVD<Pair, SVDMode::Shared, false, 32, double, 52>();
    static_assert(std::is_same<Shared, decltype(shared)>::value &&
        std::is_same<Shared, decltype(make_LinalgSolverSVD<Pair, false, 32, double, 52, SVDMode::Shared>())>::value &&
        Shared::Decomposition_Type::mode == SVDMode::Shared && !VectorAccess<Shared>::has_u &&
        !VectorAccess<Shared>::has_vt, "Both factory forms preserve mode and values-only settings.");
    shared.solve(pair);
    tester.expect_near(shared.is_valid(), true, 0, "shared values-only solve converges");
    const auto result = shared.get_singular_values();
    tester.expect_near(result(0), out(0), 1e-14, "shared largest singular value");
    tester.expect_near(result(1), out(1), 1e-14, "shared smallest singular value");
}

/** @brief Checks failed solves never expose stale vectors, singular values or rank. */
template <class Solver>
void check_invalid(MCAPTester<double> &tester, const Solver &solver, SVDStatus expected) {
    tester.expect_near(!solver.is_valid() && solver.status() == expected && solver.numerical_rank() == 0,
        true, 0, "invalid SVD status and rank");
    tester.expect_near(!any(solver.get_U()) && !any(solver.get_Vt()) &&
        !any(solver.get_S()) && !any(solver.get_singular_values()),
        true, 0, "invalid SVD getters return zero");
}

/** @brief Exercises the sweep cap, non-finite input, range checks and subsequent recovery. */
template <class T> void check_status(MCAPTester<double> &tester) {
    using A = DenseMatrix_Type<T, 3, 3>;
    auto solver = make_LinalgSolverSVD<A, true, 1>();
    check_invalid(tester, solver, SVDStatus::NotComputed);
    const auto hard = make_DenseMatrix<3, 3>(T(1), T(2), T(3), T(4), T(5), T(6), T(7), T(8), T(10));
    solver.solve(hard);
    check_invalid(tester, solver, SVDStatus::NoConvergence);
    tester.expect_near(solver.sweeps() == 1, true, 0, "one sweep budget is enforced");

    auto a = make_DenseMatrix<3, 3>(T(3), T(1), T(0), T(1), T(3), T(0), T(0), T(0), T(1));
    solver.solve(a);
    check_factors(tester, a, solver, 3, "last allowed sweep can converge");
    a(2, 2) = std::numeric_limits<T>::quiet_NaN();
    solver.solve(a);
    check_invalid(tester, solver, SVDStatus::NonFiniteInput);
    a(2, 2) = -std::numeric_limits<T>::infinity();
    solver.solve(a);
    check_invalid(tester, solver, SVDStatus::NonFiniteInput);
    const T largest = (std::numeric_limits<T>::max)();
    a = make_DenseMatrixZeros<T, 3, 3>();
    a(0, 0) = a(1, 0) = largest;
    solver.solve(a);
    check_invalid(tester, solver, SVDStatus::RangeLoss);
    a(0, 0) = a(1, 0) = T(0);
    solver.solve(a);
    check_factors(tester, a, solver, 0, "zero matrix is valid after an unsuccessful solve");
}

/** @brief Runs the reduced SVD regression suite for both public precisions. */
inline void run_all() {
    MCAPTester<double> tester;
    check_shapes<float>(tester);
    check_shapes<double>(tester);
    check_scale<float>(tester);
    check_scale<double>(tester);
    check_modes(tester);
    check_sparse(tester);
    check_null_space(tester);
    check_options(tester);
    check_status<float>(tester);
    check_status<double>(tester);
    tester.throw_error_if_test_failed();
}

} // namespace SingularValueDecompositionTests

#endif // CHECK_SINGULAR_VALUE_DECOMPOSITION_HPP_
