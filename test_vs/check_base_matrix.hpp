#ifndef CHECK_BASE_MATRIX_HPP_
#define CHECK_BASE_MATRIX_HPP_

#include <cmath>
#include <cstring>
#include <type_traits>
#include <iostream>
#include <limits>
#include <tuple>

#include "MCAP_tester.hpp"

#include "base_matrix.hpp"

template<typename T>
class CheckBaseMatrix {
public:
    /* Constructor */
    CheckBaseMatrix() {}

public:
    /* Function */
    void check_matrix_vector_creation(void);
    void check_matrix_swap(void);
    void check_matrix_multiply(void);
    void check_dense_product_order(void);
    void check_dense_diag_integral_arithmetic(void);
    void check_lu_decomposition(void);
    void check_compiled_sparse_lu(void);
    void check_gmres_k_and_inverse(void);
    void check_matrix_transpose_multiply(void);
    void check_determinant_and_trace(void);
    void check_diag_matrix(void);
    void check_sparse_matrix(void);
    void check_matrix_concatenation(void);
    void check_cholesky_decomposition(void);
    void check_qr_decomposition(void);
    void check_variable_sparse_matrix(void);
    void check_triangular_matrix(void);
    void check_complex(void);
    void check_eigen_values_and_vectors(void);
    void check_math(void);
    void check_convolve(void);
    void calc(void);
};

using namespace Tester;

template<typename T>
void CheckBaseMatrix<T>::calc(void) {

    check_matrix_vector_creation();

    check_matrix_swap();

    check_matrix_multiply();

    check_dense_product_order();

    check_lu_decomposition();

    check_compiled_sparse_lu();

    check_gmres_k_and_inverse();

    check_matrix_transpose_multiply();

    check_determinant_and_trace();

    check_determinant_and_trace();

    check_diag_matrix();

    check_sparse_matrix();

    check_matrix_concatenation();

    check_cholesky_decomposition();

    check_qr_decomposition();

    check_variable_sparse_matrix();

    check_triangular_matrix();

    check_complex();

    check_eigen_values_and_vectors();

    check_math();

    check_convolve();
}

template <typename T>
void CheckBaseMatrix<T>::check_matrix_vector_creation(void) {
    using namespace Base::Matrix;

    MCAPTester<T> tester;

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-3);
    //const T NEAR_LIMIT_SOFT = 1.0e-2F;

    /* 行列の作成 */
    Matrix<T, 2, 3> A;
    A(0, 0) = 1.0F; A(0, 1) = 2.0F; A(0, 2) = 3.0F;
    A(1, 0) = 4.0F; A(1, 1) = 5.0F; A(1, 2) = 6.0F;

    /* ベクトルの作成 */
    Vector<T, 3> one_vec = Vector<T, 3>::Ones();

    for (size_t i = 0; i < one_vec.size(); ++i) {
        tester.expect_near(one_vec[i], static_cast<T>(1), NEAR_LIMIT_STRICT,
            "check Vector Ones.");
    }

    Vector<T, 3> b;
    b[0] = 1.0F;
    b[1] = 2.0F;
    b[2] = 3.0F;

    Vector<T, 2> c;
    c[0] = 4.0F;
    c[1] = 5.0F;

    Vector<T, 3> b_add_b = b + b;

    Vector<T, 3> b_add_b_answer({ 2, 4, 6 });

    tester.expect_near(b_add_b.data, b_add_b_answer.data, NEAR_LIMIT_STRICT,
        "check Vector add.");

    Matrix<T, 2, 3> A_add_A = A + A;

    Matrix<T, 2, 3> A_add_A_answer({
        {2, 4, 6},
        {8, 10, 12}
        });

    tester.expect_near(A_add_A.data, A_add_A_answer.data, NEAR_LIMIT_STRICT,
        "check Matrix add.");

    Vector<T, 3> r = b * static_cast<T>(3.0F);
    //std::cout << "scalar calc ";
    //for (size_t i = 0; i < r.size(); ++i) {
    //    std::cout << r[i] << " ";
    //}
    //std::cout << std::endl;
    //std::cout << std::endl;

    Vector<T, 3> r_answer({ 3, 6, 9 });
    tester.expect_near(r.data, r_answer.data, NEAR_LIMIT_STRICT,
        "check Vector multiply.");

    T b_dot = b.dot(b);
    //std::cout << "b dot b = ";
    //std::cout << b_dot << " ";
    //std::cout << std::endl;
    //std::cout << std::endl;

    T b_dot_answer = 14.0F;
    tester.expect_near(b_dot, b_dot_answer, NEAR_LIMIT_STRICT, "check Vector dot.");

    /* Matrix fill */
    Matrix<T, 2, 3> A_fill;
    A_fill.fill(static_cast<T>(7));

    Matrix<T, 2, 3> A_fill_answer({
        {7, 7, 7},
        {7, 7, 7}
        });

    tester.expect_near(A_fill.data, A_fill_answer.data, NEAR_LIMIT_STRICT,
        "check Matrix fill.");


    tester.throw_error_if_test_failed();
}

template <typename T>
void CheckBaseMatrix<T>::check_matrix_swap(void) {
    using namespace Base::Matrix;

    MCAPTester<T> tester;

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-3);
    //const T NEAR_LIMIT_SOFT = 1.0e-2F;

    Matrix<T, 2, 3> A;
    A(0, 0) = 1.0F; A(0, 1) = 2.0F; A(0, 2) = 3.0F;
    A(1, 0) = 4.0F; A(1, 1) = 5.0F; A(1, 2) = 6.0F;

    Vector<T, 3> b;
    b[0] = 1.0F;
    b[1] = 2.0F;
    b[2] = 3.0F;

    /* スワップ */
    Matrix<T, 3, 3>Test_swap({ {1, 2, 3}, {4, 5, 6}, {7, 8, 9} });
    matrix_col_swap(0, 2, Test_swap);
    //std::cout << "Test_swap = " << std::endl;
    //for (size_t j = 0; j < 3; ++j) {
    //    for (size_t i = 0; i < 3; ++i) {
    //        std::cout << Test_swap(j, i) << " ";
    //    }
    //    std::cout << std::endl;
    //}
    //std::cout << std::endl;

    Matrix<T, 3, 3>Test_swap_answer({ {3, 2, 1}, {6, 5, 4}, {9, 8, 7} });
    tester.expect_near(Test_swap.data, Test_swap_answer.data, NEAR_LIMIT_STRICT,
        "check Matrix row swap.");


    tester.throw_error_if_test_failed();
}

template <typename T>
void CheckBaseMatrix<T>::check_matrix_multiply(void) {
    using namespace Base::Matrix;

    MCAPTester<T> tester;

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-3);
    //const T NEAR_LIMIT_SOFT = 1.0e-2F;

    Matrix<T, 2, 3> A;
    A(0, 0) = 1.0F; A(0, 1) = 2.0F; A(0, 2) = 3.0F;
    A(1, 0) = 4.0F; A(1, 1) = 5.0F; A(1, 2) = 6.0F;

    Vector<T, 3> b;
    b[0] = 1.0F;
    b[1] = 2.0F;
    b[2] = 3.0F;

    Vector<T, 2> c;
    c[0] = 4.0F;
    c[1] = 5.0F;

    /* 行列とベクトルの積 */
    Vector<T, 2> x = A * b;
    //std::cout << "A * b = ";
    //for (size_t i = 0; i < x.size(); ++i) {
    //    std::cout << x[i] << " ";
    //}
    //std::cout << std::endl;
    //std::cout << std::endl;

    Vector<T, 2> x_answer({ 14, 32 });
    tester.expect_near(x.data, x_answer.data, NEAR_LIMIT_STRICT,
        "check Matrix multiply Vector.");

    /* ベクトルと行列の積 */
    ColVector<T, 2> c_col(c);
    ColVector<T, 3> y = c_col * A;
    //std::cout << "c^T * A = ";
    //for (size_t i = 0; i < y.size(); ++i) {
    //    std::cout << y[i] << " ";
    //}
    //std::cout << std::endl;
    //std::cout << std::endl;

    ColVector<T, 3> y_answer({ 24, 33, 42 });
    tester.expect_near(y.data, y_answer.data, NEAR_LIMIT_STRICT,
        "check Column Vector multiply Matrix.");

    /* ベクトルと行列の積 2 */
    Vector<T, 2> d;
    d[0] = 1.0F; d[1] = 2.0F;
    Matrix<T, 1, 3> BB;
    BB(0, 0) = 3.0F; BB(0, 1) = 4.0F; BB(0, 2) = 5.0F;
    Matrix<T, 2, 3> Y = d * BB;
    //std::cout << "Y = " << std::endl;
    //for (size_t j = 0; j < Y.rows(); ++j) {
    //    for (size_t i = 0; i < Y.cols(); ++i) {
    //        std::cout << Y(j, i) << " ";
    //    }
    //    std::cout << std::endl;
    //}
    //std::cout << std::endl;

    Matrix<T, 2, 3> Y_answer({ {3, 4, 5}, { 6, 8, 10 } });
    tester.expect_near(Y.data, Y_answer.data, NEAR_LIMIT_STRICT,
        "check Row Vector multiply Matrix.");

    /* 行列と行列の積 */
    Matrix<T, 2, 3> E_;
    E_(0, 0) = 1.0F; E_(0, 1) = 2.0F; E_(0, 2) = 3.0F;
    E_(1, 0) = 4.0F; E_(1, 1) = 5.0F; E_(1, 2) = 6.0F;

    Matrix<T, 3, 2> F;
    F(0, 0) = 7.0F; F(1, 0) = 8.0F; F(2, 0) = 9.0F;
    F(0, 1) = 10.0F; F(1, 1) = 11.0F; F(2, 1) = 12.0F;

    Matrix<T, 3, 3> G = F * E_;
    //std::cout << "F * E_ = " << std::endl;
    //for (size_t j = 0; j < 3; ++j) {
    //    for (size_t i = 0; i < 3; ++i) {
    //        std::cout << G(j, i) << " ";
    //    }
    //    std::cout << std::endl;
    //}
    //std::cout << std::endl;

    Matrix<T, 3, 3> G_answer({
        {47, 64, 81},
        {52, 71, 90},
        {57, 78, 99}
        });
    tester.expect_near(G.data, G_answer.data, NEAR_LIMIT_STRICT,
        "check Matrix multiply Matrix.");


    tester.throw_error_if_test_failed();
}

template <typename T>
void CheckBaseMatrix<T>::check_dense_product_order(void) {
    using namespace Base::Matrix;
    MCAPTester<T> tester;

#ifndef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
    using IndexRange::UseArithmeticPack;
    static_assert(!UseArithmeticPack<float, 6, 6, 6>::value &&
                  !UseArithmeticPack<float, 8, 8, 8>::value,
                  "Small float products use the coordinate kernel.");
    static_assert(UseArithmeticPack<float, 9, 1, 1>::value &&
                  UseArithmeticPack<float, 1, 9, 1>::value &&
                  UseArithmeticPack<float, 1, 1, 9>::value &&
                  UseArithmeticPack<float, 1, 1, 0>::value,
                  "A large or empty axis uses the bounded pack kernel.");
    using IndexRange::UseElementwisePack;
    static_assert(!UseElementwisePack<float, 140, 1>::value &&
                  !UseElementwisePack<float, 1, 256>::value &&
                  !UseElementwisePack<float, 2, 32>::value &&
                  UseElementwisePack<float, 257, 1>::value &&
                  UseElementwisePack<float, 5, 13>::value &&
                  UseElementwisePack<float, 2, 0>::value &&
                  UseElementwisePack<double, 2, 10>::value,
                  "Only bounded nonempty float shapes use coordinate elementwise operations.");
#endif

    Matrix<T, 2, 10> horizon, increments;
    horizon(1, 9) = T(7);
    increments(1, 9) = T(3);
    const auto horizon_sum = horizon + increments;
    tester.expect_near(horizon_sum(1, 9), T(10), T(0),
        "check elementwise addition at the end of a control horizon.");
    MatrixSubMatrix::compute(horizon, increments, horizon);
    tester.expect_near(horizon(1, 9), T(4), T(0),
        "check elementwise subtraction with an aliased output.");
    Matrix<T, 140, 1> primal;
    primal(139, 0) = T(0);
    const auto negated_primal = -primal;
    const T negative_zero_tail = -T(0);
    tester.expect_near(T(std::memcmp(&negated_primal(139, 0), &negative_zero_tail, sizeof(T)) == 0),
        T(1), T(0), "check signed zero at the end of a long column.");

    // Each EKF-sized dot product loses its second term to rounding before
    // the first and third terms cancel. Power-of-two factors scale exactly.
    Matrix<T, 6, 6> a, b, expected_small;
    for (std::size_t i = 0; i < 6; ++i) {
        a(i, 0) = T(1e20);
        a(i, 1) = T(1);
        a(i, 2) = -a(i, 0);
        a(i, 5) = static_cast<T>(i + 1);
        for (std::size_t j = 0; j < 6; ++j) {
            b(i, j) = static_cast<T>(1u << j);
            expected_small(i, j) = a(i, 5) * b(i, j);
        }
    }
    tester.expect_near((a * b).data, expected_small.data, T(0),
        "check 6x6 product keeps the reduction order in every entry.");

    // The cancellation straddles the pack boundary in a rectangular product.
    Matrix<T, 9, 10> left;
    Matrix<T, 10, 1> right;
    Matrix<T, 9, 1> expected;
    for (std::size_t i = 0; i < 9; ++i) {
        left(i, 0) = T(1e20);
        left(i, 4) = T(1);
        left(i, 5) = -left(i, 0);
        left(i, 9) = static_cast<T>(i + 1);
        expected(i, 0) = left(i, 9);
    }
    for (std::size_t k = 0; k < 10; ++k) {
        right(k, 0) = T(1);
    }
    const auto product = left * right;
    tester.expect_near(product.data, expected.data, T(0),
        "check dense product reduction order and rectangular pack tails.");

    // Negation also runs on a rectangular pack. Check its final row and column.
    left(8, 9) = T(0);
    const auto negated = -left;
    const T negative_zero_value = -T(0);
    tester.expect_near(T(std::memcmp(&negated(8, 9), &negative_zero_value, sizeof(T)) == 0),
        T(1), T(0), "check dense negation preserves negative zero at the pack tail.");

    // With one factor there are no further terms to accumulate.
    Matrix<T, 1, 1> negative_zero{{-T(0)}};
    Matrix<T, 1, 2> factors{{T(1), T(2)}};
    const auto zeros = negative_zero * factors;
#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_
    const T expected_zero = T(0); // The loop adds the first term to +0.
#else
    const T expected_zero = -T(0); // The template paths start at the first term.
#endif
    for (std::size_t j = 0; j < 2; ++j) {
        tester.expect_near(T(std::memcmp(&zeros(0, j), &expected_zero, sizeof(T)) == 0),
            T(1), T(0), "check dense product preserves the sign of zero.");
    }
    tester.throw_error_if_test_failed();
}

template <typename T>
void CheckBaseMatrix<T>::check_dense_diag_integral_arithmetic(void) {
    using namespace Base::Matrix;
    MCAPTester<int> tester;
    const Matrix<T, 2, 2> a{{T(0), T(2)}, {T(0), T(3)}};
    const Matrix<T, 2, 2> b{{T(1), T(0)}, {T(-2), T(4)}};
    const DiagMatrix<T, 2> d{T(2), T(-3)};
    const DiagMatrix<T, 2> e{T(0), T(1)};

    const auto sum = a + b;
    const auto diff = a - b;
    const auto negated = -a;
    const auto product = a * b;
    const auto diag_sum = d + e;
    const auto diag_diff = d - e;
    const auto diag_product = d * e;
    const auto left_sum = d + a;
    const auto right_sum = a + d;
    const auto left_diff = d - a;
    const auto right_diff = a - d;
    const auto left_product = d * a;
    const auto right_product = a * d;

    const auto check = [&](int actual, int expected, const char* message) {
        tester.expect_near(actual, static_cast<int>(static_cast<T>(expected)), 0, message);
    };
    for (std::size_t i = 0; i < 2; ++i) {
        const int di = d.data[i];
        const int ei = e.data[i];
        check(diag_sum.data[i], di + ei, "check diag + diag.");
        check(diag_diff.data[i], di - ei, "check diag - diag.");
        check(diag_product.data[i], di * ei, "check diag * diag.");
        for (std::size_t j = 0; j < 2; ++j) {
            const int x = a.data[j][i];
            const int y = b.data[j][i];
            const int on_diag = i == j ? di : 0;
            check(sum.data[j][i], x + y, "check dense + dense.");
            check(diff.data[j][i], x - y, "check dense - dense.");
            check(negated.data[j][i], -x, "check dense unary minus.");
            const int dot = a.data[0][i] * b.data[j][0] + a.data[1][i] * b.data[j][1];
            check(product.data[j][i], dot, "check dense * dense.");
            check(left_sum.data[j][i], x + on_diag, "check diag + dense.");
            check(right_sum.data[j][i], x + on_diag, "check dense + diag.");
            // Negation is stored as T before adding the diagonal.
            check(left_diff.data[j][i], static_cast<int>(static_cast<T>(-x)) + on_diag,
                "check diag - dense.");
            check(right_diff.data[j][i], x - on_diag, "check dense - diag.");
            check(left_product.data[j][i], di * x, "check diag * dense.");
            check(right_product.data[j][i], x * d.data[j], "check dense * diag.");
        }
    }
    tester.throw_error_if_test_failed();
}

// User-defined arithmetic can observe both operand order and element visits.
inline void check_dense_diag_custom_scalar() {
    using namespace Base::Matrix;
    struct Number {
        Number(int n = 0, int* log = nullptr) : value(n), visits(log) {}
        Number operator+(const Number& rhs) const {
            if (visits) {
                *visits = 10 * *visits + value;
            }
            return Number(2 * value + rhs.value);
        }
        Number& operator+=(const Number& rhs) { return *this = *this + rhs; }
        Number operator*(const Number& rhs) const { return Number(10 * value + rhs.value); }
        int value;
        int* visits;
    };

    int visits = 0;
    Matrix<Number, 2, 2> a{{Number(1, &visits), Number(2, &visits)},
                           {Number(3, &visits), Number(4, &visits)}};
    const DiagMatrix<Number, 2> d{7, 8};
    const auto sum = a + a;
    const auto product = a * a;
    const auto left_product = d * a;
    const auto right_product = a * d;
    MCAPTester<int> tester;
#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_
    tester.expect_near(visits, 1234, 0, "check custom scalar loop visit order.");
    tester.expect_near(product(0, 0).value, 45, 0, "check custom scalar loop accumulation.");
#else
    tester.expect_near(visits, 4321, 0, "check custom scalar recursive visit order.");
    tester.expect_near(product(0, 0).value, 57, 0, "check custom scalar recursive accumulation.");
#endif
    tester.expect_near(sum(0, 1).value, 6, 0, "check custom scalar sum.");
    tester.expect_near(left_product(0, 1).value, 72, 0, "check diag is the left factor.");
    tester.expect_near(right_product(0, 1).value, 28, 0, "check diag is the right factor.");
    tester.throw_error_if_test_failed();
}

/** @brief Distinguishes consecutive corrections for the scalar system -2x = 1. */
template <typename T, class Solver, class Input>
void check_lu_refinement_passes(MCAPTester<T>& tester, const Solver& lu, const Input& a) {
    const Base::Matrix::Vector<T, 1> rhs{1}, initial{T(1e20)};
    // The first residual loses the unit term to rounding. Only the second
    // pass, starting from zero, can recover the exact solution.
    tester.expect_near(lu.template refine<1>(a, rhs, initial)[0], T(0), T(0),
        "First correction cancels the large initial estimate.");
    tester.expect_near(lu.template refine<2>(a, rhs, initial)[0], T(-0.5), T(0),
        "Second correction uses the estimate from the first pass.");
}

template <typename T>
void CheckBaseMatrix<T>::check_lu_decomposition(void) {
    using namespace Base::Matrix;

    MCAPTester<T> tester;

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-3);
    //const T NEAR_LIMIT_SOFT = 1.0e-2F;

    Vector<T, 3> b;
    b[0] = 1.0F;
    b[1] = 2.0F;
    b[2] = 3.0F;

    /* LU分解 */
    Matrix<T, 3, 3> H({ {1, 2, 9}, {8, 5, 4}, {6, 3, 7} });

    LUDecomposition<T, 3> lu;
    lu.division_min = static_cast<T>(1.0e-10F);

    Vector<T, 3> xx = lu.solve(H, b);

    Matrix<T, 3, 3> L = lu.get_L();

    // Partial pivoting changes the individual factors; PA = LU is invariant.
    auto permuted_H = lu.get_P() * H;
    auto reconstructed_H = L * lu.get_U();
    tester.expect_near(reconstructed_H.data, permuted_H.data, NEAR_LIMIT_STRICT,
        "check pivoted LU Decomposition PA equals LU.");
    for (std::size_t i = 0; i < 3; ++i) {
        tester.expect_near(L(i, i), static_cast<T>(1), NEAR_LIMIT_STRICT,
            "check LU Decomposition L unit diagonal.");
    }

    Vector<T, 3> xx_answer({ 0.652632F, -0.821053F, 0.221053F });
    tester.expect_near(xx.data, xx_answer.data, NEAR_LIMIT_STRICT,
        "check LU Decomposition solve.");

    const Vector<T, 3> initial;
    tester.expect_near(lu.template refine<0>(H, b, xx).data, xx.data, T(0),
        "Zero corrections preserve the initial estimate.");
    tester.expect_near(lu.template refine<1>(H, b, initial).data, xx.data, T(0),
        "One correction from zero solves the pivoted system.");
    tester.expect_near(lu.template refine<2, double>(H, b, initial).data,
        lu.template refine<double>(H, b, initial, 2).data, T(0),
        "Compile-time and runtime correction counts agree with double residuals.");

    T det = lu.get_determinant();

    T det_answer = -95.0F;
    tester.expect_near(det, det_answer, NEAR_LIMIT_STRICT,
        "check Matrix determinant.");

    // A single column has no entries below the unit diagonal.
    Matrix<T, 1, 1> single;
    single(0, 0) = T(-2);
    LUDecomposition<T, 1> scalar;
    scalar.solve(single);
    tester.expect_near(scalar.get_L()(0, 0), T(1), T(0), "1x1 L");
    tester.expect_near(scalar.get_U()(0, 0), T(-2), T(0), "1x1 U");
    tester.expect_near(scalar.get_P()(0, 0), T(1), T(0), "1x1 P");
    tester.expect_near(scalar.get_determinant(), T(-2), T(0), "1x1 determinant");
    check_lu_refinement_passes(tester, scalar, single);
    scalar.division_min = T(3);
    scalar.solve(single);
    tester.expect_near(scalar.get_determinant(), T(0), T(0),
        "A rejected nonzero pivot gives a zero determinant.");
    const Vector<T, 1> estimate({ T(3) });
    tester.expect_near(scalar.template refine<2>(single, estimate, estimate).data,
        estimate.data, T(0), "Invalid factors leave the estimate unchanged.");

#ifndef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
    // Cross the shared traversal threshold with a partial final pack. Keep
    // the large fixtures off the stack on targets with small default stacks.
    constexpr std::size_t N = 257;
    const auto pivot = [](std::size_t i) {
        return i == 0 ? N - 1 : (i == N - 1 ? 0 : i);
    };
    static Matrix<T, N, N> input;
    // Form PA = LU exactly. Each term before the diagonal contributes
    // (1/2)(1/4), and the final pivot is 2.
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            input(pivot(i), j) = T(i < j ? i : j) / T(8)
                + (i == j ? T(1) : (i > j ? T(0.5) : T(0.25)));
        }
    }
    input(pivot(N - 1), N - 1) += T(1);
    static LUDecomposition<T, N, true> large;
    large.solve(input);
    static const auto lower = large.get_L();
    static const auto upper = large.get_U();
    static const auto permutation = large.get_P();
    for (std::size_t i = 0; i < N; ++i) {
        const T diagonal = i == N - 1 ? T(2) : T(1);
        for (std::size_t j = 0; j < N; ++j) {
            tester.expect_near(lower(i, j), i == j ? T(1) : (i > j ? T(0.5) : T(0)),
                T(0), "Large LU lower triangle");
            tester.expect_near(upper(i, j), i == j ? diagonal : (i < j ? T(0.25) : T(0)),
                T(0), "Large LU upper triangle");
            tester.expect_near(permutation(i, j), T(pivot(i) == j), T(0), "Large LU permutation");
        }
    }
    tester.expect_near(large.get_determinant(), T(-2), T(0), "Large LU odd permutation");
#endif

    tester.throw_error_if_test_failed();
}

namespace CompiledSparseLUTests {
using namespace Base::Matrix;

#if !defined(BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_) && !defined(BASE_MATRIX_USE_FOR_LOOP_OPERATION_)
namespace Detail = TemplatesOperation::SparseDetail;

/** @brief Forms a tridiagonal CSR with two entries at each end and three in every interior row. */
template <class Slots, class Rows> struct Tridiagonal;
template <std::size_t... S, std::size_t... R>
struct Tridiagonal<Detail::IndexPack<S...>, Detail::IndexPack<R...>> {
    static constexpr std::size_t N = sizeof...(R) - 1;
    using Indices = CSRIndices<((S + 1) / 3 + (S + 1) % 3 - 1)...>;
    using Pointers = CSRPointers<(R == 0 ? 0 : (R == N ? 3 * N - 2 : 3 * R - 1))...>;
    using Input = CompiledSparseMatrix<float, N, N, Indices, Pointers>;
};

using Band32 = Tridiagonal<Detail::MakeIndexPack<3 * 32 - 2>::type,
    Detail::MakeIndexPack<32 + 1>::type>::Input;
static_assert(CompiledSparseLU<Band32>::mode == SparseLUMode::Pruned,
    "A narrow 32-row band still benefits from fixed sparse updates.");
#endif

/**
 * @brief Checks both pivot rules against dense LU on the same coefficients.
 *
 * Reuse the solver so each pass must clear its old permutation, fill-in and
 * failure state. The residual checks are independent of the dense solver.
 */
template <typename T, class I, class P, bool Cache, SparseLUMode Mode>
void compare(MCAPTester<T>& tester,
    CompiledSparseLU<CompiledSparseMatrix<T, 3, 3, I, P>, Cache, Mode>& sparse,
    const CompiledSparseMatrix<T, 3, 3, I, P>& a) {
    using Lower = decltype(create_LowerTriangularSparseMatrix<T, 3, 3>());
    using Upper = decltype(create_UpperTriangularSparseMatrix<T, 3, 3>());
    static_assert(std::is_same<decltype(sparse.get_L()), const Lower&>::value,
        "get_L must borrow the lower CSR factor.");
    static_assert(std::is_same<decltype(sparse.get_U()), const Upper&>::value,
        "get_U must borrow the upper CSR factor.");

    const T tolerance = std::is_same<T, double>::value ? T(1e-11) : T(1e-4);
    const auto original = a.values;
    const auto matrix = output_dense_matrix(a);
    const Vector<T, 3> b{1, 2, 3};
    const Vector<T, 3> initial{2, -1, 1};
    LUDecomposition<T, 3, Cache> dense;
    for (bool scaled : {false, true}) {
        dense.division_min = sparse.division_min;
        if (scaled) {
            dense.solve_scaled(matrix);
            sparse.solve_scaled(a);
        } else {
            dense.solve(matrix);
            sparse.solve(a);
        }
        tester.expect_near(a.values, original, T(0), "Sparse LU preserves its input.");
        tester.expect_near(sparse.is_valid(), dense.is_valid(), T(0), "Sparse LU validity.");
        tester.expect_near(sparse.is_singular(), dense.is_singular(), T(0), "Sparse LU singularity.");
        tester.expect_near(sparse.threshold_was_adjusted(), dense.threshold_was_adjusted(), T(0),
            "Sparse LU threshold adjustment.");
        tester.expect_near(sparse.division_min, dense.division_min, T(0), "Sparse LU threshold.");
        tester.expect_near(sparse.get_determinant(), dense.get_determinant(), tolerance,
            "Sparse LU signed determinant.");
        const auto x = sparse.solve_rhs(b);
        tester.expect_near(x.data, dense.solve_rhs(b).data, tolerance, "Sparse LU solve_rhs.");
        const auto refined = sparse.template refine<2, double>(a, b, initial);
        tester.expect_near(refined.data, sparse.template refine<double>(a, b, initial, 2).data,
            T(0), "Sparse LU compile-time and runtime corrections agree.");
        tester.expect_near(refined.data, dense.template refine<double>(matrix, b, initial, 2).data,
            tolerance, "Sparse LU refinement with double residuals.");
        if (!dense.is_valid()) {
            tester.expect_near(x.data, Vector<T, 3>().data, T(0), "Failed sparse solve returns zero.");
            tester.expect_near(refined.data, initial.data, T(0), "Failed sparse LU preserves estimate.");
            continue;
        }
        const auto lower = output_dense_matrix(sparse.get_L());
        const auto upper = output_dense_matrix(sparse.get_U());
        tester.expect_near(lower.data, dense.get_L().data, tolerance, "Sparse lower triangle.");
        tester.expect_near(upper.data, dense.get_U().data, tolerance, "Sparse upper triangle.");
        tester.expect_near(sparse.get_P().data, dense.get_P().data, T(0), "Sparse LU permutation.");
        tester.expect_near((lower * upper).data, (sparse.get_P() * matrix).data, tolerance,
            "Sparse LU satisfies PA = LU.");
        tester.expect_near((matrix * x).data, b.data, tolerance, "Sparse LU satisfies Ax = b.");
        tester.expect_near((matrix * sparse.solve_rhs(initial)).data, initial.data, tolerance,
            "Sparse LU handles a different right-hand side.");
        tester.expect_near(sparse.template refine<0>(a, b, initial).data, initial.data, T(0),
            "Zero sparse corrections preserve the initial estimate.");
    }
}

/** @brief Varies pivot order and fill-in without changing the input CSR type. */
template <typename T, bool Cache, SparseLUMode Mode>
void check_pivots(MCAPTester<T>& tester) {
    using Input = CompiledSparseMatrix<T, 3, 3, CSRIndices<0, 0, 2, 1, 2>,
        CSRPointers<0, 1, 3, 5>>;
    CompiledSparseLU<Input, Cache, Mode> solver;
    tester.expect_near(solver.is_valid(), false, T(0), "A new sparse solver has no factors.");
    solver.division_min = T(-1);
    compare(tester, solver, Input{1, 3, 8, 2, 4}); // Two swaps move an established multiplier.
    compare(tester, solver, Input{6, 3, 8, 2, 4}); // Only the second pivot swaps.
    compare(tester, solver, Input{3, -3, 8, 2, 4}); // Equal magnitudes retain the first row.
    compare(tester, solver, Input{1, 3, 8, 0, 4}); // A stored zero is the sole candidate.
    compare(tester, solver, Input{1, 3, 8, 2, 4});
}
} // namespace CompiledSparseLUTests

/** @brief Exercises triangular CSR factorization, pivoting and reuse. */
template <typename T>
void CheckBaseMatrix<T>::check_compiled_sparse_lu(void) {
    using namespace Base::Matrix;
    using namespace CompiledSparseLUTests;
    MCAPTester<T> tester;
    check_pivots<T, false, SparseLUMode::Automatic>(tester);
    check_pivots<T, true, SparseLUMode::Automatic>(tester);
    check_pivots<T, false, SparseLUMode::Loop>(tester);
    check_pivots<T, true, SparseLUMode::Fixed>(tester);
    check_pivots<T, false, SparseLUMode::Pruned>(tester);
    check_pivots<T, true, SparseLUMode::Shared>(tester);

    // Elimination creates the missing (1,1) pivot candidate. Varying (2,1)
    // changes the second pivot and can cancel the last diagonal exactly.
    using Fill = CompiledSparseMatrix<T, 3, 3, CSRIndices<0, 1, 0, 2, 1, 2>,
        CSRPointers<0, 2, 4, 6>>;
    CompiledSparseLU<Fill> fill;
    for (T y : {T(2), T(4), T(-3)}) {
        compare(tester, fill, Fill{2, 6, 1, 1, y, 1});
    }
    // The final slot at a repeated coordinate wins even for row scales and
    // residuals. The discarded value would otherwise change the scaled pivot.
    using Repeated = CompiledSparseMatrix<T, 3, 3, CSRIndices<2, 0, 2, 0, 1, 2, 0>,
        CSRPointers<0, 3, 5, 7>>;
    CompiledSparseLU<Repeated, true> repeated;
    const Repeated a{80, 4, 1, 1, 2, 3, 2};
    compare(tester, repeated, Repeated{80, 1, 1, 1, 2, 3, 6}); // Row 2 wins the first pivot.
    compare(tester, repeated, a);
    const Vector<T, 3> b{5, 3, 5};
    const auto ones = Vector<T, 3>::Ones();
    tester.expect_near(repeated.solve(a, b).data, ones.data, T(1e-5),
        "Sparse LU solves the input and right-hand side together.");
    tester.expect_near(repeated.template solve_refined<double>(a, b, 2).data, ones.data,
        T(1e-5), "Sparse LU uses the final value at repeated columns.");

    using MissingRow = CompiledSparseMatrix<T, 3, 3, CSRIndices<1, 0, 2>,
        CSRPointers<0, 1, 1, 3>>;
    CompiledSparseLU<MissingRow> missing;
    compare(tester, missing, MissingRow{1, 2, 3});
    using Empty = CompiledSparseMatrix<T, 3, 3, CSRIndices<0>, CSRPointers<0, 0, 0, 0>>;
    CompiledSparseLU<Empty> empty;
    empty.solve(Empty{});
    tester.expect_near(empty.is_singular(), true, T(0), "Empty CSR has no pivot candidates.");
    using ZeroOrder = CompiledSparseMatrix<T, 0, 0, CSRIndices<0>, CSRPointers<0>>;
    CompiledSparseLU<ZeroOrder> zero_order;
    zero_order.solve(ZeroOrder{});
    tester.expect_near(zero_order.is_valid(), true, T(0), "A zero-order matrix has no failed pivot.");
    tester.expect_near(zero_order.get_determinant(), T(1), T(0), "The empty diagonal product is one.");
#ifdef BASE_MATRIX_USE_STD_VECTOR_
    auto truncated = a;
    truncated.values.pop_back();
    tester.expect_near(repeated.template refine<2>(truncated, b, b).data, b.data,
        T(0), "Sparse refinement preserves the estimate for truncated CSR storage.");
    repeated.solve(truncated);
    tester.expect_near(repeated.is_valid(), false, T(0), "Reject truncated CSR storage.");
#endif

    using Single = CompiledSparseMatrix<T, 1, 1, CSRIndices<0>, CSRPointers<0, 1>>;
    CompiledSparseLU<Single, true> single;
    const Single negative{-2};
    single.solve(negative);
    check_lu_refinement_passes(tester, single, negative);
    single.division_min = T(1);
    for (T value : {std::nextafter(T(1), T(0)), T(1), std::nextafter(T(1), T(2))}) {
        single.solve_scaled(Single{-value});
        tester.expect_near(single.is_valid(), value >= T(1), T(0),
            "Only pivots strictly below the threshold are rejected.");
    }
    const T tiny = T(1e-35);
    single.division_min = tiny;
    single.solve(Single{tiny});
    single.division_min = T(1);
    tester.expect_near(single.solve_rhs(Vector<T, 1>{tiny})[0], T(1), T(0),
        "A tiny accepted pivot uses direct division even after a threshold change.");

    // A unique structural candidate can tie the zero diagonal after scaling.
    using Shift = CompiledSparseMatrix<T, 2, 2, CSRIndices<1, 0, 1>, CSRPointers<0, 1, 3>>;
    const Shift shifted{T(1), std::numeric_limits<T>::min(), std::numeric_limits<T>::max()};
    CompiledSparseLU<Shift> shift;
    shift.division_min = std::numeric_limits<T>::min();
    shift.solve(shifted);
    tester.expect_near(shift.is_valid(), true, T(0), "Unscaled pivot takes the only candidate.");
    shift.solve_scaled(shifted);
    tester.expect_near(shift.is_singular(), true, T(0),
        "Underflowed scaled scores retain the first row on a zero tie.");

    // A borrowed factor can itself be the next input when its CSR types match.
    // Resetting the work arrays before reading the input would erase these entries.
    using Lower = decltype(create_LowerTriangularSparseMatrix<T, 3, 3>());
    using Upper = decltype(create_UpperTriangularSparseMatrix<T, 3, 3>());
    const Lower lower{T(1), T(0.25), T(1), T(-0.5), T(0.25), T(1)};
    const Upper upper{2, 1, -1, 3, 1, 4};
    CompiledSparseLU<Lower> lower_solver;
    lower_solver.solve(lower);
    lower_solver.solve(lower_solver.get_L());
    tester.expect_near(lower_solver.is_valid(), true, T(0), "Reusing the lower CSR factor.");
    tester.expect_near(lower_solver.get_L().values, lower.values, T(0),
        "An aliased unit lower factor survives factorization.");
    // Scaled pivoting leaves L(1,0) = 2. The following ordinary solve swaps
    // rows, so refinement must retain a snapshot of the original lower factor.
    lower_solver.solve_scaled(Lower{1, 2, 4, 0, 0, 1});
    const auto alias_x = lower_solver.solve_refined(lower_solver.get_L(), Vector<T, 3>{1, 3, 1}, 1);
    tester.expect_near(alias_x.data, ones.data, T(0), "Refinement uses the unmodified lower input.");
    CompiledSparseLU<Upper> upper_solver;
    upper_solver.solve(upper);
    upper_solver.solve_scaled(upper_solver.get_U());
    tester.expect_near(upper_solver.is_valid(), true, T(0), "Reusing the upper CSR factor.");
    tester.expect_near(upper_solver.get_U().values, upper.values, T(0),
        "An aliased upper factor survives scaled factorization.");
    tester.throw_error_if_test_failed();
}

/** @brief Checks the first innovation covariance of the two-wheel vehicle EKF. */
inline void check_gmres_ekf_inverse() {
    using namespace Base::Matrix;
    MCAPTester<double> tester;

    // Preserve the rounded inputs. The independent blocks have orders two and three.
    Matrix<double, 5, 5> a;
    a(0, 0) = a(2, 2) = 3.0000999999999998;
    a(1, 1) = 3.0000249999999999;
    a(3, 3) = 2.2334982400000003;
    a(4, 4) = 3.0;
    a(0, 4) = a(4, 0) = 0.01;
    a(1, 2) = a(2, 1) = 0.005;
    a(2, 3) = a(3, 2) = 0.0048320000000000004;

    const auto result = gmres_k_matrix_inv(a, 0.0, 1.0e-23, Matrix<double, 5, 5>());
    const auto product = a * std::get<0>(result);
    for (std::size_t j = 0; j < 5; ++j) {
        tester.expect_near(std::get<1>(result)[j], 0.0, 1.0e-13,
            "Each EKF inverse column has a small true residual.");
        const std::size_t block_size = (j == 0 || j == 4) ? 2 : 3;
        tester.expect_near(std::get<2>(result)[j] <= block_size, true, 0.0,
            "GMRES stops when the current block has no independent direction left.");
        for (std::size_t i = 0; i < 5; ++i) {
            tester.expect_near(product(i, j), i == j ? 1.0 : 0.0, 1.0e-13,
                "GMRES must retain all columns of the EKF inverse.");
        }
    }
    tester.throw_error_if_test_failed();
}

template <typename T>
void CheckBaseMatrix<T>::check_gmres_k_and_inverse(void) {
    using namespace Base::Matrix;

    MCAPTester<T> tester;

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-3);
    //const T NEAR_LIMIT_SOFT = 1.0e-2F;

    Vector<T, 3> b;
    b[0] = 1.0F;
    b[1] = 2.0F;
    b[2] = 3.0F;

    Matrix<T, 3, 3> H({ {1, 2, 9}, {8, 5, 4}, {6, 3, 7} });

    /* GMRES k */
    T rho;
    size_t rep_num;
    Vector<T, 3> x_gmres_k_0;
    Vector<T, 3> x_gmres_k;
    std::tie(x_gmres_k, rho, rep_num)
        = gmres_k(H, b, x_gmres_k_0, static_cast<T>(0.0F), static_cast<T>(1.0e-10F));

    //std::cout << "x_gmres_k = ";
    //for (size_t i = 0; i < x_gmres_k.size(); ++i) {
    //    std::cout << x_gmres_k[i] << " ";
    //}
    //std::cout << std::endl;
    //std::cout << std::endl;

    Vector<T, 3> x_gmres_k_answer({ 0.652632F, -0.821053F, 0.221053F });
    tester.expect_near(x_gmres_k.data, x_gmres_k_answer.data, NEAR_LIMIT_STRICT,
        "check GMRES k.");
    tester.expect_near(rho, Numerical::norm(b - H * x_gmres_k), T(0),
        "GMRES reports the residual of the returned solution.");

    auto close_rhs = H * b;
    close_rhs[0] += T(0.5);
    const auto warm = gmres_k(H, close_rhs, b, T(0.1), T(1.0e-10));
    tester.expect_near(std::get<0>(warm).data, b.data, T(0),
        "GMRES retains an initial guess within the relative RHS tolerance.");
    tester.expect_near(T(std::get<2>(warm)), T(0), T(0),
        "GMRES skips Arnoldi when the initial residual meets tolerance.");

    // With zero residual tolerance, only the relative Arnoldi test can stop
    // after one step. Scaling A must not change that decision.
    const Vector<T, 2> unit{T(1), T(0)};
    for (const T scale : {T(1), T(1) / T(1048576)}) {
        Matrix<T, 2, 2> a;
        a(0, 0) = a(1, 1) = scale;
        a(1, 0) = scale * T(1.0e-13);
        const auto dependent = gmres_k(a, unit, Vector<T, 2>(), T(0), T(1.0e-23));
        tester.expect_near(std::get<2>(dependent) == 1, true, T(0),
            "GMRES ignores a negligible nonzero Arnoldi direction.");
        tester.expect_near(std::get<1>(dependent), Numerical::norm(unit - a * std::get<0>(dependent)), T(0),
            "Breakdown retains the actual residual of the current step.");
        a(1, 0) = scale * T(1.0e-9);
        const auto independent = gmres_k(a, unit, Vector<T, 2>(), T(0), T(1.0e-23));
        tester.expect_near(std::get<2>(independent) == 2, true, T(0),
            "GMRES retains a small but independent Arnoldi direction.");
    }

    // The raw Arnoldi squares are outside the normal float range.
    for (const T scale : {T(1.0e-24), T(1.0e24)}) {
        const auto scaled_matrix = H * scale;
        const auto scaled_rhs = scaled_matrix * b;
        const auto scaled = gmres_k(scaled_matrix, scaled_rhs, x_gmres_k_0,
                                    T(0), T(1.0e-30));
        tester.expect_near(std::get<0>(scaled).data, b.data, NEAR_LIMIT_STRICT,
            "GMRES handles underflow or overflow in intermediate squares.");
    }

    /* GMRES k rect */
    Vector<T, 4> b_2;
    b_2[0] = 1.0F;
    b_2[1] = 2.0F;
    b_2[2] = 3.0F;
    b_2[3] = 4.0F;
    Matrix<T, 4, 3> H_2;
    H_2(0, 0) = 1.0F; H_2(0, 1) = 2.0F; H_2(0, 2) = 9.0F;
    H_2(1, 0) = 8.0F; H_2(1, 1) = 5.0F; H_2(1, 2) = 4.0F;
    H_2(2, 0) = 6.0F; H_2(2, 1) = 3.0F; H_2(2, 2) = 7.0F;
    H_2(3, 0) = 10.0F; H_2(3, 1) = 12.0F; H_2(3, 2) = 11.0F;

    Vector<T, 3> x_gmres_k_rect_0;
    Vector<T, 3> x_gmres_k_rect;
    std::tie(x_gmres_k_rect, rho, rep_num) =
        gmres_k_rect(H_2, b_2, x_gmres_k_rect_0, static_cast<T>(0.0F), static_cast<T>(1.0e-10F));

    //std::cout << "x_gmres_k_rect = ";
    //for (size_t i = 0; i < x_gmres_k_rect.size(); ++i) {
    //    std::cout << x_gmres_k_rect[i] << " ";
    //}
    //std::cout << std::endl;

    Vector<T, 3> x_gmres_k_rect_answer({ 0.271401F, -0.0229407F, 0.127345F });
    tester.expect_near(x_gmres_k_rect.data, x_gmres_k_rect_answer.data, NEAR_LIMIT_STRICT,
        "check GMRES k rect.");

    /* 逆行列 */
    Matrix<T, 3, 3> H_inv;

    H_inv = H.inv();

    Matrix<T, 3, 3> H_inv_answer({
        {-0.242105F, -0.136842F, 0.389474F},
        {0.336842F, 0.494737F, -0.715789F},
        {0.0631579F, -0.0947368F, 0.115789F}
        });
    tester.expect_near(H_inv.data, H_inv_answer.data, NEAR_LIMIT_STRICT,
        "check Matrix inverse.");


    tester.throw_error_if_test_failed();
}

template <typename T>
void CheckBaseMatrix<T>::check_matrix_transpose_multiply(void) {
    using namespace Base::Matrix;

    MCAPTester<T> tester;

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-3);
    //const T NEAR_LIMIT_SOFT = 1.0e-2F;

    Vector<T, 3> b;
    b[0] = 1.0F;
    b[1] = 2.0F;
    b[2] = 3.0F;

    Matrix<T, 2, 3> E_;
    E_(0, 0) = 1.0F; E_(0, 1) = 2.0F; E_(0, 2) = 3.0F;
    E_(1, 0) = 4.0F; E_(1, 1) = 5.0F; E_(1, 2) = 6.0F;

    Matrix<T, 3, 3> H({ {1, 2, 9}, {8, 5, 4}, {6, 3, 7} });

    /* 転置積 */
    Matrix<T, 3, 2> Trans = matrix_multiply_A_mul_BTranspose(H, E_);
    //std::cout << "Trans = " << std::endl;
    //for (size_t j = 0; j < 3; ++j) {
    //    for (size_t i = 0; i < 2; ++i) {
    //        std::cout << Trans(j, i) << " ";
    //    }
    //    std::cout << std::endl;
    //}
    //std::cout << std::endl;

    Matrix<T, 3, 2> Trans_answer({
        {32, 68},
        {30, 81},
        {33, 81}
        });
    tester.expect_near(Trans.data, Trans_answer.data, NEAR_LIMIT_STRICT,
        "check Matrix multiply Matrix transpose.");

    Vector<T, 3> b_T = matrix_multiply_AT_mul_b(H, b);

    //std::cout << "b_T = ";
    //for (size_t i = 0; i < xx.size(); ++i) {
    //    std::cout << b_T[i] << " ";
    //}
    //std::cout << std::endl;
    //std::cout << std::endl;

    Vector<T, 3> b_T_answer({ 35, 21, 38 });
    tester.expect_near(b_T.data, b_T_answer.data, NEAR_LIMIT_STRICT,
        "check Matrix transpose multiply Vector.");


    tester.throw_error_if_test_failed();
}

template <typename T>
void CheckBaseMatrix<T>::check_determinant_and_trace(void) {
    using namespace Base::Matrix;

    MCAPTester<T> tester;

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-3);
    //const T NEAR_LIMIT_SOFT = 1.0e-2F;

    Matrix<T, 3, 3> H({ {1, 2, 9}, {8, 5, 4}, {6, 3, 7} });

    /* 行列式、トレース */
    T trace = H.get_trace();
    //std::cout << "trace = " << trace << std::endl;
    //std::cout << std::endl;

    T trace_answer = 13.0F;
    tester.expect_near(trace, trace_answer, NEAR_LIMIT_STRICT,
        "check Matrix trace.");


    tester.throw_error_if_test_failed();
}

template <typename T>
void CheckBaseMatrix<T>::check_diag_matrix(void) {
    using namespace Base::Matrix;

    MCAPTester<T> tester;

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-3);
    //const T NEAR_LIMIT_SOFT = 1.0e-2F;

    Vector<T, 3> b;
    b[0] = 1.0F;
    b[1] = 2.0F;
    b[2] = 3.0F;

    Matrix<T, 3, 3> H({ {1, 2, 9}, {8, 5, 4}, {6, 3, 7} });

    /* 対角行列 */
    DiagMatrix<T, 3> D;
    D[0] = 1.0F;
    D[1] = 2.0F;
    D[2] = 3.0F;

    DiagMatrix<T, 3> D_mul_D = D * D;

    DiagMatrix<T, 3> D_mul_D_answer({ 1, 4, 9 });

    tester.expect_near(D_mul_D.data, D_mul_D_answer.data, NEAR_LIMIT_STRICT,
        "check DiagMatrix multiply DiagMatrix.");

    Vector<T, 3> D_d = D * b;

    //std::cout << "D_d = ";
    //for (size_t i = 0; i < D_d.size(); ++i) {
    //    std::cout << D_d[i] << " ";
    //}
    //std::cout << std::endl;

    Vector<T, 3> D_d_answer({ 1, 4, 9 });
    tester.expect_near(D_d.data, D_d_answer.data, NEAR_LIMIT_STRICT,
        "check DiagMatrix multiply Vector.");

    Matrix<T, 3, 3> D_2 = D * H;

    //std::cout << "D_2 = " << std::endl;
    //for (size_t j = 0; j < 3; ++j) {
    //    for (size_t i = 0; i < 3; ++i) {
    //        std::cout << D_2(j, i) << " ";
    //    }
    //    std::cout << std::endl;
    //}
    //std::cout << std::endl;

    Matrix<T, 3, 3> D_2_answer({
        {1, 2, 9},
        {16, 10, 8},
        {18, 9, 21}
        });
    tester.expect_near(D_2.data, D_2_answer.data, NEAR_LIMIT_STRICT,
        "check DiagMatrix multiply Matrix.");

    DiagMatrix<T, 3> D_3({ 4, 5, 6 });
    DiagMatrix<T, 3> D_4 = D - D_3;

    //std::cout << "D_4 = ";
    //for (size_t i = 0; i < D_4.cols(); ++i) {
    //    std::cout << D_4[i] << " ";
    //}
    //std::cout << std::endl;

    DiagMatrix<T, 3> D_4_answer({ -3, -3, -3 });
    tester.expect_near(D_4.data, D_4_answer.data, NEAR_LIMIT_STRICT,
        "check DiagMatrix subtract DiagMatrix.");

    T ddd = output_trace(D);
    //std::cout << "trace " << ddd << std::endl;

    T ddd_answer = 6.0F;
    tester.expect_near(ddd, ddd_answer, NEAR_LIMIT_STRICT,
        "check DiagMatrix trace.");

    Matrix<T, 3, 3> D_dense = output_dense_matrix(D);

    Matrix<T, 3, 3> D_dense_answer({
    {1, 0, 0},
    {0, 2, 0},
    {0, 0, 3}
        });

    tester.expect_near(D_dense.data, D_dense_answer.data, NEAR_LIMIT_STRICT,
        "check DiagMatrix create dense.");

    Matrix<T, 3, 1> Diagonal_vector = output_diagonal_vector(D);

    Matrix<T, 3, 1> Diagonal_vector_answer({
        {1},
        {2},
        {3}
        });

    tester.expect_near(Diagonal_vector.data, Diagonal_vector_answer.data, NEAR_LIMIT_STRICT,
        "check DiagMatrix create diagonal vector.");

    /* DiagMatrix fill */
    DiagMatrix<T, 3> D_fill;
    D_fill.fill(static_cast<T>(5));

    DiagMatrix<T, 3> D_fill_answer({ 5, 5, 5 });

    tester.expect_near(D_fill.data, D_fill_answer.data, NEAR_LIMIT_STRICT,
        "check DiagMatrix fill.");


    tester.throw_error_if_test_failed();
}

template <typename T>
void CheckBaseMatrix<T>::check_sparse_matrix(void) {
    using namespace Base::Matrix;

    MCAPTester<T> tester;

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-3);
    //const T NEAR_LIMIT_SOFT = 1.0e-2F;

    Vector<T, 3> b;
    b[0] = 1.0F;
    b[1] = 2.0F;
    b[2] = 3.0F;

    /* スパース行列 */
    std::vector<T> A_value({ 1.0F, 3.0F, 8.0F, 2.0F, 4.0F });
    std::vector<size_t> A_csr_indices({ 0, 0, 2, 1, 2 });
    std::vector<size_t> A_csr_pointers({ 0, 1, 3, 5 });

    Matrix<T, 3, 3> DenseB({ { 1, 2, 3 }, {5, 4, 6}, {9, 8, 7} });
    SparseMatrix<T, 3, 3, 5> SA(A_value, A_csr_indices, A_csr_pointers);

    Matrix<T, 3, 3> DenseA({ { 1, 2, 3 }, {5, 4, 6}, {9, 8, 7} });

    SparseMatrix<T, 3, 3, 5> SparseCn({ 1.0F, 3.0F, 8.0F, 2.0F, 4.0F },
        { 0, 0, 2, 1, 2 },
        { 0, 1, 3, 5 });

    CompiledSparseMatrix<T, 3, 3,
        CSRIndices<0, 0, 2, 1, 2>,
        CSRPointers<0, 1, 3, 5>> SparseCc({ 1.0F, 3.0F, 8.0F, 2.0F, 4.0F });

    auto Cc_mul_A = output_matrix_transpose(SparseCc);
    auto Cc_mul_A_dense = output_dense_matrix(Cc_mul_A);
    Matrix<T, 3, 3> Cn_mul_A = SparseCn.transpose();

    tester.expect_near(Cc_mul_A_dense.data, Cn_mul_A.data, NEAR_LIMIT_STRICT,
        "check CompiledSparseMatrix transpose.");

    CompiledSparseMatrix<T, 3, 3,
        CSRIndices<0, 0, 2, 1, 2>,
        CSRPointers<0, 1, 3, 5>> SparseCc_mul_scalar = SparseCc * static_cast<T>(3);
    Matrix<T, 3, 3> SparseCc_mul_scalar_dense = Base::Matrix::output_dense_matrix(SparseCc_mul_scalar);

    Matrix<T, 3, 3> SparseCc_mul_scalar_answer({
        {3, 0, 0},
        {9, 0, 24},
        {0, 6, 12}
        });

    tester.expect_near(SparseCc_mul_scalar_dense.data, SparseCc_mul_scalar_answer.data, NEAR_LIMIT_STRICT,
        "check CompiledSparseMatrix multiply scalar.");

    CompiledSparseMatrix<T, 3, 3,
        CSRIndices<0, 0, 2, 1, 2>,
        CSRPointers<0, 1, 3, 5>> Scalar_mul_SparseCc = static_cast<T>(3) * SparseCc;
    Matrix<T, 3, 3> Scalar_mul_SparseCc_dense = Base::Matrix::output_dense_matrix(Scalar_mul_SparseCc);

    tester.expect_near(Scalar_mul_SparseCc_dense.data, SparseCc_mul_scalar_answer.data, NEAR_LIMIT_STRICT,
        "check CompiledSparseMatrix multiply scalar.");

    Vector<T, 3> SparseCc_mul_vector = SparseCc * b;
    Vector<T, 3> SparseCc_mul_vector_answer({ 1, 27, 16 });

    tester.expect_near(SparseCc_mul_vector.data, SparseCc_mul_vector_answer.data, NEAR_LIMIT_STRICT,
        "check CompiledSparseMatrix multiply Vector.");

    Matrix<T, 3, 3> C_Add_A = SparseCc + DenseA;

    Matrix<T, 3, 3> C_Add_A_answer({
        {2, 2, 3},
        {8, 4, 14},
        {9, 10, 11}
        });

    tester.expect_near(C_Add_A.data, C_Add_A_answer.data, NEAR_LIMIT_STRICT,
        "check SparseMatrix add Matrix.");

    Matrix<T, 3, 3> A_Add_C = DenseA + SparseCc;

    tester.expect_near(A_Add_C.data, C_Add_A_answer.data, NEAR_LIMIT_STRICT,
        "check Matrix add SparseMatrix.");

    Matrix<T, 3, 3> Sparse_mul_Dense = SparseCc * DenseB;

    //std::cout << "DenseC = " << std::endl;
    //for (size_t j = 0; j < DenseC.rows(); ++j) {
    //    for (size_t i = 0; i < DenseC.cols(); ++i) {
    //        std::cout << DenseC(j, i) << " ";
    //    }
    //    std::cout << std::endl;
    //}
    //std::cout << std::endl;

    Matrix<T, 3, 3> Sparse_mul_Dense_answer({
        {1, 2, 3},
        {75, 70, 65},
        {46, 40, 40}
        });

    tester.expect_near(Sparse_mul_Dense.data, Sparse_mul_Dense_answer.data, NEAR_LIMIT_STRICT,
        "check SparseMatrix multiply Matrix.");

    Matrix<T, 3, 3> Dense_mul_Sparse = DenseB * SparseCc;

    Matrix<T, 3, 3> Dense_mul_Sparse_answer({
        {7, 6, 28},
        {17, 12, 56},
        {33, 14, 92}
        });

    tester.expect_near(Dense_mul_Sparse.data, Dense_mul_Sparse_answer.data, NEAR_LIMIT_STRICT,
        "check Matrix multiply SparseMatrix.");

    Matrix<T, 5, 3> DenseD({ {1, 2, 3}, {5, 4, 6}, {9, 8, 7},{2, 2, 3}, {1, 9, 8} });
    SparseMatrix<T, 3, 4, 6> SE({ 1, 3, 8, 1, 2, 4 }, { 0, 0, 2, 3, 1, 2 }, { 0, 1, 4, 6 });

    Matrix<T, 5, 4> DenseF = DenseD * SE;

    //std::cout << "DenseF = " << std::endl;
    //for (size_t j = 0; j < DenseF.rows(); ++j) {
    //    for (size_t i = 0; i < DenseF.cols(); ++i) {
    //        std::cout << DenseF(j, i) << " ";
    //    }
    //    std::cout << std::endl;
    //}
    //std::cout << std::endl;

    Matrix<T, 5, 4> DenseF_answer({
        {7, 6, 28, 2},
        {17, 12, 56, 4 },
        {33, 14, 92, 8},
        {8, 6, 28, 2},
        {28, 16, 104, 9}
        });
    tester.expect_near(DenseF.data, DenseF_answer.data, NEAR_LIMIT_STRICT,
        "check Matrix multiply SparseMatrix.");

    Matrix<T, 3, 3> DenseG({ {1, 2, 3}, {5, 4, 6}, {9, 8, 7} });

    Matrix<T, 3, 3> Sparse_sub_Dense = SparseCc - DenseG;
    //Matrix<T, 3, 3> DenseH = DenseG - SA;

    //std::cout << "DenseH = " << std::endl;
    //for (size_t j = 0; j < DenseH.rows(); ++j) {
    //    for (size_t i = 0; i < DenseH.cols(); ++i) {
    //        std::cout << DenseH(j, i) << " ";
    //    }
    //    std::cout << std::endl;
    //}
    //std::cout << std::endl;

    Matrix<T, 3, 3> Sparse_sub_Dense_answer({
        {0, -2, -3},
        {-2, -4, 2},
        {-9, -6, -3}
        });
    tester.expect_near(Sparse_sub_Dense.data, Sparse_sub_Dense_answer.data, NEAR_LIMIT_STRICT,
        "check SparseMatrix subtract Matrix.");

    Matrix<T, 3, 3> Dense_sub_Sparse = DenseG - SparseCc;

    Matrix<T, 3, 3> Dense_sub_Sparse_answer({
        {0, 2, 3},
        {2, 4, -2},
        {9, 6, 3}
        });

    tester.expect_near(Dense_sub_Sparse.data, Dense_sub_Sparse_answer.data, NEAR_LIMIT_STRICT,
        "check Matrix subtract SparseMatrix.");

    CompiledSparseMatrix<T, 3, 4,
        CSRIndices<0, 0, 2, 3, 1, 2>,
        CSRPointers<0, 1, 4, 6>> SEc({ 1, 3, 8, 1, 2, 4 });

    auto Sparse_mul_Sparse = SparseCc * SEc;
    Matrix<T, 3, 4> Sparse_mul_Sparse_dense = Base::Matrix::output_dense_matrix(Sparse_mul_Sparse);

    Matrix<T, 3, 4> Sparse_mul_Sparse_answer({
        {1, 0, 0, 0},
        {3, 16, 32, 0},
        {6, 8, 32, 2}
        });

    tester.expect_near(Sparse_mul_Sparse_dense.data, Sparse_mul_Sparse_answer.data, NEAR_LIMIT_STRICT,
        "check SparseMatrix multiply SparseMatrix.");

    auto SparseTranspose_mul_Sparse =
        matrix_multiply_SparseATranspose_mul_SparseB(SparseCc, SEc);
    auto SparseTranspose_mul_Sparse_dense =
        Base::Matrix::output_dense_matrix(SparseTranspose_mul_Sparse);

    Matrix<T, 3, 4> SparseTranspose_mul_Sparse_answer({
        {10, 0, 24, 3},
        {0, 4, 8, 0},
        {24, 8, 80, 8}
        });

    tester.expect_near(SparseTranspose_mul_Sparse_dense.data,
        SparseTranspose_mul_Sparse_answer.data, NEAR_LIMIT_STRICT,
        "check SparseMatrix transpose multiply SparseMatrix.");

    auto Sparse_mul_SparseTranspose =
        matrix_multiply_SparseA_mul_SparseBTranspose(SparseCc, SparseCc);
    Matrix<T, 3, 3> Sparse_mul_SparseTranspose_dense =
        Base::Matrix::output_dense_matrix(Sparse_mul_SparseTranspose);

    Matrix<T, 3, 3> Sparse_mul_SparseTranspose_answer({
        {1, 3, 0},
        {3, 73, 32},
        {0, 32, 20}
        });

    tester.expect_near(Sparse_mul_SparseTranspose_dense.data,
        Sparse_mul_SparseTranspose_answer.data, NEAR_LIMIT_STRICT,
        "check SparseMatrix multiply SparseMatrix transpose.");

    DiagMatrix<T, 3> DiagJ({ 10, 20, 30 });

    auto Sparse_add_Diag = SparseCc + DiagJ;
    Matrix<T, 3, 3> Sparse_add_Diag_dense = Base::Matrix::output_dense_matrix(Sparse_add_Diag);

    Matrix<T, 3, 3> Sparse_add_Diag_answer({
        {11, 0, 0},
        {3, 20, 8},
        {0, 2, 34}
        });

    tester.expect_near(Sparse_add_Diag_dense.data, Sparse_add_Diag_answer.data, NEAR_LIMIT_STRICT,
        "check SparseMatrix add DiagMatrix.");

    auto Diag_add_Sparse = DiagJ + SparseCc;
    Matrix<T, 3, 3> Diag_add_Sparse_dense = Base::Matrix::output_dense_matrix(Diag_add_Sparse);

    tester.expect_near(Diag_add_Sparse_dense.data, Sparse_add_Diag_answer.data, NEAR_LIMIT_STRICT,
        "check DiagMatrix add SparseMatrix.");

    auto Sparse_sub_Diag = SparseCc - DiagJ;
    Matrix<T, 3, 3> Sparse_sub_Diag_dense = Base::Matrix::output_dense_matrix(Sparse_sub_Diag);

    Matrix<T, 3, 3> Sparse_sub_Diag_answer({
        {-9, 0, 0},
        {3, -20, 8},
        {0, 2, -26}
        });

    tester.expect_near(Sparse_sub_Diag_dense.data, Sparse_sub_Diag_answer.data, NEAR_LIMIT_STRICT,
        "check SparseMatrix sub DiagMatrix.");

    auto Diag_sub_Sparse = DiagJ - SparseCc;
    Matrix<T, 3, 3> Diag_sub_Sparse_dense = Base::Matrix::output_dense_matrix(Diag_sub_Sparse);

    Matrix<T, 3, 3> Diag_sub_Sparse_answer({
        {9, 0, 0},
        {-3, 20, -8},
        {0, -2, 26}
        });

    tester.expect_near(Diag_sub_Sparse_dense.data, Diag_sub_Sparse_answer.data, NEAR_LIMIT_STRICT,
        "check DiagMatrix sub SparseMatrix.");

    auto Sparse_mul_Diag = SparseCc * DiagJ;
    Matrix<T, 3, 3> Sparse_mul_Diag_dense = Base::Matrix::output_dense_matrix(Sparse_mul_Diag);

    Matrix<T, 3, 3> Sparse_mul_Diag_answer({
        {10, 0, 0},
        {30, 0, 240},
        {0, 40, 120}
        });

    tester.expect_near(Sparse_mul_Diag_dense.data, Sparse_mul_Diag_answer.data, NEAR_LIMIT_STRICT,
        "check SparseMatrix multiply DiagMatrix.");

    auto Diag_mul_Sparse = DiagJ * SparseCc;
    Matrix<T, 3, 3> Diag_mul_Sparse_dense = Base::Matrix::output_dense_matrix(Diag_mul_Sparse);

    Matrix<T, 3, 3> Diag_mul_Sparse_answer({
        {10, 0, 0},
        {60, 0, 160},
        {0, 60, 120}
        });

    tester.expect_near(Diag_mul_Sparse_dense.data, Diag_mul_Sparse_answer.data, NEAR_LIMIT_STRICT,
        "check DiagMatrix multiply SparseMatrix.");

    auto Sparse_add_Sparse = SparseCc + SparseCc;
    auto Sparse_add_Sparse_dense = Base::Matrix::output_dense_matrix(Sparse_add_Sparse);

    Matrix<T, 3, 3> Sparse_add_Sparse_answer({
        {2, 0, 0},
        {6, 0, 16},
        {0, 4, 8}
        });

    tester.expect_near(Sparse_add_Sparse_dense.data, Sparse_add_Sparse_answer.data, NEAR_LIMIT_STRICT,
        "check SparseMatrix add SparseMatrix.");

    auto Sparse_sub_Sparse = SparseCc - SparseCc;
    auto Sparse_sub_Sparse_dense = Base::Matrix::output_dense_matrix(Sparse_sub_Sparse);

    Matrix<T, 3, 3> Sparse_sub_Sparse_answer({
        {0, 0, 0},
        {0, 0, 0},
        {0, 0, 0}
        });

    tester.expect_near(Sparse_sub_Sparse_dense.data, Sparse_sub_Sparse_answer.data, NEAR_LIMIT_STRICT,
        "check SparseMatrix sub SparseMatrix.");

    auto Transpose_Diag_mul_Sparse = matrix_multiply_Transpose_DiagA_mul_SparseB(DiagJ, SparseCc);
    Matrix<T, 3, 3> Transpose_Diag_mul_Sparse_dense = Base::Matrix::output_dense_matrix(Transpose_Diag_mul_Sparse);

    Matrix<T, 3, 3> Transpose_Diag_mul_Sparse_answer({
        {10, 60, 0},
        {0, 0, 60},
        {0, 160, 120}
        });

    tester.expect_near(Transpose_Diag_mul_Sparse_dense.data,
        Transpose_Diag_mul_Sparse_answer.data, NEAR_LIMIT_STRICT,
        "check Transpose DiagMatrix multiply SparseMatrix.");

    Matrix<T, 3, 3> Sparse_mul_Dense_T = matrix_multiply_SparseA_mul_BTranspose(SparseCc, DenseG);

    Matrix<T, 3, 3> Sparse_mul_Dense_T_answer({
        {1, 5, 9},
        {27, 63, 83},
        {16, 32, 44}
        });

    tester.expect_near(Sparse_mul_Dense_T.data, Sparse_mul_Dense_T_answer.data, NEAR_LIMIT_STRICT,
        "check SparseMatrix multiply Matrix transpose.");

    Matrix<T, 3, 3> Dense_mul_SparseT = matrix_multiply_A_mul_SparseBTranspose(DenseG, SparseCc);

    //std::cout << "DenseL = " << std::endl;
    //for (size_t j = 0; j < DenseL.rows(); ++j) {
    //    for (size_t i = 0; i < DenseL.cols(); ++i) {
    //        std::cout << DenseL(j, i) << " ";
    //    }
    //    std::cout << std::endl;
    //}
    //std::cout << std::endl;

    Matrix<T, 3, 3> Dense_mul_SparseT_answer({
        {1, 27, 16},
        {5, 63, 32},
        {9, 83, 44}
        });
    tester.expect_near(Dense_mul_SparseT.data, Dense_mul_SparseT_answer.data, NEAR_LIMIT_STRICT,
        "check Matrix multiply SparseMatrix transpose.");

    Matrix<T, 4, 4> Dense_44({ {1, 2, 3, 4}, {5, 4, 6, 7}, {9, 8, 7, 3}, {1, 2, 3, 4} });

    CompiledSparseMatrix<T, 2, 4,
        CSRIndices<0, 0, 2>,
        CSRPointers<0, 1, 3>> Sparse_24({ 1, 3, 8 });

    Matrix<T, 4, 2> Dense_44_mul_SparseT_answer = matrix_multiply_A_mul_SparseBTranspose(Dense_44, Sparse_24);

    Matrix<T, 4, 2> Dense_44_mul_SparseT({
        {1, 27},
        {5, 63},
        {9, 83},
        {1, 27}
        });

    tester.expect_near(Dense_44_mul_SparseT.data, Dense_44_mul_SparseT_answer.data, NEAR_LIMIT_STRICT,
        "check Matrix multiply SparseMatrix transpose 2.");


    Matrix<T, 3, 3> DenseT_mul_Sparse = matrix_multiply_ATranspose_mul_SparseB(DenseG, SparseCc);

    //std::cout << "DenseM = " << std::endl;
    //for (size_t j = 0; j < DenseM.rows(); ++j) {
    //    for (size_t i = 0; i < DenseM.cols(); ++i) {
    //        std::cout << DenseM(j, i) << " ";
    //    }
    //    std::cout << std::endl;
    //}
    //std::cout << std::endl;

    Matrix<T, 3, 3> DenseT_mul_Sparse_answer({
        {16, 18, 76},
        {14, 16, 64},
        {21, 14, 76}
        });
    tester.expect_near(DenseT_mul_Sparse.data, DenseT_mul_Sparse_answer.data, NEAR_LIMIT_STRICT,
        "check Matrix transpose multiply SparseMatrix.");

    Matrix<T, 3, 3> SparseT_mul_Dense = matrix_multiply_SparseAT_mul_B(SparseCc, DenseG);

    Matrix<T, 3, 3> SparseT_mul_Dense_answer({
        {16, 14, 21},
        {18, 16, 14},
        {76, 64, 76}
        });

    tester.expect_near(SparseT_mul_Dense.data, SparseT_mul_Dense_answer.data, NEAR_LIMIT_STRICT,
        "check SparseMatrix transpose multiply Matrix.");

    Vector<T, 3> Dense_n = SA * b;

    //std::cout << "SA * b = ";
    //for (size_t i = 0; i < Dense_n.size(); ++i) {
    //    std::cout << Dense_n[i] << " ";
    //}
    //std::cout << std::endl;
    //std::cout << std::endl;

    Vector<T, 3> Dense_n_answer({ 1, 27, 16 });
    tester.expect_near(Dense_n.data, Dense_n_answer.data, NEAR_LIMIT_STRICT,
        "check SparseMatrix multiply Vector.");

    ColVector<T, 3> b_row(b);
    ColVector<T, 3> Dense_m = colVector_a_mul_SparseB(b_row, SparseCc);

    //std::cout << "b_row * SA = ";
    //for (size_t i = 0; i < Dense_m.size(); ++i) {
    //    std::cout << Dense_m[i] << " ";
    //}
    //std::cout << std::endl;
    //std::cout << std::endl;

    ColVector<T, 3> Dense_m_answer({ 7, 6, 28 });
    tester.expect_near(Dense_m.data, Dense_m_answer.data, NEAR_LIMIT_STRICT,
        "check Column Vector multiply SparseMatrix.");

    auto Dense_to_sparse = create_compiled_sparse(DenseG);

    Matrix<T, 3, 3> A_mul_A_sparse = DenseG * Dense_to_sparse;

    Matrix<T, 3, 3> A_mul_A_sparse_answer({
        {38, 34, 36},
        {79, 74, 81},
        {112, 106, 124}
        });

    tester.expect_near(A_mul_A_sparse.data, A_mul_A_sparse_answer.data, NEAR_LIMIT_STRICT,
        "check DenseMatrix to CompiledSparseMatrix.");

    CompiledSparseMatrix<T, 3, 3,
        CSRIndices<0, 0, 2, 1, 2>,
        CSRPointers<0, 1, 3, 5>> SparseCc_set = SparseCc;

    set_sparse_matrix_value<2, 0>(SparseCc_set, static_cast<T>(100));
    set_sparse_matrix_value<2, 2>(SparseCc_set, static_cast<T>(100));

    CompiledSparseMatrix<T, 3, 3,
        CSRIndices<0, 0, 2, 1, 2>,
        CSRPointers<0, 1, 3, 5>> SparseCc_set_answer({ 1, 3, 8, 2, 100 });

    tester.expect_near(SparseCc_set.values, SparseCc_set_answer.values, NEAR_LIMIT_STRICT,
        "check CompiledSparseMatrix set value.");

    T SparseCc_value = get_sparse_matrix_value<1, 0>(SparseCc_set);

    T SparseCc_value_answer = static_cast <T>(3.0F);

    tester.expect_near(SparseCc_value, SparseCc_value_answer, NEAR_LIMIT_STRICT,
        "check CompiledSparseMatrix get value.");

    auto Diag_to_Sparse = create_compiled_sparse(DiagJ);

    Matrix<T, 3, 3> A_mul_Diag_sparse = DenseG * Diag_to_Sparse;

    Matrix<T, 3, 3> A_mul_Diag_sparse_answer({
        {10, 40, 90},
        {50, 80, 180},
        {90, 160, 210}
        });

    tester.expect_near(A_mul_Diag_sparse.data, A_mul_Diag_sparse_answer.data, NEAR_LIMIT_STRICT,
        "check DiagMatrix to CompiledSparseMatrix.");

    auto C_from_list = create_compiled_sparse<T,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<true, false, true>,
        ColumnAvailable<false, true, true>>
        >({ 1, 3, 8, 2, 4 });

    Matrix<T, 3, 3> A_mul_C_from_list = DenseG * C_from_list;

    Matrix<T, 3, 3> A_mul_C_from_list_answer({
        {7, 6, 28},
        {17, 12, 56},
        {33, 14, 92}
        });

    tester.expect_near(A_mul_C_from_list.data, A_mul_C_from_list_answer.data, NEAR_LIMIT_STRICT,
        "check CompiledSparseMatrix from list.");

    /* スパース行列の逆行列計算 */
    T rho;
    size_t rep_num;

    std::array<T, 3> rho_vec;
    std::array<std::size_t, 3> rep_num_vec;

    Vector<T, 3> x_gmres_k_0;
    Vector<T, 3> x_gmres_k;
    std::tie(x_gmres_k, rho, rep_num)
        = sparse_gmres_k(SparseCc, b, x_gmres_k_0,
            static_cast<T>(0.0F), static_cast<T>(1.0e-10F));

    //std::cout << "x_gmres_k = ";
    //for (size_t i = 0; i < x_gmres_k.size(); ++i) {
    //    std::cout << x_gmres_k[i] << " ";
    //}
    //std::cout << std::endl;
    //std::cout << std::endl;

    Vector<T, 3> x_gmres_k_answer_2({ 1, 1.75, -0.125 });
    tester.expect_near(x_gmres_k.data, x_gmres_k_answer_2.data, NEAR_LIMIT_STRICT,
        "check SparseMatrix GMRES k.");

    CompiledSparseMatrix<T, 4, 3,
        CSRIndices<0, 1, 2, 1, 2, 1>,
        CSRPointers<0, 2, 3, 5, 6>> SBc({ 1, 3, 2, 8, 4, 1 });

    Vector<T, 4> b_2;
    b_2[0] = 1.0F;
    b_2[1] = 2.0F;
    b_2[2] = 3.0F;
    b_2[3] = 4.0F;
    Matrix<T, 4, 3> H_2;
    H_2(0, 0) = 1.0F; H_2(0, 1) = 2.0F; H_2(0, 2) = 9.0F;
    H_2(1, 0) = 8.0F; H_2(1, 1) = 5.0F; H_2(1, 2) = 4.0F;
    H_2(2, 0) = 6.0F; H_2(2, 1) = 3.0F; H_2(2, 2) = 7.0F;
    H_2(3, 0) = 10.0F; H_2(3, 1) = 12.0F; H_2(3, 2) = 11.0F;

    Vector<T, 3> x_gmres_k_rect_0;
    std::tie(x_gmres_k, rho, rep_num)
        = sparse_gmres_k_rect(SBc, b_2, x_gmres_k_rect_0,
        static_cast<T>(0.0F), static_cast<T>(1.0e-10F));

    //std::cout << "x_gmres_k = ";
    //for (size_t i = 0; i < x_gmres_k.size(); ++i) {
    //    std::cout << x_gmres_k[i] << " ";
    //}
    //std::cout << std::endl;
    //std::cout << std::endl;

    Vector<T, 3> x_gmres_k_answer_3({ 0.478261F, 0.173913F, 0.521739F });
    tester.expect_near(x_gmres_k.data, x_gmres_k_answer_3.data, NEAR_LIMIT_STRICT,
        "check SparseMatrix GMRES k rect.");

    Matrix<T, 4, 3> SB_dense = Base::Matrix::output_dense_matrix(SBc);

    //std::cout << "SB_dense = " << std::endl;
    //for (size_t j = 0; j < SB_dense.rows(); ++j) {
    //    for (size_t i = 0; i < SB_dense.cols(); ++i) {
    //        std::cout << SB_dense(j, i) << " ";
    //    }
    //    std::cout << std::endl;
    //}
    //std::cout << std::endl;

    Matrix<T, 4, 3> SB_dense_answer({
        {1, 3, 0},
        {0, 0, 2},
        {0, 8, 4},
        {0, 1, 0}
        });
    tester.expect_near(SB_dense.data, SB_dense_answer.data, NEAR_LIMIT_STRICT,
        "check SparseMatrix create dense.");

    Matrix<T, 3, 3> X_temp = Matrix<T, 3, 3>::identity();
    Matrix<T, 3, 3> S_inv;
    std::tie(S_inv, rho_vec, rep_num_vec)
        = sparse_gmres_k_matrix_inv(SparseCc,
            static_cast<T>(0.0F), static_cast<T>(1.0e-10F), X_temp);

    //std::cout << "S_inv = " << std::endl;
    //for (size_t j = 0; j < S_inv.rows(); ++j) {
    //    for (size_t i = 0; i < S_inv.cols(); ++i) {
    //        std::cout << S_inv(j, i) << " ";
    //    }
    //    std::cout << std::endl;
    //}
    //std::cout << std::endl;

    Matrix<T, 3, 3> S_inv_answer({
        {1.0F, 0.0F, 0.0F},
        {0.75F, -0.25F, 0.5F},
        {-0.375F, 0.125F, 0.0F}
        });
    tester.expect_near(S_inv.data, S_inv_answer.data, NEAR_LIMIT_STRICT,
        "check SparseMatrix inverse.");


    /* スパース行列を作成 */
    SparseMatrix<T, 3, 3, 5> S_test(Matrix<T, 3, 3>({ {1, 0, 0}, {3, 0, 8}, {0 ,2, 4} }));

    Matrix<T, 3, 3> Dense_T = S_test * DenseB;

    //std::cout << "Dense_T = " << std::endl;
    //for (size_t j = 0; j < Dense_T.rows(); ++j) {
    //    for (size_t i = 0; i < Dense_T.cols(); ++i) {
    //        std::cout << Dense_T(j, i) << " ";
    //    }
    //    std::cout << std::endl;
    //}
    //std::cout << std::endl;

    Matrix<T, 3, 3> Dense_T_answer({
        {1, 2, 3},
        {75, 70, 65},
        {46, 40, 40}
        });
    tester.expect_near(Dense_T.data, Dense_T_answer.data, NEAR_LIMIT_STRICT,
        "create Sparse and check SparseMatrix multiply Matrix.");

    DiagMatrix<T, 3> D;
    D[0] = 1.0F;
    D[1] = 2.0F;
    D[2] = 3.0F;

    SparseMatrix<T, 3, 3, 3> G_s = create_sparse(D);
    Matrix<T, 3, 3> G_s_d = G_s.create_dense();
    //std::cout << "G_s_d = " << std::endl;
    //for (size_t j = 0; j < G_s_d.rows(); ++j) {
    //    for (size_t i = 0; i < G_s_d.cols(); ++i) {
    //        std::cout << G_s_d(j, i) << " ";
    //    }
    //    std::cout << std::endl;
    //}
    //std::cout << std::endl;

    Matrix<T, 3, 3> G_s_d_answer({
        {1, 0, 0},
        {0, 2, 0},
        {0, 0, 3}
        });
    tester.expect_near(G_s_d.data, G_s_d_answer.data, NEAR_LIMIT_STRICT,
        "check create_sparse command.");

    /* スパース行列要素の有効判定 */
    bool valid_3_3 = SparseCc.is_valid_indices(3, 3);

    tester.expect_near(static_cast<T>(valid_3_3), static_cast<T>(0), NEAR_LIMIT_STRICT,
        "check valid indices 3, 3.");

    std::size_t value_index_3_3 = SparseCc.get_value_index(3, 3);

    tester.expect_near(static_cast<T>(value_index_3_3), static_cast<T>(static_cast<std::size_t>(-1)), NEAR_LIMIT_STRICT,
        "check value index 3, 3.");

    bool valid_3_2 = SparseCc.is_valid_indices(3, 2);

    tester.expect_near(static_cast<T>(valid_3_2), static_cast<T>(0), NEAR_LIMIT_STRICT,
        "check valid indices 3, 2.");

    std::size_t value_index_3_2 = SparseCc.get_value_index(3, 2);

    tester.expect_near(static_cast<T>(value_index_3_2), static_cast<T>(static_cast<std::size_t>(-1)), NEAR_LIMIT_STRICT,
        "check value index 3, 2.");

    bool valid_2_3 = SparseCc.is_valid_indices(2, 3);

    tester.expect_near(static_cast<T>(valid_2_3), static_cast<T>(0), NEAR_LIMIT_STRICT,
        "check valid indices 2, 3.");

    std::size_t value_index_2_3 = SparseCc.get_value_index(2, 3);

    tester.expect_near(static_cast<T>(value_index_2_3), static_cast<T>(static_cast<std::size_t>(-1)), NEAR_LIMIT_STRICT,
        "check value index 2, 3.");

    bool valid_2_2 = SparseCc.is_valid_indices(2, 2);

    tester.expect_near(static_cast<T>(valid_2_2), static_cast<T>(1), NEAR_LIMIT_STRICT,
        "check valid indices 2, 2.");

    std::size_t value_index_2_2 = SparseCc.get_value_index(2, 2);

    tester.expect_near(static_cast<T>(value_index_2_2), static_cast<T>(4), NEAR_LIMIT_STRICT,
        "check value index 2, 2.");

    bool valid_1_1 = SparseCc.is_valid_indices(1, 1);

    tester.expect_near(static_cast<T>(valid_1_1), static_cast<T>(0), NEAR_LIMIT_STRICT,
        "check valid indices 1, 1.");

    std::size_t value_index_1_1 = SparseCc.get_value_index(1, 1);

    tester.expect_near(static_cast<T>(value_index_1_1), static_cast<T>(static_cast<std::size_t>(-1)), NEAR_LIMIT_STRICT,
        "check value index 1, 1.");

    /* CompiledSparseMatrix fill */
    CompiledSparseMatrix<T, 3, 3,
        CSRIndices<0, 0, 2, 1, 2>,
        CSRPointers<0, 1, 3, 5>> SparseCc_fill({ 1.0F, 3.0F, 8.0F, 2.0F, 4.0F });
    SparseCc_fill.fill(static_cast<T>(9));

    CompiledSparseMatrix<T, 3, 3,
        CSRIndices<0, 0, 2, 1, 2>,
        CSRPointers<0, 1, 3, 5>> SparseCc_fill_answer({ 9.0F, 9.0F, 9.0F, 9.0F, 9.0F });

    tester.expect_near(SparseCc_fill.values, SparseCc_fill_answer.values, NEAR_LIMIT_STRICT,
        "check CompiledSparseMatrix fill.");


    tester.throw_error_if_test_failed();
}

template <typename T>
void CheckBaseMatrix<T>::check_matrix_concatenation(void) {
    using namespace Base::Matrix;

    MCAPTester<T> tester;

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-3);
    //const T NEAR_LIMIT_SOFT = 1.0e-2F;

    Matrix<T, 3, 3> DenseA({ { 1, 2, 3 }, {5, 4, 6}, {9, 8, 7} });

    DiagMatrix<T, 3> D;
    D[0] = 1.0F;
    D[1] = 2.0F;
    D[2] = 3.0F;

    CompiledSparseMatrix<T, 3, 3,
        CSRIndices<0, 0, 2, 1, 2>,
        CSRPointers<0, 1, 3, 5>> SparseCc({ 1.0F, 3.0F, 8.0F, 2.0F, 4.0F });

    /* 行列結合 */
    auto A_v_A = concatenate_vertically(DenseA, DenseA);

    Matrix<T, 6, 3> A_v_A_answer({
    {1, 2, 3},
    {5, 4, 6},
    {9, 8, 7},
    {1, 2, 3},
    {5, 4, 6},
    {9, 8, 7}
        });

    tester.expect_near(A_v_A.data, A_v_A_answer.data, NEAR_LIMIT_STRICT,
        "check concatenate vertically Dense and Dense.");

    auto A_v_B = concatenate_vertically(DenseA, D);
    auto A_v_B_dense = Base::Matrix::output_dense_matrix(A_v_B);

    Matrix<T, 6, 3> A_v_B_answer({
        {1, 2, 3},
        {5, 4, 6},
        {9, 8, 7},
        {1, 0, 0},
        {0, 2, 0},
        {0, 0, 3}
        });

    tester.expect_near(A_v_B_dense.data, A_v_B_answer.data, NEAR_LIMIT_STRICT,
        "check concatenate vertically Dense and Diag.");

    auto A_v_C = concatenate_vertically(DenseA, SparseCc);
    auto A_v_C_dense = Base::Matrix::output_dense_matrix(A_v_C);

    Matrix<T, 6, 3> A_v_C_answer({
        {1, 2, 3},
        {5, 4, 6},
        {9, 8, 7},
        {1, 0, 0},
        {3, 0, 8},
        {0, 2, 4}
        });

    tester.expect_near(A_v_C_dense.data, A_v_C_answer.data, NEAR_LIMIT_STRICT,
        "check concatenate vertically Dense and Sparse.");

    auto B_v_A = concatenate_vertically(D, DenseA);
    auto B_v_A_dense = Base::Matrix::output_dense_matrix(B_v_A);

    Matrix<T, 6, 3> B_v_A_answer({
        {1, 0, 0},
        {0, 2, 0},
        {0, 0, 3},
        {1, 2, 3},
        {5, 4, 6},
        {9, 8, 7}
        });

    tester.expect_near(B_v_A_dense.data, B_v_A_answer.data, NEAR_LIMIT_STRICT,
        "check concatenate vertically Diag and Dense.");

    auto B_v_B = concatenate_vertically(D, D * static_cast<T>(2));
    auto B_v_B_dense = Base::Matrix::output_dense_matrix(B_v_B);

    Matrix<T, 6, 3> B_v_B_answer({
        {1, 0, 0},
        {0, 2, 0},
        {0, 0, 3},
        {2, 0, 0},
        {0, 4, 0},
        {0, 0, 6}
        });

    tester.expect_near(B_v_B_dense.data, B_v_B_answer.data, NEAR_LIMIT_STRICT,
        "check concatenate vertically Diag and Diag.");

    auto B_v_C = concatenate_vertically(D, SparseCc);
    auto B_v_C_dense = Base::Matrix::output_dense_matrix(B_v_C);

    Matrix<T, 6, 3> B_v_C_answer({
        {1, 0, 0},
        {0, 2, 0},
        {0, 0, 3},
        {1, 0, 0},
        {3, 0, 8},
        {0, 2, 4}
        });

    tester.expect_near(B_v_C_dense.data, B_v_C_answer.data, NEAR_LIMIT_STRICT,
        "check concatenate vertically Diag and Sparse.");

    auto C_v_A = concatenate_vertically(SparseCc, DenseA);
    auto C_v_A_dense = Base::Matrix::output_dense_matrix(C_v_A);

    Matrix<T, 6, 3> C_v_A_answer({
        {1, 0, 0},
        {3, 0, 8},
        {0, 2, 4},
        {1, 2, 3},
        {5, 4, 6},
        {9, 8, 7}
        });

    tester.expect_near(C_v_A_dense.data, C_v_A_answer.data, NEAR_LIMIT_STRICT,
        "check concatenate vertically Sparse and Dense.");

    auto C_v_B = concatenate_vertically(SparseCc, D);
    auto C_v_B_dense = Base::Matrix::output_dense_matrix(C_v_B);

    Matrix<T, 6, 3> C_v_B_answer({
        {1, 0, 0},
        {3, 0, 8},
        {0, 2, 4},
        {1, 0, 0},
        {0, 2, 0},
        {0, 0, 3}
        });

    tester.expect_near(C_v_B_dense.data, C_v_B_answer.data, NEAR_LIMIT_STRICT,
        "check concatenate vertically Sparse and Diag.");

    auto C_v_C = concatenate_vertically(SparseCc, SparseCc * static_cast<T>(2));
    auto C_v_C_dense = Base::Matrix::output_dense_matrix(C_v_C);

    Matrix<T, 6, 3> C_v_C_answer({
        {1, 0, 0},
        {3, 0, 8},
        {0, 2, 4},
        {2, 0, 0},
        {6, 0, 16},
        {0, 4, 8}
        });

    tester.expect_near(C_v_C_dense.data, C_v_C_answer.data, NEAR_LIMIT_STRICT,
        "check concatenate vertically Sparse and Sparse.");

    auto A_h_A = concatenate_horizontally(DenseA, DenseA);

    Matrix<T, 3, 6> A_h_A_answer({
        {1, 2, 3, 1, 2, 3},
        {5, 4, 6, 5, 4, 6},
        {9, 8, 7, 9, 8, 7}
        });

    tester.expect_near(A_h_A.data, A_h_A_answer.data, NEAR_LIMIT_STRICT,
        "check concatenate horizontally Dense and Dense.");

    auto A_h_B = concatenate_horizontally(DenseA, D);
    auto A_h_B_dense = Base::Matrix::output_dense_matrix(A_h_B);

    Matrix<T, 3, 6> A_h_B_answer({
        {1, 2, 3, 1, 0, 0},
        {5, 4, 6, 0, 2, 0},
        {9, 8, 7, 0, 0, 3}
        });

    tester.expect_near(A_h_B_dense.data, A_h_B_answer.data, NEAR_LIMIT_STRICT,
        "check concatenate horizontally Dense and Diag.");

    auto A_h_C = concatenate_horizontally(DenseA, SparseCc);
    auto A_h_C_dense = Base::Matrix::output_dense_matrix(A_h_C);

    Matrix<T, 3, 6> A_h_C_answer({
        {1, 2, 3, 1, 0, 0},
        {5, 4, 6, 3, 0, 8},
        {9, 8, 7, 0, 2, 4}
        });

    tester.expect_near(A_h_C_dense.data, A_h_C_answer.data, NEAR_LIMIT_STRICT,
        "check concatenate horizontally Dense and Sparse.");

    auto B_h_A = concatenate_horizontally(D, DenseA);
    auto B_h_A_dense = Base::Matrix::output_dense_matrix(B_h_A);

    Matrix<T, 3, 6> B_h_A_answer({
        {1, 0, 0, 1, 2, 3},
        {0, 2, 0, 5, 4, 6},
        {0, 0, 3, 9, 8, 7}
        });

    tester.expect_near(B_h_A_dense.data, B_h_A_answer.data, NEAR_LIMIT_STRICT,
        "check concatenate horizontally Diag and Dense.");

    auto B_h_B = concatenate_horizontally(D, D * static_cast<T>(2));
    auto B_h_B_dense = Base::Matrix::output_dense_matrix(B_h_B);

    Matrix<T, 3, 6> B_h_B_answer({
        {1, 0, 0, 2, 0, 0},
        {0, 2, 0, 0, 4, 0},
        {0, 0, 3, 0, 0, 6}
        });

    tester.expect_near(B_h_B_dense.data, B_h_B_answer.data, NEAR_LIMIT_STRICT,
        "check concatenate horizontally Diag and Diag.");

    auto B_h_C = concatenate_horizontally(D, SparseCc);
    auto B_h_C_dense = Base::Matrix::output_dense_matrix(B_h_C);

    Matrix<T, 3, 6> B_h_C_answer({
        {1, 0, 0, 1, 0, 0},
        {0, 2, 0, 3, 0, 8},
        {0, 0, 3, 0, 2, 4}
        });

    tester.expect_near(B_h_C_dense.data, B_h_C_answer.data, NEAR_LIMIT_STRICT,
        "check concatenate horizontally Diag and Sparse.");

    auto C_h_A = concatenate_horizontally(SparseCc, DenseA);
    auto C_h_A_dense = Base::Matrix::output_dense_matrix(C_h_A);

    Matrix<T, 3, 6> C_h_A_answer({
        {1, 0, 0, 1, 2, 3},
        {3, 0, 8, 5, 4, 6},
        {0, 2, 4, 9, 8, 7}
        });

    tester.expect_near(C_h_A_dense.data, C_h_A_answer.data, NEAR_LIMIT_STRICT,
        "check concatenate horizontally Sparse and Dense.");

    auto C_h_B = concatenate_horizontally(SparseCc, D);
    auto C_h_B_dense = Base::Matrix::output_dense_matrix(C_h_B);

    Matrix<T, 3, 6> C_h_B_answer({
        {1, 0, 0, 1, 0, 0},
        {3, 0, 8, 0, 2, 0},
        {0, 2, 4, 0, 0, 3}
        });

    tester.expect_near(C_h_B_dense.data, C_h_B_answer.data, NEAR_LIMIT_STRICT,
        "check concatenate horizontally Sparse and Diag.");

    auto C_h_C = concatenate_horizontally(SparseCc, SparseCc * static_cast<T>(2));
    auto C_h_C_dense = Base::Matrix::output_dense_matrix(C_h_C);

    Matrix<T, 3, 6> C_h_C_answer({
        {1, 0, 0, 2, 0, 0},
        {3, 0, 8, 6, 0, 16},
        {0, 2, 4, 0, 4, 8}
        });

    tester.expect_near(C_h_C_dense.data, C_h_C_answer.data, NEAR_LIMIT_STRICT,
        "check concatenate horizontally Sparse and Sparse.");


    tester.throw_error_if_test_failed();
}

template <typename T>
void CheckBaseMatrix<T>::check_cholesky_decomposition(void) {
    using namespace Base::Matrix;

    MCAPTester<T> tester;

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-3);
    //const T NEAR_LIMIT_SOFT = 1.0e-2F;

    DiagMatrix<T, 3> D;
    D[0] = 1.0F;
    D[1] = 2.0F;
    D[2] = 3.0F;

    T division_min = static_cast<T>(1.0e-10F);

    /* コレスキー分解 */
    Matrix<T, 3, 3> K({ {10, 1, 2}, {1, 20, 4}, {2, 4, 30} });

    Matrix<T, 3, 3> K_ch;
    bool flag = false;
    std::tie(K_ch, flag) = cholesky_decomposition(K, K_ch, division_min);

    //std::cout << "K_ch = " << std::endl;
    //for (size_t j = 0; j < 3; ++j) {
    //    for (size_t i = 0; i < 3; ++i) {
    //        std::cout << K_ch(j, i) << " ";
    //    }
    //    std::cout << std::endl;
    //}
    //std::cout << std::endl;

    Matrix<T, 3, 3> K_ch_2 = matrix_multiply_AT_mul_B(K_ch, K_ch);
    //std::cout << "K_ch_2 = " << std::endl;
    //for (size_t j = 0; j < 3; ++j) {
    //    for (size_t i = 0; i < 3; ++i) {
    //        std::cout << K_ch_2(j, i) << " ";
    //    }
    //    std::cout << std::endl;
    //}
    //std::cout << std::endl;

    Matrix<T, 3, 3> K_ch_2_answer({
        {10, 1, 2},
        {1, 20, 4},
        {2, 4, 30}
        });
    tester.expect_near(K_ch_2.data, K_ch_2_answer.data, NEAR_LIMIT_STRICT,
        "check Cholesky decomposition.");

    DiagMatrix<T, 3> K_diag;
    std::tie(K_diag, flag) = cholesky_decomposition_diag(D, D);

    //std::cout << "K_diag = ";
    //for (size_t i = 0; i < K_diag.cols(); ++i) {
    //    std::cout << K_diag[i] << " ";
    //}
    //std::cout << std::endl;

    DiagMatrix<T, 3> K_diag_answer({ 1, 1.41421F, 1.73205F });
    tester.expect_near(K_diag.data, K_diag_answer.data, NEAR_LIMIT_STRICT,
        "check Cholesky decomposition diag.");

    CompiledSparseMatrix<T, 3, 3,
        CSRIndices<0, 1, 2, 1, 2 >,
        CSRPointers<0, 1, 3, 5>> K_s({ 1, 8, 3, 3, 4 });

    Matrix<T, 3, 3> K_ch_sparse;
    std::tie(K_ch_sparse, flag) = cholesky_decomposition_sparse(K_s, K_ch_sparse, division_min);

    Matrix<T, 3, 3> K_ch_sparse_2 = matrix_multiply_AT_mul_B(K_ch_sparse, K_ch_sparse);

    Matrix<T, 3, 3> K_ch_sparse_2_answer({
        {1, 0, 0},
        {0, 8, 3},
        {0, 3, 4}
        });

    tester.expect_near(K_ch_sparse_2.data, K_ch_sparse_2_answer.data, NEAR_LIMIT_STRICT,
        "check Cholesky decomposition sparse.");

    tester.throw_error_if_test_failed();
}

template <typename T>
void CheckBaseMatrix<T>::check_qr_decomposition(void) {
    using namespace Base::Matrix;

    MCAPTester<T> tester;

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-3);
    //const T NEAR_LIMIT_SOFT = 1.0e-2F;

    DiagMatrix<T, 3> DiagJ({ 10, 20, 30 });

    CompiledSparseMatrix<T, 3, 3,
        CSRIndices<0, 0, 2, 1, 2>,
        CSRPointers<0, 1, 3, 5>> SparseCc({ 1.0F, 3.0F, 8.0F, 2.0F, 4.0F });

    /* QR分解 */
    Matrix<T, 3, 3> C_dense({ {1, 0, 0}, {3, 0, 8}, {0 ,2, 4} });
    QRDecomposition<T, 3, 3> qr;
    qr.division_min = static_cast<T>(1.0e-10F);
    qr.solve(C_dense);

    Matrix<T, 3, 3> Q = qr.get_Q();
    Matrix<T, 3, 3> R = qr.get_R();

    //std::cout << "Q = " << std::endl;
    //for (size_t j = 0; j < 3; ++j) {
    //    for (size_t i = 0; i < 3; ++i) {
    //        std::cout << Q(j, i) << " ";
    //    }
    //    std::cout << std::endl;
    //}
    //std::cout << std::endl;

    Matrix<T, 3, 3> Q_answer({
        {-0.316228F, 0, 0.948683F},
        {-0.948683F, 0, -0.316228F},
        {0, -1, 0}
        });
    tester.expect_near(Q.data, Q_answer.data, NEAR_LIMIT_STRICT,
        "check QR Decomposition Q.");


    QRDecompositionSparse<T, 3, 3, CSRIndices<0, 0, 2, 1, 2>,
        CSRPointers<0, 1, 3, 5>> qr_s;
    qr_s.division_min = static_cast<T>(1.0e-10F);
    qr_s.solve(SparseCc);

    Matrix<T, 3, 3> Q_s = qr_s.get_Q();

    Matrix<T, 3, 3> Q_s_answer({
        {-0.316228F, 0.0F, 0.948683F},
        {-0.948683F, 0.0F, -0.316228F},
        {0.0F, -1.0F, 0.0F}
        });

    tester.expect_near(Q_s.data, Q_s_answer.data, NEAR_LIMIT_STRICT,
        "check QR Decomposition Sparse Q.");

    //std::cout << "R = " << std::endl;
    //for (size_t j = 0; j < 3; ++j) {
    //    for (size_t i = 0; i < 3; ++i) {
    //        std::cout << R(j, i) << " ";
    //    }
    //    std::cout << std::endl;
    //}
    //std::cout << std::endl;

    Matrix<T, 3, 3> R_answer({
        {-3.16228F, 0, -7.58947F},
        {0, -2, -4},
        {0, 0, -2.52982F}
        });
    tester.expect_near(R.data, R_answer.data, NEAR_LIMIT_STRICT,
        "check QR Decomposition R.");

    QRDecompositionDiag<T, 3> qr_d;
    qr_d.division_min = static_cast<T>(1.0e-10F);
    qr_d.solve(DiagJ);

    DiagMatrix<T, 3> Q_d = qr_d.get_Q();

    DiagMatrix<T, 3> Q_d_answer({ 1, 1, 1 });
    tester.expect_near(Q_d.data, Q_d_answer.data, NEAR_LIMIT_STRICT,
        "check QR Decomposition Diag Q.");

    DiagMatrix<T, 3> R_d = qr_d.get_R();
    DiagMatrix<T, 3> R_d_answer({ 10, 20, 30 });
    tester.expect_near(R_d.data, R_d_answer.data, NEAR_LIMIT_STRICT,
        "check QR Decomposition Diag R.");

    /* QR分解 矩形行列 */
    Matrix<T, 4, 3> A_rect({
        {1, 2, 3},
        {5, 4, 6},
        {9 ,8, 7},
        {10, 11, 12}
    });

    QRDecomposition<T, 4, 3> qr_rect;
    qr_rect.solve(A_rect);

    Matrix<T, 4, 4> Q_rect = qr_rect.get_Q();
    Matrix<T, 4, 3> R_rect = qr_rect.get_R();

    Matrix<T, 4, 4> Q_rect_answer({
        {-0.0695048F, -0.51002583F, -0.26266152F, 0.81611988F},
        {-0.34752402F, 0.46630933F, -0.81350025F, 0.0F},
        {-0.62554324F, 0.43716499F, 0.51781843F, 0.38658310F},
        {-0.69504805F, -0.57560058F, -0.03302031F, -0.42953678F}
    });

    tester.expect_near(Q_rect.data, Q_rect_answer.data, NEAR_LIMIT_STRICT,
        "check QR Decomposition Rect Q.");

    Matrix<T, 4, 3> R_rect_answer({
        {-14.38749457F, -14.17898016F, -15.01303781F},
        {0.0F, -1.98910074F, -2.57927348F},
        {0.0F, 0.0F, -2.44050076F},
        {0.0F, 0.0F, 0.0F}
        });

    tester.expect_near(R_rect.data, R_rect_answer.data, NEAR_LIMIT_STRICT,
        "check QR Decomposition Rect R.");

    Matrix<T, 4, 3> A_rect_result = Q_rect * R_rect;

    tester.expect_near(A_rect_result.data, A_rect.data, NEAR_LIMIT_STRICT,
        "check QR Decomposition Rect result.");


    tester.throw_error_if_test_failed();
}

template <typename T>
void CheckBaseMatrix<T>::check_variable_sparse_matrix(void) {
    using namespace Base::Matrix;

    MCAPTester<T> tester;

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-3);
    //const T NEAR_LIMIT_SOFT = 1.0e-2F;

    std::vector<T> A_value({ 1.0F, 3.0F, 8.0F, 2.0F, 4.0F });
    std::vector<size_t> A_csr_indices({ 0, 0, 2, 1, 2 });
    std::vector<size_t> A_csr_pointers({ 0, 1, 3, 5 });

    /* 可変スパース行列 */
    VariableSparseMatrix<T, 3, 3> CV;
    std::copy(A_value.begin(),
        A_value.end(), CV.values.begin());
    std::copy(A_csr_indices.begin(),
        A_csr_indices.end(), CV.csr_indices.begin());
    std::copy(A_csr_pointers.begin(),
        A_csr_pointers.end(), CV.csr_pointers.begin());

    Matrix<T, 3, 3> VS_test = CV * CV;
    //std::cout << "VS_test = " << std::endl;
    //for (size_t j = 0; j < VS_test.rows(); ++j) {
    //    for (size_t i = 0; i < VS_test.cols(); ++i) {
    //        std::cout << VS_test(j, i) << " ";
    //    }
    //    std::cout << std::endl;
    //}
    //std::cout << std::endl;

    Matrix<T, 3, 3> VS_test_answer({
        {1, 0, 0},
        {3, 16, 32},
        {6, 8, 32}
        });
    tester.expect_near(VS_test.data, VS_test_answer.data, NEAR_LIMIT_STRICT,
        "check VariableSparseMatrix multiply VariableSparseMatrix.");


    tester.throw_error_if_test_failed();
}

template <typename T>
void CheckBaseMatrix<T>::check_triangular_matrix(void) {
    using namespace Base::Matrix;

    MCAPTester<T> tester;

#ifdef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
    // Exercise the recursive CSR construction on a small rectangular factor.
    constexpr std::size_t rows = 5, cols = 3;
    static_assert(!IndexRange::UseSharedTraversal<500, 500>::value,
                  "Large dimensions must also select conventional traversal.");
#else
    // Cross the compact triangular mask threshold in the default build.
    constexpr std::size_t rows = 257, cols = 128;
#endif
    using Upper = UpperTriangularAvailable<rows, cols>;
    using Lower = LowerTriangularAvailable<cols, rows>;
    using Columns = CSRIndicesFromSparseAvailable<Upper>;
    using Offsets = CSRPointersFromSparseAvailable<Upper>;
    static_assert(Upper::lists[1][1] && !Upper::lists[1][0] &&
                  !Upper::lists[cols][cols - 1] && Lower::lists[cols - 1][cols - 1] &&
                  !Lower::lists[0][1], "Rectangular triangular masks retain their boundaries.");
    static_assert(Columns::list[Offsets::list[1]] == 1 &&
                  Columns::list[Offsets::list[2] - 1] == cols - 1 &&
                  Offsets::list[cols] == Offsets::list[rows] &&
                  std::is_same<SparseAvailableTranspose<Upper>, Lower>::value,
                  "Empty trailing rows and transpose retain their CSR coordinates.");
    const std::size_t* raw_columns = Columns::list;
    bool exact_columns = true;
    for (std::size_t row = 0; row < cols; ++row) {
        for (std::size_t slot = Offsets::list[row]; slot < Offsets::list[row + 1]; ++slot) {
            exact_columns = exact_columns && raw_columns[slot] == row + slot - Offsets::list[row];
        }
    }
    tester.expect_near(T(exact_columns), T(1), T(0), "check contiguous triangular CSR column indices.");

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-3);
    //const T NEAR_LIMIT_SOFT = 1.0e-2F;


    /* 三角スパース行列 */
    Matrix<T, 3, 3> Dense_33({ {1, 2, 3}, {5, 6, 7}, {9, 10, 11} });
    auto Dense_33_Triangular = create_UpperTriangularSparseMatrix<T, 3, 3>(Dense_33);

    set_sparse_matrix_value<1, 1>(Dense_33_Triangular, static_cast<T>(0));
    set_values_UpperTriangularSparseMatrix<T, 3, 3>(Dense_33_Triangular, Dense_33);

    Matrix<T, 3, 3> Dense_33_mul_33 = Dense_33_Triangular * Dense_33;

    Matrix<T, 3, 3> Dense_33_mul_33_answer({
        {38, 44, 50},
        {93, 106, 119},
        {99, 110, 121}
        });

    tester.expect_near(Dense_33_mul_33.data, Dense_33_mul_33_answer.data, NEAR_LIMIT_STRICT,
        "check Upper TriangularSparse multiply DenseMatrix.");

    auto TS = create_LowerTriangularSparseMatrix<T, 4, 4>();
    Matrix<T, 4, 4> Test_ts({ {1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}, {13, 14, 15, 16} });
    set_values_LowerTriangularSparseMatrix<T, 4, 4>(TS, Test_ts);

    Matrix<T, 4, 4> Test_lower = Base::Matrix::output_dense_matrix(TS);
    //for (size_t j = 0; j < Test_lower.rows(); ++j) {
    //    for (size_t i = 0; i < Test_lower.cols(); ++i) {
    //        std::cout << Test_lower(j, i) << " ";
    //    }
    //    std::cout << std::endl;
    //}
    //std::cout << std::endl;

    Matrix<T, 4, 4> Test_lower_answer({
        {1, 0, 0, 0},
        {5, 6, 0, 0},
        {9, 10, 11, 0},
        {13, 14, 15, 16}
        });
    tester.expect_near(Test_lower.data, Test_lower_answer.data, NEAR_LIMIT_STRICT,
        "check TriangularSparse create lower.");

    /* 三角スパース行列 矩形行列 */
    Matrix<T, 4, 3> Dense_43({ {1, 2, 3}, {5, 6, 7}, {9, 10, 11}, {13, 14, 15} });
    auto Dense_43_Upper = create_UpperTriangularSparseMatrix<T, 4, 3>(Dense_43);
    auto Dense_43_Upper_dense = Base::Matrix::output_dense_matrix(Dense_43_Upper);

    Matrix<T, 4, 3> Dense_43_answer({
        {1, 2, 3},
        {0, 6, 7},
        {0, 0, 11},
        {0, 0, 0}
        });

    tester.expect_near(Dense_43_Upper_dense.data, Dense_43_answer.data, NEAR_LIMIT_STRICT,
        "check Upper TriangularSparse create from DenseMatrix, Rect.");

    Matrix <T, 3, 4> Dense_34({ {1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12} });
    auto Dense_34_Lower = create_LowerTriangularSparseMatrix<T, 3, 4>(Dense_34);
    auto Dense_34_Lower_dense = Base::Matrix::output_dense_matrix(Dense_34_Lower);

    Matrix <T, 3, 4> Dense_34_answer({
        {1, 0, 0, 0},
        {5, 6, 0, 0},
        {9, 10, 11, 0}
        });

    tester.expect_near(Dense_34_Lower_dense.data, Dense_34_answer.data, NEAR_LIMIT_STRICT,
        "check Lower TriangularSparse create from DenseMatrix, Rect.");


    tester.throw_error_if_test_failed();
}

template <typename T>
void CheckBaseMatrix<T>::check_complex(void) {
    using namespace Base::Matrix;

    MCAPTester<T> tester;

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-3);
    //const T NEAR_LIMIT_SOFT = 1.0e-2F;

    T rho;
    size_t rep_num;

    /* 複素数 */
    Complex<T> a_comp(1, 2);
    Complex<T> b_comp(3, 4);
    a_comp *= b_comp;

    const DiagMatrix<Complex<T>, 2> phases{Complex<T>(2, 1), Complex<T>(1, -1)};
    Matrix<Complex<T>, 2, 2> values;
    values(0, 0) = Complex<T>(3, -1);
    values(0, 1) = Complex<T>(1, 2);
    const auto row_scaled = phases * values;
    const auto col_scaled = values * phases;
    const auto difference = phases - values;
    tester.expect_near(row_scaled(0, 1).real, T(0), T(0), "check complex row scaling real part.");
    tester.expect_near(row_scaled(0, 1).imag, T(5), T(0), "check complex row scaling imaginary part.");
    tester.expect_near(col_scaled(0, 1).real, T(3), T(0), "check complex column scaling real part.");
    tester.expect_near(col_scaled(0, 1).imag, T(1), T(0), "check complex column scaling imaginary part.");
    tester.expect_near(difference(0, 0).real, T(-1), T(0), "check complex diagonal difference real part.");
    tester.expect_near(difference(0, 0).imag, T(2), T(0), "check complex diagonal difference imaginary part.");

    /* 複素数 GMRES K */
    Matrix<Complex<T>, 3, 3> H_comp({ {1, 2, 9}, {8, 5, 4}, {6, 3, 7} });
    H_comp(0, 1).imag = 1.0F;
    Vector<Complex<T>, 3> b_comp_2({ 1, 2, 3 });

    Vector<Complex<T>, 3> x_gmres_k_0_comp;
    Vector<Complex<T>, 3> x_gmres_k_comp;
    std::tie(x_gmres_k_comp, rho, rep_num)
        = complex_gmres_k(H_comp, b_comp_2, x_gmres_k_0_comp,
            static_cast<T>(0.0F), static_cast<T>(1.0e-10F));

    //std::cout << "x_gmres_k_comp = ";
    //std::cout << "[";
    //for (size_t i = 0; i < x_gmres_k_comp.size(); ++i) {
    //    std::cout << x_gmres_k_comp[i].real << " + " << x_gmres_k_comp[i].imag << "j, ";
    //}
    //std::cout << "]";
    //std::cout << std::endl;
    //std::cout << std::endl;

    Vector<T, 3> x_gmres_k_comp_real = get_real_vector_from_complex_vector(x_gmres_k_comp);
    Vector<T, 3> x_gmres_k_comp_answer_real({ 0.592496765847348F, -0.737386804657180F, 0.236739974126779F });
    tester.expect_near(x_gmres_k_comp_real.data, x_gmres_k_comp_answer_real.data, NEAR_LIMIT_STRICT,
        "check Complex GMRES k real.");

    Vector<T, 3> x_gmres_k_comp_imag = get_imag_vector_from_complex_vector(x_gmres_k_comp);
    Vector<T, 3> x_gmres_k_comp_answer_imag({ -0.178525226390686F, 0.248382923673997F, 0.046571798188875F });
    tester.expect_near(x_gmres_k_comp_imag.data, x_gmres_k_comp_answer_imag.data, NEAR_LIMIT_STRICT,
        "check Complex GMRES k imag.");


    std::array<T, 3> rho_vec;
    std::array<std::size_t, 3> rep_num_vec;

    Matrix<Complex<T>, 3, 3> H_inv_H;

    std::tie(H_inv_H, rho_vec, rep_num_vec) = complex_gmres_k_matrix(H_comp, H_comp, H_inv_H,
        static_cast<T>(0.0F), static_cast<T>(1.0e-10F));

    Matrix<T, 3, 3> H_inv_H_real = get_real_matrix_from_complex_matrix(H_inv_H);
    Matrix<T, 3, 3> H_inv_H_answer_real = {
        {1.0F, 0.0F, 0.0F},
        {0.0F, 1.0F, 0.0F},
        {0.0F, 0.0F, 1.0F}
    };
    tester.expect_near(H_inv_H_real.data, H_inv_H_answer_real.data, NEAR_LIMIT_STRICT,
        "check Complex GMRES k matrix real.");

    Matrix<T, 3, 3> H_inv_H_imag = get_imag_matrix_from_complex_matrix(H_inv_H);
    Matrix<T, 3, 3> H_inv_H_answer_imag = {
        {0.0F, 0.0F, 0.0F},
        {0.0F, 0.0F, 0.0F},
        {0.0F, 0.0F, 0.0F}
    };
    tester.expect_near(H_inv_H_imag.data, H_inv_H_answer_imag.data, NEAR_LIMIT_STRICT,
        "check Complex GMRES k matrix imag.");

    DiagMatrix<Complex<T>, 3> I_Comp(DiagMatrix<Complex<T>, 3>::identity());
    Matrix<Complex<T>, 3, 3> H_inv_I;

    std::tie(H_inv_I, rho_vec, rep_num_vec) = complex_gmres_k_matrix(H_comp, I_Comp, H_inv_I,
        static_cast<T>(0.0F), static_cast<T>(1.0e-10F));

    Matrix<T, 3, 3> I_real = get_real_matrix_from_complex_matrix(H_comp * H_inv_I);

    Matrix<T, 3, 3> I_answer_real({
        {1.0F, 0.0F, 0.0F},
        {0.0F, 1.0F, 0.0F},
        {0.0F, 0.0F, 1.0F}
        });

    tester.expect_near(I_real.data, I_answer_real.data, NEAR_LIMIT_STRICT,
        "check Complex GMRES k matrix real, diag.");

    Matrix<T, 3, 3> I_imag = get_imag_matrix_from_complex_matrix(H_comp * H_inv_I);

    Matrix<T, 3, 3> I_answer_imag({
        {0.0F, 0.0F, 0.0F},
        {0.0F, 0.0F, 0.0F},
        {0.0F, 0.0F, 0.0F}
        });

    tester.expect_near(I_imag.data, I_answer_imag.data, NEAR_LIMIT_STRICT,
        "check Complex GMRES k matrix imag, diag.");


    CompiledSparseMatrix<Complex<T>, 3, 3,
        CSRIndices<0, 0, 2, 1, 2>,
        CSRPointers<0, 1, 3, 5>> C_comp({ 1.0F, 3.0F, 8.0F, 2.0F, 4.0F });

    Matrix<Complex<T>, 3, 3> C_inv;

    std::tie(C_inv, rho_vec, rep_num_vec) = complex_sparse_gmres_k_matrix_inv(C_comp,
        static_cast<T>(0.0F), static_cast<T>(1.0e-10F), C_inv);

    Matrix<T, 3, 3> C_I_real = get_real_matrix_from_complex_matrix(C_comp * C_inv);

    Matrix<T, 3, 3> C_I_answer_real({
        {1.0F, 0.0F, 0.0F},
        {0.0F, 1.0F, 0.0F},
        {0.0F, 0.0F, 1.0F}
        });

    tester.expect_near(C_I_real.data, C_I_answer_real.data, NEAR_LIMIT_STRICT,
        "check Complex GMRES k matrix real, sparse.");


    tester.throw_error_if_test_failed();
}

template <typename T>
void CheckBaseMatrix<T>::check_eigen_values_and_vectors(void) {
    using namespace Base::Matrix;

    MCAPTester<T> tester;

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-3);
    const T NEAR_LIMIT_SOFT = 1.0e-2F;

    /* 実数値のみの固有値 */
    Matrix<T, 3, 3> A0({ {6, -3, 5}, {-1, 4, -5}, {-3, 3, -4} });
    Matrix<T, 3, 3> A1({ {1, 2, 3}, {3, 1, 2}, {2, 3, 1} });
    Matrix<T, 4, 4> Ae({ {11, 8, 5, 10}, {14, 1, 4, 15}, {2, 13, 16, 3}, {7, 12, 9, 6} });

    EigenSolverReal<T, 3> eigen_solver;
    eigen_solver.set_iteration_max(5);
    eigen_solver.set_division_min(static_cast<T>(1.0e-20F));

    eigen_solver.solve_eigen_values(A0);

#ifdef BASE_MATRIX_USE_STD_VECTOR_
    std::vector<T> eigen_values = eigen_solver.get_eigen_values();
#else
    std::array<T, 3> eigen_values = eigen_solver.get_eigen_values();
#endif

    //std::cout << "eigen_values = ";
    //for (size_t i = 0; i < eigen_values.size(); ++i) {
    //    std::cout << eigen_values[i] << " ";
    //}
    //std::cout << std::endl << std::endl;

#ifdef BASE_MATRIX_USE_STD_VECTOR_
    std::vector<T> eigen_values_answer(
#else
    std::array<T, 3> eigen_values_answer(
#endif
        { 1, 2, 3 });

    eigen_solver.continue_solving_eigen_values();
    eigen_values = eigen_solver.get_eigen_values();

    decltype(eigen_values) eigen_values_sorted = eigen_values;
    Base::Utility::sort(eigen_values_sorted);

    tester.expect_near(eigen_values_sorted, eigen_values_answer, NEAR_LIMIT_SOFT,
        "check EigenSolverReal eigen values.");


    eigen_solver.continue_solving_eigen_values();
    eigen_solver.continue_solving_eigen_values();
    eigen_solver.continue_solving_eigen_values();
    eigen_values = eigen_solver.get_eigen_values();

    eigen_values_sorted = eigen_values;
    Base::Utility::sort(eigen_values_sorted);

    tester.expect_near(eigen_values_sorted, eigen_values_answer, NEAR_LIMIT_STRICT,
        "check EigenSolverReal eigen values, strict.");

    eigen_solver.solve_eigen_vectors(A0);
    Matrix<T, 3, 3> eigen_vectors = eigen_solver.get_eigen_vectors();

    //std::cout << "eigen_vectors = " << std::endl;
    //for (size_t j = 0; j < eigen_vectors.rows(); ++j) {
    //    for (size_t i = 0; i < eigen_vectors.cols(); ++i) {
    //        std::cout << eigen_vectors(j, i) << " ";
    //    }
    //    std::cout << std::endl;
    //}
    //std::cout << std::endl;

    Matrix<T, 3, 3> A_mul_V = A0 * eigen_vectors;
    Matrix<T, 3, 3> V_mul_D = eigen_vectors * DiagMatrix<T, 3>(eigen_values);

    tester.expect_near(A_mul_V.data, V_mul_D.data, NEAR_LIMIT_SOFT,
        "check EigenSolverReal eigen vectors.");

    eigen_solver.solve_eigen_vectors(A0);
    eigen_vectors = eigen_solver.get_eigen_vectors();
    A_mul_V = A0 * eigen_vectors;
    V_mul_D = eigen_vectors * DiagMatrix<T, 3>(eigen_values);

    tester.expect_near(A_mul_V.data, V_mul_D.data, NEAR_LIMIT_STRICT,
        "check EigenSolverReal eigen vectors, strict.");

    Matrix<T, 3, 3> result_A0 = eigen_solver.check_validity(A0);

    Matrix<T, 3, 3> result_A0_answer({
        {0, 0, 0},
        {0, 0, 0},
        {0, 0, 0}
        });

    tester.expect_near(result_A0.data, result_A0_answer.data, NEAR_LIMIT_STRICT,
        "check EigenSolverReal check validity.");


    /* 複素数 固有値 */
    Matrix<Complex<T>, 3, 3> A1_comp({ {1, 2, 3}, {3, 1, 2}, {2, 3, 1} });
    EigenSolverComplex<T, 3> eigen_solver_comp;
    eigen_solver_comp.set_iteration_max(5);
    eigen_solver_comp.set_iteration_max_for_eigen_vector(15);
    eigen_solver_comp.set_division_min(static_cast<T>(1.0e-20F));

    eigen_solver_comp.solve_eigen_values(A1);

#ifdef BASE_MATRIX_USE_STD_VECTOR_
    std::vector<Complex<T>> eigen_values_comp
#else
    std::array<Complex<T>, 3> eigen_values_comp
#endif
        = eigen_solver_comp.get_eigen_values();

    decltype(eigen_values_comp) eigen_values_comp_sorted = eigen_values_comp;
    Base::Utility::sort(eigen_values_comp_sorted);

#ifdef BASE_MATRIX_USE_STD_VECTOR_
    std::vector<T> eigen_values_comp_answer_real(
#else
    std::array<T, 3> eigen_values_comp_answer_real(
#endif
        { -1.5F, -1.5F, 6.0F });
#ifdef BASE_MATRIX_USE_STD_VECTOR_
    std::vector<T> eigen_values_comp_real = get_real_vector_from_complex_vector<T, 3>(eigen_values_comp_sorted);
#else
    std::array<T, 3> eigen_values_comp_real = get_real_vector_from_complex_vector<T, 3>(eigen_values_comp_sorted);
#endif

    tester.expect_near(eigen_values_comp_real, eigen_values_comp_answer_real, NEAR_LIMIT_SOFT,
        "check EigenSolverComplex real eigen values.");

#ifdef BASE_MATRIX_USE_STD_VECTOR_
    std::vector<T> eigen_values_comp_answer_imag(
#else
    std::array<T, 3> eigen_values_comp_answer_imag(
#endif
        { -0.8660254F, 0.8660254F, 0.0F });

#ifdef BASE_MATRIX_USE_STD_VECTOR_
    std::vector<T> eigen_values_comp_imag = get_imag_vector_from_complex_vector<T, 3>(eigen_values_comp_sorted);
#else
    std::array<T, 3> eigen_values_comp_imag = get_imag_vector_from_complex_vector<T, 3>(eigen_values_comp_sorted);
#endif

    tester.expect_near(eigen_values_comp_imag, eigen_values_comp_answer_imag, NEAR_LIMIT_SOFT,
        "check EigenSolverComplex imag eigen values.");

    eigen_solver_comp.continue_solving_eigen_values();
    eigen_values_comp = eigen_solver_comp.get_eigen_values();

    eigen_values_comp_sorted = eigen_values_comp;
    Base::Utility::sort(eigen_values_comp_sorted);

    eigen_values_comp_real = get_real_vector_from_complex_vector<T, 3>(eigen_values_comp_sorted);
    tester.expect_near(eigen_values_comp_real, eigen_values_comp_answer_real, NEAR_LIMIT_STRICT,
        "check EigenSolverComplex real eigen values, strict.");
    eigen_values_comp_imag = get_imag_vector_from_complex_vector<T, 3>(eigen_values_comp_sorted);

    tester.expect_near(eigen_values_comp_imag, eigen_values_comp_answer_imag, NEAR_LIMIT_STRICT,
        "check EigenSolverComplex imag eigen values, strict.");


    eigen_solver_comp.solve_eigen_vectors(A1);
    Matrix<Complex<T>, 3, 3> eigen_vectors_comp = eigen_solver_comp.get_eigen_vectors();

    //std::cout << "eigen_vectors_comp = " << std::endl;
    //for (size_t j = 0; j < eigen_vectors_comp.rows(); ++j) {
    //    for (size_t i = 0; i < eigen_vectors_comp.cols(); ++i) {
    //        std::cout << eigen_vectors_comp(j, i).real << " + " << eigen_vectors_comp(j, i).imag << "j, ";
    //    }
    //    std::cout << std::endl;
    //}
    //std::cout << std::endl;


    eigen_solver_comp.solve_eigen_vectors(A1);
    eigen_vectors_comp = eigen_solver_comp.get_eigen_vectors();

    Matrix<Complex<T>, 3, 3> A_mul_V_comp = A1_comp * eigen_vectors_comp;
    Matrix<Complex<T>, 3, 3> V_mul_D_comp = eigen_vectors_comp * DiagMatrix<Complex<T>, 3>(eigen_values_comp);

    Matrix<T, 3, 3> A_mul_V_real = get_real_matrix_from_complex_matrix(A_mul_V_comp);
    Matrix<T, 3, 3> V_mul_D_real = get_real_matrix_from_complex_matrix(V_mul_D_comp);
    tester.expect_near(A_mul_V_real.data, V_mul_D_real.data, NEAR_LIMIT_SOFT,
        "check EigenSolverComplex real eigen vectors.");

    Matrix<T, 3, 3> A_mul_V_imag = get_imag_matrix_from_complex_matrix(A_mul_V_comp);
    Matrix<T, 3, 3> V_mul_D_imag = get_imag_matrix_from_complex_matrix(V_mul_D_comp);
    tester.expect_near(A_mul_V_imag.data, V_mul_D_imag.data, NEAR_LIMIT_SOFT,
        "check EigenSolverComplex imag eigen vectors.");

    eigen_solver_comp.solve_eigen_vectors(A1);
    eigen_vectors_comp = eigen_solver_comp.get_eigen_vectors();
    A_mul_V_comp = A1_comp * eigen_vectors_comp;
    V_mul_D_comp = eigen_vectors_comp * DiagMatrix<Complex<T>, 3>(eigen_values_comp);

    A_mul_V_real = get_real_matrix_from_complex_matrix(A_mul_V_comp);
    V_mul_D_real = get_real_matrix_from_complex_matrix(V_mul_D_comp);
    tester.expect_near(A_mul_V_real.data, V_mul_D_real.data, NEAR_LIMIT_STRICT,
        "check EigenSolverComplex real eigen vectors, strict.");

    A_mul_V_imag = get_imag_matrix_from_complex_matrix(A_mul_V_comp);
    V_mul_D_imag = get_imag_matrix_from_complex_matrix(V_mul_D_comp);
    tester.expect_near(A_mul_V_imag.data, V_mul_D_imag.data, NEAR_LIMIT_STRICT,
        "check EigenSolverComplex imag eigen vectors, strict.");


    Matrix<Complex<T>, 3, 3> result_A1 = eigen_solver_comp.check_validity(A1);

    Matrix<T, 3, 3> result_A1_answer_real({
        {0.0F, 0.0F, 0.0F},
        {0.0F, 0.0F, 0.0F},
        {0.0F, 0.0F, 0.0F}
        });

    Matrix<T, 3, 3> result_A1_real = get_real_matrix_from_complex_matrix(result_A1);

    tester.expect_near(result_A1_real.data, result_A1_answer_real.data, NEAR_LIMIT_STRICT,
        "check EigenSolverComplex check validity real.");

    Matrix<T, 3, 3> result_answer_A1_imag({
        {0.0F, 0.0F, 0.0F},
        {0.0F, 0.0F, 0.0F},
        {0.0F, 0.0F, 0.0F}
        });

    Matrix<T, 3, 3> result_A1_imag = get_imag_matrix_from_complex_matrix(result_A1);

    tester.expect_near(result_A1_imag.data, result_answer_A1_imag.data, NEAR_LIMIT_STRICT,
        "check EigenSolverComplex check validity imag.");


    tester.throw_error_if_test_failed();
}

template <typename T>
void CheckBaseMatrix<T>::check_math(void) {
    using namespace Base::Matrix;

    MCAPTester<T> tester;

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-4);
    //const T NEAR_LIMIT_SOFT = 1.0e-2F;

    /* abs */

    T scalar_x = static_cast<T>(-3.5F);
    T scalar_abs = Base::Matrix::abs(scalar_x);
    T scalar_abs_answer = static_cast<T>(3.5F);

    tester.expect_near(scalar_abs, scalar_abs_answer, NEAR_LIMIT_STRICT,
        "check abs scalar.");

    Matrix<T, 2, 3> mat_x({
        {-1, 2, -3},
        {4, -5, -6}
        });
    Matrix<T, 2, 3> mat_abs = Base::Matrix::abs(mat_x);
    Matrix<T, 2, 3> mat_abs_answer({
        {1, 2, 3},
        {4, 5, 6}
        });

    tester.expect_near(mat_abs.data, mat_abs_answer.data, NEAR_LIMIT_STRICT,
        "check abs Matrix.");

    DiagMatrix<T, 3> diag_x({ -1, 2, -3 });
    DiagMatrix<T, 3> diag_abs = Base::Matrix::abs(diag_x);
    DiagMatrix<T, 3> diag_abs_answer({ 1, 2, 3 });

    tester.expect_near(diag_abs.data, diag_abs_answer.data, NEAR_LIMIT_STRICT,
        "check abs DiagMatrix.");

    CompiledSparseMatrix<T, 3, 3,
        CSRIndices<0, 0, 2, 1, 2>,
        CSRPointers<0, 1, 3, 5>> sparse_x({ -1.0F, -3.0F, 8.0F, -2.0F, 4.0F });

    auto sparse_abs = Base::Matrix::abs(sparse_x);
    Matrix<T, 3, 3> sparse_abs_dense = output_dense_matrix(sparse_abs);

    Matrix<T, 3, 3> sparse_abs_dense_answer({
        {1, 0, 0},
        {3, 0, 8},
        {0, 2, 4}
        });

    tester.expect_near(sparse_abs_dense.data, sparse_abs_dense_answer.data, NEAR_LIMIT_STRICT,
        "check abs CompiledSparseMatrix.");

    /* fmod */
    // fmod スカラー版のテスト
    T scalar_fmod = Base::Matrix::fmod(static_cast<T>(7.5F), static_cast<T>(2.5F));
    T scalar_fmod_answer = static_cast<T>(0.0F);
    tester.expect_near(scalar_fmod, scalar_fmod_answer, NEAR_LIMIT_STRICT,
        "check fmod scalar.");

    Matrix<T, 2, 3> mat_fmod_x({
        {7.5F, 8.5F, 9.5F},
        {10.5F, 11.5F, 12.5F}
        });

    Matrix<T, 2, 3> mat_fmod = Base::Matrix::fmod(mat_fmod_x, static_cast<T>(2.5F));

    Matrix<T, 2, 3> mat_fmod_answer({
        {0.0F, 1.0F, 2.0F},
        {0.5F, 1.5F, 0.0F}
        });

    tester.expect_near(mat_fmod.data, mat_fmod_answer.data, NEAR_LIMIT_STRICT,
        "check fmod Matrix.");

    DiagMatrix<T, 3> diag_fmod_x({ 7.5F, 8.5F, 9.5F });
    DiagMatrix<T, 3> diag_fmod = Base::Matrix::fmod(diag_fmod_x, static_cast<T>(2.5F));
    DiagMatrix <T, 3> diag_fmod_answer({ 0.0F, 1.0F, 2.0F });

    tester.expect_near(diag_fmod.data, diag_fmod_answer.data, NEAR_LIMIT_STRICT,
        "check fmod DiagMatrix.");

    CompiledSparseMatrix<T, 3, 3,
        CSRIndices<0, 1, 2>,
        CSRPointers<0, 1, 2, 3>> sparse_fmod_x({ 7.5F, 8.5F, 9.5F });
    auto sparse_fmod = Base::Matrix::fmod(sparse_fmod_x, static_cast<T>(2.5F));
    Matrix<T, 3, 3> sparse_fmod_dense = output_dense_matrix(sparse_fmod);

    Matrix<T, 3, 3> sparse_fmod_dense_answer({
        {0.0F, 0.0F, 0.0F},
        {0.0F, 1.0F, 0.0F},
        {0.0F, 0.0F, 2.0F}
        });

    tester.expect_near(sparse_fmod_dense.data, sparse_fmod_dense_answer.data, NEAR_LIMIT_STRICT,
        "check fmod CompiledSparseMatrix.");

    /* sqrt */

    T scalar_sqrt = Base::Matrix::sqrt(static_cast<T>(4.0F));
    T scalar_sqrt_answer = static_cast<T>(2.0F);
    tester.expect_near(scalar_sqrt, scalar_sqrt_answer, NEAR_LIMIT_STRICT,
        "check sqrt scalar.");

    Matrix<T, 2, 2> mat_sqrt_x({
        {1, 4},
        {9, 16}
        });
    Matrix<T, 2, 2> mat_sqrt = Base::Matrix::sqrt(mat_sqrt_x);
    Matrix<T, 2, 2> mat_sqrt_answer({
        {1, 2},
        {3, 4}
        });
    tester.expect_near(mat_sqrt.data, mat_sqrt_answer.data, NEAR_LIMIT_STRICT,
        "check sqrt Matrix.");

    DiagMatrix<T, 3> diag_sqrt_x({ 1, 4, 9 });
    DiagMatrix<T, 3> diag_sqrt = Base::Matrix::sqrt(diag_sqrt_x);
    DiagMatrix<T, 3> diag_sqrt_answer({ 1, 2, 3 });
    tester.expect_near(diag_sqrt.data, diag_sqrt_answer.data, NEAR_LIMIT_STRICT,
        "check sqrt DiagMatrix.");

    CompiledSparseMatrix<T, 3, 3,
        CSRIndices<0, 1, 2>,
        CSRPointers<0, 1, 2, 3>> sparse_sqrt_x({ 1.0F, 4.0F, 9.0F });
    auto sparse_sqrt = Base::Matrix::sqrt(sparse_sqrt_x);
    Matrix<T, 3, 3> sparse_sqrt_dense = output_dense_matrix(sparse_sqrt);
    Matrix<T, 3, 3> sparse_sqrt_dense_answer({
        {1, 0, 0},
        {0, 2, 0},
        {0, 0, 3}
        });
    tester.expect_near(sparse_sqrt_dense.data, sparse_sqrt_dense_answer.data, NEAR_LIMIT_STRICT,
        "check sqrt CompiledSparseMatrix.");

    /* exp */
    T scalar_exp = Base::Matrix::exp(static_cast<T>(0.0F));
    T scalar_exp_answer = static_cast<T>(1.0F);
    tester.expect_near(scalar_exp, scalar_exp_answer, NEAR_LIMIT_STRICT,
        "check exp scalar.");

    Matrix<T, 2, 2> mat_exp_x({
        {0, 1},
        {0, 0}
        });
    Matrix<T, 2, 2> mat_exp = Base::Matrix::exp(mat_exp_x);
    tester.expect_near(mat_exp(0, 0), static_cast<T>(1.0F), NEAR_LIMIT_STRICT,
        "check exp Matrix[0,0].");
    tester.expect_near(mat_exp(0, 1), static_cast<T>(2.71828F), NEAR_LIMIT_STRICT * static_cast<T>(10.0F),
        "check exp Matrix[0,1].");

    /* exp2 */
    T scalar_exp2 = Base::Matrix::exp2(static_cast<T>(3.0F));
    T scalar_exp2_answer = static_cast<T>(8.0F);
    tester.expect_near(scalar_exp2, scalar_exp2_answer, NEAR_LIMIT_STRICT,
        "check exp2 scalar.");

    Matrix<T, 2, 2> mat_exp2_x({
        {0, 1},
        {2, 0}
        });
    Matrix<T, 2, 2> mat_exp2 = Base::Matrix::exp2(mat_exp2_x);
    tester.expect_near(mat_exp2(0, 0), static_cast<T>(1.0F), NEAR_LIMIT_STRICT,
        "check exp2 Matrix[0,0].");
    tester.expect_near(mat_exp2(0, 1), static_cast<T>(2.0F), NEAR_LIMIT_STRICT,
        "check exp2 Matrix[0,1].");
    tester.expect_near(mat_exp2(1, 0), static_cast<T>(4.0F), NEAR_LIMIT_STRICT,
        "check exp2 Matrix[1,0].");

    /* log */
    T scalar_log = Base::Matrix::log(static_cast<T>(2.71828F));
    T scalar_log_answer = static_cast<T>(1.0F);
    tester.expect_near(scalar_log, scalar_log_answer, NEAR_LIMIT_STRICT * static_cast<T>(10.0F),
        "check log scalar.");

    Matrix<T, 2, 2> mat_log_x({
        {1, 2.71828F},
        {7.389F, 1}
        });
    Matrix<T, 2, 2> mat_log = Base::Matrix::log(mat_log_x);
    tester.expect_near(mat_log(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check log Matrix[0,0].");
    tester.expect_near(mat_log(0, 1), static_cast<T>(1.0F), NEAR_LIMIT_STRICT * static_cast<T>(10.0F),
        "check log Matrix[0,1].");

    /* log2 */
    T scalar_log2 = Base::Matrix::log2(static_cast<T>(8.0F));
    T scalar_log2_answer = static_cast<T>(3.0F);
    tester.expect_near(scalar_log2, scalar_log2_answer, NEAR_LIMIT_STRICT,
        "check log2 scalar.");

    Matrix<T, 2, 2> mat_log2_x({
        {1, 2},
        {4, 8}
        });
    Matrix<T, 2, 2> mat_log2 = Base::Matrix::log2(mat_log2_x);
    tester.expect_near(mat_log2(1, 1), static_cast<T>(3.0F), NEAR_LIMIT_STRICT,
        "check log2 Matrix[1,1].");

    /* pow */
    // pow スカラー版のテスト
    T scalar_pow = Base::Matrix::pow(static_cast<T>(2.0F), static_cast<T>(3.0F));
    T scalar_pow_answer = static_cast<T>(8.0F);
    tester.expect_near(scalar_pow, scalar_pow_answer, NEAR_LIMIT_STRICT,
        "check pow scalar.");

    Matrix<T, 2, 3> mat_pow_x({
        {1.0F, 2.0F, 3.0F},
        {4.0F, 5.0F, 6.0F}
        });

    Matrix<T, 2, 3> mat_pow = Base::Matrix::pow(mat_pow_x, static_cast<T>(2.0F));

    Matrix<T, 2, 3> mat_pow_answer({
        {1.0F, 4.0F, 9.0F},
        {16.0F, 25.0F, 36.0F}
        });

    tester.expect_near(mat_pow.data, mat_pow_answer.data, NEAR_LIMIT_STRICT,
        "check pow Matrix.");

    DiagMatrix<T, 3> diag_pow_x({ 1.0F, 2.0F, 3.0F });
    DiagMatrix<T, 3> diag_pow = Base::Matrix::pow(diag_pow_x, static_cast<T>(2.0F));
    DiagMatrix <T, 3> diag_pow_answer({ 1.0F, 4.0F, 9.0F });

    tester.expect_near(diag_pow.data, diag_pow_answer.data, NEAR_LIMIT_STRICT,
        "check pow DiagMatrix.");

    CompiledSparseMatrix<T, 3, 3,
        CSRIndices<0, 1, 2>,
        CSRPointers<0, 1, 2, 3>> sparse_pow_x({ 1.0F, 2.0F, 3.0F });
    auto sparse_pow = Base::Matrix::pow(sparse_pow_x, static_cast<T>(2.0F));
    Matrix<T, 3, 3> sparse_pow_dense = output_dense_matrix(sparse_pow);

    Matrix<T, 3, 3> sparse_pow_dense_answer({
        {1.0F, 0.0F, 0.0F},
        {0.0F, 4.0F, 0.0F},
        {0.0F, 0.0F, 9.0F}
        });

    tester.expect_near(sparse_pow_dense.data, sparse_pow_dense_answer.data, NEAR_LIMIT_STRICT,
        "check pow CompiledSparseMatrix.");

    /* log10 */
    T scalar_log10 = Base::Matrix::log10(static_cast<T>(100.0F));
    T scalar_log10_answer = static_cast<T>(2.0F);
    tester.expect_near(scalar_log10, scalar_log10_answer, NEAR_LIMIT_STRICT,
        "check log10 scalar.");

    Matrix<T, 2, 2> mat_log10_x({
        {1, 10},
        {100, 1}
        });
    Matrix<T, 2, 2> mat_log10 = Base::Matrix::log10(mat_log10_x);
    tester.expect_near(mat_log10(1, 0), static_cast<T>(2.0F), NEAR_LIMIT_STRICT,
        "check log10 Matrix[1,0].");

    /* sin */
    T scalar_sin = Base::Matrix::sin(static_cast<T>(0.0F));
    T scalar_sin_answer = static_cast<T>(0.0F);
    tester.expect_near(scalar_sin, scalar_sin_answer, NEAR_LIMIT_STRICT,
        "check sin scalar.");

    Matrix<T, 2, 2> mat_sin_x({
        {0, static_cast<T>(Base::Matrix::HALF_PI)},
        {static_cast<T>(Base::Matrix::PI), 0}
        });
    Matrix<T, 2, 2> mat_sin = Base::Matrix::sin(mat_sin_x);
    tester.expect_near(mat_sin(0, 1), static_cast<T>(1.0F), NEAR_LIMIT_STRICT,
        "check sin Matrix[0,1].");

    /* cos */
    T scalar_cos = Base::Matrix::cos(static_cast<T>(0.0F));
    T scalar_cos_answer = static_cast<T>(1.0F);
    tester.expect_near(scalar_cos, scalar_cos_answer, NEAR_LIMIT_STRICT,
        "check cos scalar.");

    Matrix<T, 2, 2> mat_cos_x({
        {0, static_cast<T>(Base::Matrix::PI)},
        {static_cast<T>(Base::Matrix::HALF_PI), 0}
        });
    Matrix<T, 2, 2> mat_cos = Base::Matrix::cos(mat_cos_x);
    tester.expect_near(mat_cos(0, 0), static_cast<T>(1.0F), NEAR_LIMIT_STRICT,
        "check cos Matrix[0,0].");
    tester.expect_near(mat_cos(0, 1), static_cast<T>(-1.0F), NEAR_LIMIT_STRICT,
        "check cos Matrix[0,1].");

    /* tan */
    T scalar_tan = Base::Matrix::tan(static_cast<T>(0.0F));
    T scalar_tan_answer = static_cast<T>(0.0F);
    tester.expect_near(scalar_tan, scalar_tan_answer, NEAR_LIMIT_STRICT,
        "check tan scalar.");

    /* asin */
    T scalar_asin = Base::Matrix::asin(static_cast<T>(0.0F));
    T scalar_asin_answer = static_cast<T>(0.0F);
    tester.expect_near(scalar_asin, scalar_asin_answer, NEAR_LIMIT_STRICT,
        "check asin scalar.");

    Matrix<T, 2, 2> mat_asin_x({
        {0, 0.5F},
        {1, 0}
        });
    Matrix<T, 2, 2> mat_asin = Base::Matrix::asin(mat_asin_x);
    tester.expect_near(mat_asin(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check asin Matrix[0,0].");

    /* acos */
    T scalar_acos = Base::Matrix::acos(static_cast<T>(1.0F));
    T scalar_acos_answer = static_cast<T>(0.0F);
    tester.expect_near(scalar_acos, scalar_acos_answer, NEAR_LIMIT_STRICT,
        "check acos scalar.");

    Matrix<T, 2, 2> mat_acos_x({
        {1, 0.5F},
        {0, 1}
        });
    Matrix<T, 2, 2> mat_acos = Base::Matrix::acos(mat_acos_x);
    tester.expect_near(mat_acos(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check acos Matrix[0,0].");

    /* atan */
    T scalar_atan = Base::Matrix::atan(static_cast<T>(0.0F));
    T scalar_atan_answer = static_cast<T>(0.0F);
    tester.expect_near(scalar_atan, scalar_atan_answer, NEAR_LIMIT_STRICT,
        "check atan scalar.");

    Matrix<T, 2, 2> mat_atan_x({
        {0, 1},
        {0, 1}
        });
    Matrix<T, 2, 2> mat_atan = Base::Matrix::atan(mat_atan_x);
    tester.expect_near(mat_atan(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check atan Matrix[0,0].");

    /* atan2 */
    T scalar_atan2 = Base::Matrix::atan2(static_cast<T>(0.0F), static_cast<T>(1.0F));
    T scalar_atan2_answer = static_cast<T>(0.0F);
    tester.expect_near(scalar_atan2, scalar_atan2_answer, NEAR_LIMIT_STRICT,
        "check atan2 scalar.");

    /* atan2 for Matrix */
    Matrix<T, 2, 2> mat_atan2_y({
        {0, 1},
        {1, 1}
        });
    Matrix<T, 2, 2> mat_atan2_x({
        {1, 0},
        {1, 0}
        });
    Matrix<T, 2, 2> mat_atan2 = Base::Matrix::atan2(mat_atan2_y, mat_atan2_x);
    // Expected values: atan2(0,1)=0, atan2(1,0)~1.5708, atan2(1,1)~0.7854
    tester.expect_near(mat_atan2(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check atan2 Matrix[0,0].");
    tester.expect_near(mat_atan2(0, 1), static_cast<T>(1.5708F), NEAR_LIMIT_STRICT,
        "check atan2 Matrix[0,1].");
    tester.expect_near(mat_atan2(1, 0), static_cast<T>(0.7854F), NEAR_LIMIT_STRICT,
        "check atan2 Matrix[1,0].");
    tester.expect_near(mat_atan2(1, 1), static_cast<T>(1.5708F), NEAR_LIMIT_STRICT,
        "check atan2 Matrix[1,1].");

    /* atan2 for DiagMatrix */
    DiagMatrix<T, 3> diag_atan2_y({ 0, 1, 1 });
    DiagMatrix<T, 3> diag_atan2_x({ 1, 1, 0 });
    DiagMatrix<T, 3> diag_atan2 = Base::Matrix::atan2(diag_atan2_y, diag_atan2_x);
    // Expected values: atan2(0,1)=0, atan2(1,1)~0.7854, atan2(1,0)~1.5708
    Vector<T, 3> diag_atan2_answer({ 0.0F, 0.7854F, 1.5708F });

    tester.expect_near(diag_atan2.data[0], diag_atan2_answer[0], NEAR_LIMIT_STRICT,
        "check atan2 DiagMatrix[0].");
    tester.expect_near(diag_atan2.data[1], diag_atan2_answer[1], NEAR_LIMIT_STRICT,
        "check atan2 DiagMatrix[1].");
    tester.expect_near(diag_atan2.data[2], diag_atan2_answer[2], NEAR_LIMIT_STRICT,
        "check atan2 DiagMatrix[2].");

    /* atan2 for CompiledSparseMatrix */
    CompiledSparseMatrix<T, 2, 2,
        CSRIndices<0, 1, 0, 1>,
        CSRPointers<0, 2, 4>> sparse_atan2_y({ 0.0F, 1.0F, 1.0F, 1.0F });
    CompiledSparseMatrix<T, 2, 2,
        CSRIndices<0, 1, 0, 1>,
        CSRPointers<0, 2, 4>> sparse_atan2_x({ 1.0F, 0.0F, 1.0F, 0.0F });
    auto sparse_atan2 = Base::Matrix::atan2(sparse_atan2_y, sparse_atan2_x);
    Matrix<T, 2, 2> sparse_atan2_dense = output_dense_matrix(sparse_atan2);

    // Expected values: atan2(0,1)=0, atan2(1,0)~1.5708, atan2(1,1)~0.7854
    tester.expect_near(sparse_atan2_dense(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check atan2 CompiledSparseMatrix[0,0].");
    tester.expect_near(sparse_atan2_dense(0, 1), static_cast<T>(1.5708F), NEAR_LIMIT_STRICT,
        "check atan2 CompiledSparseMatrix[0,1].");
    tester.expect_near(sparse_atan2_dense(1, 0), static_cast<T>(0.7854F), NEAR_LIMIT_STRICT,
        "check atan2 CompiledSparseMatrix[1,0].");
    tester.expect_near(sparse_atan2_dense(1, 1), static_cast<T>(1.5708F), NEAR_LIMIT_STRICT,
        "check atan2 CompiledSparseMatrix[1,1].");

    /* sinh */
    T scalar_sinh = Base::Matrix::sinh(static_cast<T>(0.0F));
    T scalar_sinh_answer = static_cast<T>(0.0F);
    tester.expect_near(scalar_sinh, scalar_sinh_answer, NEAR_LIMIT_STRICT,
        "check sinh scalar.");

    Matrix<T, 2, 2> mat_sinh_x({
        {0, 1},
        {0, 0}
        });
    Matrix<T, 2, 2> mat_sinh = Base::Matrix::sinh(mat_sinh_x);
    tester.expect_near(mat_sinh(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check sinh Matrix[0,0].");

    /* cosh */
    T scalar_cosh = Base::Matrix::cosh(static_cast<T>(0.0F));
    T scalar_cosh_answer = static_cast<T>(1.0F);
    tester.expect_near(scalar_cosh, scalar_cosh_answer, NEAR_LIMIT_STRICT,
        "check cosh scalar.");

    Matrix<T, 2, 2> mat_cosh_x({
        {0, 1},
        {0, 0}
        });
    Matrix<T, 2, 2> mat_cosh = Base::Matrix::cosh(mat_cosh_x);
    tester.expect_near(mat_cosh(0, 0), static_cast<T>(1.0F), NEAR_LIMIT_STRICT,
        "check cosh Matrix[0,0].");

    /* tanh */
    T scalar_tanh = Base::Matrix::tanh(static_cast<T>(0.0F));
    T scalar_tanh_answer = static_cast<T>(0.0F);
    tester.expect_near(scalar_tanh, scalar_tanh_answer, NEAR_LIMIT_STRICT,
        "check tanh scalar.");

    Matrix<T, 2, 2> mat_tanh_x({
        {0, 1},
        {0, 0}
        });
    Matrix<T, 2, 2> mat_tanh = Base::Matrix::tanh(mat_tanh_x);
    tester.expect_near(mat_tanh(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check tanh Matrix[0,0].");

    tester.throw_error_if_test_failed();
}

template <typename T>
void CheckBaseMatrix<T>::check_convolve(void) {
    using namespace Base::Matrix;

    MCAPTester<T> tester;

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-4);
    //const T NEAR_LIMIT_SOFT = 1.0e-2F;

    Matrix<T, 1, 5> row_a({ { 1, 2, 3, 4, 5 } });
    Matrix<T, 1, 3> row_b({ { 1, 1, 1 } });
    CompiledSparseMatrix<T, 1, 5,
        CSRIndices<0, 1, 2, 3, 4>,
        CSRPointers<0, 5>> sparse_row_a({ 1, 2, 3, 4, 5 });
    CompiledSparseMatrix<T, 1, 3,
        CSRIndices<0, 1, 2>,
        CSRPointers<0, 3>> sparse_row_b({ 1, 1, 1 });

    Matrix<T, 1, 7> row_full_answer({ { 1, 3, 6, 9, 12, 9, 5 } });
    Matrix<T, 1, 5> row_same_answer({ { 3, 6, 9, 12, 9 } });
    Matrix<T, 1, 3> row_valid_answer({ { 6, 9, 12 } });

    tester.expect_near(convolve_full(row_a, row_b).data, row_full_answer.data,
        NEAR_LIMIT_STRICT, "check convolve_full dense row inputs.");
    tester.expect_near(convolve_full(row_a, sparse_row_b).data, row_full_answer.data,
        NEAR_LIMIT_STRICT, "check convolve_full dense and sparse row inputs.");
    tester.expect_near(convolve_full(sparse_row_a, row_b).data, row_full_answer.data,
        NEAR_LIMIT_STRICT, "check convolve_full sparse and dense row inputs.");
    tester.expect_near(convolve_full(sparse_row_a, sparse_row_b).data, row_full_answer.data,
        NEAR_LIMIT_STRICT, "check convolve_full sparse row inputs.");

    tester.expect_near(convolve_same(row_a, row_b).data, row_same_answer.data,
        NEAR_LIMIT_STRICT, "check convolve_same dense row inputs.");
    tester.expect_near(convolve_same(row_a, sparse_row_b).data, row_same_answer.data,
        NEAR_LIMIT_STRICT, "check convolve_same dense and sparse row inputs.");
    tester.expect_near(convolve_same(sparse_row_a, row_b).data, row_same_answer.data,
        NEAR_LIMIT_STRICT, "check convolve_same sparse and dense row inputs.");
    tester.expect_near(convolve_same(sparse_row_a, sparse_row_b).data, row_same_answer.data,
        NEAR_LIMIT_STRICT, "check convolve_same sparse row inputs.");

    tester.expect_near(convolve_valid(row_a, row_b).data, row_valid_answer.data,
        NEAR_LIMIT_STRICT, "check convolve_valid dense row inputs.");
    tester.expect_near(convolve_valid(row_a, sparse_row_b).data, row_valid_answer.data,
        NEAR_LIMIT_STRICT, "check convolve_valid dense and sparse row inputs.");
    tester.expect_near(convolve_valid(sparse_row_a, row_b).data, row_valid_answer.data,
        NEAR_LIMIT_STRICT, "check convolve_valid sparse and dense row inputs.");
    tester.expect_near(convolve_valid(sparse_row_a, sparse_row_b).data, row_valid_answer.data,
        NEAR_LIMIT_STRICT, "check convolve_valid sparse row inputs.");

    Matrix<T, 5, 1> column_a({ { 1 }, { 2 }, { 3 }, { 4 }, { 5 } });
    Matrix<T, 3, 1> column_b({ { 1 }, { 1 }, { 1 } });
    CompiledSparseMatrix<T, 5, 1,
        CSRIndices<0, 0, 0, 0, 0>,
        CSRPointers<0, 1, 2, 3, 4, 5>> sparse_column_a({ 1, 2, 3, 4, 5 });
    CompiledSparseMatrix<T, 3, 1,
        CSRIndices<0, 0, 0>,
        CSRPointers<0, 1, 2, 3>> sparse_column_b({ 1, 1, 1 });

    Matrix<T, 7, 1> column_full_answer({ { 1 }, { 3 }, { 6 }, { 9 }, { 12 }, { 9 }, { 5 } });
    Matrix<T, 5, 1> column_same_answer({ { 3 }, { 6 }, { 9 }, { 12 }, { 9 } });
    Matrix<T, 3, 1> column_valid_answer({ { 6 }, { 9 }, { 12 } });

    tester.expect_near(convolve_full(column_a, column_b).data, column_full_answer.data,
        NEAR_LIMIT_STRICT, "check convolve_full dense column inputs.");
    tester.expect_near(convolve_full(column_a, sparse_column_b).data, column_full_answer.data,
        NEAR_LIMIT_STRICT, "check convolve_full dense and sparse column inputs.");
    tester.expect_near(convolve_full(sparse_column_a, column_b).data, column_full_answer.data,
        NEAR_LIMIT_STRICT, "check convolve_full sparse and dense column inputs.");
    tester.expect_near(convolve_full(sparse_column_a, sparse_column_b).data, column_full_answer.data,
        NEAR_LIMIT_STRICT, "check convolve_full sparse column inputs.");

    tester.expect_near(convolve_same(column_a, column_b).data, column_same_answer.data,
        NEAR_LIMIT_STRICT, "check convolve_same dense column inputs.");
    tester.expect_near(convolve_same(column_a, sparse_column_b).data, column_same_answer.data,
        NEAR_LIMIT_STRICT, "check convolve_same dense and sparse column inputs.");
    tester.expect_near(convolve_same(sparse_column_a, column_b).data, column_same_answer.data,
        NEAR_LIMIT_STRICT, "check convolve_same sparse and dense column inputs.");
    tester.expect_near(convolve_same(sparse_column_a, sparse_column_b).data, column_same_answer.data,
        NEAR_LIMIT_STRICT, "check convolve_same sparse column inputs.");

    tester.expect_near(convolve_valid(column_a, column_b).data, column_valid_answer.data,
        NEAR_LIMIT_STRICT, "check convolve_valid dense column inputs.");
    tester.expect_near(convolve_valid(column_a, sparse_column_b).data, column_valid_answer.data,
        NEAR_LIMIT_STRICT, "check convolve_valid dense and sparse column inputs.");
    tester.expect_near(convolve_valid(sparse_column_a, column_b).data, column_valid_answer.data,
        NEAR_LIMIT_STRICT, "check convolve_valid sparse and dense column inputs.");
    tester.expect_near(convolve_valid(sparse_column_a, sparse_column_b).data, column_valid_answer.data,
        NEAR_LIMIT_STRICT, "check convolve_valid sparse column inputs.");

    tester.throw_error_if_test_failed();
}



#endif // CHECK_BASE_MATRIX_HPP_
