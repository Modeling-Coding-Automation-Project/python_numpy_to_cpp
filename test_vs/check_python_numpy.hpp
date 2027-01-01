#ifndef CHECK_PYTHON_NUMPY_HPP_
#define CHECK_PYTHON_NUMPY_HPP_

#include <algorithm>
#include <array>
#include <cstdint>
#include <type_traits>
#include <iostream>
#include <limits>

#include "MCAP_tester.hpp"

#include "python_numpy.hpp"
#include "base_matrix.hpp"

using namespace Tester;

template<typename T>
class CheckPythonNumpy {
public:
    /* Constructor */
    CheckPythonNumpy() {}

public:
    /* Function */
    void check_python_numpy_base(void);
    void check_python_numpy_base_simplification(void);
    void check_python_numpy_left_divide_and_inv(void);
    void check_python_numpy_concatenate(void);
    void check_python_numpy_transpose(void);
    void check_python_numpy_lu(void);
    void check_python_numpy_cholesky(void);
    void check_python_numpy_transpose_operation(void);
    void check_python_numpy_qr(void);
    void check_python_numpy_eig(void);
    void check_python_numpy_augmented(void);
    void check_python_numpy_math(void);
    void check_python_numpy_convolve(void);
    void check_classification_and_clip(void);
    void check_logical_reductions(void);
    void check_differences_and_sums(void);
    void check_interp(void);
    void check_search_and_selection(void);
    void check_extremum_indices(void);
    void check_random_generator(void);
    void check_dot(void);

    void calc(void);
};

template <typename T>
void CheckPythonNumpy<T>::calc(void) {

    check_python_numpy_base();

    check_python_numpy_base_simplification();

    check_python_numpy_left_divide_and_inv();

    check_python_numpy_concatenate();

    check_python_numpy_transpose();

    check_python_numpy_lu();

    check_python_numpy_cholesky();

    check_python_numpy_transpose_operation();

    check_python_numpy_qr();

    check_python_numpy_eig();

    check_python_numpy_augmented();

    check_python_numpy_math();

    check_python_numpy_convolve();
    check_classification_and_clip();
    check_logical_reductions();
    check_differences_and_sums();
    check_interp();
    check_search_and_selection();
    check_extremum_indices();
    check_random_generator();
    check_dot();
}

template <typename T>
void CheckPythonNumpy<T>::check_python_numpy_base(void) {
    using namespace PythonNumpy;

    MCAPTester<T> tester;

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-3);
    //const T NEAR_LIMIT_SOFT = 1.0e-2F;

    /* 配列代入 */
    T in[2][3];
    in[0][0] = 1.0F;
    in[0][1] = 2.0F;
    in[0][2] = 3.0F;
    in[1][0] = 4.0F;
    in[1][1] = 5.0F;
    in[1][2] = 6.0F;

    Matrix<DefDense, T, 2, 3> IN(in);

    T in_diag[3];
    in_diag[0] = 1.0F;
    in_diag[1] = 2.0F;
    in_diag[2] = 3.0F;

    Matrix<DefDiag, T, 3> IN_DIAG(in_diag);

    /* 基本 */
    Matrix<DefDense, T, 3, 3> A({ { 1, 2, 3 }, {5, 4, 6}, {9, 8, 7} });
    Matrix<DefDense, T, 4, 3> AA({ { 1, 3, 0 }, {0, 0, 2}, {0, 8, 4}, {0, 1, 0} });

    T a_value = A.unsafe_access(1, 2);

    tester.expect_near(a_value, 6, NEAR_LIMIT_STRICT,
        "check Matrix get value.");

    T a_value_outlier = A(100, 100);

    tester.expect_near(a_value_outlier, 7, NEAR_LIMIT_STRICT,
        "check Matrix get value outlier.");

    A.unsafe_access(1, 2) = 100;

    Matrix<DefDense, T, 3, 3> A_set_answer({
        {1, 2, 3},
        {5, 4, 100},
        {9, 8, 7}
        });

    tester.expect_near(A.matrix.data, A_set_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check Matrix set value.");

    A(1, 2) = static_cast<T>(6);

    A.template set<1, 2>(static_cast<T>(100));

    tester.expect_near(A.matrix.data, A_set_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check Matrix set value template.");

    T A_template_value = A.template get<1, 2>();

    tester.expect_near(A_template_value, 100, NEAR_LIMIT_STRICT,
        "check Matrix get value template.");

    A.template set<1, 2>(static_cast<T>(6));

    Matrix<DefDiag, T, 3> B({ 1, 2, 3 });
    Matrix<DefDense, T, 4, 2> BB({ { 1, 2 }, {3, 4}, {5, 6}, {7, 8} });

    T b_value = B.unsafe_access(1);

    tester.expect_near(b_value, 2, NEAR_LIMIT_STRICT,
        "check DiagMatrix get value.");

    T b_value_outlier = B(100);

    tester.expect_near(b_value_outlier, 3, NEAR_LIMIT_STRICT,
        "check DiagMatrix get value outlier.");

    B.unsafe_access(1) = 100;

    Matrix<DefDiag, T, 3> B_set_answer({ 1, 100, 3 });

    tester.expect_near(B.matrix.data, B_set_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check DiagMatrix set value.");

    B(1) = static_cast<T>(2);

    T B_template_value = B.template get<1, 1>();

    tester.expect_near(B_template_value, 2, NEAR_LIMIT_STRICT,
        "check DiagMatrix get value template.");

    T B_template_value_2 = B.template get<1, 2>();

    tester.expect_near(B_template_value_2, 0, NEAR_LIMIT_STRICT,
        "check DiagMatrix get value template 0.");

    B.template set<1, 1>(static_cast<T>(100));

    Matrix<DefDiag, T, 3> B_set_answer_2({ 1, 100, 3 });

    tester.expect_near(B.matrix.data, B_set_answer_2.matrix.data, NEAR_LIMIT_STRICT,
        "check DiagMatrix set value template.");

    B.template set<1, 1>(static_cast<T>(2));

    Matrix<DefSparse, T, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<true, false, true>,
        ColumnAvailable<false, true, true>>
        > C({ 1, 3, 8, 2, 4 });

    Matrix<DefSparse, T, 3, 3,
        SparseAvailableEmpty<3, 3>> Empty;

    T c_value = C.unsafe_access(2);

    tester.expect_near(c_value, 8, NEAR_LIMIT_STRICT,
        "check SparseMatrix get value.");

    T c_value_outlier = C(100);

    tester.expect_near(c_value_outlier, 4, NEAR_LIMIT_STRICT,
        "check SparseMatrix get value outlier.");

    C.unsafe_access(2) = 100;

    Matrix<DefDense, T, 3, 3> C_set_dense_1 = C.create_dense();
    Matrix<DefDense, T, 3, 3> C_set_answer_1({
        {1, 0, 0},
        {3, 0, 100},
        {0, 2, 4}
        });

    tester.expect_near(C_set_dense_1.matrix.data, C_set_answer_1.matrix.data, NEAR_LIMIT_STRICT,
        "check SparseMatrix set value.");

    C(2) = static_cast<T>(8);

    T C_val = C.template get<1, 2>();

    tester.expect_near(C_val, 8, NEAR_LIMIT_STRICT,
        "check SparseMatrix get value.");

    C.template set<2, 2>(static_cast<T>(100));
    auto C_set_dense = C.create_dense();

    Matrix<DefDense, T, 3, 3> C_set_answer({
        {1, 0, 0},
        {3, 0, 8},
        {0, 2, 100}
        });

    tester.expect_near(C_set_dense.matrix.data, C_set_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check SparseMatrix set value.");

    C.template set<2, 2>(static_cast<T>(4));

    Empty.template set<1, 1>(static_cast<T>(100));

    T empty_value = Empty.template get<1, 1>();

    tester.expect_near(empty_value, static_cast<T>(0), NEAR_LIMIT_STRICT,
        "check SparseMatrix get value empty.");

    static_assert(std::is_same<typename Matrix<DefDense, T, 3, 3>::Value_Type, T>::value,
        "check Dense Matrix get value type.");

    static_assert(std::is_same<typename Matrix<DefDiag, T, 3>::Value_Type, T>::value,
        "check Diag Matrix get value type.");

    static_assert(std::is_same<typename Matrix<DefSparse, T, 3, 3, DenseAvailable<3, 3>>::Value_Type, T>::value,
        "check Sparse Matrix get value type.");

    /* 取り出し */
    auto B_diagonal_vector = B.diagonal_vector();

    Matrix<DefDense, T, 3, 1> B_diagonal_vector_answer({
        {1.0F},
        {2.0F},
        {3.0F}
        });

    tester.expect_near(B_diagonal_vector.matrix.data, B_diagonal_vector_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check Diag Matrix diagonal vector.");


    /* 演算 */
    Matrix<DefDense, T, 3, 3> A_minus = -A;

    Matrix<DefDense, T, 3, 3> A_minus_answer({
        { -1, -2, -3 },
        { -5, -4, -6 },
        { -9, -8, -7 }
        });

    tester.expect_near(A_minus.matrix.data, A_minus_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check Dense Matrix minus.");

    Matrix<DefDiag, T, 3> B_minus = -B;

    Matrix<DefDiag, T, 3> B_minus_answer({ -1, -2, -3 });

    tester.expect_near(B_minus.matrix.data, B_minus_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check Diag Matrix minus.");

    decltype(C) C_minus = -C;
    auto C_minus_dense = C_minus.create_dense();

    Matrix<DefDense, T, 3, 3> C_minus_answer({
        { -1, 0, 0 },
        { -3, 0, -8 },
        { 0, -2, -4 }
        });

    tester.expect_near(C_minus_dense.matrix.data, C_minus_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check Sparse Matrix minus.");


    Matrix<DefDiag, T, 3> DiagJ({ 10, 20, 30 });

    auto Dense_add_Diag = A + DiagJ;

    Matrix<DefDense, T, 3, 3> Dense_add_Diag_answer({
        {11, 2, 3},
        {5, 24, 6},
        {9, 8, 37}
        });

    tester.expect_near(Dense_add_Diag.matrix.data, Dense_add_Diag_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check DenseMatrix add DiagMatrix.");

    auto Diag_add_Dense = DiagJ + A;

    tester.expect_near(Diag_add_Dense.matrix.data, Dense_add_Diag_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check DiagMatrix add DenseMatrix.");

    auto Dense_minus_Diag = A - DiagJ;

    Matrix<DefDense, T, 3, 3> Dense_minus_Diag_answer({
        { -9, 2, 3 },
        { 5, -16, 6 },
        { 9, 8, -23 }
        });

    tester.expect_near(Dense_minus_Diag.matrix.data, Dense_minus_Diag_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check DenseMatrix minus DiagMatrix.");

    auto Diag_minus_Dense = DiagJ - A;

    Matrix<DefDense, T, 3, 3> Diag_minus_Dense_answer({
        { 9, -2, -3 },
        { -5, 16, -6 },
        { -9, -8, 23 }
        });

    tester.expect_near(Diag_minus_Dense.matrix.data, Diag_minus_Dense_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check DiagMatrix minus DenseMatrix.");


    auto Diag_add_Diag = B + DiagJ;
    auto Diag_add_Diag_dense = Diag_add_Diag.create_dense();

    Matrix<DefDense, T, 3, 3> Diag_add_Diag_answer({
        {11, 0, 0},
        {0, 22, 0},
        {0, 0, 33}
        });

    tester.expect_near(Diag_add_Diag_dense.matrix.data, Diag_add_Diag_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check DiagMatrix add DiagMatrix.");

    auto Diag_minus_Diag = B - DiagJ;
    auto Diag_minus_Diag_dense = Diag_minus_Diag.create_dense();

    Matrix<DefDense, T, 3, 3> Diag_minus_Diag_answer({
        { -9, 0, 0 },
        { 0, -18, 0 },
        { 0, 0, -27 }
        });

    tester.expect_near(Diag_minus_Diag_dense.matrix.data, Diag_minus_Diag_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check DiagMatrix minus DiagMatrix.");


    auto Sparse_add_Diag = C + DiagJ;
    auto Sparse_add_Diag_dense = Sparse_add_Diag.create_dense();

    Matrix<DefDense, T, 3, 3> Sparse_add_Diag_answer({
        {11, 0, 0},
        {3, 20, 8},
        {0, 2, 34}
        });

    tester.expect_near(Sparse_add_Diag_dense.matrix.data, Sparse_add_Diag_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check SparseMatrix add DiagMatrix.");

    auto Diag_add_Sparse = DiagJ + C;
    auto Diag_add_Sparse_dense = Diag_add_Sparse.create_dense();

    tester.expect_near(Diag_add_Sparse_dense.matrix.data, Sparse_add_Diag_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check DiagMatrix add SparseMatrix.");

    auto Sparse_sub_Diag = C - DiagJ;
    auto Sparse_sub_Diag_dense = Sparse_sub_Diag.create_dense();

    Matrix<DefDense, T, 3, 3> Sparse_sub_Diag_answer({
        {-9, 0, 0},
        {3, -20, 8},
        {0, 2, -26}
        });

    tester.expect_near(Sparse_sub_Diag_dense.matrix.data, Sparse_sub_Diag_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check SparseMatrix sub DiagMatrix.");

    auto Diag_sub_Sparse = DiagJ - C;
    auto Diag_sub_Sparse_dense = Diag_sub_Sparse.create_dense();

    Matrix<DefDense, T, 3, 3> Diag_sub_Sparse_answer({
        {9, 0, 0},
        {-3, 20, -8},
        {0, -2, 26}
        });

    tester.expect_near(Diag_sub_Sparse_dense.matrix.data, Diag_sub_Sparse_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check DiagMatrix sub SparseMatrix.");

    Matrix<DefSparse, T, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, true, true>,
        ColumnAvailable<false, true, true>,
        ColumnAvailable<false, false, true>>
        > U({ 1, 2, 3, 4, 5, 6 });

    auto Sparse_add_Sparse = C + U;
    auto Sparse_add_Sparse_dense = Sparse_add_Sparse.create_dense();

    Matrix<DefDense, T, 3, 3> Sparse_add_Sparse_answer({
        {2, 2, 3},
        {3, 4, 13},
        {0, 2, 10}
        });

    tester.expect_near(Sparse_add_Sparse_dense.matrix.data, Sparse_add_Sparse_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check SparseMatrix add SparseMatrix.");

    auto Sparse_sub_Sparse = C - U;
    auto Sparse_sub_Sparse_dense = Sparse_sub_Sparse.create_dense();

    Matrix<DefDense, T, 3, 3> Sparse_sub_Sparse_answer({
        {0, -2, -3},
        {3, -4, 3},
        {0, 2, -2}
        });

    tester.expect_near(Sparse_sub_Sparse_dense.matrix.data, Sparse_sub_Sparse_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check SparseMatrix sub SparseMatrix.");

    auto Dense_mul_Dense = AA * AA.transpose();

    Matrix<DefDense, T, 4, 4> Dense_mul_Dense_answer({
        { 10, 0, 24, 3 },
        { 0, 4, 8, 0 },
        { 24, 8, 80, 8 },
        { 3, 0, 8, 1 }
        });

    tester.expect_near(Dense_mul_Dense.matrix.data, Dense_mul_Dense_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check DenseMatrix multiply DenseMatrix.");

    A_Multiply_B_Type<decltype(AA), decltype(B)>
        Dense_mul_Diag = AA * B;

    Matrix<DefDense, T, 4, 3> Dense_mul_Diag_answer({
        { 1, 6, 0 },
        { 0, 0, 6 },
        { 0, 16, 12 },
        { 0, 2, 0 }
        });

    tester.expect_near(Dense_mul_Diag.matrix.data, Dense_mul_Diag_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check DenseMatrix multiply DiagMatrix.");

    auto Dense_mul_Sparse = AA * C;

    Matrix<DefDense, T, 4, 3> Dense_mul_Sparse_answer({
        { 10, 0, 24 },
        { 0, 4, 8 },
        { 24, 8, 80 },
        { 3, 0, 8 }
        });

    tester.expect_near(Dense_mul_Sparse.matrix.data, Dense_mul_Sparse_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check DenseMatrix multiply SparseMatrix.");

    auto Diag_mul_Dense = B * AA.transpose();

    Matrix<DefDense, T, 3, 4> Diag_mul_Dense_answer({
        { 1, 0, 0, 0 },
        { 6, 0, 16, 2 },
        { 0, 6, 12, 0 }
        });

    tester.expect_near(Diag_mul_Dense.matrix.data, Diag_mul_Dense_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check DiagMatrix multiply DenseMatrix.");


    auto Diag_mul_Diag = B * B;
    auto Diag_mul_Diag_dense = Diag_mul_Diag.create_dense();

    Matrix<DefDense, T, 3, 3> Diag_mul_Diag_answer({
        {1, 0, 0},
        {0, 4, 0},
        {0, 0, 9}
        });

    tester.expect_near(Diag_mul_Diag_dense.matrix.data, Diag_mul_Diag_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check DiagMatrix multiply DiagMatrix.");

    Matrix<DefSparse, T, 3, 4,
        SparseAvailable<
        ColumnAvailable<true, false, false, false>,
        ColumnAvailable<true, false, true, true>,
        ColumnAvailable<false, true, true, false>
        >> CL({ 1, 3, 8, 1, 2, 4 });

    auto Diag_mul_Sparse = B * CL;
    auto Diag_mul_Sparse_dense = Diag_mul_Sparse.create_dense();

    Matrix<DefDense, T, 3, 4> Diag_mul_Sparse_answer({
        {1, 0, 0, 0},
        {6, 0, 16, 2},
        {0, 6, 12, 0}
        });

    tester.expect_near(Diag_mul_Sparse_dense.matrix.data, Diag_mul_Sparse_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check DiagMatrix multiply SparseMatrix.");

    auto Sparse_mul_Dense = C * AA.transpose();

    Matrix<DefDense, T, 3, 4> Sparse_mul_Dense_answer({
        { 1, 0, 0, 0 },
        { 3, 16, 32, 0 },
        { 6, 8, 32, 2 }
        });

    tester.expect_near(Sparse_mul_Dense.matrix.data, Sparse_mul_Dense_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check SparseMatrix multiply DenseMatrix.");

    Matrix<DefDiag, T, 4> BL({ 1, 2, 3, 4 });

    auto Sparse_mul_Diag = CL * BL;
    auto Sparse_mul_Diag_dense = Sparse_mul_Diag.create_dense();

    Matrix<DefDense, T, 3, 4> Sparse_mul_Diag_answer({
        { 1, 0, 0, 0 },
        { 3, 0, 24, 4 },
        { 0, 4, 12, 0 }
        });

    tester.expect_near(Sparse_mul_Diag_dense.matrix.data, Sparse_mul_Diag_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check SparseMatrix multiply DiagMatrix.");

    auto Sparse_mul_Sparse = C * CL;
    auto Sparse_mul_Sparse_dense = Sparse_mul_Sparse.create_dense();

    Matrix<DefDense, T, 3, 4> Sparse_mul_Sparse_answer({
        { 1, 0, 0, 0 },
        { 3, 16, 32, 0 },
        { 6, 8, 32, 2 }
        });

    tester.expect_near(Sparse_mul_Sparse_dense.matrix.data, Sparse_mul_Sparse_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check SparseMatrix multiply SparseMatrix.");

    auto A_add_E = A + Empty;

    Matrix<DefDense, T, 3, 3> A_add_E_answer({
        {1, 2, 3},
        {5, 4, 6},
        {9, 8, 7}
        });

    tester.expect_near(A_add_E.matrix.data, A_add_E_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check Matrix add EmptyMatrix.");

    auto A_sub_E = A - Empty;

    tester.expect_near(A_sub_E.matrix.data, A_add_E_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check Matrix sub EmptyMatrix.");

    auto A_mul_E = A * Empty;

    Matrix<DefDense, T, 3, 3> A_mul_E_answer({
        {0, 0, 0},
        {0, 0, 0},
        {0, 0, 0}
        });

    tester.expect_near(A_mul_E.matrix.data, A_mul_E_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check Matrix multiply EmptyMatrix.");


    /* Empty 演算 補足 */
    Matrix<DefSparse, T, 4, 1, SparseAvailableEmpty<4, 1>> SS_D;

    Matrix<DefSparse, T, 1, 1, DenseAvailable<1, 1>> SS_U;

    auto SS_D_mul_SS_U = SS_D * SS_U;
    auto SS_D_mul_SS_U_dense = SS_D_mul_SS_U.create_dense();

    Matrix<DefDense, T, 4, 1> SS_D_mul_SS_U_answer({
        {0},
        {0},
        {0},
        {0}
        });

    tester.expect_near(SS_D_mul_SS_U_dense.matrix.data, SS_D_mul_SS_U_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check EmptyMatrix multiply EmptyMatrix SS.");

    /* 複素数 */
    Matrix<DefDense, Complex<T>, 3, 3> A_complex = A.create_complex();

    Matrix<DefDense, Complex<T>, 3, 3> A_complex_answer({
        {1, 2, 3},
        {5, 4, 6},
        {9, 8, 7}
        });

    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            tester.expect_near(A_complex.matrix.data[j][i].real, A_complex_answer.matrix.data[j][i].real, NEAR_LIMIT_STRICT,
                "check Dense Matrix create complex real.");
            tester.expect_near(A_complex.matrix.data[j][i].imag, A_complex_answer.matrix.data[j][i].imag, NEAR_LIMIT_STRICT,
                "check Dense Matrix create complex imag.");
        }
    }

    Matrix<DefDiag, Complex<T>, 3> B_complex = B.create_complex();

    Matrix<DefDiag, Complex<T>, 3> B_complex_answer({ 1, 2, 3 });

    for (int i = 0; i < 3; i++) {
        tester.expect_near(B_complex.matrix.data[i].real, B_complex_answer.matrix.data[i].real, NEAR_LIMIT_STRICT,
            "check Diag Matrix create complex real.");
        tester.expect_near(B_complex.matrix.data[i].imag, B_complex_answer.matrix.data[i].imag, NEAR_LIMIT_STRICT,
            "check Diag Matrix create complex imag.");
    }

    Matrix<DefSparse, Complex<T>, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<true, false, true>,
        ColumnAvailable<false, true, true>>
        > C_complex = C.create_complex();

    Matrix<DefSparse, Complex<T>, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<true, false, true>,
        ColumnAvailable<false, true, true>>
        > C_complex_answer({ 1, 3, 8, 2, 4 });

    for (int i = 0; i < 5; i++) {
        tester.expect_near(C_complex.matrix.values[i].real, C_complex_answer.matrix.values[i].real, NEAR_LIMIT_STRICT,
            "check Sparse Matrix create complex real.");
        tester.expect_near(C_complex.matrix.values[i].imag, C_complex_answer.matrix.values[i].imag, NEAR_LIMIT_STRICT,
            "check Sparse Matrix create complex imag.");
    }

    /* 密行列を対角行列で初期化 */
    Matrix<DefDense, T, 3, 3> Dense_i_Diag(DiagJ);

    Matrix<DefDense, T, 3, 3> Dense_i_Diag_answer({
        {10, 0, 0},
        {0, 20, 0},
        {0, 0, 30}
        });

    tester.expect_near(Dense_i_Diag.matrix.data, Dense_i_Diag_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check Dense Matrix initialize from Diag Matrix.");


    Matrix<DefDense, T, 3, 3> Dense_i_Diag_Identity(make_DiagMatrixIdentity<T, 3>());

    Matrix<DefDense, T, 3, 3> Dense_i_Diag_Identity_answer({
        {1, 0, 0},
        {0, 1, 0},
        {0, 0, 1}
        });

    tester.expect_near(Dense_i_Diag_Identity.matrix.data, Dense_i_Diag_Identity_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check Dense Matrix initialize from Diag Matrix Identity.");


    /* 密行列をスパース行列で初期化 */
    Matrix<DefDense, T, 3, 3> Dense_i_Sparse(C);

    Matrix<DefDense, T, 3, 3> Dense_i_Sparse_answer({
        {1, 0, 0},
        {3, 0, 8},
        {0, 2, 4}
        });

    tester.expect_near(Dense_i_Sparse.matrix.data, Dense_i_Sparse_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check Dense Matrix initialize from Sparse Matrix.");

    using SparseAvailable_C = SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<true, false, true>,
        ColumnAvailable<false, true, true>>;

    Matrix<DefDense, T, 3, 3> Dense_i_Sparse_Full(make_SparseMatrixFull<SparseAvailable_C, T>(
        static_cast<T>(1)));

    Matrix<DefDense, T, 3, 3> Dense_i_Sparse_Full_answer({
        {1, 0, 0},
        {1, 0, 1},
        {0, 1, 1}
        });

    tester.expect_near(Dense_i_Sparse_Full.matrix.data, Dense_i_Sparse_Full_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check Dense Matrix initialize from Sparse Matrix Full.");

    /* 対角行列を密行列で初期化 */
    Matrix<DefDiag, T, 3> Diag_i_Dense(A);

    Matrix<DefDiag, T, 3> Diag_i_Dense_answer({ 1, 4, 7 });

    tester.expect_near(Diag_i_Dense.matrix.data, Diag_i_Dense_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check Diag Matrix initialize from Dense Matrix.");

    Matrix<DefDiag, T, 3> Diag_i_Dense_Ones(make_DenseMatrixOnes<T, 3, 3>());

    Matrix<DefDiag, T, 3> Diag_i_Dense_Ones_answer({ 1, 1, 1 });

    tester.expect_near(Diag_i_Dense_Ones.matrix.data, Diag_i_Dense_Ones_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check Diag Matrix initialize from Dense Matrix Ones.");

    /* 対角行列をスパース行列で初期化 */
    Matrix<DefDiag, T, 3> Diag_i_Sparse(C);

    Matrix<DefDiag, T, 3> Diag_i_Sparse_answer({ 1, 0, 4 });

    tester.expect_near(Diag_i_Sparse.matrix.data, Diag_i_Sparse_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check Diag Matrix initialize from Sparse Matrix.");

    Matrix<DefDiag, T, 3> Diag_i_Sparse_Full(make_SparseMatrixFull<SparseAvailable_C, T>(
        static_cast<T>(1)));

    Matrix<DefDiag, T, 3> Diag_i_Sparse_Full_answer({ 1, 0, 1 });

    tester.expect_near(Diag_i_Sparse_Full.matrix.data, Diag_i_Sparse_Full_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check Diag Matrix initialize from Sparse Matrix Full.");


    /* スパース行列を密行列で初期化 */
    Matrix<DefSparse, T, 3, 3, SparseAvailable_C> Sparse_i_Dense(A);

    Matrix<DefSparse, T, 3, 3, SparseAvailable_C> Sparse_i_Dense_answer({ 1, 5, 6, 8, 7 });

    tester.expect_near(Sparse_i_Dense.matrix.values, Sparse_i_Dense_answer.matrix.values, NEAR_LIMIT_STRICT,
        "check Sparse Matrix initialize from Dense Matrix.");

    Matrix<DefSparse, T, 3, 3, SparseAvailable_C> Sparse_i_Dense_Ones(make_DenseMatrixOnes<T, 3, 3>());

    Matrix<DefSparse, T, 3, 3, SparseAvailable_C> Sparse_i_Dense_Ones_answer({ 1, 1, 1, 1, 1 });

    tester.expect_near(Sparse_i_Dense_Ones.matrix.values, Sparse_i_Dense_Ones_answer.matrix.values, NEAR_LIMIT_STRICT,
        "check Sparse Matrix initialize from Dense Matrix Ones.");


    /* スパース行列を対角行列で初期化 */
    Matrix<DefSparse, T, 3, 3, SparseAvailable_C> Sparse_i_Diag(B);

    Matrix<DefSparse, T, 3, 3, SparseAvailable_C> Sparse_i_Diag_answer({ 1, 0, 0, 0, 3 });

    tester.expect_near(Sparse_i_Diag.matrix.values, Sparse_i_Diag_answer.matrix.values, NEAR_LIMIT_STRICT,
        "check Sparse Matrix initialize from Diag Matrix.");

    Matrix<DefSparse, T, 3, 3, SparseAvailable_C> Sparse_i_Diag_Identity(make_DiagMatrixIdentity<T, 3>());

    Matrix<DefSparse, T, 3, 3, SparseAvailable_C> Sparse_i_Diag_Identity_answer({ 1, 0, 0, 0, 1 });

    tester.expect_near(Sparse_i_Diag_Identity.matrix.values, Sparse_i_Diag_Identity_answer.matrix.values, NEAR_LIMIT_STRICT,
        "check Sparse Matrix initialize from Diag Matrix Identity.");


    /* 密行列の要素に1個のインデックスでアクセス */
    T value_of_dense = A(5);

    tester.expect_near(value_of_dense, static_cast<T>(6), NEAR_LIMIT_STRICT,
        "check Dense Matrix access value.");

    A(4) = static_cast<T>(100);
    value_of_dense = A(4);

    tester.expect_near(value_of_dense, static_cast<T>(100), NEAR_LIMIT_STRICT,
        "check Dense Matrix set value.");

    value_of_dense = A(10);

    tester.expect_near(value_of_dense, static_cast<T>(7), NEAR_LIMIT_STRICT,
        "check Dense Matrix access value out of range.");

    Matrix<DefDense, T, 4, 1> VectorV({ {1}, {2}, {3}, {4} });

    value_of_dense = VectorV(2);

    tester.expect_near(value_of_dense, static_cast<T>(3), NEAR_LIMIT_STRICT,
        "check Dense Vector access value.");

    Matrix<DefDense, T, 1, 4> VectorW({ {1, 2, 3, 4} });

    value_of_dense = VectorW(1);

    tester.expect_near(value_of_dense, static_cast<T>(2), NEAR_LIMIT_STRICT,
        "check Dense Vector access value row vector.");


    /* 対角行列の要素に動的アクセス */
    T value_of_diag = DiagJ(1, 2);

    tester.expect_near(value_of_diag, static_cast<T>(0), NEAR_LIMIT_STRICT,
        "check Diag Matrix access off-diagonal value.");

    DiagJ(2, 1) = static_cast<T>(100);
    T value_of_diag_set = DiagJ(2, 1);

    tester.expect_near(value_of_diag_set, static_cast<T>(0), NEAR_LIMIT_STRICT,
        "check Diag Matrix set off-diagonal value.");

    const Matrix<DefDiag, T, 3>& DiagJ_const = DiagJ;
    T value_of_diag_set_const = DiagJ_const(2, 1);

    tester.expect_near(value_of_diag_set_const, static_cast<T>(0), NEAR_LIMIT_STRICT,
        "check Diag Matrix set off-diagonal value const.");

    value_of_diag = DiagJ(1, 1);

    tester.expect_near(value_of_diag, static_cast<T>(20), NEAR_LIMIT_STRICT,
        "check Diag Matrix access diagonal value.");

    /* スパース行列の要素に動的アクセス */
    T value_of_sparse = C(1, 1);

    tester.expect_near(value_of_sparse, static_cast<T>(0), NEAR_LIMIT_STRICT,
        "check Sparse Matrix access zero value.");

    C(1, 1) = static_cast<T>(100);
    T value_of_sparse_set = C(1, 1);

    tester.expect_near(value_of_sparse_set, static_cast<T>(0), NEAR_LIMIT_STRICT,
        "check Sparse Matrix set value.");

    const Matrix<DefSparse, T, 3, 3, SparseAvailable_C>& C_const = C;
    T value_of_sparse_const = C_const(1, 1);

    tester.expect_near(value_of_sparse_const, static_cast<T>(0), NEAR_LIMIT_STRICT,
        "check Sparse Matrix access const value.");

    C(2, 1) = static_cast<T>(8);
    value_of_sparse_set = C(2, 1);

    tester.expect_near(value_of_sparse_set, static_cast<T>(8), NEAR_LIMIT_STRICT,
        "check Sparse Matrix set value.");

    /* 要素数 */
    std::size_t matrix_size = A.size();

    tester.expect_near(static_cast<T>(matrix_size), static_cast<T>(9), NEAR_LIMIT_STRICT,
        "check Matrix size.");

    matrix_size = DiagJ.size();

    tester.expect_near(static_cast<T>(matrix_size), static_cast<T>(9), NEAR_LIMIT_STRICT,
        "check Diag Matrix size.");

    matrix_size = C.size();

    tester.expect_near(static_cast<T>(matrix_size), static_cast<T>(9), NEAR_LIMIT_STRICT,
        "check Sparse Matrix size.");

    std::size_t cols_size;
    std::size_t rows_size;

    std::tie(rows_size, cols_size) = A.shape();

    tester.expect_near(static_cast<T>(rows_size), static_cast<T>(3), NEAR_LIMIT_STRICT,
        "check Matrix shape rows.");
    tester.expect_near(static_cast<T>(cols_size), static_cast<T>(3), NEAR_LIMIT_STRICT,
        "check Matrix shape cols.");

    std::tie(rows_size, cols_size) = DiagJ.shape();

    tester.expect_near(static_cast<T>(rows_size), static_cast<T>(3), NEAR_LIMIT_STRICT,
        "check Diag Matrix shape rows.");
    tester.expect_near(static_cast<T>(cols_size), static_cast<T>(3), NEAR_LIMIT_STRICT,
        "check Diag Matrix shape cols.");

    std::tie(rows_size, cols_size) = C.shape();

    tester.expect_near(static_cast<T>(rows_size), static_cast<T>(3), NEAR_LIMIT_STRICT,
        "check Sparse Matrix shape rows.");
    tester.expect_near(static_cast<T>(cols_size), static_cast<T>(3), NEAR_LIMIT_STRICT,
        "check Sparse Matrix shape cols.");

    std::size_t ndim_value = A.ndim();

    tester.expect_near(static_cast<T>(ndim_value), static_cast<T>(2), NEAR_LIMIT_STRICT,
        "check Matrix ndim.");

    ndim_value = DiagJ.ndim();

    tester.expect_near(static_cast<T>(ndim_value), static_cast<T>(2), NEAR_LIMIT_STRICT,
        "check Diag Matrix ndim.");

    ndim_value = C.ndim();

    tester.expect_near(static_cast<T>(ndim_value), static_cast<T>(2), NEAR_LIMIT_STRICT,
        "check Sparse Matrix ndim.");

    /* Dense Matrix fill */
    Matrix<DefDense, T, 3, 3> A_fill({ { 1, 2, 3 }, {5, 4, 6}, {9, 8, 7} });
    A_fill.fill(static_cast<T>(7));

    Matrix<DefDense, T, 3, 3> A_fill_answer({
        {7, 7, 7},
        {7, 7, 7},
        {7, 7, 7}
        });

    tester.expect_near(A_fill.matrix.data, A_fill_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check Dense Matrix fill.");

    /* Diag Matrix fill */
    Matrix<DefDiag, T, 3> B_fill({ 1, 2, 3 });
    B_fill.fill(static_cast<T>(5));

    Matrix<DefDiag, T, 3> B_fill_answer({ 5, 5, 5 });

    tester.expect_near(B_fill.matrix.data, B_fill_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check Diag Matrix fill.");

    /* Sparse Matrix fill */
    Matrix<DefSparse, T, 3, 3, SparseAvailable_C> C_fill({ 1, 3, 8, 2, 4 });
    C_fill.fill(static_cast<T>(9));

    Matrix<DefSparse, T, 3, 3, SparseAvailable_C> C_fill_answer({ 9, 9, 9, 9, 9 });

    tester.expect_near(C_fill.matrix.values, C_fill_answer.matrix.values, NEAR_LIMIT_STRICT,
        "check Sparse Matrix fill.");


    tester.throw_error_if_test_failed();
}

template <typename T>
void CheckPythonNumpy<T>::check_python_numpy_base_simplification(void) {
    using namespace PythonNumpy;

    MCAPTester<T> tester;

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-3);
    //const T NEAR_LIMIT_SOFT = 1.0e-2F;

    DenseMatrix_Type<T, 4, 3> Zeros = make_DenseMatrixZeros<T, 4, 3>();

    Matrix<DefDense, T, 4, 3> Zeros_answer;

    tester.expect_near(Zeros.matrix.data, Zeros_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check make_MatrixZeros.");

    auto Ones = make_DenseMatrixOnes<T, 4, 3>();

    Matrix<DefDense, T, 4, 3> Ones_answer({
        {1, 1, 1},
        {1, 1, 1},
        {1, 1, 1},
        {1, 1, 1}
        });

    tester.expect_near(Ones.matrix.data, Ones_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check make_DenseMatrixOnes.");

    auto Full = make_DenseMatrixFull<3, 3>(static_cast<T>(2));

    Matrix<DefDense, T, 3, 3> Full_answer({
        {2, 2, 2},
        {2, 2, 2},
        {2, 2, 2}
        });

    tester.expect_near(Full.matrix.data, Full_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check make_DenseMatrixFull.");


    auto Identity = make_DiagMatrixIdentity<T, 3>();
    auto Identity_dense = Identity.create_dense();

    Matrix<DefDense, T, 3, 3> Identity_answer({
        {1, 0, 0},
        {0, 1, 0},
        {0, 0, 1}
        });

    tester.expect_near(Identity_dense.matrix.data, Identity_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check make_DiagMatrixIdentity.");

    auto Diag_Full = make_DiagMatrixFull<3>(static_cast<T>(2));
    auto Diag_Full_dense = Diag_Full.create_dense();

    Matrix<DefDense, T, 3, 3> Diag_Full_answer({
        {2, 0, 0},
        {0, 2, 0},
        {0, 0, 2}
        });

    tester.expect_near(Diag_Full_dense.matrix.data, Diag_Full_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check make_DiagMatrixFull.");


    SparseMatrixEmpty_Type<T, 3, 4> Empty = make_SparseMatrixEmpty<T, 3, 4>();
    auto Empty_dense = Empty.create_dense();

    Matrix<DefDense, T, 3, 4> Empty_answer;

    tester.expect_near(Empty_dense.matrix.data, Empty_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check make_SparseMatrixEmpty.");

    DiagMatrix_Type<T, 3> Diag = make_DiagMatrix<3>(
        static_cast<T>(1),
        static_cast<T>(2),
        static_cast<T>(3));

    Matrix<DefDiag, T, 3> Diag_answer({ 1, 2, 3 });

    tester.expect_near(Diag.matrix.data, Diag_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check make_DiagMatrix.");

    DiagMatrix_Type<T, 3> Diag_zeros = make_DiagMatrixZeros<T, 3>();

    Matrix<DefDiag, T, 3> Diag_zeros_answer({ 0, 0, 0 });

    tester.expect_near(Diag_zeros.matrix.data, Diag_zeros_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check make_DiagMatrixZeros.");

    auto Dense = make_DenseMatrix<3, 3>(
        static_cast<T>(1), static_cast<T>(2), static_cast<T>(3),
        static_cast<T>(5), static_cast<T>(4), static_cast<T>(6),
        static_cast<T>(9), static_cast<T>(8), static_cast<T>(7));

    Matrix<DefDense, T, 3, 3> Dense_answer({
        {1, 2, 3},
        {5, 4, 6},
        {9, 8, 7}
        });

    tester.expect_near(Dense.matrix.data, Dense_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check make_DenseMatrix.");

    auto Dense_2 = make_DenseMatrix<2, 4>(
        static_cast<T>(1), static_cast<T>(2), static_cast<T>(3), static_cast<T>(5),
        static_cast<T>(4), static_cast<T>(6), static_cast<T>(9), static_cast<T>(8)
    );

    Matrix<DefDense, T, 2, 4> Dense_2_answer({
        {1, 2, 3, 5},
        {4, 6, 9, 8}
        });

    tester.expect_near(Dense_2.matrix.data, Dense_2_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check make_DenseMatrix 2x4.");


    using SparseAvailable_C = SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<true, false, true>,
        ColumnAvailable<false, true, true>>;

    auto SparseZeros = make_SparseMatrixZeros<T, SparseAvailable_C>();
    auto SparseZeros_dense = SparseZeros.create_dense();

    Matrix<DefDense, T, 3, 3> SparseZeros_answer({
        {0, 0, 0},
        {0, 0, 0},
        {0, 0, 0}
        });

    tester.expect_near(SparseZeros_dense.matrix.data, SparseZeros_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check make_SparseMatrixZeros.");

    auto SparseOnes = make_SparseMatrixOnes<T, SparseAvailable_C>();
    auto SparseOnes_dense = SparseOnes.create_dense();

    Matrix<DefDense, T, 3, 3> SparseOnes_answer({
        {1, 0, 0},
        {1, 0, 1},
        {0, 1, 1}
        });

    tester.expect_near(SparseOnes_dense.matrix.data, SparseOnes_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check make_SparseMatrixOnes.");

    auto SparseFull = make_SparseMatrixFull<SparseAvailable_C>(static_cast<T>(2));
    auto SparseFull_dense = SparseFull.create_dense();

    Matrix<DefDense, T, 3, 3> SparseFull_answer({
        {2, 0, 0},
        {2, 0, 2},
        {0, 2, 2}
        });

    tester.expect_near(SparseFull_dense.matrix.data, SparseFull_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check make_SparseMatrixFull.");

    SparseMatrix_Type<T, SparseAvailable_C> Sparse
        = make_SparseMatrix<SparseAvailable_C>(
            static_cast<T>(1),
            static_cast<T>(3),
            static_cast<T>(8),
            static_cast<T>(2),
            static_cast<T>(4));
    auto Sparse_dense = Sparse.create_dense();

    Matrix<DefDense, T, 3, 3> Sparse_answer({
        {1, 0, 0},
        {3, 0, 8},
        {0, 2, 4}
        });

    tester.expect_near(Sparse_dense.matrix.data, Sparse_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check make_SparseMatrix.");

    T sparse_value = Sparse.template get<3>();

    tester.expect_near(sparse_value, static_cast<T>(2), NEAR_LIMIT_STRICT,
        "check SparseMatrix get value.");

    auto CD = make_SparseMatrixFromDenseMatrix(Dense);
    auto CD_dense = CD.create_dense();

    tester.expect_near(CD_dense.matrix.data, Dense_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check make_SparseMatrixFromDenseMatrix.");

    /* Get */
    auto Dense_row = get_row<1>(Dense);

    Matrix<DefDense, T, 3, 1> Dense_row_answer({
        {2},
        {4},
        {8}
        });

    tester.expect_near(Dense_row.matrix.data, Dense_row_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check get_row.");

    auto Diag_Full_row = get_row<1>(Diag_Full);
    auto Diag_Full_row_dense = Diag_Full_row.create_dense();

    Matrix<DefDense, T, 3, 1> Diag_Full_row_answer({
        { 0 },
        { 2 },
        { 0 }
        });

    tester.expect_near(Diag_Full_row_dense.matrix.data, Diag_Full_row_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check get_row DiagMatrix.");

    auto Sparse_row = get_row<1>(Sparse);
    auto Sparse_row_dense = Sparse_row.create_dense();

    Matrix<DefDense, T, 3, 1> Sparse_row_answer({
        { 0 },
        { 0 },
        { 2 }
        });

    tester.expect_near(Sparse_row_dense.matrix.data, Sparse_row_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check get_row SparseMatrix.");


    /* Set */
    auto row_vector = make_DenseMatrix<3, 1>(
        static_cast<T>(1), static_cast<T>(2), static_cast<T>(3));

    auto Dense_set_row = Dense;
    set_row<1>(Dense_set_row, row_vector);

    Matrix<DefDense, T, 3, 3> Dense_set_row_answer({
        {1, 1, 3},
        {5, 2, 6},
        {9, 3, 7}
        });

    tester.expect_near(Dense_set_row.matrix.data, Dense_set_row_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check set_row.");

    auto Diag_set_row = Diag_Full;

    set_row<2>(Diag_set_row, row_vector);
    auto Diag_set_row_dense = Diag_set_row.create_dense();

    Matrix<DefDense, T, 3, 3> Diag_set_row_answer({
        {2, 0, 0},
        {0, 2, 0},
        {0, 0, 3}
        });

    tester.expect_near(Diag_set_row_dense.matrix.data, Diag_set_row_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check set_row DiagMatrix.");

    auto Sparse_set_row = Sparse;

    set_row<1>(Sparse_set_row, row_vector);
    auto Sparse_set_row_dense = Sparse_set_row.create_dense();

    Matrix<DefDense, T, 3, 3> Sparse_set_row_answer({
        {1, 0, 0},
        {3, 0, 8},
        {0, 3, 4}
        });

    tester.expect_near(Sparse_set_row_dense.matrix.data, Sparse_set_row_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check set_row SparseMatrix.");

    /* reshape */
    Matrix<DefDense, T, 1, 12> A_reshape({
        {1.0F, 2.0F, 3.0F, 4.0F,
        5.0F, 6.0F, 7.0F, 8.0F,
        9.0F, 10.0F, 11.0F, 12.0F}
        });
    Matrix<DefDense, T, 3, 4> B_reshape;

    update_reshaped_matrix(B_reshape, A_reshape);

    Matrix<DefDense, T, 3, 4> B_reshape_answer({
        {1.0F, 4.0F, 7.0F, 10.0F},
        {2.0F, 5.0F, 8.0F, 11.0F},
        {3.0F, 6.0F, 9.0F, 12.0F}
        });

    tester.expect_near(B_reshape.matrix.data, B_reshape_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check update_reshaped_matrix, 1, 12 to 3, 4");

    Matrix<DefDense, T, 12, 1> A_reshape_2({
        {1.0F}, {2.0F}, {3.0F}, {4.0F},
        {5.0F}, {6.0F}, {7.0F}, {8.0F},
        {9.0F}, {10.0F}, {11.0F}, {12.0F}
        });
    Matrix<DefDense, T, 3, 4> B_reshape_2;

    Matrix<DefDense, T, 3, 4> B_reshape_answer_2({
        {1.0F, 4.0F, 7.0F, 10.0F},
        {2.0F, 5.0F, 8.0F, 11.0F},
        {3.0F, 6.0F, 9.0F, 12.0F}
        });

    update_reshaped_matrix(B_reshape_2, A_reshape_2);

    tester.expect_near(B_reshape_2.matrix.data, B_reshape_answer_2.matrix.data, NEAR_LIMIT_STRICT,
        "check update_reshaped_matrix, 12, 1 to 3, 4");

    Matrix<DefDense, T, 4, 3> A_reshape_3({
        {1.0F, 2.0F, 3.0F},
        {4.0F, 5.0F, 6.0F},
        {7.0F, 8.0F, 9.0F},
        {10.0F, 11.0F, 12.0F}
        });
    Matrix<DefDense, T, 3, 4> B_reshape_3;

    update_reshaped_matrix(B_reshape_3, A_reshape_3);

    Matrix<DefDense, T, 3, 4> B_reshape_answer_3({
        {1.0F, 10.0F, 8.0F, 6.0F},
        {4.0F, 2.0F, 11.0F, 9.0F},
        {7.0F, 5.0F, 3.0F, 12.0F}
        });

    tester.expect_near(B_reshape_3.matrix.data, B_reshape_answer_3.matrix.data, NEAR_LIMIT_STRICT,
        "check update_reshaped_matrix, 4, 3 to 3, 4");

    auto A_reshape_4 = reshape<6, 2>(A_reshape_3);

    Matrix<DefDense, T, 6, 2> A_reshape_answer_4({
        {1.0F, 8.0F},
        {4.0F, 11.0F},
        {7.0F, 3.0F},
        {10.0F, 6.0F},
        {2.0F, 9.0F},
        {5.0F, 12.0F}
        });

    tester.expect_near(A_reshape_4.matrix.data, A_reshape_answer_4.matrix.data, NEAR_LIMIT_STRICT,
        "check reshape, 4, 3 to 6, 2");


    /* 違うタイプ同士の行列を代入 */
    auto B = make_DiagMatrixIdentity<T, 3>();

    Matrix<DefSparse, T, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<true, false, true>,
        ColumnAvailable<false, true, true>>
        > C({ 1, 3, 8, 2, 4 });

    substitute_matrix(C, B);
    auto C_dense = C.create_dense();

    auto C_answer = make_DenseMatrix<3, 3>(
        static_cast<T>(1), static_cast<T>(0), static_cast<T>(0),
        static_cast<T>(0), static_cast<T>(0), static_cast<T>(0),
        static_cast<T>(0), static_cast<T>(0), static_cast<T>(1));

    tester.expect_near(C_dense.matrix.data, C_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check substitute_matrix.");

    /* 大きい行列に対して小さい行列を代入 */
    Matrix<DefDense, T, 4, 4> A_P({
        {1, 2, 3, 10},
        {5, 4, 6, 11},
        {9, 8, 7, 12},
        {13, 14, 15, 16}
        });

    Matrix<DefDense, T, 2, 2> B_P({
        {1, 2},
        {3, 4}
        });

    substitute_part_matrix<1, 1>(A_P, B_P);

    Matrix<DefDense, T, 4, 4> A_P_answer({
        {1, 2, 3, 10},
        {5, 1, 2, 11},
        {9, 3, 4, 12},
        {13, 14, 15, 16}
        });

    tester.expect_near(A_P.matrix.data, A_P_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check substitute_part_matrix, 4, 4 to 2, 2 at 1, 1");

    /* norm */
    auto A_norm = norm(Dense);
    T A_norm_answer = static_cast<T>(16.881943016134134);

    tester.expect_near(A_norm, A_norm_answer, NEAR_LIMIT_STRICT,
        "check A norm.");

    auto Diag_2 = make_DiagMatrix<3>(
        static_cast<T>(1),
        static_cast<T>(2),
        static_cast<T>(3));

    auto B_norm = norm(Diag_2);
    T B_norm_answer = static_cast<T>(3.7416573867739413);

    tester.expect_near(B_norm, B_norm_answer, NEAR_LIMIT_STRICT,
        "check B norm.");

    Matrix<DefSparse, T, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<true, false, true>,
        ColumnAvailable<false, true, true>>
        > C_2({ 1, 3, 8, 2, 4 });

    auto C_norm = norm(C_2);
    T C_norm_answer = static_cast<T>(9.695359714832659);

    tester.expect_near(C_norm, C_norm_answer, NEAR_LIMIT_STRICT,
        "check C norm.");

    Matrix<DefSparse, Complex<T>, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<true, false, true>,
        ColumnAvailable<false, true, true>>
        > C_complex({
        Complex<T>(1, 2),
        Complex<T>(3, 4),
        Complex<T>(5, 6),
        Complex<T>(7, 8),
        Complex<T>(9, 10)
            });

    auto C_complex_norm = norm(C_complex);
    T C_complex_norm_answer = static_cast<T>(19.621416870348583);

    tester.expect_near(C_complex_norm, C_complex_norm_answer, NEAR_LIMIT_STRICT,
        "check C_complex norm.");

    /* 要素積 */
    auto Out = make_DenseMatrixZeros<T, 3, 3>();

    element_wise_multiply(Out, Dense, C_2);

    Matrix<DefDense, T, 3, 3> Out_answer({
        {1, 0, 0},
        {15, 0, 48},
        {0, 16, 28}
        });

    tester.expect_near(Out.matrix.data, Out_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check element_wise_multiply.");

    /* 同形行列の対応する要素の積和 */
    auto Out_inner = inner_product(Dense, C_2);
    static_assert(std::is_same<decltype(Out_inner), T>::value, "inner_product must return a scalar.");
    tester.expect_near(Out_inner, T(108), NEAR_LIMIT_STRICT, "dense and sparse inner_product");

    const auto matrix_product = dot(Dense, C_2);
    Matrix<DefDense, T, 3, 3> matrix_product_answer({
        {7, 6, 28},
        {17, 12, 56},
        {33, 14, 92}
        });
    tester.expect_near(matrix_product.matrix.data, matrix_product_answer.matrix.data, NEAR_LIMIT_STRICT,
        "dot multiplies the same dense and sparse matrices");

    const auto ones = make_DenseMatrixOnes<int, 2, 3>();
    const auto fractions = make_DenseMatrix<2, 3>(T(0.75), T(-1), T(0.75), T(2), T(0.75), T(3));
    static_assert(std::is_same<decltype(inner_product(ones, fractions)), int>::value,
        "inner_product must use the left element type.");
    // Each addition stores its result in the integer accumulator.
    tester.expect_near(inner_product(ones, fractions) == 4, true, 0, "mixed-type rectangular inner_product");

    const T large = (std::numeric_limits<T>::max)();
    const auto cancellation = make_DenseMatrix<2, 2>(T(1), -large, large, T(0));
    tester.expect_near(inner_product(cancellation, make_DenseMatrixOnes<T, 2, 2>()), T(1), T(0),
        "inner_product accumulates in reverse row-major order");

    const auto diagonal = make_DiagMatrix<2>(T(1), T(2));
    const auto off_diagonal_inf = make_DenseMatrix<2, 2>(T(1), std::numeric_limits<T>::infinity(), T(2), T(3));
    tester.expect_near(PythonNumpy::isnan(inner_product(diagonal, off_diagonal_inf)), true, 0,
        "inner_product multiplies off-diagonal zeros by infinity");

    const auto mask = make_DenseMatrix<1, 3>(true, false, true);
    static_assert(std::is_same<decltype(inner_product(mask, mask)), bool>::value,
        "a boolean inner_product must return bool.");
    tester.expect_near(inner_product(mask, mask), true, 0, "overlapping boolean inner_product");
    tester.expect_near(inner_product(mask, make_DenseMatrix<1, 3>(false, true, false)),
        false, 0, "disjoint boolean inner_product");

    /* std::array, std::vector から変換 */
    std::array<std::array<T, 3>, 2> arr = { {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}} };

    auto from_array = make_DenseMatrix_from_row_major(arr);

    auto from_array_answer = make_DenseMatrix<2, 3>(
        static_cast<T>(1), static_cast<T>(2), static_cast<T>(3),
        static_cast<T>(4), static_cast<T>(5), static_cast<T>(6));

    tester.expect_near(from_array.matrix.data, from_array_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check make_DenseMatrix_from_row_major from std::array.");


    std::vector<std::vector<T>> vec = { {7.0, 8.0, 9.0}, {10.0, 11.0, 12.0} };

    auto from_vector = make_DenseMatrix_from_row_major<T, 2, 3>(vec);

    auto from_vector_answer = make_DenseMatrix<2, 3>(
        static_cast<T>(7), static_cast<T>(8), static_cast<T>(9),
        static_cast<T>(10), static_cast<T>(11), static_cast<T>(12));

    tester.expect_near(from_vector.matrix.data, from_vector_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check make_DenseMatrix_from_row_major from std::vector.");


    auto from_array_col = make_DenseMatrix_from_col_major(arr);

    auto from_array_col_answer = make_DenseMatrix<3, 2>(
        static_cast<T>(1), static_cast<T>(4),
        static_cast<T>(2), static_cast<T>(5),
        static_cast<T>(3), static_cast<T>(6));

    tester.expect_near(from_array_col.matrix.data, from_array_col_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check make_DenseMatrix_from_col_major from std::array.");


    auto from_vector_col = make_DenseMatrix_from_col_major<T, 3, 2>(vec);

    auto from_vector_col_answer = make_DenseMatrix<3, 2>(
        static_cast<T>(7), static_cast<T>(10),
        static_cast<T>(8), static_cast<T>(11),
        static_cast<T>(9), static_cast<T>(12));

    tester.expect_near(from_vector_col.matrix.data, from_vector_col_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check make_DenseMatrix_from_col_major from std::vector.");

    std::array<T, 4> data = { 1.0, 2.0, 3.0, 4.0 };

    auto VA = make_DenseMatrix_from_row_major(data);

    auto VA_answer = make_DenseMatrix<1, 4>(
        static_cast<T>(1), static_cast<T>(2),
        static_cast<T>(3), static_cast<T>(4));

    tester.expect_near(VA.matrix.data, VA_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check make_DenseMatrix_from_row_major from std::array<T>.");

    std::vector<T> data2 = { 5.0, 6.0, 7.0, 8.0 };

    auto VB = make_DenseMatrix_from_row_major<T, 4>(data2);

    auto VB_answer = make_DenseMatrix<1, 4>(
        static_cast<T>(5), static_cast<T>(6),
        static_cast<T>(7), static_cast<T>(8));

    tester.expect_near(VB.matrix.data, VB_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check make_DenseMatrix_from_row_major from std::vector<T>.");

    auto VA_col = make_DenseMatrix_from_col_major(data);

    auto VA_col_answer = make_DenseMatrix<4, 1>(
        static_cast<T>(1),
        static_cast<T>(2),
        static_cast<T>(3),
        static_cast<T>(4));

    tester.expect_near(VA_col.matrix.data, VA_col_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check make_DenseMatrix_from_col_major from std::array<T>.");

    auto VB_col = make_DenseMatrix_from_col_major<T, 4>(data2);

    auto VB_col_answer = make_DenseMatrix<4, 1>(
        static_cast<T>(5),
        static_cast<T>(6),
        static_cast<T>(7),
        static_cast<T>(8));

    tester.expect_near(VB_col.matrix.data, VB_col_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check make_DenseMatrix_from_col_major from std::vector<T>.");


    tester.throw_error_if_test_failed();
}

template <typename T>
void CheckPythonNumpy<T>::check_python_numpy_left_divide_and_inv(void) {
    using namespace PythonNumpy;

    MCAPTester<T> tester;

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-3);
    const T NEAR_LIMIT_SOFT = 1.0e-3F;

    /* 定義 */
    Matrix<DefDense, T, 3, 3> A({ { 1, 2, 3 }, {5, 4, 6}, {9, 8, 7} });
    Matrix<DefDiag, T, 3> B({ 1, 2, 3 });
    Matrix<DefSparse, T, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<true, false, true>,
        ColumnAvailable<false, true, true>>
        > C({ 1, 3, 8, 2, 4 });


    /* 左除算 */
    Matrix<DefDense, T, 3, 2> b({ { 4, 10 }, { 5, 18 }, { 6, 23 } });

    LinalgSolver_Type<decltype(A), decltype(b)> A_b_linalg_solver
        = make_LinalgSolver<decltype(A), decltype(b)>();

    auto A_b_x = A_b_linalg_solver.solve(A, b);

    Matrix<DefDense, T, 3, 2> A_b_x_answer({
        { -1.0F, -0.66666667F },
        { 1.0F, 1.23333333F },
        { 1.0F, 2.73333333F }
        });

    tester.expect_near(A_b_x.matrix.data, A_b_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolver solve Dense and Dense small.");

    Matrix<DefDense, T, 3, 3> I({
        { 1.0F, 0.0F, 0.0F },
        { 0.0F, 1.0F, 0.0F },
        { 0.0F, 0.0F, 1.0F }
        });

    Matrix<DefDense, T, 3, 1> b_1({
        { 2.0F },
        { 3.0F },
        { 1.0F }
        });

    LinalgSolver_Type<decltype(I), decltype(b_1)> I_b_linalg_solver
        = make_LinalgSolver<decltype(I), decltype(b_1)>();

    I_b_linalg_solver.set_division_min(static_cast<T>(1.0e-5));

    auto I_b_x = I_b_linalg_solver.solve(I, b_1);

    Matrix<DefDense, T, 3, 1> I_b_x_answer({
        { 2.0F },
        { 3.0F },
        { 1.0F }
        });

    tester.expect_near(I_b_x.matrix.data, I_b_x_answer.matrix.data, NEAR_LIMIT_SOFT,
        "check LinalgSolver solve Dense Identity and Vector.");

    LinalgSolver_Type<decltype(A), decltype(A)> A_A_linalg_solver
        = make_LinalgSolver<decltype(A), decltype(A)>();

    A_A_linalg_solver.set_division_min(static_cast<T>(1.0e-10));
    A_A_linalg_solver.set_decay_rate(static_cast<T>(0));

    LinalgSolver_Type<decltype(A), decltype(A)> A_A_linalg_solver_copy = A_A_linalg_solver;
    LinalgSolver_Type<decltype(A), decltype(A)> A_A_linalg_solver_move = std::move(A_A_linalg_solver_copy);
    A_A_linalg_solver = A_A_linalg_solver_move;

    auto A_A_x = A_A_linalg_solver.solve(A, A);

    Matrix<DefDense, T, 3, 3> A_A_x_answer({
        { 1.0F, 0.0F, 0.0F },
        { 0.0F, 1.0F, 0.0F },
        { 0.0F, 0.0F, 1.0F }
        });

    tester.expect_near(A_A_x.matrix.data, A_A_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolver solve Dense and Dense.");

    static auto A_B_linalg_solver = make_LinalgSolver<decltype(A), decltype(B)>();

    auto A_B_x = A_B_linalg_solver.solve(A, B);

    Matrix<DefDense, T, 3, 3> A_B_x_answer({
        {-6.66666667e-01F, 6.66666667e-01F, 0.0F},
        {6.33333333e-01F, -1.33333333F, 0.9F},
        {1.33333333e-01F, 6.66666667e-01F, -0.6F}
        });

    tester.expect_near(A_B_x.matrix.data, A_B_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolver solve Dense and Diag.");

    static auto A_C_linalg_solver = make_LinalgSolver<decltype(A), decltype(C)>();

    auto A_C_x = A_C_linalg_solver.solve(A, C);

    Matrix<DefDense, T, 3, 3> A_C_x_answer({
        { 3.33333333e-01F, 0.0F, 2.66666667F},
        {-1.36666667F, 0.6F, -4.13333333F},
        {1.13333333F, -0.4F, 1.86666667F}
        });

    tester.expect_near(A_C_x.matrix.data, A_C_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolver solve Dense and Sparse.");

    static auto B_A_linalg_solver = make_LinalgSolver<decltype(B), decltype(A)>();

    auto B_A_x = B_A_linalg_solver.solve(B, A);

    Matrix<DefDense, T, 3, 3> B_A_x_answer({
        { 1.0F, 2.0F, 3.0F },
        { 2.5F, 2.0F, 3.0F },
        { 3.0F, 2.66666667F, 2.33333333F }
        });

    tester.expect_near(B_A_x.matrix.data, B_A_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolver solve Diag and Dense.");

    static auto B_B_linalg_solver = make_LinalgSolver<decltype(B), decltype(B)>();

    auto B_B_x = B_B_linalg_solver.solve(B, B);
    auto B_B_x_dense = B_B_x.create_dense();

    Matrix<DefDense, T, 3, 3> B_B_x_answer({
        { 1.0F, 0.0F, 0.0F },
        { 0.0F, 1.0F, 0.0F },
        { 0.0F, 0.0F, 1.0F }
        });

    tester.expect_near(B_B_x_dense.matrix.data, B_B_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolver solve Diag and Diag.");

    static auto B_C_linalg_solver = make_LinalgSolver<decltype(B), decltype(C)>();

    auto B_C_x = B_C_linalg_solver.solve(B, C);

    Matrix<DefDense, T, 3, 3> B_C_x_answer({
        { 1.0F, 0.0F, 0.0F },
        { 1.5F, 0.0F, 4.0F },
        { 0.0F, 0.66666667F, 1.33333333F }
        });

    tester.expect_near(B_C_x.matrix.data, B_C_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolver solve Diag and Sparse.");

    static auto C_C_linalg_solver = make_LinalgSolver<decltype(C), decltype(C)>();

    auto C_C_x = C_C_linalg_solver.solve(C, C);

    Matrix<DefDense, T, 3, 3> C_C_x_answer({
        { 1.0F, 0.0F, 0.0F },
        { 0.0F, 1.0F, 0.0F },
        { 0.0F, 0.0F, 1.0F }
        });

    tester.expect_near(C_C_x.matrix.data, C_C_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolver solve Sparse and Sparse.");

    /* 部分的 左除算 */
    Matrix<DefDense, T, 4, 4> A_P({
        {1, 2, 3, 10},
        {5, 4, 6, 11},
        {9, 8, 7, 12},
        {13, 14, 15, 16}
        });
    Matrix<DefDiag, T, 4> B_P({ 1, 2, 3, 4 });
    Matrix<DefSparse, T, 4, 4,
        SparseAvailable<
        ColumnAvailable<true, false, false, true>,
        ColumnAvailable<true, false, true, false>,
        ColumnAvailable<false, true, true, true>,
        ColumnAvailable<false, true, false, true>>
        > C_P({ 1, 10, 3, 8, 2, 4, 11, 12, 13 });

    LinalgPartitionSolver_Type<decltype(A_P), decltype(A_P)> A_A_P_linalg_solver
        = make_LinalgPartitionSolver<decltype(A_P), decltype(A_P)>();

    A_A_P_linalg_solver.set_division_min(static_cast<T>(1.0e-10));
    A_A_P_linalg_solver.set_decay_rate(static_cast<T>(0));

    LinalgPartitionSolver_Type<decltype(A_P), decltype(A_P)> A_A_P_linalg_solver_copy
        = A_A_P_linalg_solver;
    LinalgPartitionSolver_Type<decltype(A_P), decltype(A_P)> A_A_P_linalg_solver_move
        = std::move(A_A_P_linalg_solver_copy);
    A_A_P_linalg_solver = A_A_P_linalg_solver_move;

    auto A_A_P_x = A_A_P_linalg_solver.solve(A_P, A_P, 3);

    Matrix<DefDense, T, 4, 4> A_A_P_x_answer({
        { 1.0F, 0.0F, 0.0F, 0.0F },
        { 0.0F, 1.0F, 0.0F, 0.0F },
        { 0.0F, 0.0F, 1.0F, 0.0F },
        { 0.0F, 0.0F, 0.0F, 0.0F }
        });

    tester.expect_near(A_A_P_x.matrix.data, A_A_P_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgPartitionSolver solve Dense and Dense.");

    A_A_P_x = A_A_P_linalg_solver.cold_solve(A_P, A_P, 3);

    tester.expect_near(A_A_P_x.matrix.data, A_A_P_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgPartitionSolver solve Dense and Dense cold solve.");

    static auto A_B_P_linalg_solver = make_LinalgPartitionSolver<decltype(A_P), decltype(B_P)>();

    auto A_B_P_x = A_B_P_linalg_solver.solve(A_P, B_P, 3);

    Matrix<DefDense, T, 4, 4> A_B_P_x_answer({
        {-6.66666667e-01F, 6.66666667e-01F, 0.0F, 0.0F},
        {6.33333333e-01F, -1.33333333F, 0.9F, 0.0F},
        {1.33333333e-01F, 6.66666667e-01F, -0.6F, 0.0F},
        {0.0F, 0.0F, 0.0F, 0.0F}
        });

    tester.expect_near(A_B_P_x.matrix.data, A_B_P_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgPartitionSolver solve Dense and Diag.");

    A_B_P_x = A_B_P_linalg_solver.cold_solve(A_P, B_P, 3);

    tester.expect_near(A_B_P_x.matrix.data, A_B_P_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgPartitionSolver solve Dense and Diag cold solve.");

    static auto A_C_P_linalg_solver = make_LinalgPartitionSolver<decltype(A_P), decltype(C_P)>();

    auto A_C_P_x = A_C_P_linalg_solver.solve(A_P, C_P, 3);

    Matrix<DefDense, T, 4, 4> A_C_P_x_answer({
        { 3.33333333e-01F, 0.0F, 2.66666667F, 0.0F},
        {-1.36666667F, 0.6F, -4.13333333F, 0.0F},
        {1.13333333F, -0.4F, 1.86666667F, 0.0F},
        {0.0F, 0.0F, 0.0F, 0.0F}
        });

    tester.expect_near(A_C_P_x.matrix.data, A_C_P_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgPartitionSolver solve Dense and Sparse.");

    A_C_P_x = A_C_P_linalg_solver.cold_solve(A_P, C_P, 3);

    tester.expect_near(A_C_P_x.matrix.data, A_C_P_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgPartitionSolver solve Dense and Sparse cold solve.");

    static auto B_A_P_linalg_solver = make_LinalgPartitionSolver<decltype(B_P), decltype(A_P)>();

    auto B_A_P_x = B_A_P_linalg_solver.solve(B_P, A_P, 3);

    Matrix<DefDense, T, 4, 4> B_A_P_x_answer({
        { 1.0F, 2.0F, 3.0F, 0.0F },
        { 2.5F, 2.0F, 3.0F, 0.0F },
        { 3.0F, 2.66666667F, 2.33333333F, 0.0F },
        { 0.0F, 0.0F, 0.0F, 0.0F }
        });

    tester.expect_near(B_A_P_x.matrix.data, B_A_P_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgPartitionSolver solve Diag and Dense.");

    B_A_P_x = B_A_P_linalg_solver.cold_solve(B_P, A_P, 3);

    tester.expect_near(B_A_P_x.matrix.data, B_A_P_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgPartitionSolver solve Diag and Dense cold solve.");

    static auto B_B_P_linalg_solver = make_LinalgPartitionSolver<decltype(B_P), decltype(B_P)>();

    auto B_B_P_x = B_B_P_linalg_solver.solve(B_P, B_P, 3);
    auto B_B_P_x_dense = B_B_P_x.create_dense();

    Matrix<DefDense, T, 4, 4> B_B_P_x_answer({
        { 1.0F, 0.0F, 0.0F, 0.0F },
        { 0.0F, 1.0F, 0.0F, 0.0F },
        { 0.0F, 0.0F, 1.0F, 0.0F },
        { 0.0F, 0.0F, 0.0F, 0.0F }
        });

    tester.expect_near(B_B_P_x_dense.matrix.data, B_B_P_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgPartitionSolver solve Diag and Diag.");

    static auto B_C_P_linalg_solver = make_LinalgPartitionSolver<decltype(B_P), decltype(C_P)>();

    auto B_C_P_x = B_C_P_linalg_solver.solve(B_P, C_P, 3);

    Matrix<DefDense, T, 4, 4> B_C_P_x_answer({
        { 1.0F, 0.0F, 0.0F, 0.0F },
        { 1.5F, 0.0F, 4.0F, 0.0F },
        { 0.0F, 0.66666667F, 1.33333333F, 0.0F },
        { 0.0F, 0.0F, 0.0F, 0.0F }
        });

    tester.expect_near(B_C_P_x.matrix.data, B_C_P_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgPartitionSolver solve Diag and Sparse.");

    B_C_P_x = B_C_P_linalg_solver.cold_solve(B_P, C_P, 3);

    tester.expect_near(B_C_P_x.matrix.data, B_C_P_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgPartitionSolver solve Diag and Sparse cold solve.");

    static auto C_A_P_linalg_solver = make_LinalgPartitionSolver<decltype(C_P), decltype(A_P)>();

    auto C_A_P_x = C_A_P_linalg_solver.solve(C_P, A_P, 3);

    Matrix<DefDense, T, 4, 4> C_A_P_x_answer({
        { 1.0F, 2.0F, 3.0F, 0.0F },
        { 4.0F, 4.5F, 4.25F, 0.0F },
        {0.25F, -0.25F, -0.375F, 0.0F },
        {0.0F, 0.0F, 0.0F, 0.0F }
        });

    tester.expect_near(C_A_P_x.matrix.data, C_A_P_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgPartitionSolver solve Sparse and Dense.");

    C_A_P_x = C_A_P_linalg_solver.cold_solve(C_P, A_P, 3);

    tester.expect_near(C_A_P_x.matrix.data, C_A_P_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgPartitionSolver solve Sparse and Dense cold solve.");

    static auto C_B_P_linalg_solver = make_LinalgPartitionSolver<decltype(C_P), decltype(B_P)>();

    auto C_B_P_x = C_B_P_linalg_solver.solve(C_P, B_P, 3);

    Matrix<DefDense, T, 4, 4> C_B_P_x_answer({
        { 1.0F, 0.0F, 0.0F, 0.0F },
        { 0.75F, -0.5F, 1.5F, 0.0F },
        { -0.375F, 0.25F, 0.0F, 0.0F },
        { 0.0F, 0.0F, 0.0F, 0.0F }
        });

    tester.expect_near(C_B_P_x.matrix.data, C_B_P_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgPartitionSolver solve Sparse and Diag.");

    C_B_P_x = C_B_P_linalg_solver.cold_solve(C_P, B_P, 3);

    tester.expect_near(C_B_P_x.matrix.data, C_B_P_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgPartitionSolver solve Sparse and Diag cold solve.");

    static auto C_C_P_linalg_solver = make_LinalgPartitionSolver<decltype(C_P), decltype(C_P)>();

    auto C_C_P_x = C_C_P_linalg_solver.solve(C_P, C_P, 3);

    Matrix<DefDense, T, 4, 4> C_C_P_x_answer({
        { 1.0F, 0.0F, 0.0F, 0.0F },
        { 0.0F, 1.0F, 0.0F, 0.0F },
        { 0.0F, 0.0F, 1.0F, 0.0F },
        { 0.0F, 0.0F, 0.0F, 0.0F }
        });

    tester.expect_near(C_C_P_x.matrix.data, C_C_P_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgPartitionSolver solve Sparse and Sparse.");

    C_C_P_x = C_C_P_linalg_solver.cold_solve(C_P, C_P, 3);

    tester.expect_near(C_C_P_x.matrix.data, C_C_P_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgPartitionSolver solve Sparse and Sparse cold solve.");


    /* 矩形　左除算 */
    Matrix<DefDense, T, 4, 3> AL({ {1, 2, 3}, {5, 4, 6}, {9, 8, 7}, {2, 2, 3} });
    Matrix<DefDiag, T, 4> BL({ 1, 2, 3, 4 });
    Matrix<DefSparse, T, 4, 3,
        SparseAvailable<
        ColumnAvailable<true, true, false>,
        ColumnAvailable<false, false, true>,
        ColumnAvailable<false, true, true>,
        ColumnAvailable<false, true, false>>
        >
        CL({ 1, 3, 2, 8, 4, 1 });

    static auto AL_AL_lstsq_solver = make_LinalgLstsqSolver<decltype(AL), decltype(AL)>();
    AL_AL_lstsq_solver.set_division_min(static_cast<T>(1.0e-10));
    AL_AL_lstsq_solver.set_decay_rate(static_cast<T>(0));

    auto AL_AL_x = AL_AL_lstsq_solver.solve(AL, AL);

    Matrix<DefDense, T, 3, 3> AL_AL_x_answer({
        { 1.0F, 0.0F, 0.0F },
        { 0.0F, 1.0F, 0.0F },
        { 0.0F, 0.0F, 1.0F }
        });

    tester.expect_near(AL_AL_x.matrix.data, AL_AL_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgLstsqSolver solve Dense and Dense.");

    static auto AL_BL_lstsq_solver = make_LinalgLstsqSolver<decltype(AL), decltype(BL)>();

    auto AL_BL_x = AL_BL_lstsq_solver.solve(AL, BL);

    Matrix<DefDense, T, 3, 4> AL_BL_x_answer({
        {-6.36363636e-01F, 7.27272727e-01F, 0.0F, -3.63636364e-01F },
        {6.36363636e-01F, -1.32727273e+00F, 0.9F, -3.63636364e-02F },
        {9.09090909e-02F, 5.81818182e-01F, -0.6F, 5.09090909e-01F }
        });

    tester.expect_near(AL_BL_x.matrix.data, AL_BL_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgLstsqSolver solve Dense and Diag.");

    static auto AL_CL_lstsq_solver = make_LinalgLstsqSolver<decltype(AL), decltype(CL)>();

    auto AL_CL_x = AL_CL_lstsq_solver.solve(AL, CL);

    Matrix<DefDense, T, 3, 3> AL_CL_x_answer({
        {-0.63636364F, -2.0F, 0.72727273F },
        { 0.63636364F, 4.3F, -0.12727273F },
        { 0.09090909F, -1.2F, -0.21818182F }
        });

    tester.expect_near(AL_CL_x.matrix.data, AL_CL_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgLstsqSolver solve Dense and Sparse.");

    static auto CL_AL_lstsq_solver = make_LinalgLstsqSolver<decltype(CL), decltype(AL)>();

    auto CL_AL_x = CL_AL_lstsq_solver.solve(CL, AL);

    Matrix<DefDense, T, 3, 3> CL_AL_x_answer({
        { 0.91304348F, 1.56521739F, 4.08695652F },
        { 0.02898551F, 0.14492754F, -0.36231884F },
        { 2.25362319F, 1.76811594F, 2.57971014F }
        });

    tester.expect_near(CL_AL_x.matrix.data, CL_AL_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgLstsqSolver solve Sparse and Dense.");

    LinalgLstsqSolver_Type<decltype(CL), decltype(CL)> CL_CL_lstsq_solver
        = make_LinalgLstsqSolver<decltype(CL), decltype(CL)>();

    LinalgLstsqSolver_Type<decltype(CL), decltype(CL)> CL_CL_lstsq_solver_copy = CL_CL_lstsq_solver;
    LinalgLstsqSolver_Type<decltype(CL), decltype(CL)> CL_CL_lstsq_solver_move = std::move(CL_CL_lstsq_solver_copy);
    CL_CL_lstsq_solver = CL_CL_lstsq_solver_move;

    auto CL_CL_x = CL_CL_lstsq_solver.solve(CL, CL);

    Matrix<DefDense, T, 3, 3> CL_CL_x_answer({
        { 1.0F, 0.0F, 0.0F },
        { 0.0F, 1.0F, 0.0F },
        { 0.0F, 0.0F, 1.0F }
        });

    tester.expect_near(CL_CL_x.matrix.data, CL_CL_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgLstsqSolver solve Sparse and Sparse.");

    /* 逆行列 */
    LinalgSolverInv_Type<decltype(A)> A_inv_solver
        = make_LinalgSolverInv<decltype(A)>();

    auto A_Inv = A_inv_solver.inv(A);

    LinalgSolverInv_Type<decltype(A)> A_inv_solver_copy = A_inv_solver;
    LinalgSolverInv_Type<decltype(A)> A_inv_solver_move = std::move(A_inv_solver_copy);
    A_inv_solver = A_inv_solver_move;

    Matrix<DefDense, T, 3, 3> A_Inv_answer({
        {-6.66666667e-01F, 3.33333333e-01F, 0.0F },
        {6.33333333e-01F, -6.66666667e-01F, 3.00000000e-01F },
        {1.33333333e-01F, 3.33333333e-01F, -0.2F }
        });

    tester.expect_near(A_Inv.matrix.data, A_Inv_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolver inv Dense.");

    static auto B_inv_solver = make_LinalgSolverInv<decltype(B)>();

    LinalgSolverInv_Type<decltype(B)> B_inv_solver_copy = B_inv_solver;
    LinalgSolverInv_Type<decltype(B)> B_inv_solver_move = std::move(B_inv_solver_copy);
    B_inv_solver = B_inv_solver_move;

    auto B_Inv = B_inv_solver.inv(B);
    B_Inv = B_inv_solver.get_answer();
    auto B_Inv_dense = B_Inv.create_dense();

    Matrix<DefDense, T, 3, 3> B_Inv_answer({
        {1.0F, 0.0F, 0.0F},
        {0.0F, 0.5F, 0.0F},
        {0.0F, 0.0F, 0.33333333F}
        });

    tester.expect_near(B_Inv_dense.matrix.data, B_Inv_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolver inv Diag.");

    static auto C_inv_solver = make_LinalgSolverInv<decltype(C)>();

    auto C_Inv = C_inv_solver.inv(C);

    Matrix<DefDense, T, 3, 3> Inv_answer({
        {1.0F, 0.0F, 0.0F},
        {0.75F, -0.25F, 0.5F},
        {-0.375F, 0.125F, 0}
        });

    tester.expect_near(C_Inv.matrix.data, Inv_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolver inv Sparse.");


    /* 逆行列 複素数 */
    Matrix<DefDense, Complex<T>, 3, 3> A_comp({ { 1, 2, 3 }, {5, 4, 6}, {9, 8, 7} });
    Matrix<DefDiag, Complex<T>, 3> B_comp({ 1, 2, 3 });
    Matrix<DefSparse, Complex<T>, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<true, false, true>,
        ColumnAvailable<false, true, true>>
        > C_comp({ 1, 3, 8, 2, 4 });

    static auto A_comp_inv_solver = make_LinalgSolverInv<decltype(A_comp)>();

    auto A_comp_Inv = A_comp_inv_solver.inv(A_comp);
    auto A_comp_Inv_real = A_comp_Inv.real();

    Matrix<DefDense, T, 3, 3> A_comp_Inv_answer_real({
        {-6.66666667e-01F, 3.33333333e-01F, 0.0F },
        {6.33333333e-01F, -6.66666667e-01F, 3.00000000e-01F },
        {1.33333333e-01F, 3.33333333e-01F, -0.2F }
        });

    tester.expect_near(A_comp_Inv_real.matrix.data,
        A_comp_Inv_answer_real.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolver inv Dense complex real.");

    auto A_comp_Inv_imag = A_comp_Inv.imag();

    Matrix<DefDense, T, 3, 3> A_comp_Inv_answer_imag({
        {0.0F, 0.0F, 0.0F},
        {0.0F, 0.0F, 0.0F},
        {0.0F, 0.0F, 0.0F}
        });

    tester.expect_near(A_comp_Inv_imag.matrix.data,
        A_comp_Inv_answer_imag.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolver inv Dense complex imag.");

    static auto B_comp_inv_solver = make_LinalgSolverInv<decltype(B_comp)>();

    auto B_comp_Inv = B_comp_inv_solver.inv(B_comp);
    auto B_comp_Inv_real = B_comp_Inv.real();

    Matrix<DefDiag, T, 3> B_comp_Inv_answer_real(
        { 1.0F, 0.5F, 0.33333333F }
    );

    tester.expect_near(B_comp_Inv_real.matrix.data,
        B_comp_Inv_answer_real.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolver inv Diag complex real.");

    auto B_comp_Inv_imag = B_comp_Inv.imag();

    Matrix<DefDiag, T, 3> B_comp_Inv_answer_imag(
        { 0.0F, 0.0F, 0.0F }
    );

    tester.expect_near(B_comp_Inv_imag.matrix.data,
        B_comp_Inv_answer_imag.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolver inv Diag complex imag.");

    auto C_comp_real = C_comp.real();
    auto C_comp_real_dense = C_comp_real.create_dense();

    Matrix<DefDense, T, 3, 3> C_comp_real_answer({
        {1.0F, 0.0F, 0.0F},
        {3.0F, 0.0F, 8.0F},
        {0.0F, 2.0F, 4.0F}
        });

    tester.expect_near(C_comp_real_dense.matrix.data, C_comp_real_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check SparseMatrix get real.");

    auto C_comp_imag = C_comp.imag();
    auto C_comp_imag_dense = C_comp_imag.create_dense();

    Matrix<DefDense, T, 3, 3> C_comp_imag_answer({
        {0.0F, 0.0F, 0.0F},
        {0.0F, 0.0F, 0.0F},
        {0.0F, 0.0F, 0.0F}
        });

    tester.expect_near(C_comp_imag_dense.matrix.data, C_comp_imag_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check SparseMatrix get imag.");

    static auto C_comp_inv_solver = make_LinalgSolverInv<decltype(C_comp)>();

    auto C_comp_Inv = C_comp_inv_solver.inv(C_comp);
    auto C_comp_Inv_real = C_comp_Inv.real();

    Matrix<DefDense, T, 3, 3> C_comp_Inv_answer_real({
        {1.0F, 0.0F, 0.0F},
        {0.75F, -0.25F, 0.5F},
        {-0.375F, 0.125F, 0.0F}
        });

    tester.expect_near(C_comp_Inv_real.matrix.data,
        C_comp_Inv_answer_real.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolver inv Sparse complex real.");

    auto C_comp_Inv_imag = C_comp_Inv.imag();

    Matrix<DefDense, T, 3, 3> C_comp_Inv_answer_imag({
        {0.0F, 0.0F, 0.0F},
        {0.0F, 0.0F, 0.0F},
        {0.0F, 0.0F, 0.0F}
        });

    tester.expect_near(C_comp_Inv_imag.matrix.data,
        C_comp_Inv_answer_imag.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolver inv Sparse complex imag.");


    /* スカラー左除算 */
    Matrix<DefDense, T, 1, 1> A_scalar({ { 2 } });
    Matrix<DefDiag, T, 1> B_scalar({ 3 });
    Matrix<DefSparse, T, 1, 1,
        SparseAvailable<
        ColumnAvailable<true>>
        > C_scalar({ 4 });

    auto A_scalar_linalg_solver = make_LinalgSolver<decltype(A_scalar), decltype(A_scalar)>();
    auto A_scalar_x = A_scalar_linalg_solver.solve(A_scalar, A_scalar);

    Matrix<DefDense, T, 1, 1> A_scalar_x_answer({
        { 1.0F }
        });

    tester.expect_near(A_scalar_x.matrix.data, A_scalar_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolver solve Dense and Dense scalar.");


    auto A_scalar_B_scalar_linalg_solver = make_LinalgSolver<decltype(A_scalar), decltype(B_scalar)>();
    auto A_scalar_B_scalar_x = A_scalar_B_scalar_linalg_solver.solve(A_scalar, B_scalar);

    Matrix<DefDense, T, 1, 1> A_scalar_B_scalar_x_answer({
        { 1.5F }
        });

    tester.expect_near(A_scalar_B_scalar_x.matrix.data, A_scalar_B_scalar_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolver solve Dense and Diag scalar.");

    auto A_scalar_C_scalar_linalg_solver = make_LinalgSolver<decltype(A_scalar), decltype(C_scalar)>();
    auto A_scalar_C_scalar_x = A_scalar_C_scalar_linalg_solver.solve(A_scalar, C_scalar);

    Matrix<DefDense, T, 1, 1> A_scalar_C_scalar_x_answer({
        { 2.0F }
        });

    tester.expect_near(A_scalar_C_scalar_x.matrix.data, A_scalar_C_scalar_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolver solve Dense and Sparse scalar.");

    auto B_scalar_A_scalar_linalg_solver = make_LinalgSolver<decltype(B_scalar), decltype(A_scalar)>();
    auto B_scalar_A_scalar_x = B_scalar_A_scalar_linalg_solver.solve(B_scalar, A_scalar);

    Matrix<DefDense, T, 1, 1> B_scalar_A_scalar_x_answer({
        { 0.666666667F }
        });

    tester.expect_near(B_scalar_A_scalar_x.matrix.data, B_scalar_A_scalar_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolver solve Diag and Dense scalar.");

    auto B_scalar_B_scalar_linalg_solver = make_LinalgSolver<decltype(B_scalar), decltype(B_scalar)>();
    auto B_scalar_B_scalar_x = B_scalar_B_scalar_linalg_solver.solve(B_scalar, B_scalar);
    auto B_scalar_B_scalar_x_dense = B_scalar_B_scalar_x.create_dense();

    Matrix<DefDense, T, 1, 1> B_scalar_B_scalar_x_answer({
        { 1.0F }
        });

    tester.expect_near(B_scalar_B_scalar_x_dense.matrix.data, B_scalar_B_scalar_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolver solve Diag and Diag scalar.");

    auto B_scalar_C_scalar_linalg_solver = make_LinalgSolver<decltype(B_scalar), decltype(C_scalar)>();
    auto B_scalar_C_scalar_x = B_scalar_C_scalar_linalg_solver.solve(B_scalar, C_scalar);

    Matrix<DefDense, T, 1, 1> B_scalar_C_scalar_x_answer({
        { 1.33333333F }
        });

    tester.expect_near(B_scalar_C_scalar_x.matrix.data, B_scalar_C_scalar_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolver solve Diag and Sparse scalar.");

    auto C_scalar_A_scalar_linalg_solver = make_LinalgSolver<decltype(C_scalar), decltype(A_scalar)>();
    auto C_scalar_A_scalar_x = C_scalar_A_scalar_linalg_solver.solve(C_scalar, A_scalar);

    Matrix<DefDense, T, 1, 1> C_scalar_A_scalar_x_answer({
        { 0.5F }
        });

    tester.expect_near(C_scalar_A_scalar_x.matrix.data, C_scalar_A_scalar_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolver solve Sparse and Dense scalar.");

    auto C_scalar_B_scalar_linalg_solver = make_LinalgSolver<decltype(C_scalar), decltype(B_scalar)>();
    auto C_scalar_B_scalar_x = C_scalar_B_scalar_linalg_solver.solve(C_scalar, B_scalar);

    Matrix<DefDense, T, 1, 1> C_scalar_B_scalar_x_answer({
        { 0.75F }
        });

    tester.expect_near(C_scalar_B_scalar_x.matrix.data, C_scalar_B_scalar_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolver solve Sparse and Diag scalar.");

    auto C_scalar_C_scalar_linalg_solver = make_LinalgSolver<decltype(C_scalar), decltype(C_scalar)>();
    auto C_scalar_C_scalar_x = C_scalar_C_scalar_linalg_solver.solve(C_scalar, C_scalar);

    Matrix<DefDense, T, 1, 1> C_scalar_C_scalar_x_answer({
        { 1.0F }
        });

    tester.expect_near(C_scalar_C_scalar_x.matrix.data, C_scalar_C_scalar_x_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolver solve Sparse and Sparse scalar.");

    /* 逆行列 スカラー */
    auto A_scalar_inv_solver = make_LinalgSolverInv<decltype(A_scalar)>();
    auto A_scalar_Inv = A_scalar_inv_solver.inv(A_scalar);

    Matrix<DefDense, T, 1, 1> A_scalar_Inv_answer({
        { 0.5F }
        });

    tester.expect_near(A_scalar_Inv.matrix.data, A_scalar_Inv_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolver inv Dense scalar.");

    auto B_scalar_inv_solver = make_LinalgSolverInv<decltype(B_scalar)>();
    auto B_scalar_Inv = B_scalar_inv_solver.inv(B_scalar);
    auto B_scalar_Inv_dense = B_scalar_Inv.create_dense();

    Matrix<DefDense, T, 1, 1> B_scalar_Inv_answer({
        { 0.333333333F }
        });

    tester.expect_near(B_scalar_Inv_dense.matrix.data, B_scalar_Inv_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolver inv Diag scalar.");

    auto C_scalar_inv_solver = make_LinalgSolverInv<decltype(C_scalar)>();
    auto C_scalar_Inv = C_scalar_inv_solver.inv(C_scalar);

    Matrix<DefDense, T, 1, 1> C_scalar_Inv_answer({
        { 0.25F }
        });

    tester.expect_near(C_scalar_Inv.matrix.data, C_scalar_Inv_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolver inv Sparse scalar.");


    tester.throw_error_if_test_failed();
}

template <typename T>
void CheckPythonNumpy<T>::check_python_numpy_concatenate(void) {
    using namespace PythonNumpy;

    MCAPTester<T> tester;

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-3);
    //const T NEAR_LIMIT_SOFT = 1.0e-2F;

    Matrix<DefDense, T, 3, 3> A({ { 1, 2, 3 }, {5, 4, 6}, {9, 8, 7} });
    Matrix<DefDiag, T, 3> B({ 1, 2, 3 });
    Matrix<DefSparse, T, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<true, false, true>,
        ColumnAvailable<false, true, true>>
        > C({ 1, 3, 8, 2, 4 });

    Matrix<DefDense, T, 4, 3> AL({ {1, 2, 3}, {5, 4, 6}, {9, 8, 7}, {2, 2, 3} });
    Matrix<DefDiag, T, 4> BL({ 1, 2, 3, 4 });
    Matrix<DefSparse, T, 4, 3,
        SparseAvailable<
        ColumnAvailable<true, true, false>,
        ColumnAvailable<false, false, true>,
        ColumnAvailable<false, true, true>,
        ColumnAvailable<false, true, false>>
        >
        CL({ 1, 3, 2, 8, 4, 1 });

    Matrix<DefSparse, T, 3, 3,
        SparseAvailableEmpty<3, 3>> Empty;
    Matrix<DefSparse, T, 4, 3,
        SparseAvailableEmpty<4, 3>> EmptyL;


    /* 結合 */
    auto test_vertical_concatenation = [&]() {
        Matrix<DefDense, T, 1, 1> a({ {1} });
        Matrix<DefDense, T, 1, 1> b({ {2} });
        Matrix<DefDense, T, 2, 1> aa({ {1}, {2} });
        Matrix<DefDense, T, 2, 1> bb({ {3}, {4} });

        auto a_v_b = concatenate_vertically(a, b);

        Matrix<DefDense, T, 2, 1> a_v_b_answer({
            {1},
            {2}
            });

        tester.expect_near(a_v_b.matrix.data, a_v_b_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate vertically Dense and Dense small, 1 1.");

        auto aa_v_b = concatenate_vertically(aa, b);

        Matrix<DefDense, T, 3, 1> aa_v_b_answer({
            {1},
            {2},
            {2}
            });

        tester.expect_near(aa_v_b.matrix.data, aa_v_b_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate vertically Dense and Dense small, 2 1.");

        auto a_v_bb = concatenate_vertically(a, bb);

        Matrix<DefDense, T, 3, 1> a_v_bb_answer({
            {1},
            {3},
            {4}
            });

        tester.expect_near(a_v_bb.matrix.data, a_v_bb_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate vertically Dense and Dense small, 1 2.");


        auto A_v_A = concatenate_vertically(A, A);
        ConcatenateVertically_Type<decltype(A), decltype(A)> A_v_A_t;
        A_v_A_t = A_v_A;

        Matrix<DefDense, T, 6, 3> A_v_A_answer({
            { 1, 2, 3 },
            { 5, 4, 6 },
            { 9, 8, 7 },
            { 1, 2, 3 },
            { 5, 4, 6 },
            { 9, 8, 7 }
            });

        tester.expect_near(A_v_A_t.matrix.data, A_v_A_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate vertically Dense and Dense.");

        update_vertically_concatenated_matrix(A_v_A, static_cast<T>(2) * A, A);

        Matrix<DefDense, T, 6, 3> A_v_A_answer_2({
            { 2, 4, 6 },
            { 10, 8, 12 },
            { 18, 16, 14 },
            { 1, 2, 3 },
            { 5, 4, 6 },
            { 9, 8, 7 }
            });

        tester.expect_near(A_v_A.matrix.data, A_v_A_answer_2.matrix.data, NEAR_LIMIT_STRICT,
            "check update vertically concatenated matrix Dense and Dense.");

        auto A_v_B = concatenate_vertically(A, B);
        ConcatenateVertically_Type<decltype(A), decltype(B)> A_v_B_t;
        A_v_B_t = A_v_B;
        auto A_v_B_t_dense = A_v_B_t.create_dense();

        Matrix<DefDense, T, 6, 3> A_v_B_answer({
            { 1, 2, 3 },
            { 5, 4, 6 },
            { 9, 8, 7 },
            { 1, 0, 0 },
            { 0, 2, 0 },
            { 0, 0, 3 }
            });

        tester.expect_near(A_v_B_t_dense.matrix.data, A_v_B_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate vertically Dense and Diag.");

        update_vertically_concatenated_matrix(A_v_B, A, static_cast<T>(2) * B);
        auto A_v_B_dense = A_v_B.create_dense();

        Matrix<DefDense, T, 6, 3> A_v_B_answer_2({
            { 1, 2, 3 },
            { 5, 4, 6 },
            { 9, 8, 7 },
            { 2, 0, 0 },
            { 0, 4, 0 },
            { 0, 0, 6 }
            });

        tester.expect_near(A_v_B_dense.matrix.data, A_v_B_answer_2.matrix.data, NEAR_LIMIT_STRICT,
            "check update vertically concatenated matrix Dense and Diag.");


        auto A_v_C = concatenate_vertically(A, C);
        ConcatenateVertically_Type<decltype(A), decltype(C)> A_v_C_t;
        A_v_C_t = A_v_C;
        auto A_v_C_t_dense = A_v_C_t.create_dense();

        Matrix<DefDense, T, 6, 3> A_v_C_answer({
            { 1, 2, 3 },
            { 5, 4, 6 },
            { 9, 8, 7 },
            { 1, 0, 0 },
            { 3, 0, 8 },
            { 0, 2, 4 }
            });

        tester.expect_near(A_v_C_t_dense.matrix.data, A_v_C_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate vertically Dense and Sparse.");

        update_vertically_concatenated_matrix(A_v_C, A, static_cast<T>(2) * C);
        auto A_v_C_dense = A_v_C.create_dense();

        Matrix<DefDense, T, 6, 3> A_v_C_answer_2({
            { 1, 2, 3 },
            { 5, 4, 6 },
            { 9, 8, 7 },
            { 2, 0, 0 },
            { 6, 0, 16 },
            { 0, 4, 8 }
            });

        tester.expect_near(A_v_C_dense.matrix.data, A_v_C_answer_2.matrix.data, NEAR_LIMIT_STRICT,
            "check update vertically concatenated matrix Dense and Sparse.");

        auto A_v_E = concatenate_vertically(A, Empty);
        ConcatenateVertically_Type<decltype(A), decltype(Empty)> A_v_E_t;
        A_v_E_t = A_v_E;
        auto A_v_E_t_dense = A_v_E_t.create_dense();

        Matrix<DefDense, T, 6, 3> A_v_E_answer({
            { 1, 2, 3 },
            { 5, 4, 6 },
            { 9, 8, 7 },
            { 0, 0, 0 },
            { 0, 0, 0 },
            { 0, 0, 0 }
            });

        tester.expect_near(A_v_E_t_dense.matrix.data, A_v_E_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate vertically Dense and Empty.");

        update_vertically_concatenated_matrix(A_v_E, static_cast<T>(2) * A, Empty);
        auto A_v_E_dense = A_v_E.create_dense();

        Matrix<DefDense, T, 6, 3> A_v_E_answer_2({
            { 2, 4, 6 },
            { 10, 8, 12 },
            { 18, 16, 14 },
            { 0, 0, 0 },
            { 0, 0, 0 },
            { 0, 0, 0 }
            });

        tester.expect_near(A_v_E_dense.matrix.data, A_v_E_answer_2.matrix.data, NEAR_LIMIT_STRICT,
            "check update vertically concatenated matrix Dense and Empty.");

        auto B_v_A = concatenate_vertically(B, A);
        ConcatenateVertically_Type<decltype(B), decltype(A)> B_v_A_t;
        B_v_A_t = B_v_A;
        auto B_v_A_t_dense = B_v_A_t.create_dense();

        Matrix<DefDense, T, 6, 3> B_v_A_answer({
            { 1, 0, 0 },
            { 0, 2, 0 },
            { 0, 0, 3 },
            { 1, 2, 3 },
            { 5, 4, 6 },
            { 9, 8, 7 }
            });

        tester.expect_near(B_v_A_t_dense.matrix.data, B_v_A_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate vertically Diag and Dense.");

        update_vertically_concatenated_matrix(B_v_A, static_cast<T>(2) * B, A);
        auto B_v_A_dense = B_v_A.create_dense();

        Matrix<DefDense, T, 6, 3> B_v_A_answer_2({
            { 2, 0, 0 },
            { 0, 4, 0 },
            { 0, 0, 6 },
            { 1, 2, 3 },
            { 5, 4, 6 },
            { 9, 8, 7 }
            });

        tester.expect_near(B_v_A_dense.matrix.data, B_v_A_answer_2.matrix.data, NEAR_LIMIT_STRICT,
            "check update vertically concatenated matrix Diag and Dense.");

        auto B_v_B = concatenate_vertically(B, B * static_cast<T>(2));
        ConcatenateVertically_Type<decltype(B), decltype(B)> B_v_B_t;
        B_v_B_t = B_v_B;
        auto B_v_B_t_dense = B_v_B_t.create_dense();

        Matrix<DefDense, T, 6, 3> B_v_B_answer({
            { 1, 0, 0 },
            { 0, 2, 0 },
            { 0, 0, 3 },
            { 2, 0, 0 },
            { 0, 4, 0 },
            { 0, 0, 6 }
            });

        tester.expect_near(B_v_B_t_dense.matrix.data, B_v_B_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate vertically Diag and Diag.");

        update_vertically_concatenated_matrix(B_v_B, static_cast<T>(2) * B, B);
        auto B_v_B_dense = B_v_B.create_dense();

        Matrix<DefDense, T, 6, 3> B_v_B_answer_2({
            { 2, 0, 0 },
            { 0, 4, 0 },
            { 0, 0, 6 },
            { 1, 0, 0 },
            { 0, 2, 0 },
            { 0, 0, 3 }
            });

        tester.expect_near(B_v_B_dense.matrix.data, B_v_B_answer_2.matrix.data, NEAR_LIMIT_STRICT,
            "check update vertically concatenated matrix Diag and Diag.");

        auto B_v_C = concatenate_vertically(B, C);
        ConcatenateVertically_Type<decltype(B), decltype(C)> B_v_C_t;
        B_v_C_t = B_v_C;
        auto B_v_C_t_dense = B_v_C_t.create_dense();

        Matrix<DefDense, T, 6, 3> B_v_C_answer({
            { 1, 0, 0 },
            { 0, 2, 0 },
            { 0, 0, 3 },
            { 1, 0, 0 },
            { 3, 0, 8 },
            { 0, 2, 4 }
            });

        tester.expect_near(B_v_C_t_dense.matrix.data, B_v_C_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate vertically Diag and Sparse.");

        update_vertically_concatenated_matrix(B_v_C, B, static_cast<T>(2) * C);
        auto B_v_C_dense = B_v_C.create_dense();

        Matrix<DefDense, T, 6, 3> B_v_C_answer_2({
            { 1, 0, 0 },
            { 0, 2, 0 },
            { 0, 0, 3 },
            { 2, 0, 0 },
            { 6, 0, 16 },
            { 0, 4, 8 }
            });

        tester.expect_near(B_v_C_dense.matrix.data, B_v_C_answer_2.matrix.data, NEAR_LIMIT_STRICT,
            "check update vertically concatenated matrix Diag and Sparse.");

        auto B_v_E = concatenate_vertically(B, Empty);
        auto B_v_E_dense = B_v_E.create_dense();

        Matrix<DefDense, T, 6, 3> B_v_E_answer({
            { 1, 0, 0 },
            { 0, 2, 0 },
            { 0, 0, 3 },
            { 0, 0, 0 },
            { 0, 0, 0 },
            { 0, 0, 0 }
            });

        tester.expect_near(B_v_E_dense.matrix.data, B_v_E_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate vertically Diag and Empty.");

        auto C_v_A = concatenate_vertically(C, A);
        ConcatenateVertically_Type<decltype(C), decltype(A)> C_v_A_t;
        C_v_A_t = C_v_A;
        auto C_v_A_t_dense = C_v_A.create_dense();

        Matrix<DefDense, T, 6, 3> C_v_A_answer({
            { 1, 0, 0 },
            { 3, 0, 8 },
            { 0, 2, 4 },
            { 1, 2, 3 },
            { 5, 4, 6 },
            { 9, 8, 7 },
            });

        tester.expect_near(C_v_A_t_dense.matrix.data, C_v_A_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate vertically Sparse and Dense.");

        update_vertically_concatenated_matrix(C_v_A, C, static_cast<T>(2) * A);
        auto C_v_A_dense = C_v_A.create_dense();

        Matrix<DefDense, T, 6, 3> C_v_A_answer_2({
            { 1, 0, 0 },
            { 3, 0, 8 },
            { 0, 2, 4 },
            { 2, 4, 6 },
            { 10, 8, 12 },
            { 18, 16, 14 }
            });

        tester.expect_near(C_v_A_dense.matrix.data, C_v_A_answer_2.matrix.data, NEAR_LIMIT_STRICT,
            "check update vertically concatenated matrix Sparse and Dense.");

        auto E_v_A = concatenate_vertically(Empty, A);
        auto E_v_A_dense = E_v_A.create_dense();

        Matrix<DefDense, T, 6, 3> E_v_A_answer({
            { 0, 0, 0 },
            { 0, 0, 0 },
            { 0, 0, 0 },
            { 1, 2, 3 },
            { 5, 4, 6 },
            { 9, 8, 7 }
            });

        tester.expect_near(E_v_A_dense.matrix.data, E_v_A_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate vertically Empty and Dense.");

        auto C_v_B = concatenate_vertically(C, B);
        ConcatenateVertically_Type<decltype(C), decltype(B)> C_v_B_t;
        C_v_B_t = C_v_B;
        auto C_v_B_t_dense = C_v_B.create_dense();

        Matrix<DefDense, T, 6, 3> C_v_B_answer({
            { 1, 0, 0 },
            { 3, 0, 8 },
            { 0, 2, 4 },
            { 1, 0, 0 },
            { 0, 2, 0 },
            { 0, 0, 3 }
            });

        tester.expect_near(C_v_B_t_dense.matrix.data, C_v_B_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate vertically Sparse and Diag.");

        update_vertically_concatenated_matrix(C_v_B, C, static_cast<T>(2) * B);
        auto C_v_B_dense = C_v_B.create_dense();

        Matrix<DefDense, T, 6, 3> C_v_B_answer_2({
            { 1, 0, 0 },
            { 3, 0, 8 },
            { 0, 2, 4 },
            { 2, 0, 0 },
            { 0, 4, 0 },
            { 0, 0, 6 }
            });

        tester.expect_near(C_v_B_dense.matrix.data, C_v_B_answer_2.matrix.data, NEAR_LIMIT_STRICT,
            "check update vertically concatenated matrix Sparse and Diag.");

        auto E_v_B = concatenate_vertically(Empty, B);
        auto E_v_B_dense = E_v_B.create_dense();

        Matrix<DefDense, T, 6, 3> E_v_B_answer({
            { 0, 0, 0 },
            { 0, 0, 0 },
            { 0, 0, 0 },
            { 1, 0, 0 },
            { 0, 2, 0 },
            { 0, 0, 3 }
            });

        tester.expect_near(E_v_B_dense.matrix.data, E_v_B_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate vertically Empty and Diag.");

        auto C_v_C = concatenate_vertically(C, C * static_cast<T>(2));
        ConcatenateVertically_Type<decltype(C), decltype(C)> C_v_C_t;
        C_v_C_t = C_v_C;
        auto C_v_C_t_dense = C_v_C.create_dense();

        Matrix<DefDense, T, 6, 3> C_v_C_answer({
        { 1, 0, 0 },
        { 3, 0, 8 },
        { 0, 2, 4 },
        { 2, 0, 0 },
        { 6, 0, 16 },
        { 0, 4, 8 }
            });

        tester.expect_near(C_v_C_t_dense.matrix.data, C_v_C_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate vertically Sparse and Sparse.");

        update_vertically_concatenated_matrix(C_v_C, static_cast<T>(2) * C, C);
        auto C_v_C_dense = C_v_C.create_dense();

        Matrix<DefDense, T, 6, 3> C_v_C_answer_2({
            { 2, 0, 0 },
            { 6, 0, 16 },
            { 0, 4, 8 },
            { 1, 0, 0 },
            { 3, 0, 8 },
            { 0, 2, 4 }
            });

        tester.expect_near(C_v_C_dense.matrix.data, C_v_C_answer_2.matrix.data, NEAR_LIMIT_STRICT,
            "check update vertically concatenated matrix Sparse and Sparse.");

        auto E_v_C = concatenate_vertically(Empty, C);
        auto E_v_C_dense = E_v_C.create_dense();

        Matrix<DefDense, T, 6, 3> E_v_C_answer({
            { 0, 0, 0 },
            { 0, 0, 0 },
            { 0, 0, 0 },
            { 1, 0, 0 },
            { 3, 0, 8 },
            { 0, 2, 4 }
            });

        tester.expect_near(E_v_C_dense.matrix.data, E_v_C_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate vertically Empty and Sparse.");

    };
    test_vertical_concatenation();

    auto test_horizontal_concatenation = [&]() {
        auto AL_h_AL = concatenate_horizontally(AL, AL);
        ConcatenateHorizontally_Type<decltype(AL), decltype(AL)> AL_h_AL_t;
        AL_h_AL_t = AL_h_AL;

        Matrix<DefDense, T, 4, 6> AL_h_AL_answer({
            {1, 2, 3, 1, 2, 3},
            {5, 4, 6, 5, 4, 6},
            {9, 8, 7, 9, 8, 7},
            {2, 2, 3, 2, 2, 3}
            });

        tester.expect_near(AL_h_AL_t.matrix.data, AL_h_AL_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate horizontally Dense and Dense.");

        update_horizontally_concatenated_matrix(AL_h_AL, static_cast<T>(2) * AL, AL);

        Matrix<DefDense, T, 4, 6> AL_h_AL_answer_2({
            {2, 4, 6, 1, 2, 3},
            {10, 8, 12, 5, 4, 6},
            {18, 16, 14, 9, 8, 7},
            {4, 4, 6, 2, 2, 3}
            });

        tester.expect_near(AL_h_AL.matrix.data, AL_h_AL_answer_2.matrix.data, NEAR_LIMIT_STRICT,
            "check update horizontally concatenated matrix Dense and Dense.");

        auto AL_h_BL = concatenate_horizontally(AL, BL);
        ConcatenateHorizontally_Type<decltype(AL), decltype(BL)> AL_h_BL_t;
        AL_h_BL_t = AL_h_BL;
        auto AL_h_BL_t_dense = AL_h_BL_t.create_dense();

        Matrix<DefDense, T, 4, 7> AL_h_BL_answer({
            {1, 2, 3, 1, 0, 0, 0},
            {5, 4, 6, 0, 2, 0, 0},
            {9, 8, 7, 0, 0, 3, 0},
            {2, 2, 3, 0, 0, 0, 4}
            });

        tester.expect_near(AL_h_BL_t_dense.matrix.data, AL_h_BL_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate horizontally Dense and Diag.");

        update_horizontally_concatenated_matrix(AL_h_BL, AL, static_cast<T>(2) * BL);
        auto AL_h_BL_dense = AL_h_BL.create_dense();

        Matrix<DefDense, T, 4, 7> AL_h_BL_answer_2({
            {1, 2, 3, 2, 0, 0, 0},
            {5, 4, 6, 0, 4, 0, 0},
            {9, 8, 7, 0, 0, 6, 0},
            {2, 2, 3, 0, 0, 0, 8}
            });

        tester.expect_near(AL_h_BL_dense.matrix.data, AL_h_BL_answer_2.matrix.data, NEAR_LIMIT_STRICT,
            "check update horizontally concatenated matrix Dense and Diag.");

        auto AL_h_CL = concatenate_horizontally(AL, CL);
        ConcatenateHorizontally_Type<decltype(AL), decltype(CL)> AL_h_CL_t;
        AL_h_CL_t = AL_h_CL;
        auto AL_h_CL_t_dense = AL_h_CL.create_dense();

        Matrix<DefDense, T, 4, 6> AL_h_CL_answer({
            {1, 2, 3, 1, 3, 0},
            {5, 4, 6, 0, 0, 2},
            {9, 8, 7, 0, 8, 4},
            {2, 2, 3, 0, 1, 0}
            });

        tester.expect_near(AL_h_CL_t_dense.matrix.data, AL_h_CL_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate horizontally Dense and Sparse.");

        update_horizontally_concatenated_matrix(AL_h_CL, AL, static_cast<T>(2) * CL);
        auto AL_h_CL_dense = AL_h_CL.create_dense();

        Matrix<DefDense, T, 4, 6> AL_h_CL_answer_2({
            {1, 2, 3, 2, 6, 0},
            {5, 4, 6, 0, 0, 4},
            {9, 8, 7, 0, 16, 8},
            {2, 2, 3, 0, 2, 0}
            });

        tester.expect_near(AL_h_CL_dense.matrix.data, AL_h_CL_answer_2.matrix.data, NEAR_LIMIT_STRICT,
            "check update horizontally concatenated matrix Dense and Sparse.");

        auto AL_h_EL = concatenate_horizontally(AL, EmptyL);
        auto AL_h_EL_dense = AL_h_EL.create_dense();

        Matrix<DefDense, T, 4, 6> AL_h_EL_answer({
            {1, 2, 3, 0, 0, 0},
            {5, 4, 6, 0, 0, 0},
            {9, 8, 7, 0, 0, 0},
            {2, 2, 3, 0, 0, 0}
            });

        tester.expect_near(AL_h_EL_dense.matrix.data, AL_h_EL_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate horizontally Dense and Empty.");

        auto BL_h_AL = concatenate_horizontally(BL, AL);
        ConcatenateHorizontally_Type<decltype(BL), decltype(AL)> BL_h_AL_t;
        BL_h_AL_t = BL_h_AL;
        auto BL_h_AL_t_dense = BL_h_AL.create_dense();

        Matrix<DefDense, T, 4, 7> BL_h_AL_answer({
            {1, 0, 0, 0, 1, 2, 3},
            {0, 2, 0, 0, 5, 4, 6},
            {0, 0, 3, 0, 9, 8, 7},
            {0, 0, 0, 4, 2, 2, 3}
            });

        tester.expect_near(BL_h_AL_t_dense.matrix.data, BL_h_AL_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate horizontally Diag and Dense.");

        update_horizontally_concatenated_matrix(BL_h_AL, static_cast<T>(2) * BL, AL);
        auto BL_h_AL_dense = BL_h_AL.create_dense();

        Matrix<DefDense, T, 4, 7> BL_h_AL_answer_2({
            {2, 0, 0, 0, 1, 2, 3},
            {0, 4, 0, 0, 5, 4, 6},
            {0, 0, 6, 0, 9, 8, 7},
            {0, 0, 0, 8, 2, 2, 3}
            });

        tester.expect_near(BL_h_AL_dense.matrix.data, BL_h_AL_answer_2.matrix.data, NEAR_LIMIT_STRICT,
            "check update horizontally concatenated matrix Diag and Dense.");

        auto BL_h_BL = concatenate_horizontally(BL, BL * static_cast<T>(2));
        ConcatenateHorizontally_Type<decltype(BL), decltype(BL)> BL_h_BL_t;
        BL_h_BL_t = BL_h_BL;
        auto BL_h_BL_t_dense = BL_h_BL.create_dense();

        Matrix<DefDense, T, 4, 8> BL_h_BL_answer({
            {1, 0, 0, 0, 2, 0, 0, 0},
            {0, 2, 0, 0, 0, 4, 0, 0},
            {0, 0, 3, 0, 0, 0, 6, 0},
            {0, 0, 0, 4, 0, 0, 0, 8}
            });

        tester.expect_near(BL_h_BL_t_dense.matrix.data, BL_h_BL_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate horizontally Diag and Diag.");

        update_horizontally_concatenated_matrix(BL_h_BL, static_cast<T>(2) * BL, BL);
        auto BL_h_BL_dense = BL_h_BL.create_dense();

        Matrix<DefDense, T, 4, 8> BL_h_BL_answer_2({
            {2, 0, 0, 0, 1, 0, 0, 0},
            {0, 4, 0, 0, 0, 2, 0, 0},
            {0, 0, 6, 0, 0, 0, 3, 0},
            {0, 0, 0, 8, 0, 0, 0, 4}
            });

        tester.expect_near(BL_h_BL_dense.matrix.data, BL_h_BL_answer_2.matrix.data, NEAR_LIMIT_STRICT,
            "check update horizontally concatenated matrix Diag and Diag.");

        auto BL_h_CL = concatenate_horizontally(BL, CL);
        ConcatenateHorizontally_Type<decltype(BL), decltype(CL)> BL_h_CL_t;
        BL_h_CL_t = BL_h_CL;
        auto BL_h_CL_t_dense = BL_h_CL.create_dense();

        Matrix<DefDense, T, 4, 7> BL_h_CL_answer({
            {1, 0, 0, 0, 1, 3, 0},
            {0, 2, 0, 0, 0, 0, 2},
            {0, 0, 3, 0, 0, 8, 4},
            {0, 0, 0, 4, 0, 1, 0}
            });

        tester.expect_near(BL_h_CL_t_dense.matrix.data, BL_h_CL_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate horizontally Diag and Sparse.");

        update_horizontally_concatenated_matrix(BL_h_CL, static_cast<T>(2) * BL, CL);
        auto BL_h_CL_dense = BL_h_CL.create_dense();

        Matrix<DefDense, T, 4, 7> BL_h_CL_answer_2({
            {2, 0, 0, 0, 1, 3, 0},
            {0, 4, 0, 0, 0, 0, 2},
            {0, 0, 6, 0, 0, 8, 4},
            {0, 0, 0, 8, 0, 1, 0}
            });

        tester.expect_near(BL_h_CL_dense.matrix.data, BL_h_CL_answer_2.matrix.data, NEAR_LIMIT_STRICT,
            "check update horizontally concatenated matrix Diag and Sparse.");

        auto BL_h_EL = concatenate_horizontally(BL, EmptyL);
        auto BL_h_EL_dense = BL_h_EL.create_dense();

        Matrix<DefDense, T, 4, 7> BL_h_EL_answer({
            {1, 0, 0, 0, 0, 0, 0},
            {0, 2, 0, 0, 0, 0, 0},
            {0, 0, 3, 0, 0, 0, 0},
            {0, 0, 0, 4, 0, 0, 0}
            });

        tester.expect_near(BL_h_EL_dense.matrix.data, BL_h_EL_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate horizontally Diag and Empty.");

        auto CL_h_AL = concatenate_horizontally(CL, AL);
        ConcatenateHorizontally_Type<decltype(CL), decltype(AL)> CL_h_AL_t;
        CL_h_AL_t = CL_h_AL;
        auto CL_h_AL_t_dense = CL_h_AL.create_dense();

        Matrix<DefDense, T, 4, 6> CL_h_AL_answer({
            {1, 3, 0, 1, 2, 3},
            {0, 0, 2, 5, 4, 6},
            {0, 8, 4, 9, 8, 7},
            {0, 1, 0, 2, 2, 3}
            });

        tester.expect_near(CL_h_AL_t_dense.matrix.data, CL_h_AL_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate horizontally Sparse and Dense.");

        update_horizontally_concatenated_matrix(CL_h_AL, CL, static_cast<T>(2) * AL);
        auto CL_h_AL_dense = CL_h_AL.create_dense();

        Matrix<DefDense, T, 4, 6> CL_h_AL_answer_2({
            {1, 3, 0, 2, 4, 6},
            {0, 0, 2, 10, 8, 12},
            {0, 8, 4, 18, 16, 14},
            {0, 1, 0, 4, 4, 6}
            });

        tester.expect_near(CL_h_AL_dense.matrix.data, CL_h_AL_answer_2.matrix.data, NEAR_LIMIT_STRICT,
            "check update horizontally concatenated matrix Sparse and Dense.");

        auto EL_h_AL = concatenate_horizontally(EmptyL, AL);
        auto EL_h_AL_dense = EL_h_AL.create_dense();

        Matrix<DefDense, T, 4, 6> EL_h_AL_answer({
            {0, 0, 0, 1, 2, 3},
            {0, 0, 0, 5, 4, 6},
            {0, 0, 0, 9, 8, 7},
            {0, 0, 0, 2, 2, 3}
            });

        tester.expect_near(EL_h_AL_dense.matrix.data, EL_h_AL_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate horizontally Empty and Dense.");

        auto CL_h_BL = concatenate_horizontally(CL, BL);
        ConcatenateHorizontally_Type<decltype(CL), decltype(BL)> CL_h_BL_t;
        CL_h_BL_t = CL_h_BL;
        auto CL_h_BL_t_dense = CL_h_BL.create_dense();

        Matrix<DefDense, T, 4, 7> CL_h_BL_answer({
            {1, 3, 0, 1, 0, 0, 0},
            {0, 0, 2, 0, 2, 0, 0},
            {0, 8, 4, 0, 0, 3, 0},
            {0, 1, 0, 0, 0, 0, 4}
            });

        tester.expect_near(CL_h_BL_t_dense.matrix.data, CL_h_BL_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate horizontally Sparse and Diag.");

        update_horizontally_concatenated_matrix(CL_h_BL, CL, static_cast<T>(2) * BL);
        auto CL_h_BL_dense = CL_h_BL.create_dense();

        Matrix<DefDense, T, 4, 7> CL_h_BL_answer_2({
            {1, 3, 0, 2, 0, 0, 0},
            {0, 0, 2, 0, 4, 0, 0},
            {0, 8, 4, 0, 0, 6, 0},
            {0, 1, 0, 0, 0, 0, 8}
            });

        tester.expect_near(CL_h_BL_dense.matrix.data, CL_h_BL_answer_2.matrix.data, NEAR_LIMIT_STRICT,
            "check update horizontally concatenated matrix Sparse and Diag.");

        auto EL_h_BL = concatenate_horizontally(EmptyL, BL);
        auto EL_h_BL_dense = EL_h_BL.create_dense();

        Matrix<DefDense, T, 4, 7> EL_h_BL_answer({
            {0, 0, 0, 1, 0, 0, 0},
            {0, 0, 0, 0, 2, 0, 0},
            {0, 0, 0, 0, 0, 3, 0},
            {0, 0, 0, 0, 0, 0, 4}
            });

        tester.expect_near(EL_h_BL_dense.matrix.data, EL_h_BL_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate horizontally Empty and Diag.");

        auto CL_h_CL = concatenate_horizontally(CL, CL);
        ConcatenateHorizontally_Type<decltype(CL), decltype(CL)> CL_h_CL_t;
        CL_h_CL_t = CL_h_CL;
        auto CL_h_CL_t_dense = CL_h_CL.create_dense();

        Matrix<DefDense, T, 4, 6> CL_h_CL_answer({
            {1, 3, 0, 1, 3, 0},
            {0, 0, 2, 0, 0, 2},
            {0, 8, 4, 0, 8, 4},
            {0, 1, 0, 0, 1, 0}
            });

        tester.expect_near(CL_h_CL_t_dense.matrix.data, CL_h_CL_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate horizontally Sparse and Sparse.");

        update_horizontally_concatenated_matrix(CL_h_CL, static_cast<T>(2) * CL, CL);
        auto CL_h_CL_dense = CL_h_CL.create_dense();

        Matrix<DefDense, T, 4, 6> CL_h_CL_answer_2({
            {2, 6, 0, 1, 3, 0},
            {0, 0, 4, 0, 0, 2},
            {0, 16, 8, 0, 8, 4},
            {0, 2, 0, 0, 1, 0}
            });

        tester.expect_near(CL_h_CL_dense.matrix.data, CL_h_CL_answer_2.matrix.data, NEAR_LIMIT_STRICT,
            "check update horizontally concatenated matrix Sparse and Sparse.");

        auto EL_h_CL = concatenate_horizontally(EmptyL, CL);
        auto EL_h_CL_dense = EL_h_CL.create_dense();

        Matrix<DefDense, T, 4, 6> EL_h_CL_answer({
            {0, 0, 0, 1, 3, 0},
            {0, 0, 0, 0, 0, 2},
            {0, 0, 0, 0, 8, 4},
            {0, 0, 0, 0, 1, 0}
            });

        tester.expect_near(EL_h_CL_dense.matrix.data, EL_h_CL_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate horizontally Empty and Sparse.");

    };
    test_horizontal_concatenation();

    auto test_block_and_tile_concatenation = [&]() {
        /* Block結合 */
        auto ABCE_block = concatenate_block_2x2(A, B, C, Empty);
        ConcatenateBlock2X2_Type<decltype(A), decltype(B), decltype(C), decltype(Empty)> ABCE_block_t;
        ABCE_block_t = ABCE_block;
        auto ABCE_block_t_dense = ABCE_block_t.create_dense();

        Matrix<DefDense, T, 6, 6> ABCE_block_answer({
            {1, 2, 3, 1, 0, 0},
            {5, 4, 6, 0, 2, 0},
            {9, 8, 7, 0, 0, 3},
            {1, 0, 0, 0, 0, 0},
            {3, 0, 8, 0, 0, 0},
            {0, 2, 4, 0, 0, 0}
            });

        tester.expect_near(ABCE_block_t_dense.matrix.data, ABCE_block_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate block Dense, Diag, Sparse and Empty, 2 x 2.");

        update_block_2x2_concatenated_matrix(ABCE_block, A, static_cast<T>(2) * B, C, Empty);
        auto ABCE_block_dense = ABCE_block.create_dense();

        Matrix<DefDense, T, 6, 6> ABCE_block_answer_2({
            {1, 2, 3, 2, 0, 0},
            {5, 4, 6, 0, 4, 0},
            {9, 8, 7, 0, 0, 6},
            {1, 0, 0, 0, 0, 0},
            {3, 0, 8, 0, 0, 0},
            {0, 2, 4, 0, 0, 0}
            });

        tester.expect_near(ABCE_block_dense.matrix.data, ABCE_block_answer_2.matrix.data, NEAR_LIMIT_STRICT,
            "check update block concatenated matrix Dense, Diag, Sparse and Empty.");


        auto ABCE_block_2 = concatenate_block<2, 2>(A, B, C, Empty);
        ConcatenateBlock_Type<2, 2, decltype(A), decltype(B), decltype(C), decltype(Empty)> ABCE_block_t_2;
        ABCE_block_t_2 = ABCE_block_2;
        auto ABCE_block_t_dense_2 = ABCE_block_t_2.create_dense();

        tester.expect_near(ABCE_block_t_dense_2.matrix.data, ABCE_block_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check concatenate block Dense, Diag, Sparse and Empty.");

        update_block_concatenated_matrix<2, 2>(ABCE_block_2, A, static_cast<T>(2) * B, C, Empty);

        auto ABCE_block_dense_2 = ABCE_block_2.create_dense();

        Matrix<DefDense, T, 6, 6> ABCE_block_answer_2_2({
            {1, 2, 3, 2, 0, 0},
            {5, 4, 6, 0, 4, 0},
            {9, 8, 7, 0, 0, 6},
            {1, 0, 0, 0, 0, 0},
            {3, 0, 8, 0, 0, 0},
            {0, 2, 4, 0, 0, 0}
            });

        tester.expect_near(ABCE_block_dense_2.matrix.data, ABCE_block_answer_2_2.matrix.data, NEAR_LIMIT_STRICT,
            "check update block concatenated matrix Dense, Diag, Sparse and Empty.");


        /* tile */
        Tile_Type<2, 3, decltype(C)> R = concatenate_tile<2, 3>(C);
        auto R_dense = R.create_dense();

        Matrix<DefDense, T, 6, 9> R_answer({
            {1, 0, 0, 1, 0, 0, 1, 0, 0},
            {3, 0, 8, 3, 0, 8, 3, 0, 8},
            {0, 2, 4, 0, 2, 4, 0, 2, 4},
            {1, 0, 0, 1, 0, 0, 1, 0, 0},
            {3, 0, 8, 3, 0, 8, 3, 0, 8},
            {0, 2, 4, 0, 2, 4, 0, 2, 4}
            });

        tester.expect_near(R_dense.matrix.data, R_answer.matrix.data, NEAR_LIMIT_STRICT,
            "check repmat Sparse.");


    };
    test_block_and_tile_concatenation();

    tester.throw_error_if_test_failed();
}

template <typename T>
void CheckPythonNumpy<T>::check_python_numpy_transpose(void) {
    using namespace PythonNumpy;

    MCAPTester<T> tester;

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-3);
    //const T NEAR_LIMIT_SOFT = 1.0e-2F;

    Matrix<DefDense, T, 3, 3> A({ { 1, 2, 3 }, {5, 4, 6}, {9, 8, 7} });
    Matrix<DefDiag, T, 3> B({ 1, 2, 3 });
    Matrix<DefSparse, T, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<true, false, true>,
        ColumnAvailable<false, true, true>>
        > C({ 1, 3, 8, 2, 4 });

    Matrix<DefDense, T, 4, 3> AL({ {1, 2, 3}, {5, 4, 6}, {9, 8, 7}, {2, 2, 3} });
    Matrix<DefDiag, T, 4> BL({ 1, 2, 3, 4 });
    Matrix<DefSparse, T, 4, 3,
        SparseAvailable<
        ColumnAvailable<true, true, false>,
        ColumnAvailable<false, false, true>,
        ColumnAvailable<false, true, true>,
        ColumnAvailable<false, true, false>>
        >
        CL({ 1, 3, 2, 8, 4, 1 });

    /* 転置 */
    Transpose_Type<decltype(A)> AT = A.transpose();

    Matrix<DefDense, T, 3, 3> AT_answer({
        {1, 5, 9},
        {2, 4, 8},
        {3, 6, 7}
        });

    tester.expect_near(AT.matrix.data, AT_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check transpose Dense.");

    Transpose_Type<decltype(CL)> CL_T = CL.transpose();
    auto CL_T_dense = CL_T.create_dense();

    Matrix<DefDense, T, 3, 4> CL_T_answer({
        {1, 0, 0, 0},
        {3, 0, 8, 1},
        {0, 2, 4, 0}
        });

    tester.expect_near(CL_T_dense.matrix.data, CL_T_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check transpose Sparse.");

    auto B_T = B.transpose();
    //std::cout << "B_T = ";
    //for (size_t i = 0; i < B_T.cols(); ++i) {
    //    std::cout << B_T.matrix[i] << " ";
    //}
    //std::cout << std::endl;
    //std::cout << std::endl;

    Matrix<DefDiag, T, 3> B_T_answer({ 1, 2, 3 });
    tester.expect_near(B_T.matrix.data, B_T_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check transpose Diag.");


    tester.throw_error_if_test_failed();
}

namespace SparseLUModeTests {

/** @brief Checks that an explicit traversal reaches the CSR solver even with loop macros enabled. */
template <PythonNumpy::SparseLUMode Mode, class A, class B, typename T>
void check_mode(MCAPTester<T> &tester, const A &a, const B &rhs,
                const B &expected, T tolerance) {
    using namespace PythonNumpy;
    auto solver = make_LinalgSolverLU<A, Mode>();
    using Solver = LinalgSolverLU_Type<A, Mode>;
    using Decomposition = typename Solver::Decomposition_Type;
    static_assert(std::is_same<decltype(solver), Solver>::value &&
        std::is_same<Solver, LinalgSolverLU<A, Mode>>::value,
        "The LU factory, alias and solver class must agree on the requested mode.");
    static_assert(Decomposition::mode == Mode, "Explicit sparse LU mode must take precedence.");

    const auto x = solver.solve_refined(a, rhs);
    tester.expect_near(solver.is_valid(), true, T(0), "Explicit sparse LU mode is valid.");
    tester.expect_near(x.matrix.data, expected.matrix.data, tolerance,
        "Explicit sparse LU mode refines both right-hand sides.");
    const auto lu = (solver.get_L() * solver.get_U()).create_dense();
    const auto pa = solver.get_P() * a;
    tester.expect_near(lu.matrix.data, pa.matrix.data, tolerance,
        "Explicit sparse LU mode preserves PA = LU after refinement.");
}

} // namespace SparseLUModeTests

template <typename T>
void CheckPythonNumpy<T>::check_python_numpy_lu(void) {
    using namespace PythonNumpy;

    MCAPTester<T> tester;

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-3);
    //const T NEAR_LIMIT_SOFT = 1.0e-2F;

    Matrix<DefDense, T, 3, 3> A({ { 1, 2, 3 }, {5, 4, 6}, {9, 8, 7} });
    Matrix<DefDiag, T, 3> B({ 1, 2, 3 });
    Matrix<DefSparse, T, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<true, false, true>,
        ColumnAvailable<false, true, true>>
        > C({ 1, 3, 8, 2, 4 });

    /* LU分解 */
    LinalgSolverLU_Type<decltype(A)> A_LU_solver = make_LinalgSolverLU<decltype(A)>();
    A_LU_solver.set_division_min(static_cast<T>(1.0e-10));
    A_LU_solver.solve(A);

    auto A_LU = A_LU_solver.get_L() * A_LU_solver.get_U();
    auto A_LU_dense = A_LU.create_dense();

    // The public permutation follows PA = LU.
    auto A_LU_answer = A_LU_solver.get_P() * A;

    tester.expect_near(A_LU_dense.matrix.data, A_LU_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolverLU L multiply U Dense.");


    T det_answer = 30;
    tester.expect_near(A_LU_solver.get_det(), det_answer, NEAR_LIMIT_STRICT,
        "check LinalgSolverLU det.");

    auto B_LU_solver = make_LinalgSolverLU<decltype(B)>();
    B_LU_solver.solve(B);

    auto B_LU = B_LU_solver.get_L() * B_LU_solver.get_U();
    auto B_LU_dense = B_LU.create_dense();

    Matrix<DefDense, T, 3, 3> B_LU_answer({
        {1, 0, 0},
        {0, 2, 0},
        {0, 0, 3}
        });

    tester.expect_near(B_LU_dense.matrix.data, B_LU_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolverLU L multiply U Diag.");

    // Sparse C requires two row swaps and produces fill-in during elimination.
    auto C_LU_solver = make_LinalgSolverLU<decltype(C)>();
    using Sparse = decltype(C);
    using AutoLU = LinalgSolverLU_Type<Sparse, SparseLUMode::Automatic>;
    static_assert(std::is_same<decltype(C_LU_solver), AutoLU>::value &&
        std::is_same<LinalgSolverLU<Sparse>, AutoLU>::value &&
        std::is_same<decltype(make_LinalgSolverLU<Sparse, SparseLUMode::Automatic>()), AutoLU>::value,
        "Omitting the sparse LU mode is equivalent to Automatic.");
#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_
    static_assert(AutoLU::Decomposition_Type::mode == SparseLUMode::Loop,
        "Automatic sparse LU follows the loop setting.");
#else
    static_assert(AutoLU::Decomposition_Type::mode == SparseLUMode::Pruned,
        "Automatic sparse LU prunes this small CSR pattern.");
#endif
    static_assert(std::is_same<typename decltype(C_LU_solver)::Decomposition_Type,
        Base::Matrix::CompiledSparseLU<decltype(C.matrix)>>::value,
        "A sparse solver must factor the original CSR storage.");
    static_assert(std::is_same<typename decltype(A_LU_solver)::Decomposition_Type,
        Base::Matrix::LUDecomposition<T, 3>>::value &&
        std::is_same<typename decltype(B_LU_solver)::Decomposition_Type,
        Base::Matrix::LUDecomposition<T, 3>>::value,
        "Dense and diagonal solvers retain compact dense LU.");

    C_LU_solver.solve(C);
    tester.expect_near(C_LU_solver.is_valid(), true, T(0), "Sparse LU is valid.");

    const auto C_L = C_LU_solver.get_L();
    const auto C_U = C_LU_solver.get_U();
    const auto C_LU = (C_L * C_U).create_dense();
    const auto permuted_C = C_LU_solver.get_P() * C;
    tester.expect_near(C_LU.matrix.data, permuted_C.matrix.data, NEAR_LIMIT_STRICT,
        "Sparse LU satisfies P C = L U.");
    tester.expect_near(C_LU_solver.get_det(), T(-16), NEAR_LIMIT_STRICT,
        "Sparse LU determinant.");

    C_LU_solver.set_division_min(T(4));
    C_LU_solver.solve(C);
    tester.expect_near(C_LU_solver.is_singular(), true, T(0),
        "Sparse LU rejects a pivot below the configured threshold.");
    tester.expect_near(C_LU_solver.get_det(), T(0), T(0),
        "A failed sparse LU clears the previous determinant.");

    // The same solver still accepts diagonal and unrestricted dense inputs.
    C_LU_solver.solve(B);
    tester.expect_near(C_LU_solver.get_det(), T(6), NEAR_LIMIT_STRICT,
        "Diagonal input restores the default pivot threshold.");
    C_LU_solver.solve(A);
    const auto dense_LU = (C_LU_solver.get_L() * C_LU_solver.get_U()).create_dense();
    tester.expect_near(dense_LU.matrix.data, A_LU_answer.matrix.data, NEAR_LIMIT_STRICT,
        "A sparse solver uses all coefficients of a dense input.");

    // Changing a stored value changes the pivot without changing the CSR type.
    const decltype(C) C_second({ 6, 3, 8, 2, 4 });
    C_LU_solver.solve(C_second);
    const auto order = C_LU_solver.get_pivot_indices();
    tester.expect_near(order[0] == 0 && order[1] == 2 && order[2] == 1, true, T(0),
        "A second sparse input selects a different pivot.");
    tester.expect_near(C_LU_solver.get_det(), T(-96), NEAR_LIMIT_STRICT,
        "Sparse factorization clears previous fill-in.");
    const auto saved_LU = (C_L * C_U).create_dense();
    tester.expect_near(saved_LU.matrix.data, permuted_C.matrix.data, NEAR_LIMIT_STRICT,
        "Public sparse factors retain their values across calls to solve.");

    const Matrix<DefSparse, T, 3, 3, DenseAvailable<3, 3>> full_pattern(A);
    A_LU_solver.solve(full_pattern);
    tester.expect_near(A_LU_solver.get_det(), det_answer, NEAR_LIMIT_STRICT,
        "A dense solver still accepts a compatible sparse input.");

    // Each right-hand side uses the same factors and the original row order.
    const Matrix<DefDense, T, 3, 2> X({ { 1, -2 }, { 2, 1 }, { 3, 4 } });
    const auto AX = A * X;
    const auto CX = C * X;
    SparseLUModeTests::check_mode<SparseLUMode::Loop>(tester, C, CX, X, NEAR_LIMIT_STRICT);
    SparseLUModeTests::check_mode<SparseLUMode::Fixed>(tester, C, CX, X, NEAR_LIMIT_STRICT);
    SparseLUModeTests::check_mode<SparseLUMode::Pruned>(tester, C, CX, X, NEAR_LIMIT_STRICT);
    SparseLUModeTests::check_mode<SparseLUMode::Shared>(tester, C, CX, X, NEAR_LIMIT_STRICT);
    const auto refined = C_LU_solver.solve_refined(C, CX);
    tester.expect_near(refined.matrix.data, X.matrix.data, NEAR_LIMIT_STRICT,
        "Sparse LU refines both right-hand sides.");
    tester.expect_near(C_LU_solver.get_det(), T(-16), NEAR_LIMIT_STRICT,
        "Refinement retains the pivoted factors of the original matrix.");
    const auto fixed = C_LU_solver.template solve_refined<3, double>(C, CX);
    const auto runtime = C_LU_solver.template solve_refined<double>(C, CX, 3);
    tester.expect_near(fixed.matrix.data, runtime.matrix.data, T(0),
        "Fixed and runtime counts agree with wider residuals.");
    tester.expect_near(A_LU_solver.solve_refined(A, AX).matrix.data, X.matrix.data,
        NEAR_LIMIT_STRICT, "Dense LU refines multiple columns.");
    tester.expect_near(B_LU_solver.solve_refined(B, B * X).matrix.data, X.matrix.data,
        NEAR_LIMIT_STRICT, "Diagonal LU refines multiple columns.");
    tester.expect_near(C_LU_solver.solve_refined(A, AX).matrix.data, X.matrix.data,
        NEAR_LIMIT_STRICT, "Dense residuals use all entries on a sparse solver.");
    tester.expect_near(A_LU_solver.solve_refined(full_pattern, AX).matrix.data,
        X.matrix.data, NEAR_LIMIT_STRICT, "Dense solver accepts a compatible CSR input.");

    const Matrix<DefDense, T, 3, 1> b({ { 1 }, { 27 }, { 16 } });
    const auto rhs = b.matrix.get_row(0);
    // This system has non-exact quotients and changes after each pass.
    Base::Matrix::LUDecomposition<T, 3> reference;
    const auto initial = reference.solve(A.matrix, rhs);
    tester.expect_near(A_LU_solver.template solve_refined<0>(A, rhs).data, initial.data,
        T(0), "Zero corrections return the initial solution.");
    tester.expect_near(A_LU_solver.solve_refined(A, b).matrix.data[0],
        reference.refine(A.matrix, rhs, initial, 2).data, T(0),
        "The default correction count is two.");
    C_LU_solver.set_division_min(T(4));
    const auto failed = C_LU_solver.solve_refined(C, b);
    tester.expect_near(C_LU_solver.is_singular(), true, T(0),
        "Refined solve respects the pivot threshold.");
    tester.expect_near(failed.matrix.data, decltype(b)().matrix.data, T(0),
        "Failed factorization returns zero without refining.");

    tester.throw_error_if_test_failed();
}

template<typename T>
void CheckPythonNumpy<T>::check_python_numpy_cholesky(void) {
    using namespace PythonNumpy;

    MCAPTester<T> tester;

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-3);
    //const T NEAR_LIMIT_SOFT = 1.0e-2F;

    Matrix<DefDiag, T, 3> B({ 1, 2, 3 });
    Matrix<DefDense, T, 3, 3> K({
        {10, 1, 2},
        {1, 20, 4},
        {2, 4, 30}
        });
    Matrix<DefSparse, T, 3, 3, SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<false, true, true>,
        ColumnAvailable<false, true, true>>
        >K_s({ 1, 8, 3, 3, 4 });

    /* コレスキー分解 */
    LinalgSolverCholesky_Type<decltype(K)> Chol_solver;
    Chol_solver.set_division_min(static_cast<T>(1.0e-10));
    Chol_solver = make_LinalgSolverCholesky<decltype(K)>();

    LinalgSolverCholesky_Type<decltype(K)> Chol_solver_copy = Chol_solver;
    LinalgSolverCholesky_Type<decltype(K)> Chol_solver_move = std::move(Chol_solver_copy);
    Chol_solver = std::move(Chol_solver_move);

    auto A_ch = Chol_solver.solve(K);
    auto A_ch_dense = A_ch.create_dense();

    Matrix<DefDense, T, 3, 3> A_ch_answer({
        {3.16228F, 0.316228F, 0.632456F},
        {0, 4.46094F, 0.851838F},
        {0, 0, 5.37349F}
        });
    tester.expect_near(A_ch_dense.matrix.data, A_ch_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolverCholesky solve Dense.");

    /* ゼロフラグの確認 */
    auto Zeros = make_DenseMatrixZeros<T, 3, 3>();

    static auto Chol_solver_zero = make_LinalgSolverCholesky<decltype(Zeros)>();
    auto Zeros_ch = Chol_solver_zero.solve(Zeros);
    auto Zeros_ch_dense = Zeros_ch.create_dense();

    Matrix<DefDense, T, 3, 3> Zeros_ch_answer({
        {0, 0, 0},
        {0, 0, 0},
        {0, 0, 0}
        });

    tester.expect_near(Zeros_ch_dense.matrix.data, Zeros_ch_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolverCholesky solve Dense Zero.");

    bool zero_div_flag = Chol_solver_zero.get_zero_div_flag();

    tester.expect_near(zero_div_flag, true, 0,
        "check LinalgSolverCholesky zero_div_flag.");

    /* コレスキー分解　対角 */
    LinalgSolverCholesky_Type<decltype(B)> Chol_solver_B;
    Chol_solver_B = make_LinalgSolverCholesky<decltype(B)>();

    auto B_ch = Chol_solver_B.solve(B);
    auto B_ch_dense = B_ch.create_dense();

    Matrix<DefDense, T, 3, 3> B_ch_answer({
        {1.0F, 0.0F, 0.0F},
        {0.0F, 1.41421356F, 0.0F},
        {0.0F, 0.0F, 1.73205081F}
        });

    tester.expect_near(B_ch_dense.matrix.data, B_ch_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolverCholesky solve Diag.");

    /* コレスキー分解 スパース */
    LinalgSolverCholesky_Type<decltype(K_s)> Chol_solver_s;
    Chol_solver_s = make_LinalgSolverCholesky<decltype(K_s)>();

    auto K_s_ch = Chol_solver_s.solve(K_s);
    auto K_s_ch_dense = K_s_ch.create_dense();

    Matrix<DefDense, T, 3, 3> K_s_ch_answer({
        {1.0F, 0.0F, 0.0F},
        {0.0F, 2.82842712F, 1.06066017F},
        {0.0F, 0.0F, 1.6955825F}
        });

    tester.expect_near(K_s_ch_dense.matrix.data, K_s_ch_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolverCholesky solve Sparse.");


    tester.throw_error_if_test_failed();
}


template<typename T>
void CheckPythonNumpy<T>::check_python_numpy_transpose_operation(void) {
    using namespace PythonNumpy;

    MCAPTester<T> tester;

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-3);
    //const T NEAR_LIMIT_SOFT = 1.0e-2F;

    Matrix<DefDense, T, 3, 3> A({ { 1, 2, 3 }, {5, 4, 6}, {9, 8, 7} });
    Matrix<DefDiag, T, 3> B({ 1, 2, 3 });
    Matrix<DefSparse, T, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<true, false, true>,
        ColumnAvailable<false, true, true>>
        > C({ 1, 3, 8, 2, 4 });


    /* 転置積 */
    A_mul_BTranspose_Type<decltype(A), decltype(A)> A_At
        = A_mul_BTranspose(A, A);

    Matrix<DefDense, T, 3, 3> A_At_answer({
        {14, 31, 46},
        {31, 77, 119},
        {46, 119, 194}
        });

    tester.expect_near(A_At.matrix.data, A_At_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check A_mul_BTranspose Dense and Dense.");

    auto A_Bt = A_mul_BTranspose(A, B);

    Matrix<DefDense, T, 3, 3> A_Bt_answer({
        {1, 4, 9},
        {5, 8, 18},
        {9, 16, 21}
        });

    tester.expect_near(A_Bt.matrix.data, A_Bt_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check A_mul_BTranspose Dense and Diag.");

    auto A_Ct = A_mul_BTranspose(A, C);

    Matrix<DefDense, T, 3, 3> A_Ct_answer({
        {1, 27, 16},
        {5, 63, 32},
        {9, 83, 44}
        });

    tester.expect_near(A_Ct.matrix.data, A_Ct_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check A_mul_BTranspose Dense and Sparse.");

    auto B_At = A_mul_BTranspose(B, A);

    Matrix<DefDense, T, 3, 3> B_At_answer({
        {1, 5, 9},
        {4, 8, 16},
        {9, 18, 21}
        });

    tester.expect_near(B_At.matrix.data, B_At_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check A_mul_BTranspose Diag and Dense.");

    auto B_Bt = A_mul_BTranspose(B, B);
    auto B_Bt_dense = B_Bt.create_dense();

    Matrix<DefDense, T, 3, 3> B_Bt_answer({
        {1, 0, 0},
        {0, 4, 0},
        {0, 0, 9}
        });

    tester.expect_near(B_Bt_dense.matrix.data, B_Bt_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check A_mul_BTranspose Diag and Diag.");

    auto B_Ct = A_mul_BTranspose(B, C);
    auto B_Ct_dense = B_Ct.create_dense();

    Matrix<DefDense, T, 3, 3> B_Ct_answer({
        {1, 3, 0},
        {0, 0, 4},
        {0, 24, 12}
        });

    tester.expect_near(B_Ct_dense.matrix.data, B_Ct_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check A_mul_BTranspose Diag and Sparse.");

    auto C_At = A_mul_BTranspose(C, A);

    Matrix<DefDense, T, 3, 3> C_At_answer({
        {1, 5, 9},
        {27, 63, 83},
        {16, 32, 44}
        });

    tester.expect_near(C_At.matrix.data, C_At_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check A_mul_BTranspose Sparse and Dense.");

    auto C_Bt = A_mul_BTranspose(C, B);
    auto C_Bt_dense = C_Bt.create_dense();

    Matrix<DefDense, T, 3, 3> C_Bt_answer({
        {1, 0, 0},
        {3, 0, 24},
        {0, 4, 12}
        });

    tester.expect_near(C_Bt_dense.matrix.data, C_Bt_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check A_mul_BTranspose Sparse and Diag.");

    A_mul_BTranspose_Type<decltype(C), decltype(C)> C_Ct
        = A_mul_BTranspose(C, C);
    auto C_Ct_dense = C_Ct.create_dense();

    Matrix<DefDense, T, 3, 3> C_Ct_answer({
        {1, 3, 0},
        {3, 73, 32},
        {0, 32, 20}
        });

    tester.expect_near(C_Ct_dense.matrix.data, C_Ct_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check A_mul_BTranspose Sparse and Sparse.");

    ATranspose_mul_B_Type<decltype(A), decltype(A)> At_A
        = ATranspose_mul_B(A, A);

    Matrix<DefDense, T, 3, 3> At_A_answer({
        {107, 94, 96},
        {94, 84, 86},
        {96, 86, 94}
        });

    tester.expect_near(At_A.matrix.data, At_A_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check ATranspose_mul_B Dense and Dense.");

    auto At_B = ATranspose_mul_B(A, B);

    Matrix<DefDense, T, 3, 3> At_B_answer({
        {1, 10, 27},
        {2, 8, 24},
        {3, 12, 21}
        });

    tester.expect_near(At_B.matrix.data, At_B_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check ATranspose_mul_B Dense and Diag.");

    auto At_C = ATranspose_mul_B(A, C);

    Matrix<DefDense, T, 3, 3> At_C_answer({
        {16, 18, 76},
        {14, 16, 64},
        {21, 14, 76}
        });

    tester.expect_near(At_C.matrix.data, At_C_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check ATranspose_mul_B Dense and Sparse.");

    auto Bt_A = ATranspose_mul_B(B, A);

    Matrix<DefDense, T, 3, 3> Bt_A_answer({
        {1, 2, 3},
        {10, 8, 12},
        {27, 24, 21}
        });

    tester.expect_near(Bt_A.matrix.data, Bt_A_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check ATranspose_mul_B Diag and Dense.");

    auto Bt_B = ATranspose_mul_B(B, B);
    auto Bt_B_dense = Bt_B.create_dense();

    Matrix<DefDense, T, 3, 3> Bt_B_answer({
        {1, 0, 0},
        {0, 4, 0},
        {0, 0, 9}
        });

    tester.expect_near(Bt_B_dense.matrix.data, Bt_B_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check ATranspose_mul_B Diag and Diag.");

    auto Bt_C = ATranspose_mul_B(B, C);
    auto Bt_C_dense = Bt_C.create_dense();

    Matrix<DefDense, T, 3, 3> Bt_C_answer({
        {1, 0, 0},
        {6, 0, 16},
        {0, 6, 12}
        });

    tester.expect_near(Bt_C_dense.matrix.data, Bt_C_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check ATranspose_mul_B Diag and Sparse.");

    auto Ct_A = ATranspose_mul_B(C, A);

    Matrix<DefDense, T, 3, 3> Ct_A_answer({
        {16, 14, 21},
        {18, 16, 14},
        {76, 64, 76}
        });

    tester.expect_near(Ct_A.matrix.data, Ct_A_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check ATranspose_mul_B Sparse and Dense.");

    auto Ct_B = ATranspose_mul_B(C, B);
    auto Ct_B_dense = Ct_B.create_dense();

    Matrix<DefDense, T, 3, 3> Ct_B_answer({
        {1, 6, 0},
        {0, 0, 6},
        {0, 16, 12}
        });

    tester.expect_near(Ct_B_dense.matrix.data, Ct_B_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check ATranspose_mul_B Sparse and Diag.");

    ATranspose_mul_B_Type<decltype(C), decltype(C)> Ct_C
        = ATranspose_mul_B(C, C);
    auto Ct_C_dense = Ct_C.create_dense();

    Matrix<DefDense, T, 3, 3> Ct_C_answer({
        {10, 0, 24},
        {0, 4, 8},
        {24, 8, 80}
        });

    tester.expect_near(Ct_C_dense.matrix.data, Ct_C_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check ATranspose_mul_B Sparse and Sparse.");

    /* 転置積 矩形行列 */
    using Ak_S = DenseAvailable<3, 2>;
    Matrix<DefSparse, T, 3, 2, Ak_S> Ak_sparse({ 4, 10, 5, 18, 6, 23 });

    Matrix<DefDense, T, 3, 1> Bk({ {1}, {2}, {3} });

    auto Ak_T_mul_Bk = ATranspose_mul_B(Ak_sparse, Bk);

    Matrix<DefDense, T, 2, 1> Ak_T_mul_Bk_answer({
        {32},
        {115}
        });

    tester.expect_near(Ak_T_mul_Bk.matrix.data, Ak_T_mul_Bk_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check ATranspose_mul_B Sparse and Dense, 3 x 2 rectangular.");

    Matrix<DefDense, T, 1, 2> Bl({ { 1, 2 } });

    auto Bl_mul_Ak_T = A_mul_BTranspose(Bl, Ak_sparse);

    Matrix<DefDense, T, 1, 3> Bl_mul_Ak_T_answer({
        {24, 41, 52}
        });

    tester.expect_near(Bl_mul_Ak_T.matrix.data, Bl_mul_Ak_T_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check A_mul_BTranspose Dense and Sparse, 3 x 2 rectangular.");


    tester.throw_error_if_test_failed();
}

template<typename T>
void CheckPythonNumpy<T>::check_python_numpy_qr(void) {
    using namespace PythonNumpy;

    MCAPTester<T> tester;

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-3);
    //const T NEAR_LIMIT_SOFT = 1.0e-2F;

    Matrix<DefDense, T, 3, 3> A({ { 1, 2, 3 }, {5, 4, 6}, {9, 8, 7} });
    Matrix<DefDiag, T, 3> B({ 1, 2, 3 });
    Matrix<DefSparse, T, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<true, false, true>,
        ColumnAvailable<false, true, true>>
        > C({ 1, 3, 8, 2, 4 });


    /* QR分解 */
    LinalgSolverQR_Type<decltype(A)> QR_solver_dense = make_LinalgSolverQR<decltype(A)>();
    QR_solver_dense.set_division_min(static_cast<T>(1.0e-10));
    QR_solver_dense.solve(A);

    LinalgSolverQR_Type<decltype(A)> QR_solver_dense_copy = QR_solver_dense;
    LinalgSolverQR_Type<decltype(A)> QR_solver_dense_move = std::move(QR_solver_dense_copy);
    QR_solver_dense = QR_solver_dense_move;

    auto Q = QR_solver_dense.get_Q();
    auto R = QR_solver_dense.get_R();
    auto R_dense = R.create_dense();

    Matrix<DefDense, T, 3, 3> R_answer({
        { -10.34408043F, -9.087323F, -9.28067029F},
        {0.0F, 1.19187279F, 1.39574577F},
        {0.0F, 0.0F, -2.43332132F}
        });

    tester.expect_near(R_dense.matrix.data, R_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolverQR R Dense.");

    auto QR_result = Q * R;

    Matrix<DefDense, T, 3, 3> QR_result_answer({
        {1, 2, 3},
        {5, 4, 6},
        {9, 8, 7}
        });

    tester.expect_near(QR_result.matrix.data, QR_result_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolverQR Q multiply R Dense.");

    LinalgSolverQR_Type<decltype(B)> QR_solver_diag = make_LinalgSolverQR<decltype(B)>();
    QR_solver_diag.solve(B);

    LinalgSolverQR_Type<decltype(B)> QR_solver_diag_copy = QR_solver_diag;
    LinalgSolverQR_Type<decltype(B)> QR_solver_diag_move = std::move(QR_solver_diag_copy);
    QR_solver_diag = QR_solver_diag_move;

    auto R_diag = QR_solver_diag.get_R();
    auto R_diag_dense = R_diag.create_dense();

    Matrix<DefDense, T, 3, 3> R_diag_answer({
        {1, 0, 0},
        {0, 2, 0},
        {0, 0, 3}
        });

    tester.expect_near(R_diag_dense.matrix.data, R_diag_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolverQR R Diag.");

    LinalgSolverQR_Type<decltype(C)> QR_solver_sparse = make_LinalgSolverQR<decltype(C)>();
    QR_solver_sparse.set_division_min(static_cast<T>(1.0e-10));

    LinalgSolverQR_Type<decltype(C)> QR_solver_sparse_copy = QR_solver_sparse;
    LinalgSolverQR_Type<decltype(C)> QR_solver_sparse_move = std::move(QR_solver_sparse_copy);
    QR_solver_sparse = QR_solver_sparse_move;

    QR_solver_sparse.solve(C);
    auto C_QR = QR_solver_sparse.get_Q() * QR_solver_sparse.get_R();

    Matrix<DefDense, T, 3, 3> C_QR_answer({
        {1, 0, 0},
        {3, 0, 8},
        {0, 2, 4}
        });

    tester.expect_near(C_QR.matrix.data, C_QR_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolverQR Q multiply R.");

    T division_min = static_cast<T>(1.0e-10);

    /* 後退代入 */
    Matrix<DefDense, T, 3, 4> A_2({
        {1, 2, 3, 10},
        {5, 4, 6, 11},
        {9, 8, 7, 12}
        });

    Matrix<DefDense, T, 3, 4> R_1_A_2 = QR_solver_dense.backward_substitution(A_2);

    Matrix<DefDense, T, 3, 4> R_1_A_2_answer({
        {-4.26873404F, -3.57425466F, -5.09101295F, -9.72349365F},
        {8.52639051F, 7.20611792F, 8.40289246F, 15.00425545F},
        {-3.6986484F, -3.28768747F, -2.87672653F, -4.9315312F}
        });

    tester.expect_near(R_1_A_2.matrix.data, R_1_A_2_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgQR backward_substitution Dense.");

    LinalgSolverQR_Type<decltype(A)> QR_solver_bs;
    QR_solver_bs.set_division_min(division_min);
    QR_solver_bs.solve(A);

    auto R_1_A_bs = QR_solver_bs.backward_substitution(A);

    Matrix<DefDense, T, 3, 3> R_1_A_bs_answer({
        {-4.26873404F, -3.57425466F, -5.09101295F},
        {8.52639051F, 7.20611792F, 8.40289246F},
        {-3.6986484F, -3.28768747F, -2.87672653F}
        });

    tester.expect_near(R_1_A_bs.matrix.data, R_1_A_bs_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolverQR backward_substitution Dense with LinalgSolverQR.");

    auto R_1_B = QR_solver_diag.backward_substitution(A);

    Matrix<DefDense, T, 3, 3> R_1_B_answer({
        {1.0F, 2.0F, 3.0F},
        {2.5F, 2.0F, 3.0F},
        {3.0F, 2.66666667F, 2.33333333F}
        });

    tester.expect_near(R_1_B.matrix.data, R_1_B_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolverQR backward_substitution Diag.");

    auto R_1_C = QR_solver_sparse.backward_substitution(A);

    Matrix<DefDense, T, 3, 3> R_1_C_answer({
        {8.22192192F, 6.95701085F, 5.69209979F },
        { 4.61512474F, 4.32455532F, 2.53398591F },
        { -3.55756237F, -3.16227766F, -2.76699295F }
        });

    tester.expect_near(R_1_C.matrix.data, R_1_C_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolverQR backward_substitution Sparse.");

    // A multi-column right-hand side exercises descending rows and the
    // existing column-count guard at the end of the triangular factor.
    {
        constexpr std::size_t n = 17;
        constexpr std::size_t cols = 15;
        Base::Matrix::Matrix<T, n, n> factor;
        Matrix<DefDense, T, n, cols> rhs, expected, actual;
        for (std::size_t row = 0; row < n; ++row) {
            factor(row, row) = T(2);
            if (row + 1 < n) {
                factor(row, row + 1) = T(4);
            }
        }
        for (std::size_t col = 0; col < cols; ++col) {
            for (std::size_t count = n; count > 0; --count) {
                const std::size_t row = count - 1;
                rhs(row, col) = static_cast<T>(2 * (row + col + 1));
                expected(row, col) = rhs(row, col) / T(2);
                if (row + 1 < cols) {
                    expected(row, col) -= T(2) * expected(row + 1, col);
                }
            }
        }
        const auto upper = Base::Matrix::create_UpperTriangularSparseMatrix(factor);
        LinalgQR_Operation::backward_substitution(upper, rhs, actual, division_min);
        tester.expect_near(actual.matrix.data, expected.matrix.data, T(0),
                           "check blocked backward substitution on multiple right-hand sides.");
    }

    /* QR分解 矩形行列 */
    Matrix<DefDense, T, 4, 3> AL({ {1, 2, 3}, {5, 4, 6}, {9, 8, 7}, {2, 2, 3} });

    LinalgSolverQR_Type<decltype(AL)> QR_solver_rect = make_LinalgSolverQR<decltype(AL)>();
    QR_solver_rect.set_division_min(static_cast<T>(1.0e-10));
    QR_solver_rect.solve(AL);

    auto AL_QR = QR_solver_rect.get_Q() * QR_solver_rect.get_R();

    tester.expect_near(AL_QR.matrix.data, AL.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolverQR Rect Dense.");

    Matrix<DefSparse, T, 4, 3,
        SparseAvailable<
        ColumnAvailable<true, true, false>,
        ColumnAvailable<false, false, true>,
        ColumnAvailable<false, true, true>,
        ColumnAvailable<true, true, true>>
        >
        CL({ 1, 3, 2, 8, 4, 10, 1, 15 });

    LinalgSolverQR_Type<decltype(CL)> QR_solver_rect_sparse = make_LinalgSolverQR<decltype(CL)>();
    QR_solver_rect_sparse.set_division_min(static_cast<T>(1.0e-10));
    QR_solver_rect_sparse.solve(CL);

    auto CL_QR = QR_solver_rect_sparse.get_Q() * QR_solver_rect_sparse.get_R();

    Matrix<DefDense, T, 4, 3> CL_QR_answer({
        {1.0F, 3.0F, 0.0F},
        {0.0F, 0.0F, 2.0F},
        {0.0F, 8.0F, 4.0F},
        {10.0F, 1.0F, 15.0F}
        });

    tester.expect_near(CL_QR.matrix.data, CL_QR_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolverQR Rect Sparse.");


    tester.throw_error_if_test_failed();
}

template<typename T>
void CheckPythonNumpy<T>::check_python_numpy_eig(void) {
    using namespace PythonNumpy;

    MCAPTester<T> tester;

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-3);
    const T NEAR_LIMIT_SOFT = 1.0e-2F;

    Matrix<DefDense, T, 3, 3> A({ { 1, 2, 3 }, {5, 4, 6}, {9, 8, 7} });
    Matrix<DefDiag, T, 3> B({ 1, 2, 3 });
    Matrix<DefSparse, T, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<true, false, true>,
        ColumnAvailable<false, true, true>>
        > C({ 1, 3, 8, 2, 4 });

    /* 対角行列の固有値 実数 */
    LinalgSolverEigReal_Type<decltype(B)> eig_solver_diag
        = make_LinalgSolverEigReal<decltype(B)>();

    LinalgSolverEigReal_Type<decltype(B)> eig_solver_diag_copy = eig_solver_diag;
    LinalgSolverEigReal_Type<decltype(B)> eig_solver_diag_move = std::move(eig_solver_diag_copy);
    eig_solver_diag = eig_solver_diag_move;

    eig_solver_diag.solve_eigen_values(B);

    auto eigen_values_diag = eig_solver_diag.get_eigen_values();

    Matrix<DefDense, T, 3, 1> eigen_values_diag_answer({ {1}, {2}, {3} });

    tester.expect_near(eigen_values_diag.matrix.data, eigen_values_diag_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolverEigReal eigen values Diag.");

    auto eigen_vectors_diag = eig_solver_diag.get_eigen_vectors();

    Matrix<DefDiag, T, 3> eigen_vectors_diag_answer = Matrix<DefDiag, T, 3>::identity();

    tester.expect_near(eigen_vectors_diag.matrix.data, eigen_vectors_diag_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolverEigReal eigen vectors Diag.");


    /* スパース行列の固有値 実数 */
    LinalgSolverEigReal_Type<decltype(C)> eig_solver_sparse
        = make_LinalgSolverEigReal<decltype(C)>();
    eig_solver_sparse.set_iteration_max(10);
    eig_solver_sparse.set_division_min(static_cast<T>(1.0e-20));

    LinalgSolverEigReal_Type<decltype(C)> eig_solver_sparse_copy = eig_solver_sparse;
    LinalgSolverEigReal_Type<decltype(C)> eig_solver_sparse_move = std::move(eig_solver_sparse_copy);
    eig_solver_sparse = eig_solver_sparse_move;

    eig_solver_sparse.solve_eigen_values(C);

    auto eigen_values_sparse = eig_solver_sparse.get_eigen_values();

    decltype(eigen_values_sparse) eigen_values_sparse_sorted = eigen_values_sparse;
    // Eigenvalues occupy the single column of this column-major matrix.
    Base::Utility::sort(eigen_values_sparse_sorted.matrix.data[0]);

    decltype(eigen_values_sparse) eigen_values_sparse_answer({
        {static_cast<T>(-2.47213595)},
        {static_cast<T>(1.0)},
        {static_cast<T>(6.47213595)}
        });

    tester.expect_near(eigen_values_sparse_sorted.matrix.data, eigen_values_sparse_answer.matrix.data,
        NEAR_LIMIT_SOFT * std::abs(eigen_values_sparse_answer(0, 0)),
        "check LinalgSolverEigReal eigen values Sparse.");

    eig_solver_sparse.solve_eigen_vectors(C);
    auto eigen_vectors_sparse = eig_solver_sparse.get_eigen_vectors();

    auto A_mul_V_sparse = C * eigen_vectors_sparse;
    auto V_mul_D_sparse = eigen_vectors_sparse * Matrix<DefDiag, T, 3>(eigen_values_sparse.matrix);

    tester.expect_near(A_mul_V_sparse.matrix.data, V_mul_D_sparse.matrix.data, NEAR_LIMIT_SOFT * static_cast<T>(10),
        "check LinalgSolverEigReal eigen vectors Sparse.");

    auto result_C = eig_solver_sparse.check_validity(C);

    Matrix<DefDense, T, 3, 3> result_C_answer({
        {0, 0, 0},
        {0, 0, 0},
        {0, 0, 0}
        });

    tester.expect_near(result_C.matrix.data, result_C_answer.matrix.data, NEAR_LIMIT_SOFT * static_cast<T>(10),
        "check LinalgSolverEigReal check_validity Sparse.");


    /* 実数値のみの固有値 */
    Matrix<DefDense, T, 3, 3> A0({ {6, -3, 5}, {-1, 4, -5}, {-3, 3, -4} });
    //Matrix<DefDense, T, 4, 4> A2({ {11, 8, 5, 10}, {14, 1, 4, 15}, {2, 13, 16, 3}, {7, 12, 9, 6} });
    LinalgSolverEigReal_Type<decltype(A)> eig_solver
        = make_LinalgSolverEigReal<decltype(A0)>();
    eig_solver.set_iteration_max(10);
    eig_solver.solve_eigen_values(A0);

    LinalgSolverEigReal_Type<decltype(A)> eig_solver_copy = eig_solver;
    LinalgSolverEigReal_Type<decltype(A)> eig_solver_move = std::move(eig_solver_copy);
    eig_solver = eig_solver_move;

    auto eigen_values = eig_solver.get_eigen_values();

    decltype(eigen_values) eigen_values_sorted = eigen_values;
    Base::Utility::sort(eigen_values_sorted.matrix.data[0]);

    //Matrix<DefDense, T, 4, 1> eigen_values_answer({ {34}, {8.94427191F}, {0}, {-8.94427191F} });
    Matrix<DefDense, T, 3, 1> eigen_values_answer({ {1}, {2}, {3} });
    tester.expect_near(eigen_values_sorted.matrix.data, eigen_values_answer.matrix.data, NEAR_LIMIT_SOFT,
        "check LinalgSolverEigReal eigen values.");

    eig_solver.set_iteration_max(5);
    eig_solver.continue_solving_eigen_values();
    eig_solver.continue_solving_eigen_values();
    eig_solver.continue_solving_eigen_values();
    eigen_values = eig_solver.get_eigen_values();

    eigen_values_sorted = eigen_values;
    Base::Utility::sort(eigen_values_sorted.matrix.data[0]);

    tester.expect_near(eigen_values_sorted.matrix.data, eigen_values_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolverEigReal eigen values, strict.");

    eig_solver.solve_eigen_vectors(A0);
    auto eigen_vectors = eig_solver.get_eigen_vectors();

    //std::cout << "eigen_vectors = " << std::endl;
    //for (size_t j = 0; j < eigen_vectors.rows(); ++j) {
    //    for (size_t i = 0; i < eigen_vectors.cols(); ++i) {
    //        std::cout << eigen_vectors(j, i) << " ";
    //    }
    //    std::cout << std::endl;
    //}
    //std::cout << std::endl;

    auto A_mul_V = A0 * eigen_vectors;
    auto V_mul_D = eigen_vectors * Matrix<DefDiag, T, 3>(eigen_values.matrix);

    tester.expect_near(A_mul_V.matrix.data, V_mul_D.matrix.data, NEAR_LIMIT_SOFT,
        "check LinalgSolverEigReal eigen vectors.");

    auto result_A0 = eig_solver.check_validity(A0);

    Matrix<DefDense, T, 3, 3> result_A0_answer({
        {0, 0, 0},
        {0, 0, 0},
        {0, 0, 0}
        });

    tester.expect_near(result_A0.matrix.data, result_A0_answer.matrix.data, NEAR_LIMIT_SOFT,
        "check LinalgSolverEigReal check_validity.");


    /* 対角行列の固有値 複素数 */
    static auto eig_solver_diag_comp = make_LinalgSolverEig<decltype(B)>();
    eig_solver_diag_comp.solve_eigen_values(B);

    LinalgSolverEig_Type<decltype(B)> eig_solver_diag_comp_copy = eig_solver_diag_comp;
    LinalgSolverEig_Type<decltype(B)> eig_solver_diag_comp_move = std::move(eig_solver_diag_comp_copy);
    eig_solver_diag_comp = eig_solver_diag_comp_move;

    auto eigen_values_comp_diag = eig_solver_diag_comp.get_eigen_values();

    Matrix<DefDense, T, 3, 1> eigen_values_comp_diag_real(
        Base::Matrix::get_real_matrix_from_complex_matrix(eigen_values_comp_diag.matrix));

    Matrix<DefDense, T, 3, 1> eigen_values_comp_diag_answer({ {1}, {2}, {3} });

    tester.expect_near(eigen_values_comp_diag_real.matrix.data,
        eigen_values_comp_diag_answer.matrix.data, NEAR_LIMIT_SOFT,
        "check LinalgSolverEig eigen values Diag.");

    auto eigen_vectors_comp_diag = eig_solver_diag_comp.get_eigen_vectors();
    Matrix<DefDiag, T, 3> eigen_vectors_comp_diag_real;
    eigen_vectors_comp_diag_real(0) = eigen_vectors_comp_diag(0).real;
    eigen_vectors_comp_diag_real(1) = eigen_vectors_comp_diag(1).real;
    eigen_vectors_comp_diag_real(2) = eigen_vectors_comp_diag(2).real;

    Matrix<DefDiag, T, 3> eigen_vectors_comp_diag_answer = Matrix<DefDiag, T, 3>::identity();

    tester.expect_near(eigen_vectors_comp_diag_real.matrix.data,
        eigen_vectors_comp_diag_answer.matrix.data, NEAR_LIMIT_SOFT,
        "check LinalgSolverEig eigen vectors Diag.");

    /* スパース行列の固有値 複素数 */
    LinalgSolverEig_Type<decltype(C)> eig_solver_comp_sparse
        = make_LinalgSolverEig<decltype(C)>();
    eig_solver_comp_sparse.set_iteration_max(10);
    eig_solver_comp_sparse.set_iteration_max_for_eigen_vector(30);
    eig_solver_comp_sparse.set_division_min(static_cast<T>(1.0e-20));

    LinalgSolverEig_Type<decltype(C)> eig_solver_comp_sparse_copy = eig_solver_comp_sparse;
    LinalgSolverEig_Type<decltype(C)> eig_solver_comp_sparse_move = std::move(eig_solver_comp_sparse_copy);
    eig_solver_comp_sparse = eig_solver_comp_sparse_move;

    eig_solver_comp_sparse.solve_eigen_values(C);

    auto eigen_values_comp_sparse = eig_solver_comp_sparse.get_eigen_values();

    decltype(eigen_values_comp_sparse) eigen_values_comp_sparse_sorted = eigen_values_comp_sparse;
    Base::Utility::sort(eigen_values_comp_sparse_sorted.matrix.data[0]);

    Matrix<DefDense, T, 3, 1> eigen_values_comp_sparse_real(
        Base::Matrix::get_real_matrix_from_complex_matrix(eigen_values_comp_sparse_sorted.matrix));

    decltype(eigen_values_comp_sparse_real) eigen_values_comp_sparse_answer({
        {static_cast<T>(-2.47213595)},
        {static_cast<T>(1.0)},
        {static_cast<T>(6.47213595)}
        });

    tester.expect_near(eigen_values_comp_sparse_real.matrix.data, eigen_values_comp_sparse_answer.matrix.data,
        NEAR_LIMIT_SOFT,
        "check LinalgSolverEig eigen values Sparse.");

    eig_solver_comp_sparse.solve_eigen_vectors(C);
    auto eigen_vectors_comp_sparse = eig_solver_comp_sparse.get_eigen_vectors();

    auto A_mul_V_comp_sparse = Matrix<DefDense, Base::Matrix::Complex<T>, 3, 3>(
        Base::Matrix::convert_matrix_real_to_complex(Base::Matrix::output_dense_matrix(C.matrix)))
        * eigen_vectors_comp_sparse;
    auto V_mul_D_comp_sparse = eigen_vectors_comp_sparse
        * Matrix<DefDiag, Base::Matrix::Complex<T>, 3>(eigen_values_comp_sparse.matrix);

    Matrix<DefDense, T, 3, 3> A_mul_V_real_sparse(Base::Matrix::get_real_matrix_from_complex_matrix(A_mul_V_comp_sparse.matrix));
    Matrix<DefDense, T, 3, 3> V_mul_D_real_sparse(Base::Matrix::get_real_matrix_from_complex_matrix(V_mul_D_comp_sparse.matrix));
    tester.expect_near(A_mul_V_real_sparse.matrix.data, V_mul_D_real_sparse.matrix.data, NEAR_LIMIT_SOFT,
        "check LinalgSolverEig eigen vectors real sparse.");

    Matrix<DefDense, T, 3, 3> A_mul_V_imag_sparse(Base::Matrix::get_imag_matrix_from_complex_matrix(A_mul_V_comp_sparse.matrix));
    Matrix<DefDense, T, 3, 3> V_mul_D_imag_sparse(Base::Matrix::get_imag_matrix_from_complex_matrix(V_mul_D_comp_sparse.matrix));
    tester.expect_near(A_mul_V_imag_sparse.matrix.data, V_mul_D_imag_sparse.matrix.data, NEAR_LIMIT_SOFT,
        "check LinalgSolverEig eigen vectors imag sparse.");

    auto result_C_comp = eig_solver_comp_sparse.check_validity(C);

    Matrix<DefDense, T, 3, 3> result_C_real(Base::Matrix::get_real_matrix_from_complex_matrix(result_C_comp.matrix));

    Matrix<DefDense, T, 3, 3> result_C_real_answer({
        {0, 0, 0},
        {0, 0, 0},
        {0, 0, 0}
        });

    tester.expect_near(result_C_real.matrix.data, result_C_real_answer.matrix.data, NEAR_LIMIT_SOFT,
        "check LinalgSolverEig check_validity Sparse.");

    Matrix<DefDense, T, 3, 3> result_C_imag(Base::Matrix::get_imag_matrix_from_complex_matrix(result_C_comp.matrix));

    Matrix<DefDense, T, 3, 3> result_C_imag_answer({
        {0, 0, 0},
        {0, 0, 0},
        {0, 0, 0}
        });

    tester.expect_near(result_C_imag.matrix.data, result_C_imag_answer.matrix.data, NEAR_LIMIT_SOFT,
        "check LinalgSolverEig check_validity Sparse.");


    /* 複素数固有値 */
    Matrix<DefDense, T, 3, 3> A1({ {1, 2, 3}, {3, 1, 2}, {2, 3, 1} });
    Matrix<DefDense, Complex<T>, 3, 3> A1_comp({ {1, 2, 3}, {3, 1, 2}, {2, 3, 1} });

    LinalgSolverEig_Type<decltype(A1)> eig_solver_comp
        = make_LinalgSolverEig<decltype(A1)>();
    eig_solver_comp.set_iteration_max(5);
    eig_solver_comp.set_iteration_max_for_eigen_vector(15);
    eig_solver_comp.set_division_min(static_cast<T>(1.0e-20F));

    LinalgSolverEig_Type<decltype(A1)> eig_solver_comp_copy = eig_solver_comp;
    LinalgSolverEig_Type<decltype(A1)> eig_solver_comp_move = std::move(eig_solver_comp_copy);
    eig_solver_comp = eig_solver_comp_move;

    eig_solver_comp.solve_eigen_values(A1);

    auto eigen_values_comp = eig_solver_comp.get_eigen_values();

    decltype(eigen_values_comp) eigen_values_comp_sorted = eigen_values_comp;
    Base::Utility::sort(eigen_values_comp_sorted.matrix.data[0]);


    Matrix<DefDense, T, 3, 1> eigen_values_comp_answer_real({ {-1.5F}, {-1.5F}, {6.0F} });
    Matrix<DefDense, T, 3, 1> eigen_values_comp_answer_imag({ {-0.8660254F}, {0.8660254F}, {0.0F} });

    Matrix<DefDense, T, 3, 1> eigen_values_comp_real(
        Base::Matrix::get_real_matrix_from_complex_matrix(eigen_values_comp_sorted.matrix));
    tester.expect_near(eigen_values_comp_real.matrix.data, eigen_values_comp_answer_real.matrix.data, NEAR_LIMIT_SOFT,
        "check LinalgSolverEig eigen values real.");

    Matrix<DefDense, T, 3, 1> eigen_values_comp_imag(
        Base::Matrix::get_imag_matrix_from_complex_matrix(eigen_values_comp_sorted.matrix));
    tester.expect_near(eigen_values_comp_imag.matrix.data, eigen_values_comp_answer_imag.matrix.data, NEAR_LIMIT_SOFT,
        "check LinalgSolverEig eigen values imag.");

    eig_solver_comp.continue_solving_eigen_values();
    eigen_values_comp = eig_solver_comp.get_eigen_values();

    eigen_values_comp_sorted = eigen_values_comp;
    Base::Utility::sort(eigen_values_comp_sorted.matrix.data[0]);

    tester.expect_near(eigen_values_comp_real.matrix.data, eigen_values_comp_answer_real.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolverEig eigen values real, strict.");
    tester.expect_near(eigen_values_comp_imag.matrix.data, eigen_values_comp_answer_imag.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolverEig eigen values imag, strict.");

    eig_solver_comp.solve_eigen_vectors(A1);
    auto eigen_vectors_comp = eig_solver_comp.get_eigen_vectors();

    //std::cout << "eigen_vectors_comp = " << std::endl;
    //for (size_t j = 0; j < eigen_vectors_comp.rows(); ++j) {
    //    for (size_t i = 0; i < eigen_vectors_comp.cols(); ++i) {
    //        std::cout << eigen_vectors_comp(j, i).real << " + " << eigen_vectors_comp(j, i).imag << "j, ";;
    //    }
    //    std::cout << std::endl;
    //}
    //std::cout << std::endl;


    eig_solver_comp.solve_eigen_vectors(A1);
    eigen_vectors_comp = eig_solver_comp.get_eigen_vectors();

    auto A_mul_V_comp = A1_comp * eigen_vectors_comp;
    auto V_mul_D_comp = eigen_vectors_comp * Matrix<DefDiag, Complex<T>, 3>(eigen_values_comp.matrix);

    Matrix<DefDense, T, 3, 3> A_mul_V_real(Base::Matrix::get_real_matrix_from_complex_matrix(A_mul_V_comp.matrix));
    Matrix<DefDense, T, 3, 3> V_mul_D_real(Base::Matrix::get_real_matrix_from_complex_matrix(V_mul_D_comp.matrix));
    tester.expect_near(A_mul_V_real.matrix.data, V_mul_D_real.matrix.data, NEAR_LIMIT_SOFT,
        "check LinalgSolverEig eigen vectors real.");

    Matrix<DefDense, T, 3, 3> A_mul_V_imag(Base::Matrix::get_imag_matrix_from_complex_matrix(A_mul_V_comp.matrix));
    Matrix<DefDense, T, 3, 3> V_mul_D_imag(Base::Matrix::get_imag_matrix_from_complex_matrix(V_mul_D_comp.matrix));
    tester.expect_near(A_mul_V_imag.matrix.data, V_mul_D_imag.matrix.data, NEAR_LIMIT_SOFT,
        "check LinalgSolverEig eigen vectors imag.");

    eig_solver_comp.solve_eigen_vectors(A1);
    eigen_vectors_comp = eig_solver_comp.get_eigen_vectors();
    A_mul_V_comp = A1_comp * eigen_vectors_comp;
    V_mul_D_comp = eigen_vectors_comp * Matrix<DefDiag, Complex<T>, 3>(eigen_values_comp.matrix);

    A_mul_V_real.matrix = Base::Matrix::get_real_matrix_from_complex_matrix(A_mul_V_comp.matrix);
    V_mul_D_real.matrix = Base::Matrix::get_real_matrix_from_complex_matrix(V_mul_D_comp.matrix);
    tester.expect_near(A_mul_V_real.matrix.data, V_mul_D_real.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolverEig eigen vectors real, strict.");

    A_mul_V_imag.matrix = Base::Matrix::get_imag_matrix_from_complex_matrix(A_mul_V_comp.matrix);
    V_mul_D_imag.matrix = Base::Matrix::get_imag_matrix_from_complex_matrix(V_mul_D_comp.matrix);
    tester.expect_near(A_mul_V_imag.matrix.data, V_mul_D_imag.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolverEig eigen vectors imag, strict.");

    auto result_A1_comp = eig_solver_comp.check_validity(A1);

    Matrix<DefDense, T, 3, 3> result_A1_real(Base::Matrix::get_real_matrix_from_complex_matrix(result_A1_comp.matrix));

    Matrix<DefDense, T, 3, 3> result_A1_real_answer({
        {0, 0, 0},
        {0, 0, 0},
        {0, 0, 0}
        });

    tester.expect_near(result_A1_real.matrix.data, result_A1_real_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolverEig check_validity real.");

    Matrix<DefDense, T, 3, 3> result_A1_imag(Base::Matrix::get_imag_matrix_from_complex_matrix(result_A1_comp.matrix));

    Matrix<DefDense, T, 3, 3> result_A1_imag_answer({
        {0, 0, 0},
        {0, 0, 0},
        {0, 0, 0}
        });

    tester.expect_near(result_A1_imag.matrix.data, result_A1_imag_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check LinalgSolverEig check_validity imag.");


    tester.throw_error_if_test_failed();
}


template <typename T>
void CheckPythonNumpy<T>::check_python_numpy_augmented(void) {
    using namespace PythonNumpy;

    MCAPTester<T> tester;

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-3);
    //const T NEAR_LIMIT_SOFT = 1.0e-2F;

    Matrix<DefDense, T, 2, 2> A11({ {1, 2}, {4, 5} });
    Matrix<DefDense, T, 2, 1> A12({ {3}, {6} });
    Matrix<DefDense, T, 1, 2> A21({ {7, 8} });
    Matrix<DefDense, T, 1, 1> A22({ {9} });

    using A_Tuple_Type = std::tuple<
        Matrix<DefDense, T, 2, 2>,
        Matrix<DefDense, T, 2, 1>,
        Matrix<DefDense, T, 1, 2>,
        Matrix<DefDense, T, 1, 1>
    >;

    using AugmentedMatrixType = AugmentedMatrix<A_Tuple_Type>;

    auto augmented_matrix_m = make_AugmentedMatrix(A11, A12, A21, A22);

    AugmentedMatrixType augmented_matrix = augmented_matrix_m;

    Matrix<DefDense, T, 3, 3> augmented_matrix_answer({
        {1, 2, 3},
        {4, 5, 6},
        {7, 8, 9}
        });

    auto augmented_matrix_dense = augmented_matrix.template to_matrix<Matrix<DefDense, T, 3, 3>>();

    tester.expect_near(augmented_matrix_dense.matrix.data, augmented_matrix_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check AugmentedMatrix to dense.");

    Matrix<DefDense, T, 1, 2> B11({ {11, 12} });
    Matrix<DefDense, T, 1, 2> B12({ {13, 14} });
    Matrix<DefDense, T, 1, 2> B21({ {21, 22} });
    Matrix<DefDense, T, 1, 2> B22({ {23, 24} });
    Matrix<DefDense, T, 1, 2> B31({ {31, 32} });
    Matrix<DefDense, T, 1, 2> B32({ {33, 34} });

    auto augmented_matrix_3x2 = make_AugmentedMatrix<3, 2>(B11, B12, B21, B22, B31, B32);
    auto augmented_matrix_3x2_dense = augmented_matrix_3x2.template to_matrix<Matrix<DefDense, T, 3, 4>>();

    Matrix<DefDense, T, 3, 4> augmented_matrix_3x2_answer({
        {11, 12, 13, 14},
        {21, 22, 23, 24},
        {31, 32, 33, 34}
        });

    tester.expect_near(augmented_matrix_3x2_dense.matrix.data, augmented_matrix_3x2_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check AugmentedMatrix<3,2> argument order.");

    T augmented_matrix_value = augmented_matrix.template get<1, 2>();

    tester.expect_near(augmented_matrix_value, static_cast<T>(6), NEAR_LIMIT_STRICT,
        "check AugmentedMatrix get value template.");

    T augmented_matrix_value_2 = augmented_matrix.template get<2, 1>();

    tester.expect_near(augmented_matrix_value_2, static_cast<T>(8), NEAR_LIMIT_STRICT,
        "check AugmentedMatrix get value template 2.");

    augmented_matrix.template set<1, 2>(static_cast<T>(100));

    Matrix<DefDense, T, 3, 3> augmented_matrix_set_answer({
        {1, 2, 3},
        {4, 5, 100},
        {7, 8, 9}
        });

    augmented_matrix_dense = augmented_matrix.template to_matrix<Matrix<DefDense, T, 3, 3>>();

    tester.expect_near(augmented_matrix_dense.matrix.data, augmented_matrix_set_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check AugmentedMatrix set value template.");

    augmented_matrix.template set<1, 2>(static_cast<T>(6));

    std::size_t matrix_size = augmented_matrix.size();

    tester.expect_near(static_cast<T>(matrix_size), static_cast<T>(9), NEAR_LIMIT_STRICT,
        "check AugmentedMatrix size.");

    augmented_matrix(1, 2) = static_cast<T>(100);
    T value_2_2 = augmented_matrix(1, 2);

    tester.expect_near(value_2_2, static_cast<T>(100), NEAR_LIMIT_STRICT,
        "check AugmentedMatrix operator() get value.");

    augmented_matrix(1, 2) = static_cast<T>(6);

    std::size_t rows_size;
    std::size_t cols_size;

    std::tie(rows_size, cols_size) = augmented_matrix.shape();

    tester.expect_near(static_cast<T>(rows_size), static_cast<T>(3), NEAR_LIMIT_STRICT,
        "check AugmentedMatrix shape rows.");
    tester.expect_near(static_cast<T>(cols_size), static_cast<T>(3), NEAR_LIMIT_STRICT,
        "check AugmentedMatrix shape cols.");

    std::size_t ndim_value = augmented_matrix.ndim();

    tester.expect_near(static_cast<T>(ndim_value), static_cast<T>(2), NEAR_LIMIT_STRICT,
        "check AugmentedMatrix ndim.");

    Matrix<DefDense, T, 3, 3> B({ {9, 8, 7}, {6, 5, 4}, {3, 2, 1} });

    auto matrix_plus_augmented = B + augmented_matrix;

    Matrix<DefDense, T, 3, 3> matrix_plus_augmented_answer({
        {10, 10, 10},
        {10, 10, 10},
        {10, 10, 10}
        });

    tester.expect_near(matrix_plus_augmented.matrix.data, matrix_plus_augmented_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check Matrix + AugmentedMatrix.");

    auto augmented_plus_matrix = augmented_matrix + B;

    tester.expect_near(augmented_plus_matrix.matrix.data, matrix_plus_augmented_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check AugmentedMatrix + Matrix.");

    auto augmented_plus_augmented = augmented_matrix + augmented_matrix;

    Matrix<DefDense, T, 3, 3> augmented_plus_augmented_answer({
        {2, 4, 6},
        {8, 10, 12},
        {14, 16, 18}
        });

    tester.expect_near(augmented_plus_augmented.matrix.data, augmented_plus_augmented_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check AugmentedMatrix + AugmentedMatrix.");

    auto matrix_minus_augmented = B - augmented_matrix;

    Matrix<DefDense, T, 3, 3> matrix_minus_augmented_answer({
        {8, 6, 4},
        {2, 0, -2},
        {-4, -6, -8}
        });

    tester.expect_near(matrix_minus_augmented.matrix.data, matrix_minus_augmented_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check Matrix - AugmentedMatrix.");

    auto augmented_minus_matrix = augmented_matrix - B;

    Matrix<DefDense, T, 3, 3> augmented_minus_matrix_answer({
        {-8, -6, -4},
        {-2, 0, 2},
        {4, 6, 8}
        });

    tester.expect_near(augmented_minus_matrix.matrix.data, augmented_minus_matrix_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check AugmentedMatrix - Matrix.");

    auto augmented_minus_augmented = augmented_matrix - augmented_matrix;

    Matrix<DefDense, T, 3, 3> augmented_minus_augmented_answer({
        {0, 0, 0},
        {0, 0, 0},
        {0, 0, 0}
        });

    tester.expect_near(augmented_minus_augmented.matrix.data, augmented_minus_augmented_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check AugmentedMatrix - AugmentedMatrix.");

    auto minus_augmented = -augmented_matrix;
    auto minus_augmented_dense = minus_augmented.template to_matrix<Matrix<DefDense, T, 3, 3>>();

    Matrix<DefDense, T, 3, 3> minus_augmented_answer({
        {-1, -2, -3},
        {-4, -5, -6},
        {-7, -8, -9}
        });

    tester.expect_near(minus_augmented_dense.matrix.data, minus_augmented_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check AugmentedMatrix unary minus.");

    Matrix<DefDense, T, 3, 3> C({ {1, 0, 2}, {0, 1, 3}, {4, 5, 6} });

    auto augmented_mul_matrix = augmented_matrix * C;

    Matrix<DefDense, T, 3, 3> augmented_mul_matrix_answer({
        {13, 17, 26},
        {28, 35, 59},
        {43, 53, 92}
        });

    tester.expect_near(augmented_mul_matrix.matrix.data, augmented_mul_matrix_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check AugmentedMatrix * Matrix.");

    auto matrix_mul_augmented = C * augmented_matrix;

    Matrix<DefDense, T, 3, 3> matrix_mul_augmented_answer({
        {15, 18, 21},
        {25, 29, 33},
        {66, 81, 96}
        });

    tester.expect_near(matrix_mul_augmented.matrix.data, matrix_mul_augmented_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check Matrix * AugmentedMatrix.");

    auto augmented_mul_augmented = augmented_matrix * augmented_matrix;

    Matrix<DefDense, T, 3, 3> augmented_mul_augmented_answer({
        {30, 36, 42},
        {66, 81, 96},
        {102, 126, 150}
        });

    tester.expect_near(augmented_mul_augmented.matrix.data, augmented_mul_augmented_answer.matrix.data, NEAR_LIMIT_STRICT,
        "check AugmentedMatrix * AugmentedMatrix.");

    tester.throw_error_if_test_failed();
}

template <typename T>
void CheckPythonNumpy<T>::check_python_numpy_math(void) {
    using namespace PythonNumpy;

    MCAPTester<T> tester;

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-4);
    //const T NEAR_LIMIT_SOFT = 1.0e-2F;

    {
        using namespace PythonMath;
        const T x = static_cast<T>(0.5);
        const T y = static_cast<T>(1.0);
        (void)abs<T>(x);
        (void)fmod<T>(x, y);
        (void)sqrt<T>(x);
        (void)exp<T>(x);
        (void)exp2<T>(x);
        (void)log<T>(x);
        (void)log2<T>(x);
        (void)log10<T>(x);
        (void)pow<T>(x, y);
        (void)sin<T>(x);
        (void)cos<T>(x);
        (void)tan<T>(x);
        (void)asin<T>(x);
        (void)acos<T>(x);
        (void)atan<T>(x);
        (void)atan2<T>(x, y);
        (void)sinh<T>(x);
        (void)cosh<T>(x);
        (void)tanh<T>(x);

        Matrix<DefDense, T, 1, 1> input({{x}});
        auto result = sin(input);
        tester.expect_near(result(0, 0), PythonMath::sin(x), NEAR_LIMIT_STRICT,
            "check sin Matrix with both namespaces.");
    }

    /* abs - Scalar */
    T scalar_input = -5;
    T scalar_result = PythonNumpy::abs(scalar_input);
    T scalar_expected = 5;
    tester.expect_near(scalar_result, scalar_expected, NEAR_LIMIT_STRICT,
        "check abs Scalar.");

    /* abs - Dense Matrix */
    Matrix<DefDense, T, 2, 3> dense_input({
        {1, -2, 3},
        {-4, 5, -6}
    });

    Matrix<DefDense, T, 2, 3> dense_result = PythonNumpy::abs(dense_input);

    Matrix<DefDense, T, 2, 3> dense_expected({
        {1, 2, 3},
        {4, 5, 6}
    });

    tester.expect_near(dense_result.matrix.data, dense_expected.matrix.data, NEAR_LIMIT_STRICT,
        "check abs Dense Matrix.");

    /* abs - Diagonal Matrix */
    T diag_input_array[3] = { -1, 2, -3 };
    Matrix<DefDiag, T, 3> diag_input(diag_input_array);

    Matrix<DefDiag, T, 3> diag_result = PythonNumpy::abs(diag_input);

    T diag_expected_array[3] = { 1, 2, 3 };
    Matrix<DefDiag, T, 3> diag_expected(diag_expected_array);

    tester.expect_near(diag_result.matrix.data, diag_expected.matrix.data, NEAR_LIMIT_STRICT,
        "check abs Diagonal Matrix.");

    /* abs - Sparse Matrix */
    Matrix<DefSparse, T, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<false, true, false>,
        ColumnAvailable<false, true, false>>
        > sparse_input({ -1, -5, 3 });

    auto sparse_result = PythonNumpy::abs(sparse_input);

    Matrix<DefSparse, T, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<false, true, false>,
        ColumnAvailable<false, true, false>>
        > sparse_expected({ 1, 5, 3 });

    auto sparse_result_dense = sparse_result.create_dense();
    auto sparse_expected_dense = sparse_expected.create_dense();

    tester.expect_near(sparse_result_dense.matrix.data, sparse_expected_dense.matrix.data,
        NEAR_LIMIT_STRICT,
        "check abs Sparse Matrix.");

    /* abs - AugmentedMatrix */
    Matrix<DefDense, T, 2, 2> aug_A11({ {-1, -2}, {-4, -5} });
    Matrix<DefDense, T, 2, 1> aug_A12({ {-3}, {-6} });
    Matrix<DefDense, T, 1, 2> aug_A21({ {-7, -8} });
    Matrix<DefDense, T, 1, 1> aug_A22({ {-9} });

    auto augmented_input = make_AugmentedMatrix(aug_A11, aug_A12, aug_A21, aug_A22);

    auto augmented_result = PythonNumpy::abs(augmented_input);

    auto augmented_result_dense = augmented_result.template to_matrix<Matrix<DefDense, T, 3, 3>>();

    Matrix<DefDense, T, 3, 3> augmented_expected({
        {1, 2, 3},
        {4, 5, 6},
        {7, 8, 9}
        });

    tester.expect_near(augmented_result_dense.matrix.data, augmented_expected.matrix.data, NEAR_LIMIT_STRICT,
        "check abs AugmentedMatrix.");

    /* fmod - Scalar */
    T fmod_scalar_input1 = static_cast<T>(7.5F);
    T fmod_scalar_input2 = static_cast<T>(2.5F);
    T fmod_scalar_result = PythonNumpy::fmod(fmod_scalar_input1, fmod_scalar_input2);
    T fmod_scalar_expected = static_cast<T>(0.0F);
    tester.expect_near(fmod_scalar_result, fmod_scalar_expected, NEAR_LIMIT_STRICT,
        "check fmod Scalar.");

    /* fmod - Dense Matrix */
    Matrix<DefDense, T, 2, 3> fmod_dense_input({
        {7.5F, 8.5F, 9.5F},
        {10.5F, 11.5F, 12.5F}
    });

    Matrix<DefDense, T, 2, 3> fmod_dense_result = PythonNumpy::fmod(fmod_dense_input, static_cast<T>(2.5F));

    Matrix<DefDense, T, 2, 3> fmod_dense_expected({
        {0.0F, 1.0F, 2.0F},
        {0.5F, 1.5F, 0.0F}
    });

    tester.expect_near(fmod_dense_result.matrix.data, fmod_dense_expected.matrix.data, NEAR_LIMIT_STRICT,
        "check fmod Dense Matrix.");

    /* fmod - Diagonal Matrix */
    T fmod_diag_input_array[3] = { 7.5F, 8.5F, 9.5F };
    Matrix<DefDiag, T, 3> fmod_diag_input(fmod_diag_input_array);

    Matrix<DefDiag, T, 3> fmod_diag_result = PythonNumpy::fmod(fmod_diag_input, static_cast<T>(2.5F));

    T fmod_diag_expected_array[3] = { 0.0F, 1.0F, 2.0F };
    Matrix<DefDiag, T, 3> fmod_diag_expected(fmod_diag_expected_array);

    tester.expect_near(fmod_diag_result.matrix.data, fmod_diag_expected.matrix.data, NEAR_LIMIT_STRICT,
        "check fmod Diagonal Matrix.");

    /* fmod - Sparse Matrix */
    Matrix<DefSparse, T, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<false, true, false>,
        ColumnAvailable<false, false, true>>
        > fmod_sparse_input({ 7.5F, 8.5F, 9.5F });

    auto fmod_sparse_result = PythonNumpy::fmod(fmod_sparse_input, static_cast<T>(2.5F));

    auto fmod_sparse_result_dense = fmod_sparse_result.create_dense();

    Matrix<DefDense, T, 3, 3> fmod_sparse_expected_dense({
        {0.0F, 0.0F, 0.0F},
        {0.0F, 1.0F, 0.0F},
        {0.0F, 0.0F, 2.0F}
    });

    tester.expect_near(fmod_sparse_result_dense.matrix.data, fmod_sparse_expected_dense.matrix.data, NEAR_LIMIT_STRICT,
        "check fmod Sparse Matrix.");

    /* fmod - Augmented Matrix */
    Matrix<DefDense, T, 2, 2> fmod_aug_A11({ {7.5F, 8.5F}, {9.5F, 10.5F} });
    Matrix<DefDense, T, 2, 1> fmod_aug_A12({ {11.5F}, {12.5F} });
    Matrix<DefDense, T, 1, 2> fmod_aug_A21({ {13.5F, 14.5F} });
    Matrix<DefDense, T, 1, 1> fmod_aug_A22({ {15.5F} });

    auto fmod_augmented_input = make_AugmentedMatrix(fmod_aug_A11, fmod_aug_A12, fmod_aug_A21, fmod_aug_A22);

    auto fmod_augmented_result = PythonNumpy::fmod(fmod_augmented_input, static_cast<T>(2.5F));

    auto fmod_augmented_result_dense = fmod_augmented_result.template to_matrix<Matrix<DefDense, T, 3, 3>>();

    Matrix<DefDense, T, 3, 3> fmod_augmented_expected({
        {0.0F, 1.0F, 1.5F},
        {2.0F, 0.5F, 0.0F},
        {1.0F, 2.0F, 0.5F}
    });

    tester.expect_near(fmod_augmented_result_dense.matrix.data, fmod_augmented_expected.matrix.data, NEAR_LIMIT_STRICT,
        "check fmod AugmentedMatrix.");

    /* sqrt - Scalar */
    T sqrt_scalar_input = static_cast<T>(4.0F);
    T sqrt_scalar_result = PythonNumpy::sqrt(sqrt_scalar_input);
    T sqrt_scalar_expected = static_cast<T>(2.0F);
    tester.expect_near(sqrt_scalar_result, sqrt_scalar_expected, NEAR_LIMIT_STRICT,
        "check sqrt Scalar.");

    /* sqrt - Dense Matrix */
    Matrix<DefDense, T, 2, 2> sqrt_dense_input({
        {1, 4},
        {9, 16}
    });

    Matrix<DefDense, T, 2, 2> sqrt_dense_result = PythonNumpy::sqrt(sqrt_dense_input);

    Matrix<DefDense, T, 2, 2> sqrt_dense_expected({
        {1, 2},
        {3, 4}
    });

    tester.expect_near(sqrt_dense_result.matrix.data, sqrt_dense_expected.matrix.data, NEAR_LIMIT_STRICT,
        "check sqrt Dense Matrix.");

    /* sqrt - Diagonal Matrix */
    T sqrt_diag_input_array[3] = { 1, 4, 9 };
    Matrix<DefDiag, T, 3> sqrt_diag_input(sqrt_diag_input_array);

    Matrix<DefDiag, T, 3> sqrt_diag_result = PythonNumpy::sqrt(sqrt_diag_input);

    T sqrt_diag_expected_array[3] = { 1, 2, 3 };
    Matrix<DefDiag, T, 3> sqrt_diag_expected(sqrt_diag_expected_array);

    tester.expect_near(sqrt_diag_result.matrix.data, sqrt_diag_expected.matrix.data, NEAR_LIMIT_STRICT,
        "check sqrt Diagonal Matrix.");

    /* sqrt - Sparse Matrix */
    Matrix<DefSparse, T, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<false, true, false>,
        ColumnAvailable<false, false, true>>
        > sqrt_sparse_input({ 1.0F, 4.0F, 9.0F });

    auto sqrt_sparse_result = PythonNumpy::sqrt(sqrt_sparse_input);

    auto sqrt_sparse_result_dense = sqrt_sparse_result.create_dense();

    Matrix<DefDense, T, 3, 3> sqrt_sparse_expected_dense({
        {1, 0, 0},
        {0, 2, 0},
        {0, 0, 3}
    });

    tester.expect_near(sqrt_sparse_result_dense.matrix.data, sqrt_sparse_expected_dense.matrix.data, NEAR_LIMIT_STRICT,
        "check sqrt Sparse Matrix.");

    /* sqrt - Augmented Matrix */
    Matrix<DefDense, T, 2, 2> sqrt_aug_A11({ {1, 4}, {9, 16} });
    Matrix<DefDense, T, 2, 1> sqrt_aug_A12({ {25}, {36} });
    Matrix<DefDense, T, 1, 2> sqrt_aug_A21({ {49, 64} });
    Matrix<DefDense, T, 1, 1> sqrt_aug_A22({ {81} });

    auto sqrt_augmented_input = make_AugmentedMatrix(sqrt_aug_A11, sqrt_aug_A12, sqrt_aug_A21, sqrt_aug_A22);

    auto sqrt_augmented_result = PythonNumpy::sqrt(sqrt_augmented_input);

    auto sqrt_augmented_result_dense = sqrt_augmented_result.template to_matrix<Matrix<DefDense, T, 3, 3>>();

    Matrix<DefDense, T, 3, 3> sqrt_augmented_expected({
        {1, 2, 5},
        {3, 4, 6},
        {7, 8, 9}
    });

    tester.expect_near(sqrt_augmented_result_dense.matrix.data, sqrt_augmented_expected.matrix.data, NEAR_LIMIT_STRICT,
        "check sqrt AugmentedMatrix.");

    /* exp - Scalar */
    T exp_scalar_input = static_cast<T>(0.0F);
    T exp_scalar_result = PythonNumpy::exp(exp_scalar_input);
    T exp_scalar_expected = static_cast<T>(1.0F);
    tester.expect_near(exp_scalar_result, exp_scalar_expected, NEAR_LIMIT_STRICT,
        "check exp Scalar.");

    /* exp - Dense Matrix */
    Matrix<DefDense, T, 2, 2> exp_dense_input({
        {0, 1},
        {0, 0}
    });

    Matrix<DefDense, T, 2, 2> exp_dense_result = PythonNumpy::exp(exp_dense_input);

    tester.expect_near(exp_dense_result.matrix(0, 0), static_cast<T>(1.0F), NEAR_LIMIT_STRICT,
        "check exp Dense Matrix[0,0].");
    tester.expect_near(exp_dense_result.matrix(0, 1), static_cast<T>(2.71828F), NEAR_LIMIT_STRICT * static_cast<T>(10.0F),
        "check exp Dense Matrix[0,1].");

    /* exp - Diagonal Matrix */
    T exp_diag_input_array[3] = { 0, 1, 0 };
    Matrix<DefDiag, T, 3> exp_diag_input(exp_diag_input_array);

    Matrix<DefDiag, T, 3> exp_diag_result = PythonNumpy::exp(exp_diag_input);

    T exp_diag_expected_array[3] = { 1, static_cast<T>(2.71828F), 1 };
    Matrix<DefDiag, T, 3> exp_diag_expected(exp_diag_expected_array);

    tester.expect_near(exp_diag_result.matrix.data[0], exp_diag_expected.matrix.data[0], NEAR_LIMIT_STRICT,
        "check exp Diagonal Matrix[0].");

    /* exp - Sparse Matrix */
    Matrix<DefSparse, T, 3, 3,
        SparseAvailable<
        ColumnAvailable<false, true, false>,
        ColumnAvailable<false, false, false>,
        ColumnAvailable<false, false, false>>
        > exp_sparse_input({ 1.0F });

    auto exp_sparse_result = PythonNumpy::exp(exp_sparse_input);

    auto exp_sparse_result_dense = exp_sparse_result.create_dense();

    Matrix<DefDense, T, 3, 3> exp_sparse_expected_dense({
        {0.0F, static_cast<T>(2.71828F), 0.0F},
        {0.0F, 0.0F, 0.0F},
        {0.0F, 0.0F, 0.0F}
    });

    tester.expect_near(exp_sparse_result_dense.matrix(0, 0), exp_sparse_expected_dense.matrix(0, 0), NEAR_LIMIT_STRICT,
        "check exp Sparse Matrix[0,0].");

    /* exp - Augmented Matrix */
    Matrix<DefDense, T, 1, 1> exp_aug_A11({ {0} });
    Matrix<DefDense, T, 1, 1> exp_aug_A12({ {1} });
    Matrix<DefDense, T, 1, 1> exp_aug_A21({ {0} });
    Matrix<DefDense, T, 1, 1> exp_aug_A22({ {0} });

    auto exp_augmented_input = make_AugmentedMatrix(exp_aug_A11, exp_aug_A12, exp_aug_A21, exp_aug_A22);

    auto exp_augmented_result = PythonNumpy::exp(exp_augmented_input);

    auto exp_augmented_result_dense = exp_augmented_result.template to_matrix<Matrix<DefDense, T, 2, 2>>();

    Matrix<DefDense, T, 2, 2> exp_augmented_expected({
        {1.0F, static_cast<T>(2.71828F)},
        {1.0F, 1.0F}
    });

    tester.expect_near(exp_augmented_result_dense.matrix(0, 0), exp_augmented_expected.matrix(0, 0), NEAR_LIMIT_STRICT,
        "check exp AugmentedMatrix[0,0].");

    /* exp2 - Scalar */
    T exp2_scalar_input = static_cast<T>(3.0F);
    T exp2_scalar_result = PythonNumpy::exp2(exp2_scalar_input);
    T exp2_scalar_expected = static_cast<T>(8.0F);
    tester.expect_near(exp2_scalar_result, exp2_scalar_expected, NEAR_LIMIT_STRICT,
        "check exp2 Scalar.");

    /* exp2 - Dense Matrix */
    Matrix<DefDense, T, 2, 2> exp2_dense_input({
        {0, 1},
        {2, 0}
    });

    Matrix<DefDense, T, 2, 2> exp2_dense_result = PythonNumpy::exp2(exp2_dense_input);

    tester.expect_near(exp2_dense_result.matrix(0, 0), static_cast<T>(1.0F), NEAR_LIMIT_STRICT,
        "check exp2 Dense Matrix[0,0].");
    tester.expect_near(exp2_dense_result.matrix(0, 1), static_cast<T>(2.0F), NEAR_LIMIT_STRICT,
        "check exp2 Dense Matrix[0,1].");
    tester.expect_near(exp2_dense_result.matrix(1, 0), static_cast<T>(4.0F), NEAR_LIMIT_STRICT,
        "check exp2 Dense Matrix[1,0].");

    /* exp2 - Diagonal Matrix */
    T exp2_diag_input_array[3] = { 0, 1, 2 };
    Matrix<DefDiag, T, 3> exp2_diag_input(exp2_diag_input_array);

    Matrix<DefDiag, T, 3> exp2_diag_result = PythonNumpy::exp2(exp2_diag_input);

    T exp2_diag_expected_array[3] = { 1, 2, 4 };
    Matrix<DefDiag, T, 3> exp2_diag_expected(exp2_diag_expected_array);

    tester.expect_near(exp2_diag_result.matrix.data, exp2_diag_expected.matrix.data, NEAR_LIMIT_STRICT,
        "check exp2 Diagonal Matrix.");

    /* exp2 - Sparse Matrix */
    Matrix<DefSparse, T, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<false, true, false>,
        ColumnAvailable<false, false, true>>
        > exp2_sparse_input({ 1.0F, 2.0F, 0.0F });

    auto exp2_sparse_result = PythonNumpy::exp2(exp2_sparse_input);

    auto exp2_sparse_result_dense = exp2_sparse_result.create_dense();

    Matrix<DefDense, T, 3, 3> exp2_sparse_expected_dense({
        {2.0F, 0.0F, 0.0F},
        {0.0F, 4.0F, 0.0F},
        {0.0F, 0.0F, 1.0F}
    });

    tester.expect_near(exp2_sparse_result_dense.matrix.data, exp2_sparse_expected_dense.matrix.data, NEAR_LIMIT_STRICT,
        "check exp2 Sparse Matrix.");

    /* exp2 - Augmented Matrix */
    Matrix<DefDense, T, 1, 1> exp2_aug_A11({ {0} });
    Matrix<DefDense, T, 1, 1> exp2_aug_A12({ {1} });
    Matrix<DefDense, T, 1, 1> exp2_aug_A21({ {2} });
    Matrix<DefDense, T, 1, 1> exp2_aug_A22({ {0} });

    auto exp2_augmented_input = make_AugmentedMatrix(exp2_aug_A11, exp2_aug_A12, exp2_aug_A21, exp2_aug_A22);

    auto exp2_augmented_result = PythonNumpy::exp2(exp2_augmented_input);

    auto exp2_augmented_result_dense = exp2_augmented_result.template to_matrix<Matrix<DefDense, T, 2, 2>>();

    Matrix<DefDense, T, 2, 2> exp2_augmented_expected({
        {1.0F, 2.0F},
        {4.0F, 1.0F}
    });

    tester.expect_near(exp2_augmented_result_dense.matrix.data, exp2_augmented_expected.matrix.data, NEAR_LIMIT_STRICT,
        "check exp2 AugmentedMatrix.");

    /* log - Scalar */
    T log_scalar_input = static_cast<T>(2.71828F);
    T log_scalar_result = PythonNumpy::log(log_scalar_input);
    T log_scalar_expected = static_cast<T>(1.0F);
    tester.expect_near(log_scalar_result, log_scalar_expected, NEAR_LIMIT_STRICT * static_cast<T>(10.0F),
        "check log Scalar.");

    /* log - Dense Matrix */
    Matrix<DefDense, T, 2, 2> log_dense_input({
        {1, 2.71828F},
        {7.389F, 1}
    });

    Matrix<DefDense, T, 2, 2> log_dense_result = PythonNumpy::log(log_dense_input);

    tester.expect_near(log_dense_result.matrix(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check log Dense Matrix[0,0].");
    tester.expect_near(log_dense_result.matrix(0, 1), static_cast<T>(1.0F), NEAR_LIMIT_STRICT * static_cast<T>(10.0F),
        "check log Dense Matrix[0,1].");

    /* log - Diagonal Matrix */
    T log_diag_input_array[3] = { 1, 2.71828F, 7.389F };
    Matrix<DefDiag, T, 3> log_diag_input(log_diag_input_array);

    Matrix<DefDiag, T, 3> log_diag_result = PythonNumpy::log(log_diag_input);

    tester.expect_near(log_diag_result.matrix.data[0], static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check log Diagonal Matrix[0].");
    tester.expect_near(log_diag_result.matrix.data[1], static_cast<T>(1.0F), NEAR_LIMIT_STRICT * static_cast<T>(10.0F),
        "check log Diagonal Matrix[1].");

    /* log - Sparse Matrix */
    Matrix<DefSparse, T, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<false, true, false>,
        ColumnAvailable<false, false, false>>
        > log_sparse_input({ 1.0F, 2.71828F });

    auto log_sparse_result = PythonNumpy::log(log_sparse_input);

    auto log_sparse_result_dense = log_sparse_result.create_dense();

    Matrix<DefDense, T, 3, 3> log_sparse_expected_dense({
        {0.0F, 0.0F, 0.0F},
        {0.0F, 1.0F, 0.0F},
        {0.0F, 0.0F, 0.0F}
    });

    tester.expect_near(log_sparse_result_dense.matrix(0, 0), log_sparse_expected_dense.matrix(0, 0), NEAR_LIMIT_STRICT,
        "check log Sparse Matrix[0,0].");

    /* log - Augmented Matrix */
    Matrix<DefDense, T, 1, 1> log_aug_A11({ {1} });
    Matrix<DefDense, T, 1, 1> log_aug_A12({ {2.71828F} });
    Matrix<DefDense, T, 1, 1> log_aug_A21({ {7.389F} });
    Matrix<DefDense, T, 1, 1> log_aug_A22({ {1} });

    auto log_augmented_input = make_AugmentedMatrix(log_aug_A11, log_aug_A12, log_aug_A21, log_aug_A22);

    auto log_augmented_result = PythonNumpy::log(log_augmented_input);

    auto log_augmented_result_dense = log_augmented_result.template to_matrix<Matrix<DefDense, T, 2, 2>>();

    tester.expect_near(log_augmented_result_dense.matrix(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check log AugmentedMatrix[0,0].");

    /* log2 - Scalar */
    T log2_scalar_input = static_cast<T>(8.0F);
    T log2_scalar_result = PythonNumpy::log2(log2_scalar_input);
    T log2_scalar_expected = static_cast<T>(3.0F);
    tester.expect_near(log2_scalar_result, log2_scalar_expected, NEAR_LIMIT_STRICT,
        "check log2 Scalar.");

    /* log2 - Dense Matrix */
    Matrix<DefDense, T, 2, 2> log2_dense_input({
        {1, 2},
        {4, 8}
    });

    Matrix<DefDense, T, 2, 2> log2_dense_result = PythonNumpy::log2(log2_dense_input);

    tester.expect_near(log2_dense_result.matrix(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check log2 Dense Matrix[0,0].");
    tester.expect_near(log2_dense_result.matrix(0, 1), static_cast<T>(1.0F), NEAR_LIMIT_STRICT,
        "check log2 Dense Matrix[0,1].");
    tester.expect_near(log2_dense_result.matrix(1, 0), static_cast<T>(2.0F), NEAR_LIMIT_STRICT,
        "check log2 Dense Matrix[1,0].");

    /* log2 - Diagonal Matrix */
    T log2_diag_input_array[3] = { 1, 2, 4 };
    Matrix<DefDiag, T, 3> log2_diag_input(log2_diag_input_array);

    Matrix<DefDiag, T, 3> log2_diag_result = PythonNumpy::log2(log2_diag_input);

    T log2_diag_expected_array[3] = { 0, 1, 2 };
    Matrix<DefDiag, T, 3> log2_diag_expected(log2_diag_expected_array);

    tester.expect_near(log2_diag_result.matrix.data, log2_diag_expected.matrix.data, NEAR_LIMIT_STRICT,
        "check log2 Diagonal Matrix.");

    /* log2 - Sparse Matrix */
    Matrix<DefSparse, T, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<false, true, false>,
        ColumnAvailable<false, false, true>>
        > log2_sparse_input({ 1.0F, 2.0F, 4.0F });

    auto log2_sparse_result = PythonNumpy::log2(log2_sparse_input);

    auto log2_sparse_result_dense = log2_sparse_result.create_dense();

    Matrix<DefDense, T, 3, 3> log2_sparse_expected_dense({
        {0.0F, 0.0F, 0.0F},
        {0.0F, 1.0F, 0.0F},
        {0.0F, 0.0F, 2.0F}
    });

    tester.expect_near(log2_sparse_result_dense.matrix.data, log2_sparse_expected_dense.matrix.data, NEAR_LIMIT_STRICT,
        "check log2 Sparse Matrix.");

    /* log2 - Augmented Matrix */
    Matrix<DefDense, T, 1, 1> log2_aug_A11({ {1} });
    Matrix<DefDense, T, 1, 1> log2_aug_A12({ {2} });
    Matrix<DefDense, T, 1, 1> log2_aug_A21({ {4} });
    Matrix<DefDense, T, 1, 1> log2_aug_A22({ {8} });

    auto log2_augmented_input = make_AugmentedMatrix(log2_aug_A11, log2_aug_A12, log2_aug_A21, log2_aug_A22);

    auto log2_augmented_result = PythonNumpy::log2(log2_augmented_input);

    auto log2_augmented_result_dense = log2_augmented_result.template to_matrix<Matrix<DefDense, T, 2, 2>>();

    Matrix<DefDense, T, 2, 2> log2_augmented_expected({
        {0.0F, 1.0F},
        {2.0F, 3.0F}
    });

    tester.expect_near(log2_augmented_result_dense.matrix.data, log2_augmented_expected.matrix.data, NEAR_LIMIT_STRICT,
        "check log2 AugmentedMatrix.");

    /* log10 - Scalar */
    T log10_scalar_input = static_cast<T>(100.0F);
    T log10_scalar_result = PythonNumpy::log10(log10_scalar_input);
    T log10_scalar_expected = static_cast<T>(2.0F);
    tester.expect_near(log10_scalar_result, log10_scalar_expected, NEAR_LIMIT_STRICT,
        "check log10 Scalar.");

    /* log10 - Dense Matrix */
    Matrix<DefDense, T, 2, 2> log10_dense_input({
        {1, 10},
        {100, 1}
    });

    Matrix<DefDense, T, 2, 2> log10_dense_result = PythonNumpy::log10(log10_dense_input);

    tester.expect_near(log10_dense_result.matrix(1, 0), static_cast<T>(2.0F), NEAR_LIMIT_STRICT,
        "check log10 Dense Matrix[1,0].");

    /* log10 - Diagonal Matrix */
    T log10_diag_input_array[3] = { 1, 10, 100 };
    Matrix<DefDiag, T, 3> log10_diag_input(log10_diag_input_array);

    Matrix<DefDiag, T, 3> log10_diag_result = PythonNumpy::log10(log10_diag_input);

    T log10_diag_expected_array[3] = { 0, 1, 2 };
    Matrix<DefDiag, T, 3> log10_diag_expected(log10_diag_expected_array);

    tester.expect_near(log10_diag_result.matrix.data, log10_diag_expected.matrix.data, NEAR_LIMIT_STRICT,
        "check log10 Diagonal Matrix.");

    /* log10 - Sparse Matrix */
    Matrix<DefSparse, T, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<false, true, false>,
        ColumnAvailable<false, false, true>>
        > log10_sparse_input({ 1.0F, 10.0F, 100.0F });

    auto log10_sparse_result = PythonNumpy::log10(log10_sparse_input);

    auto log10_sparse_result_dense = log10_sparse_result.create_dense();

    Matrix<DefDense, T, 3, 3> log10_sparse_expected_dense({
        {0.0F, 0.0F, 0.0F},
        {0.0F, 1.0F, 0.0F},
        {0.0F, 0.0F, 2.0F}
    });

    tester.expect_near(log10_sparse_result_dense.matrix.data, log10_sparse_expected_dense.matrix.data, NEAR_LIMIT_STRICT,
        "check log10 Sparse Matrix.");

    /* log10 - Augmented Matrix */
    Matrix<DefDense, T, 1, 1> log10_aug_A11({ {1} });
    Matrix<DefDense, T, 1, 1> log10_aug_A12({ {10} });
    Matrix<DefDense, T, 1, 1> log10_aug_A21({ {100} });
    Matrix<DefDense, T, 1, 1> log10_aug_A22({ {1000} });

    auto log10_augmented_input = make_AugmentedMatrix(log10_aug_A11, log10_aug_A12, log10_aug_A21, log10_aug_A22);

    auto log10_augmented_result = PythonNumpy::log10(log10_augmented_input);

    auto log10_augmented_result_dense = log10_augmented_result.template to_matrix<Matrix<DefDense, T, 2, 2>>();

    Matrix<DefDense, T, 2, 2> log10_augmented_expected({
        {0.0F, 1.0F},
        {2.0F, 3.0F}
    });

    tester.expect_near(log10_augmented_result_dense.matrix.data, log10_augmented_expected.matrix.data, NEAR_LIMIT_STRICT,
        "check log10 AugmentedMatrix.");

    /* pow - Scalar */
    T pow_scalar_input1 = static_cast<T>(2.0F);
    T pow_scalar_input2 = static_cast<T>(3.0F);
    T pow_scalar_result = PythonNumpy::pow(pow_scalar_input1, pow_scalar_input2);
    T pow_scalar_expected = static_cast<T>(8.0F);
    tester.expect_near(pow_scalar_result, pow_scalar_expected, NEAR_LIMIT_STRICT,
        "check pow Scalar.");

    /* pow - Dense Matrix */
    Matrix<DefDense, T, 2, 3> pow_dense_input({
        {1.0F, 2.0F, 3.0F},
        {4.0F, 5.0F, 6.0F}
    });

    Matrix<DefDense, T, 2, 3> pow_dense_result = PythonNumpy::pow(pow_dense_input, static_cast<T>(2.0F));

    Matrix<DefDense, T, 2, 3> pow_dense_expected({
        {1.0F, 4.0F, 9.0F},
        {16.0F, 25.0F, 36.0F}
    });

    tester.expect_near(pow_dense_result.matrix.data, pow_dense_expected.matrix.data, NEAR_LIMIT_STRICT,
        "check pow Dense Matrix.");

    /* pow - Diagonal Matrix */
    T pow_diag_input_array[3] = { 1.0F, 2.0F, 3.0F };
    Matrix<DefDiag, T, 3> pow_diag_input(pow_diag_input_array);

    Matrix<DefDiag, T, 3> pow_diag_result = PythonNumpy::pow(pow_diag_input, static_cast<T>(2.0F));

    T pow_diag_expected_array[3] = { 1.0F, 4.0F, 9.0F };
    Matrix<DefDiag, T, 3> pow_diag_expected(pow_diag_expected_array);

    tester.expect_near(pow_diag_result.matrix.data, pow_diag_expected.matrix.data, NEAR_LIMIT_STRICT,
        "check pow Diagonal Matrix.");

    /* pow - Sparse Matrix */
    Matrix<DefSparse, T, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<false, true, false>,
        ColumnAvailable<false, false, true>>
        > pow_sparse_input({ 1.0F, 2.0F, 3.0F });

    auto pow_sparse_result = PythonNumpy::pow(pow_sparse_input, static_cast<T>(2.0F));

    auto pow_sparse_result_dense = pow_sparse_result.create_dense();

    Matrix<DefDense, T, 3, 3> pow_sparse_expected_dense({
        {1.0F, 0.0F, 0.0F},
        {0.0F, 4.0F, 0.0F},
        {0.0F, 0.0F, 9.0F}
    });

    tester.expect_near(pow_sparse_result_dense.matrix.data, pow_sparse_expected_dense.matrix.data, NEAR_LIMIT_STRICT,
        "check pow Sparse Matrix.");

    /* pow - Augmented Matrix */
    Matrix<DefDense, T, 1, 1> pow_aug_A11({ {1} });
    Matrix<DefDense, T, 1, 1> pow_aug_A12({ {2} });
    Matrix<DefDense, T, 1, 1> pow_aug_A21({ {3} });
    Matrix<DefDense, T, 1, 1> pow_aug_A22({ {4} });

    auto pow_augmented_input = make_AugmentedMatrix(pow_aug_A11, pow_aug_A12, pow_aug_A21, pow_aug_A22);

    auto pow_augmented_result = PythonNumpy::pow(pow_augmented_input, static_cast<T>(2.0F));

    auto pow_augmented_result_dense = pow_augmented_result.template to_matrix<Matrix<DefDense, T, 2, 2>>();

    Matrix<DefDense, T, 2, 2> pow_augmented_expected({
        {1.0F, 4.0F},
        {9.0F, 16.0F}
    });

    tester.expect_near(pow_augmented_result_dense.matrix.data, pow_augmented_expected.matrix.data, NEAR_LIMIT_STRICT,
        "check pow AugmentedMatrix.");

    /* sin - Scalar */
    T sin_scalar_input = static_cast<T>(0.0F);
    T sin_scalar_result = PythonNumpy::sin(sin_scalar_input);
    T sin_scalar_expected = static_cast<T>(0.0F);
    tester.expect_near(sin_scalar_result, sin_scalar_expected, NEAR_LIMIT_STRICT,
        "check sin Scalar.");

    /* sin - Dense Matrix */
    Matrix<DefDense, T, 2, 2> sin_dense_input({
        {0, static_cast<T>(PythonNumpy::HALF_PI)},
        {static_cast<T>(PythonNumpy::PI), 0}
    });

    Matrix<DefDense, T, 2, 2> sin_dense_result = PythonNumpy::sin(sin_dense_input);

    tester.expect_near(sin_dense_result.matrix(0, 1), static_cast<T>(1.0F), NEAR_LIMIT_STRICT,
        "check sin Dense Matrix[0,1].");

    /* sin - Diagonal Matrix */
    T sin_diag_input_array[3] = { 0, static_cast<T>(PythonNumpy::HALF_PI), static_cast<T>(PythonNumpy::PI) };
    Matrix<DefDiag, T, 3> sin_diag_input(sin_diag_input_array);

    Matrix<DefDiag, T, 3> sin_diag_result = PythonNumpy::sin(sin_diag_input);

    tester.expect_near(sin_diag_result.matrix.data[0], static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check sin Diagonal Matrix[0].");
    tester.expect_near(sin_diag_result.matrix.data[1], static_cast<T>(1.0F), NEAR_LIMIT_STRICT,
        "check sin Diagonal Matrix[1].");

    /* sin - Sparse Matrix */
    Matrix<DefSparse, T, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<false, true, false>,
        ColumnAvailable<false, false, false>>
        > sin_sparse_input({ 0.0F, static_cast<T>(PythonNumpy::HALF_PI) });

    auto sin_sparse_result = PythonNumpy::sin(sin_sparse_input);

    auto sin_sparse_result_dense = sin_sparse_result.create_dense();

    tester.expect_near(sin_sparse_result_dense.matrix(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check sin Sparse Matrix[0,0].");
    tester.expect_near(sin_sparse_result_dense.matrix(1, 1), static_cast<T>(1.0F), NEAR_LIMIT_STRICT,
        "check sin Sparse Matrix[1,1].");

    /* sin - Augmented Matrix */
    Matrix<DefDense, T, 1, 1> sin_aug_A11({ {0} });
    Matrix<DefDense, T, 1, 1> sin_aug_A12({ {static_cast<T>(PythonNumpy::HALF_PI)} });
    Matrix<DefDense, T, 1, 1> sin_aug_A21({ {static_cast<T>(PythonNumpy::PI)} });
    Matrix<DefDense, T, 1, 1> sin_aug_A22({ {0} });

    auto sin_augmented_input = make_AugmentedMatrix(sin_aug_A11, sin_aug_A12, sin_aug_A21, sin_aug_A22);

    auto sin_augmented_result = PythonNumpy::sin(sin_augmented_input);

    auto sin_augmented_result_dense = sin_augmented_result.template to_matrix<Matrix<DefDense, T, 2, 2>>();

    tester.expect_near(sin_augmented_result_dense.matrix(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check sin AugmentedMatrix[0,0].");

    /* cos - Scalar */
    T cos_scalar_input = static_cast<T>(0.0F);
    T cos_scalar_result = PythonNumpy::cos(cos_scalar_input);
    T cos_scalar_expected = static_cast<T>(1.0F);
    tester.expect_near(cos_scalar_result, cos_scalar_expected, NEAR_LIMIT_STRICT,
        "check cos Scalar.");

    /* cos - Dense Matrix */
    Matrix<DefDense, T, 2, 2> cos_dense_input({
        {0, static_cast<T>(PythonNumpy::PI)},
        {static_cast<T>(PythonNumpy::HALF_PI), 0}
    });

    Matrix<DefDense, T, 2, 2> cos_dense_result = PythonNumpy::cos(cos_dense_input);

    tester.expect_near(cos_dense_result.matrix(0, 0), static_cast<T>(1.0F), NEAR_LIMIT_STRICT,
        "check cos Dense Matrix[0,0].");
    tester.expect_near(cos_dense_result.matrix(0, 1), static_cast<T>(-1.0F), NEAR_LIMIT_STRICT,
        "check cos Dense Matrix[0,1].");

    /* cos - Diagonal Matrix */
    T cos_diag_input_array[3] = { 0, static_cast<T>(PythonNumpy::PI), static_cast<T>(PythonNumpy::HALF_PI) };
    Matrix<DefDiag, T, 3> cos_diag_input(cos_diag_input_array);

    Matrix<DefDiag, T, 3> cos_diag_result = PythonNumpy::cos(cos_diag_input);

    tester.expect_near(cos_diag_result.matrix.data[0], static_cast<T>(1.0F), NEAR_LIMIT_STRICT,
        "check cos Diagonal Matrix[0].");
    tester.expect_near(cos_diag_result.matrix.data[1], static_cast<T>(-1.0F), NEAR_LIMIT_STRICT,
        "check cos Diagonal Matrix[1].");

    /* cos - Sparse Matrix */
    Matrix<DefSparse, T, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<false, true, false>,
        ColumnAvailable<false, false, false>>
        > cos_sparse_input({ 0.0F, static_cast<T>(PythonNumpy::PI) });

    auto cos_sparse_result = PythonNumpy::cos(cos_sparse_input);

    auto cos_sparse_result_dense = cos_sparse_result.create_dense();

    tester.expect_near(cos_sparse_result_dense.matrix(0, 0), static_cast<T>(1.0F), NEAR_LIMIT_STRICT,
        "check cos Sparse Matrix[0,0].");
    tester.expect_near(cos_sparse_result_dense.matrix(1, 1), static_cast<T>(-1.0F), NEAR_LIMIT_STRICT,
        "check cos Sparse Matrix[1,1].");

    /* cos - Augmented Matrix */
    Matrix<DefDense, T, 1, 1> cos_aug_A11({ {0} });
    Matrix<DefDense, T, 1, 1> cos_aug_A12({ {static_cast<T>(PythonNumpy::PI)} });
    Matrix<DefDense, T, 1, 1> cos_aug_A21({ {static_cast<T>(PythonNumpy::HALF_PI)} });
    Matrix<DefDense, T, 1, 1> cos_aug_A22({ {0} });

    auto cos_augmented_input = make_AugmentedMatrix(cos_aug_A11, cos_aug_A12, cos_aug_A21, cos_aug_A22);

    auto cos_augmented_result = PythonNumpy::cos(cos_augmented_input);

    auto cos_augmented_result_dense = cos_augmented_result.template to_matrix<Matrix<DefDense, T, 2, 2>>();

    tester.expect_near(cos_augmented_result_dense.matrix(0, 0), static_cast<T>(1.0F), NEAR_LIMIT_STRICT,
        "check cos AugmentedMatrix[0,0].");

    /* tan - Scalar */
    T tan_scalar_input = static_cast<T>(0.0F);
    T tan_scalar_result = PythonNumpy::tan(tan_scalar_input);
    T tan_scalar_expected = static_cast<T>(0.0F);
    tester.expect_near(tan_scalar_result, tan_scalar_expected, NEAR_LIMIT_STRICT,
        "check tan Scalar.");

    /* tan - Dense Matrix */
    Matrix<DefDense, T, 2, 2> tan_dense_input({
        {0, static_cast<T>(PythonNumpy::PI)},
        {static_cast<T>(PythonNumpy::HALF_PI), 0}
    });

    Matrix<DefDense, T, 2, 2> tan_dense_result = PythonNumpy::tan(tan_dense_input);

    tester.expect_near(tan_dense_result.matrix(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check tan Dense Matrix[0,0].");

    /* tan - Diagonal Matrix */
    T tan_diag_input_array[3] = { 0, 1, 0 };
    Matrix<DefDiag, T, 3> tan_diag_input(tan_diag_input_array);

    Matrix<DefDiag, T, 3> tan_diag_result = PythonNumpy::tan(tan_diag_input);

    tester.expect_near(tan_diag_result.matrix.data[0], static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check tan Diagonal Matrix[0].");

    /* tan - Sparse Matrix */
    Matrix<DefSparse, T, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<false, false, false>,
        ColumnAvailable<false, false, false>>
        > tan_sparse_input({ 0.0F });

    auto tan_sparse_result = PythonNumpy::tan(tan_sparse_input);

    auto tan_sparse_result_dense = tan_sparse_result.create_dense();

    tester.expect_near(tan_sparse_result_dense.matrix(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check tan Sparse Matrix[0,0].");

    /* tan - Augmented Matrix */
    Matrix<DefDense, T, 1, 1> tan_aug_A11({ {0} });
    Matrix<DefDense, T, 1, 1> tan_aug_A12({ {1} });
    Matrix<DefDense, T, 1, 1> tan_aug_A21({ {0} });
    Matrix<DefDense, T, 1, 1> tan_aug_A22({ {0} });

    auto tan_augmented_input = make_AugmentedMatrix(tan_aug_A11, tan_aug_A12, tan_aug_A21, tan_aug_A22);

    auto tan_augmented_result = PythonNumpy::tan(tan_augmented_input);

    auto tan_augmented_result_dense = tan_augmented_result.template to_matrix<Matrix<DefDense, T, 2, 2>>();

    tester.expect_near(tan_augmented_result_dense.matrix(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check tan AugmentedMatrix[0,0].");

    /* asin - Scalar */
    T asin_scalar_input = static_cast<T>(0.0F);
    T asin_scalar_result = PythonNumpy::asin(asin_scalar_input);
    T asin_scalar_expected = static_cast<T>(0.0F);
    tester.expect_near(asin_scalar_result, asin_scalar_expected, NEAR_LIMIT_STRICT,
        "check asin Scalar.");

    /* asin - Dense Matrix */
    Matrix<DefDense, T, 2, 2> asin_dense_input({
        {0, 0.5F},
        {1, 0}
    });

    Matrix<DefDense, T, 2, 2> asin_dense_result = PythonNumpy::asin(asin_dense_input);

    tester.expect_near(asin_dense_result.matrix(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check asin Dense Matrix[0,0].");

    /* asin - Diagonal Matrix */
    T asin_diag_input_array[3] = { 0, 0.5F, 1 };
    Matrix<DefDiag, T, 3> asin_diag_input(asin_diag_input_array);

    Matrix<DefDiag, T, 3> asin_diag_result = PythonNumpy::asin(asin_diag_input);

    tester.expect_near(asin_diag_result.matrix.data[0], static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check asin Diagonal Matrix[0].");

    /* asin - Sparse Matrix */
    Matrix<DefSparse, T, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<false, true, false>,
        ColumnAvailable<false, false, false>>
        > asin_sparse_input({ 0.0F, 0.5F });

    auto asin_sparse_result = PythonNumpy::asin(asin_sparse_input);

    auto asin_sparse_result_dense = asin_sparse_result.create_dense();

    tester.expect_near(asin_sparse_result_dense.matrix(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check asin Sparse Matrix[0,0].");

    /* asin - Augmented Matrix */
    Matrix<DefDense, T, 1, 1> asin_aug_A11({ {0} });
    Matrix<DefDense, T, 1, 1> asin_aug_A12({ {0.5F} });
    Matrix<DefDense, T, 1, 1> asin_aug_A21({ {1} });
    Matrix<DefDense, T, 1, 1> asin_aug_A22({ {0} });

    auto asin_augmented_input = make_AugmentedMatrix(asin_aug_A11, asin_aug_A12, asin_aug_A21, asin_aug_A22);

    auto asin_augmented_result = PythonNumpy::asin(asin_augmented_input);

    auto asin_augmented_result_dense = asin_augmented_result.template to_matrix<Matrix<DefDense, T, 2, 2>>();

    tester.expect_near(asin_augmented_result_dense.matrix(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check asin AugmentedMatrix[0,0].");

    /* acos - Scalar */
    T acos_scalar_input = static_cast<T>(1.0F);
    T acos_scalar_result = PythonNumpy::acos(acos_scalar_input);
    T acos_scalar_expected = static_cast<T>(0.0F);
    tester.expect_near(acos_scalar_result, acos_scalar_expected, NEAR_LIMIT_STRICT,
        "check acos Scalar.");

    /* acos - Dense Matrix */
    Matrix<DefDense, T, 2, 2> acos_dense_input({
        {1, 0.5F},
        {0, 1}
    });

    Matrix<DefDense, T, 2, 2> acos_dense_result = PythonNumpy::acos(acos_dense_input);

    tester.expect_near(acos_dense_result.matrix(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check acos Dense Matrix[0,0].");

    /* acos - Diagonal Matrix */
    T acos_diag_input_array[3] = { 1, 0.5F, 0 };
    Matrix<DefDiag, T, 3> acos_diag_input(acos_diag_input_array);

    Matrix<DefDiag, T, 3> acos_diag_result = PythonNumpy::acos(acos_diag_input);

    tester.expect_near(acos_diag_result.matrix.data[0], static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check acos Diagonal Matrix[0].");

    /* acos - Sparse Matrix */
    Matrix<DefSparse, T, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<false, true, false>,
        ColumnAvailable<false, false, false>>
        > acos_sparse_input({ 1.0F, 0.5F });

    auto acos_sparse_result = PythonNumpy::acos(acos_sparse_input);

    auto acos_sparse_result_dense = acos_sparse_result.create_dense();

    tester.expect_near(acos_sparse_result_dense.matrix(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check acos Sparse Matrix[0,0].");

    /* acos - Augmented Matrix */
    Matrix<DefDense, T, 1, 1> acos_aug_A11({ {1} });
    Matrix<DefDense, T, 1, 1> acos_aug_A12({ {0.5F} });
    Matrix<DefDense, T, 1, 1> acos_aug_A21({ {0} });
    Matrix<DefDense, T, 1, 1> acos_aug_A22({ {1} });

    auto acos_augmented_input = make_AugmentedMatrix(acos_aug_A11, acos_aug_A12, acos_aug_A21, acos_aug_A22);

    auto acos_augmented_result = PythonNumpy::acos(acos_augmented_input);

    auto acos_augmented_result_dense = acos_augmented_result.template to_matrix<Matrix<DefDense, T, 2, 2>>();

    tester.expect_near(acos_augmented_result_dense.matrix(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check acos AugmentedMatrix[0,0].");

    /* atan - Scalar */
    T atan_scalar_input = static_cast<T>(0.0F);
    T atan_scalar_result = PythonNumpy::atan(atan_scalar_input);
    T atan_scalar_expected = static_cast<T>(0.0F);
    tester.expect_near(atan_scalar_result, atan_scalar_expected, NEAR_LIMIT_STRICT,
        "check atan Scalar.");

    /* atan - Dense Matrix */
    Matrix<DefDense, T, 2, 2> atan_dense_input({
        {0, 1},
        {0, 1}
    });

    Matrix<DefDense, T, 2, 2> atan_dense_result = PythonNumpy::atan(atan_dense_input);

    tester.expect_near(atan_dense_result.matrix(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check atan Dense Matrix[0,0].");

    /* atan - Diagonal Matrix */
    T atan_diag_input_array[3] = { 0, 1, 0 };
    Matrix<DefDiag, T, 3> atan_diag_input(atan_diag_input_array);

    Matrix<DefDiag, T, 3> atan_diag_result = PythonNumpy::atan(atan_diag_input);

    tester.expect_near(atan_diag_result.matrix.data[0], static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check atan Diagonal Matrix[0].");

    /* atan - Sparse Matrix */
    Matrix<DefSparse, T, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<false, true, false>,
        ColumnAvailable<false, false, false>>
        > atan_sparse_input({ 0.0F, 1.0F });

    auto atan_sparse_result = PythonNumpy::atan(atan_sparse_input);

    auto atan_sparse_result_dense = atan_sparse_result.create_dense();

    tester.expect_near(atan_sparse_result_dense.matrix(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check atan Sparse Matrix[0,0].");

    /* atan - Augmented Matrix */
    Matrix<DefDense, T, 1, 1> atan_aug_A11({ {0} });
    Matrix<DefDense, T, 1, 1> atan_aug_A12({ {1} });
    Matrix<DefDense, T, 1, 1> atan_aug_A21({ {0} });
    Matrix<DefDense, T, 1, 1> atan_aug_A22({ {1} });

    auto atan_augmented_input = make_AugmentedMatrix(atan_aug_A11, atan_aug_A12, atan_aug_A21, atan_aug_A22);

    auto atan_augmented_result = PythonNumpy::atan(atan_augmented_input);

    auto atan_augmented_result_dense = atan_augmented_result.template to_matrix<Matrix<DefDense, T, 2, 2>>();

    tester.expect_near(atan_augmented_result_dense.matrix(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check atan AugmentedMatrix[0,0].");

    /* atan2 - Scalar */
    T atan2_scalar_input1 = static_cast<T>(0.0F);
    T atan2_scalar_input2 = static_cast<T>(1.0F);
    T atan2_scalar_result = PythonNumpy::atan2(atan2_scalar_input1, atan2_scalar_input2);
    T atan2_scalar_expected = static_cast<T>(0.0F);
    tester.expect_near(atan2_scalar_result, atan2_scalar_expected, NEAR_LIMIT_STRICT,
        "check atan2 Scalar.");

    /* atan2 - Dense Matrix */
    Matrix<DefDense, T, 2, 2> atan2_dense_y({
        {0, 1},
        {1, 1}
    });

    Matrix<DefDense, T, 2, 2> atan2_dense_x({
        {1, 0},
        {1, 0}
    });

    Matrix<DefDense, T, 2, 2> atan2_dense_result = PythonNumpy::atan2(atan2_dense_y, atan2_dense_x);

    // Expected values: atan2(0,1)=0, atan2(1,0)~1.5708, atan2(1,1)~0.7854
    tester.expect_near(atan2_dense_result.matrix(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check atan2 Dense Matrix[0,0].");
    tester.expect_near(atan2_dense_result.matrix(0, 1), static_cast<T>(1.5708F), NEAR_LIMIT_STRICT,
        "check atan2 Dense Matrix[0,1].");
    tester.expect_near(atan2_dense_result.matrix(1, 0), static_cast<T>(0.7854F), NEAR_LIMIT_STRICT,
        "check atan2 Dense Matrix[1,0].");
    tester.expect_near(atan2_dense_result.matrix(1, 1), static_cast<T>(1.5708F), NEAR_LIMIT_STRICT,
        "check atan2 Dense Matrix[1,1].");

    /* atan2 - Diagonal Matrix */
    T atan2_diag_y_array[3] = { 0, 1, 1 };
    Matrix<DefDiag, T, 3> atan2_diag_y(atan2_diag_y_array);

    T atan2_diag_x_array[3] = { 1, 1, 0 };
    Matrix<DefDiag, T, 3> atan2_diag_x(atan2_diag_x_array);

    Matrix<DefDiag, T, 3> atan2_diag_result = PythonNumpy::atan2(atan2_diag_y, atan2_diag_x);

    // Expected values: atan2(0,1)=0, atan2(1,1)~0.7854, atan2(1,0)~1.5708
    tester.expect_near(atan2_diag_result.matrix.data[0], static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check atan2 Diagonal Matrix[0].");
    tester.expect_near(atan2_diag_result.matrix.data[1], static_cast<T>(0.7854F), NEAR_LIMIT_STRICT,
        "check atan2 Diagonal Matrix[1].");
    tester.expect_near(atan2_diag_result.matrix.data[2], static_cast<T>(1.5708F), NEAR_LIMIT_STRICT,
        "check atan2 Diagonal Matrix[2].");

    /* atan2 - Sparse Matrix */
    Matrix<DefSparse, T, 2, 2,
        SparseAvailable<
        ColumnAvailable<true, true>,
        ColumnAvailable<true, true>>
        > atan2_sparse_y({ 0.0F, 1.0F, 1.0F, 1.0F });

    Matrix<DefSparse, T, 2, 2,
        SparseAvailable<
        ColumnAvailable<true, true>,
        ColumnAvailable<true, true>>
        > atan2_sparse_x({ 1.0F, 0.0F, 1.0F, 0.0F });

    auto atan2_sparse_result = PythonNumpy::atan2(atan2_sparse_y, atan2_sparse_x);

    auto atan2_sparse_result_dense = atan2_sparse_result.create_dense();

    // Expected values: atan2(0,1)=0, atan2(1,0)~1.5708, atan2(1,1)~0.7854
    tester.expect_near(atan2_sparse_result_dense.matrix(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check atan2 Sparse Matrix[0,0].");
    tester.expect_near(atan2_sparse_result_dense.matrix(0, 1), static_cast<T>(1.5708F), NEAR_LIMIT_STRICT,
        "check atan2 Sparse Matrix[0,1].");
    tester.expect_near(atan2_sparse_result_dense.matrix(1, 0), static_cast<T>(0.7854F), NEAR_LIMIT_STRICT,
        "check atan2 Sparse Matrix[1,0].");
    tester.expect_near(atan2_sparse_result_dense.matrix(1, 1), static_cast<T>(1.5708F), NEAR_LIMIT_STRICT,
        "check atan2 Sparse Matrix[1,1].");

    /* atan2 - Augmented Matrix */
    Matrix<DefDense, T, 2, 2> atan2_aug_A11_y({ {0, 1}, {1, 1} });
    Matrix<DefDense, T, 2, 1> atan2_aug_A12_y({ {0}, {1} });
    Matrix<DefDense, T, 1, 2> atan2_aug_A21_y({ {1, 0} });
    Matrix<DefDense, T, 1, 1> atan2_aug_A22_y({ {1} });

    auto atan2_augmented_y = make_AugmentedMatrix(atan2_aug_A11_y, atan2_aug_A12_y, atan2_aug_A21_y, atan2_aug_A22_y);

    Matrix<DefDense, T, 2, 2> atan2_aug_A11_x({ {1, 0}, {1, 0} });
    Matrix<DefDense, T, 2, 1> atan2_aug_A12_x({ {1}, {1} });
    Matrix<DefDense, T, 1, 2> atan2_aug_A21_x({ {0, 1} });
    Matrix<DefDense, T, 1, 1> atan2_aug_A22_x({ {0} });

    auto atan2_augmented_x = make_AugmentedMatrix(atan2_aug_A11_x, atan2_aug_A12_x, atan2_aug_A21_x, atan2_aug_A22_x);

    auto atan2_augmented_result = PythonNumpy::atan2(atan2_augmented_y, atan2_augmented_x);

    auto atan2_augmented_result_dense = atan2_augmented_result.template to_matrix<Matrix<DefDense, T, 3, 3>>();

    // Expected values based on atan2(y_ij, x_ij)
    tester.expect_near(atan2_augmented_result_dense.matrix(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check atan2 AugmentedMatrix[0,0].");
    tester.expect_near(atan2_augmented_result_dense.matrix(0, 1), static_cast<T>(1.5708F), NEAR_LIMIT_STRICT,
        "check atan2 AugmentedMatrix[0,1].");
    tester.expect_near(atan2_augmented_result_dense.matrix(1, 0), static_cast<T>(0.7854F), NEAR_LIMIT_STRICT,
        "check atan2 AugmentedMatrix[1,0].");

    /* sinh - Scalar */
    T sinh_scalar_input = static_cast<T>(0.0F);
    T sinh_scalar_result = PythonNumpy::sinh(sinh_scalar_input);
    T sinh_scalar_expected = static_cast<T>(0.0F);
    tester.expect_near(sinh_scalar_result, sinh_scalar_expected, NEAR_LIMIT_STRICT,
        "check sinh Scalar.");

    /* sinh - Dense Matrix */
    Matrix<DefDense, T, 2, 2> sinh_dense_input({
        {0, 1},
        {0, 0}
    });

    Matrix<DefDense, T, 2, 2> sinh_dense_result = PythonNumpy::sinh(sinh_dense_input);

    tester.expect_near(sinh_dense_result.matrix(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check sinh Dense Matrix[0,0].");

    /* sinh - Diagonal Matrix */
    T sinh_diag_input_array[3] = { 0, 1, 0 };
    Matrix<DefDiag, T, 3> sinh_diag_input(sinh_diag_input_array);

    Matrix<DefDiag, T, 3> sinh_diag_result = PythonNumpy::sinh(sinh_diag_input);

    tester.expect_near(sinh_diag_result.matrix.data[0], static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check sinh Diagonal Matrix[0].");

    /* sinh - Sparse Matrix */
    Matrix<DefSparse, T, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<false, true, false>,
        ColumnAvailable<false, false, false>>
        > sinh_sparse_input({ 0.0F, 1.0F });

    auto sinh_sparse_result = PythonNumpy::sinh(sinh_sparse_input);

    auto sinh_sparse_result_dense = sinh_sparse_result.create_dense();

    tester.expect_near(sinh_sparse_result_dense.matrix(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check sinh Sparse Matrix[0,0].");

    /* sinh - Augmented Matrix */
    Matrix<DefDense, T, 1, 1> sinh_aug_A11({ {0} });
    Matrix<DefDense, T, 1, 1> sinh_aug_A12({ {1} });
    Matrix<DefDense, T, 1, 1> sinh_aug_A21({ {0} });
    Matrix<DefDense, T, 1, 1> sinh_aug_A22({ {0} });

    auto sinh_augmented_input = make_AugmentedMatrix(sinh_aug_A11, sinh_aug_A12, sinh_aug_A21, sinh_aug_A22);

    auto sinh_augmented_result = PythonNumpy::sinh(sinh_augmented_input);

    auto sinh_augmented_result_dense = sinh_augmented_result.template to_matrix<Matrix<DefDense, T, 2, 2>>();

    tester.expect_near(sinh_augmented_result_dense.matrix(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check sinh AugmentedMatrix[0,0].");

    /* cosh - Scalar */
    T cosh_scalar_input = static_cast<T>(0.0F);
    T cosh_scalar_result = PythonNumpy::cosh(cosh_scalar_input);
    T cosh_scalar_expected = static_cast<T>(1.0F);
    tester.expect_near(cosh_scalar_result, cosh_scalar_expected, NEAR_LIMIT_STRICT,
        "check cosh Scalar.");

    /* cosh - Dense Matrix */
    Matrix<DefDense, T, 2, 2> cosh_dense_input({
        {0, 1},
        {0, 0}
    });

    Matrix<DefDense, T, 2, 2> cosh_dense_result = PythonNumpy::cosh(cosh_dense_input);

    tester.expect_near(cosh_dense_result.matrix(0, 0), static_cast<T>(1.0F), NEAR_LIMIT_STRICT,
        "check cosh Dense Matrix[0,0].");

    /* cosh - Diagonal Matrix */
    T cosh_diag_input_array[3] = { 0, 1, 0 };
    Matrix<DefDiag, T, 3> cosh_diag_input(cosh_diag_input_array);

    Matrix<DefDiag, T, 3> cosh_diag_result = PythonNumpy::cosh(cosh_diag_input);

    tester.expect_near(cosh_diag_result.matrix.data[0], static_cast<T>(1.0F), NEAR_LIMIT_STRICT,
        "check cosh Diagonal Matrix[0].");

    /* cosh - Sparse Matrix */
    Matrix<DefSparse, T, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<false, true, false>,
        ColumnAvailable<false, false, false>>
        > cosh_sparse_input({ 0.0F, 1.0F });

    auto cosh_sparse_result = PythonNumpy::cosh(cosh_sparse_input);

    auto cosh_sparse_result_dense = cosh_sparse_result.create_dense();

    tester.expect_near(cosh_sparse_result_dense.matrix(0, 0), static_cast<T>(1.0F), NEAR_LIMIT_STRICT,
        "check cosh Sparse Matrix[0,0].");

    /* cosh - Augmented Matrix */
    Matrix<DefDense, T, 1, 1> cosh_aug_A11({ {0} });
    Matrix<DefDense, T, 1, 1> cosh_aug_A12({ {1} });
    Matrix<DefDense, T, 1, 1> cosh_aug_A21({ {0} });
    Matrix<DefDense, T, 1, 1> cosh_aug_A22({ {0} });

    auto cosh_augmented_input = make_AugmentedMatrix(cosh_aug_A11, cosh_aug_A12, cosh_aug_A21, cosh_aug_A22);

    auto cosh_augmented_result = PythonNumpy::cosh(cosh_augmented_input);

    auto cosh_augmented_result_dense = cosh_augmented_result.template to_matrix<Matrix<DefDense, T, 2, 2>>();

    tester.expect_near(cosh_augmented_result_dense.matrix(0, 0), static_cast<T>(1.0F), NEAR_LIMIT_STRICT,
        "check cosh AugmentedMatrix[0,0].");

    /* tanh - Scalar */
    T tanh_scalar_input = static_cast<T>(0.0F);
    T tanh_scalar_result = PythonNumpy::tanh(tanh_scalar_input);
    T tanh_scalar_expected = static_cast<T>(0.0F);
    tester.expect_near(tanh_scalar_result, tanh_scalar_expected, NEAR_LIMIT_STRICT,
        "check tanh Scalar.");

    /* tanh - Dense Matrix */
    Matrix<DefDense, T, 2, 2> tanh_dense_input({
        {0, 1},
        {0, 0}
    });

    Matrix<DefDense, T, 2, 2> tanh_dense_result = PythonNumpy::tanh(tanh_dense_input);

    tester.expect_near(tanh_dense_result.matrix(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check tanh Dense Matrix[0,0].");

    /* tanh - Diagonal Matrix */
    T tanh_diag_input_array[3] = { 0, 1, 0 };
    Matrix<DefDiag, T, 3> tanh_diag_input(tanh_diag_input_array);

    Matrix<DefDiag, T, 3> tanh_diag_result = PythonNumpy::tanh(tanh_diag_input);

    T tanh_diag_expected_array[3] = { 0, static_cast<T>(0.76159F), 0 };
    Matrix<DefDiag, T, 3> tanh_diag_expected(tanh_diag_expected_array);

    tester.expect_near(tanh_diag_result.matrix.data[0], tanh_diag_expected.matrix.data[0], NEAR_LIMIT_STRICT,
        "check tanh Diagonal Matrix[0].");

    /* tanh - Sparse Matrix */
    Matrix<DefSparse, T, 3, 3,
        SparseAvailable<
        ColumnAvailable<true, false, false>,
        ColumnAvailable<false, true, false>,
        ColumnAvailable<false, false, false>>
        > tanh_sparse_input({ 0.0F, 1.0F });

    auto tanh_sparse_result = PythonNumpy::tanh(tanh_sparse_input);

    auto tanh_sparse_result_dense = tanh_sparse_result.create_dense();

    tester.expect_near(tanh_sparse_result_dense.matrix(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check tanh Sparse Matrix[0,0].");

    /* tanh - Augmented Matrix */
    Matrix<DefDense, T, 1, 1> tanh_aug_A11({ {0} });
    Matrix<DefDense, T, 1, 1> tanh_aug_A12({ {1} });
    Matrix<DefDense, T, 1, 1> tanh_aug_A21({ {0} });
    Matrix<DefDense, T, 1, 1> tanh_aug_A22({ {0} });

    auto tanh_augmented_input = make_AugmentedMatrix(tanh_aug_A11, tanh_aug_A12, tanh_aug_A21, tanh_aug_A22);

    auto tanh_augmented_result = PythonNumpy::tanh(tanh_augmented_input);

    auto tanh_augmented_result_dense = tanh_augmented_result.template to_matrix<Matrix<DefDense, T, 2, 2>>();

    tester.expect_near(tanh_augmented_result_dense.matrix(0, 0), static_cast<T>(0.0F), NEAR_LIMIT_STRICT,
        "check tanh AugmentedMatrix[0,0].");

    tester.throw_error_if_test_failed();
}

template <typename T>
void CheckPythonNumpy<T>::check_python_numpy_convolve(void) {
    using namespace PythonNumpy;

    MCAPTester<T> tester;

    constexpr T NEAR_LIMIT_STRICT = std::is_same<T, double>::value ? T(1.0e-5) : T(1.0e-4);

    typedef SparseAvailable<ColumnAvailable<true, true, true, true, true>>
        SparseRowA;
    typedef SparseAvailable<ColumnAvailable<true, true, true>> SparseRowB;
    typedef SparseAvailable<
        ColumnAvailable<true>,
        ColumnAvailable<true>,
        ColumnAvailable<true>,
        ColumnAvailable<true>,
        ColumnAvailable<true>> SparseColumnA;
    typedef SparseAvailable<
        ColumnAvailable<true>,
        ColumnAvailable<true>,
        ColumnAvailable<true>> SparseColumnB;

    Matrix<DefDense, T, 1, 5> row_a({ { 1, 2, 3, 4, 5 } });
    Matrix<DefDense, T, 1, 3> row_b({ { 1, 1, 1 } });
    Matrix<DefSparse, T, 1, 5, SparseRowA> sparse_row_a({ 1, 2, 3, 4, 5 });
    Matrix<DefSparse, T, 1, 3, SparseRowB> sparse_row_b({ 1, 1, 1 });

    Matrix<DefDense, T, 1, 7> row_full_answer({ { 1, 3, 6, 9, 12, 9, 5 } });
    Matrix<DefDense, T, 1, 5> row_same_answer({ { 3, 6, 9, 12, 9 } });
    Matrix<DefDense, T, 1, 3> row_valid_answer({ { 6, 9, 12 } });

    tester.expect_near(convolve_full(row_a, row_b).matrix.data, row_full_answer.matrix.data,
        NEAR_LIMIT_STRICT, "check convolve_full dense row inputs.");
    tester.expect_near(convolve_full(row_a, sparse_row_b).matrix.data, row_full_answer.matrix.data,
        NEAR_LIMIT_STRICT, "check convolve_full dense and sparse row inputs.");
    tester.expect_near(convolve_full(sparse_row_a, row_b).matrix.data, row_full_answer.matrix.data,
        NEAR_LIMIT_STRICT, "check convolve_full sparse and dense row inputs.");
    tester.expect_near(convolve_full(sparse_row_a, sparse_row_b).matrix.data, row_full_answer.matrix.data,
        NEAR_LIMIT_STRICT, "check convolve_full sparse row inputs.");

    tester.expect_near(convolve_same(row_a, row_b).matrix.data, row_same_answer.matrix.data,
        NEAR_LIMIT_STRICT, "check convolve_same dense row inputs.");
    tester.expect_near(convolve_same(row_a, sparse_row_b).matrix.data, row_same_answer.matrix.data,
        NEAR_LIMIT_STRICT, "check convolve_same dense and sparse row inputs.");
    tester.expect_near(convolve_same(sparse_row_a, row_b).matrix.data, row_same_answer.matrix.data,
        NEAR_LIMIT_STRICT, "check convolve_same sparse and dense row inputs.");
    tester.expect_near(convolve_same(sparse_row_a, sparse_row_b).matrix.data, row_same_answer.matrix.data,
        NEAR_LIMIT_STRICT, "check convolve_same sparse row inputs.");

    tester.expect_near(convolve_valid(row_a, row_b).matrix.data, row_valid_answer.matrix.data,
        NEAR_LIMIT_STRICT, "check convolve_valid dense row inputs.");
    tester.expect_near(convolve_valid(row_a, sparse_row_b).matrix.data, row_valid_answer.matrix.data,
        NEAR_LIMIT_STRICT, "check convolve_valid dense and sparse row inputs.");
    tester.expect_near(convolve_valid(sparse_row_a, row_b).matrix.data, row_valid_answer.matrix.data,
        NEAR_LIMIT_STRICT, "check convolve_valid sparse and dense row inputs.");
    tester.expect_near(convolve_valid(sparse_row_a, sparse_row_b).matrix.data, row_valid_answer.matrix.data,
        NEAR_LIMIT_STRICT, "check convolve_valid sparse row inputs.");

    Matrix<DefDense, T, 5, 1> column_a({ { 1 }, { 2 }, { 3 }, { 4 }, { 5 } });
    Matrix<DefDense, T, 3, 1> column_b({ { 1 }, { 1 }, { 1 } });
    Matrix<DefSparse, T, 5, 1, SparseColumnA> sparse_column_a({ 1, 2, 3, 4, 5 });
    Matrix<DefSparse, T, 3, 1, SparseColumnB> sparse_column_b({ 1, 1, 1 });

    Matrix<DefDense, T, 7, 1> column_full_answer({ { 1 }, { 3 }, { 6 }, { 9 }, { 12 }, { 9 }, { 5 } });
    Matrix<DefDense, T, 5, 1> column_same_answer({ { 3 }, { 6 }, { 9 }, { 12 }, { 9 } });
    Matrix<DefDense, T, 3, 1> column_valid_answer({ { 6 }, { 9 }, { 12 } });

    tester.expect_near(convolve_full(column_a, column_b).matrix.data, column_full_answer.matrix.data,
        NEAR_LIMIT_STRICT, "check convolve_full dense column inputs.");
    tester.expect_near(convolve_full(column_a, sparse_column_b).matrix.data, column_full_answer.matrix.data,
        NEAR_LIMIT_STRICT, "check convolve_full dense and sparse column inputs.");
    tester.expect_near(convolve_full(sparse_column_a, column_b).matrix.data, column_full_answer.matrix.data,
        NEAR_LIMIT_STRICT, "check convolve_full sparse and dense column inputs.");
    tester.expect_near(convolve_full(sparse_column_a, sparse_column_b).matrix.data, column_full_answer.matrix.data,
        NEAR_LIMIT_STRICT, "check convolve_full sparse column inputs.");

    tester.expect_near(convolve_same(column_a, column_b).matrix.data, column_same_answer.matrix.data,
        NEAR_LIMIT_STRICT, "check convolve_same dense column inputs.");
    tester.expect_near(convolve_same(column_a, sparse_column_b).matrix.data, column_same_answer.matrix.data,
        NEAR_LIMIT_STRICT, "check convolve_same dense and sparse column inputs.");
    tester.expect_near(convolve_same(sparse_column_a, column_b).matrix.data, column_same_answer.matrix.data,
        NEAR_LIMIT_STRICT, "check convolve_same sparse and dense column inputs.");
    tester.expect_near(convolve_same(sparse_column_a, sparse_column_b).matrix.data, column_same_answer.matrix.data,
        NEAR_LIMIT_STRICT, "check convolve_same sparse column inputs.");

    tester.expect_near(convolve_valid(column_a, column_b).matrix.data, column_valid_answer.matrix.data,
        NEAR_LIMIT_STRICT, "check convolve_valid dense column inputs.");
    tester.expect_near(convolve_valid(column_a, sparse_column_b).matrix.data, column_valid_answer.matrix.data,
        NEAR_LIMIT_STRICT, "check convolve_valid dense and sparse column inputs.");
    tester.expect_near(convolve_valid(sparse_column_a, column_b).matrix.data, column_valid_answer.matrix.data,
        NEAR_LIMIT_STRICT, "check convolve_valid sparse and dense column inputs.");
    tester.expect_near(convolve_valid(sparse_column_a, sparse_column_b).matrix.data, column_valid_answer.matrix.data,
        NEAR_LIMIT_STRICT, "check convolve_valid sparse column inputs.");

    tester.throw_error_if_test_failed();
}

namespace NumpyFunctionTests {

template <typename T, typename MatrixType, typename U, std::size_t M, std::size_t N>
void expect_matrix(MCAPTester<T> &tester, const MatrixType &result,
    const U (&expected)[M][N], const char *message) {
    static_assert(MatrixType::ROWS == M && MatrixType::COLS == N, "Unexpected result shape.");
    for (std::size_t row = 0; row < M; ++row) {
        for (std::size_t col = 0; col < N; ++col) {
            tester.expect_near(result(row, col) == static_cast<typename MatrixType::Value_Type>(expected[row][col]),
                true, 0, message);
        }
    }
}

} // namespace NumpyFunctionTests

template <typename T>
void CheckPythonNumpy<T>::check_classification_and_clip(void) {
    using namespace PythonNumpy;
    using NumpyFunctionTests::expect_matrix;
    MCAPTester<T> tester;
    const T inf = std::numeric_limits<T>::infinity();
    const T nan = std::numeric_limits<T>::quiet_NaN();
    const T tiny = std::numeric_limits<T>::denorm_min();
    const auto a = make_DenseMatrix<2, 3>(-T(0), inf, -inf, nan, tiny, T(-2));
    static_assert(std::is_same<decltype(PythonNumpy::isfinite(a)),
        DenseMatrix_Type<unsigned char, 2, 3>>::value, "Expected a byte mask.");
    expect_matrix(tester, PythonNumpy::isfinite(a), {{1, 0, 0}, {0, 1, 1}}, "finite mask");
    expect_matrix(tester, PythonNumpy::isinf(a), {{0, 1, 1}, {0, 0, 0}}, "infinite mask");
    expect_matrix(tester, PythonNumpy::isnan(a), {{0, 0, 0}, {1, 0, 0}}, "NaN mask");
    tester.expect_near(PythonNumpy::isfinite(0) && !PythonNumpy::isinf(0) && !PythonNumpy::isnan(0),
        true, 0, "integer classification");
    const Complex<T> mixed(nan, -inf);
    tester.expect_near(!PythonNumpy::isfinite(mixed) && PythonNumpy::isinf(mixed) && PythonNumpy::isnan(mixed),
        true, 0, "both components contribute to complex classification");

    const auto diagonal = make_DiagMatrix<2>(nan, T(-1));
    static_assert(std::is_same<decltype(PythonNumpy::isnan(diagonal)),
        DiagMatrix_Type<unsigned char, 2>>::value, "Expected a diagonal mask.");
    expect_matrix(tester, PythonNumpy::isfinite(diagonal), {{0, 1}, {1, 1}}, "implicit zeros are finite");
    expect_matrix(tester, PythonNumpy::isnan(diagonal), {{1, 0}, {0, 0}}, "diagonal NaN mask");
    using Pattern = SparseAvailable<ColumnAvailable<false, true, false>, ColumnAvailable<true, false, true>>;
    const auto sparse = make_SparseMatrix<Pattern>(T(-4), inf, T(0));
    static_assert(std::is_same<decltype(PythonNumpy::isinf(sparse)),
        SparseMatrix_Type<unsigned char, Pattern>>::value, "Expected original sparse pattern.");
    expect_matrix(tester, PythonNumpy::isfinite(sparse), {{1, 1, 1}, {0, 1, 1}}, "sparse finite mask");
    expect_matrix(tester, PythonNumpy::isinf(sparse), {{0, 0, 0}, {1, 0, 0}}, "sparse infinity mask");
    expect_matrix(tester, clip(sparse, T(1), T(3)), {{1, 1, 1}, {3, 1, 1}}, "clip structural zeros");
    expect_matrix(tester, clip(make_DiagMatrix<2>(T(-4), T(5)), T(1), T(3)),
        {{1, 1}, {1, 3}}, "clip diagonal into dense matrix");
    const auto clipped = clip(a, T(3), T(1));
    tester.expect_near(PythonNumpy::isnan(clipped(1, 0)), true, 0, "NaN survives inverted clip limits");
    tester.expect_near(clipped(0, 1) == 1 && clipped(0, 2) == 1 && clipped(1, 2) == 1,
        true, 0, "inverted clip limits return upper bound");
    tester.expect_near(PythonNumpy::isnan(clip(T(3), nan, T(1))) && PythonNumpy::isnan(clip(T(3), T(1), nan)),
        true, 0, "NaN clip limits");
    tester.expect_near(clip(2, 1, 2) == 2, true, 0, "clip at upper bound");
    tester.throw_error_if_test_failed();
}

/**
 * @brief Checks scalar, whole-matrix and axis-wise any and all reductions.
 *
 * @tparam T Floating-point type used for real and complex test inputs.
 */
template <typename T>
void CheckPythonNumpy<T>::check_logical_reductions(void) {
    using namespace PythonNumpy;
    using NumpyFunctionTests::expect_matrix;
    MCAPTester<T> tester;
    const T nan = std::numeric_limits<T>::quiet_NaN();
    const T inf = std::numeric_limits<T>::infinity();
    tester.expect_near(!any(0) && !all(-T(0)) && any(nan) && all(-inf) && all(Complex<T>(0, -2)),
        true, 0, "scalar truth values");
    const auto a = make_DenseMatrix<2, 3>(T(0), nan, -inf, -T(0), T(-3), T(0));
    static_assert(std::is_same<decltype(any(a)), bool>::value &&
        std::is_same<decltype(all(a)), bool>::value, "Flat reductions must return bool.");
    static_assert(std::is_same<decltype(any_axis0(a)), DenseMatrix_Type<bool, 1, 3>>::value &&
        std::is_same<decltype(all_axis0(a)), DenseMatrix_Type<bool, 1, 3>>::value &&
        std::is_same<decltype(any_axis1(a)), DenseMatrix_Type<bool, 2, 1>>::value &&
        std::is_same<decltype(all_axis1(a)), DenseMatrix_Type<bool, 2, 1>>::value,
        "Axis reductions must retain the reduced dimension and return dense boolean vectors.");
    tester.expect_near(any(a) && !all(a) && !any(make_DenseMatrix<1, 2>(0, 0)) &&
        all(make_DenseMatrix<1, 3>(inf, nan, std::numeric_limits<T>::denorm_min())),
        true, 0, "mixed, zero and nonzero dense inputs");
    expect_matrix(tester, any_axis0(a), {{0, 1, 1}}, "any in each column");
    expect_matrix(tester, all_axis0(a), {{0, 1, 0}}, "all in each column");
    expect_matrix(tester, any_axis1(a), {{1}, {1}}, "any in each row");
    expect_matrix(tester, all_axis1(a), {{0}, {0}}, "all in each row");
    const auto row = make_DenseMatrix<1, 3>(false, false, true);
    tester.expect_near(any(row) && !all(row) && all(PythonNumpy::isfinite(row)), true, 0,
        "boolean vector and byte mask");
    expect_matrix(tester, any_axis0(row), {{0, 0, 1}}, "boolean singleton rows");
    const auto column = make_DenseMatrix<3, 1>(Complex<T>(), Complex<T>(0, 2), Complex<T>(nan, 0));
    expect_matrix(tester, all_axis1(column), {{0}, {1}, {1}}, "complex singleton columns");

    const auto diagonal = make_DiagMatrix<2>(T(-1), T(2));
    tester.expect_near(any(diagonal) && !all(diagonal) && all(make_DiagMatrix<1>(T(-1))),
        true, 0, "only the singleton diagonal has no implicit zeros");
    expect_matrix(tester, all_axis0(diagonal), {{0, 0}}, "off-diagonal zeros in each column");
    expect_matrix(tester, any_axis1(make_DiagMatrix<2>(T(0), nan)), {{0}, {1}}, "diagonal truth by row");
    using Pattern = SparseAvailable<ColumnAvailable<true, true, true>, ColumnAvailable<true, true, false>>;
    const auto sparse = make_SparseMatrix<Pattern>(T(1), T(-2), nan, T(4), T(0));
    tester.expect_near(any(sparse) && !all(sparse) && all(make_SparseMatrix<DenseAvailable<2, 2>>(1, 2, 3, 4)),
        true, 0, "partially and fully populated CSR");
    expect_matrix(tester, all_axis0(sparse), {{1, 0, 0}}, "stored and implicit CSR zeros");
    expect_matrix(tester, all_axis1(sparse), {{1}, {0}}, "fully populated and incomplete CSR rows");
    const auto partial = make_SparseMatrix<Pattern>(T(0), T(-2), nan, T(0), T(0));
    expect_matrix(tester, any_axis0(partial), {{0, 1, 1}}, "CSR column of stored zeros");
    expect_matrix(tester, any_axis1(partial), {{1}, {0}}, "CSR row of stored and implicit zeros");
    const auto zeros = make_SparseMatrixEmpty<T, 2, 3>();
    tester.expect_near(!any(zeros) && !all(zeros), true, 0, "nonempty shape with only implicit zeros");
    expect_matrix(tester, any_axis1(zeros), {{0}, {0}}, "CSR rows without entries");

    const DenseMatrix_Type<T, 0, 3> no_rows;
    const DenseMatrix_Type<T, 2, 0> no_columns;
    tester.expect_near(!any(no_rows) && all(no_rows) && !any(no_columns) && all(no_columns),
        true, 0, "empty reduction identities");
    expect_matrix(tester, any_axis0(no_rows), {{0, 0, 0}}, "any over empty columns");
    expect_matrix(tester, all_axis0(no_rows), {{1, 1, 1}}, "all over empty columns");
    expect_matrix(tester, any_axis1(no_columns), {{0}, {0}}, "any over empty rows");
    expect_matrix(tester, all_axis1(no_columns), {{1}, {1}}, "all over empty rows");
    tester.expect_near(any_axis0(no_columns).cols() == 0 && all_axis1(no_rows).rows() == 0,
        true, 0, "empty result dimensions");
    tester.throw_error_if_test_failed();
}

template <typename T>
void CheckPythonNumpy<T>::check_differences_and_sums(void) {
    using namespace PythonNumpy;
    using NumpyFunctionTests::expect_matrix;
    MCAPTester<T> tester;
    const auto a = make_DenseMatrix<2, 3>(T(1), T(4), T(9), T(2), T(7), T(11));
    expect_matrix(tester, diff(a), {{3, 5}, {5, 4}}, "last-axis differences");
    expect_matrix(tester, diff_axis0(a), {{1, 3, 2}}, "vertical differences");
    expect_matrix(tester, cumsum(a), {{1}, {5}, {14}, {16}, {23}, {34}}, "row-major cumulative sum");
    expect_matrix(tester, cumsum_axis0(a), {{1, 4, 9}, {3, 11, 20}}, "vertical cumulative sum");
    expect_matrix(tester, cumsum_axis1(a), {{1, 5, 14}, {2, 9, 20}}, "horizontal cumulative sum");
    const auto row = make_DenseMatrix<1, 3>(T(1), T(4), T(-2));
    expect_matrix(tester, diff(row), {{3, -6}}, "row differences");
    expect_matrix(tester, diff(row.transpose()), {{3}, {-6}}, "column differences");
    expect_matrix(tester, cumsum(row), {{1, 5, 3}}, "row cumulative sum");
    expect_matrix(tester, cumsum(row.transpose()), {{1}, {5}, {3}}, "column cumulative sum");
    const T large = (std::numeric_limits<T>::max)();
    const auto cancellation = make_DenseMatrix<2, 2>(large, T(1), -large, T(1));
    expect_matrix(tester, cumsum(cancellation), {{large}, {large}, {T(0)}, {T(1)}},
        "flat cumulative sum preserves row-major addition order");
    const Complex<T> x(1, 3), y(2, -2);
    const auto complex = make_DenseMatrix<1, 2>(x, y);
    const auto cd = diff(complex)(0, 0);
    const auto cs = cumsum(complex)(0, 1);
    tester.expect_near(cd.real == 1 && cd.imag == -5 && cs.real == 3 && cs.imag == 1,
        true, 0, "complex differences and cumulative sums");
    const auto diagonal = make_DiagMatrix<2>(T(3), T(2));
    expect_matrix(tester, diff(diagonal), {{-3}, {2}}, "diagonal differences");
    expect_matrix(tester, cumsum(diagonal), {{3}, {3}, {3}, {5}}, "diagonal cumulative sum");
    using Pattern = SparseAvailable<ColumnAvailable<false, true, true>, ColumnAvailable<true, false, false>>;
    const auto sparse = make_SparseMatrix<Pattern>(T(5), T(2), T(1));
    expect_matrix(tester, diff(sparse), {{5, -3}, {-1, 0}}, "sparse last-axis differences");
    expect_matrix(tester, diff_axis0(sparse), {{1, -5, -2}}, "sparse vertical differences");
    expect_matrix(tester, cumsum(sparse), {{0}, {5}, {7}, {8}, {8}, {8}}, "sparse row-major sum");
    const auto empty = diff(make_DenseMatrix<1, 1>(T(2)));
    static_assert(std::is_same<decltype(diff(empty)), DenseMatrix_Type<T, 0, 1>>::value, "Expected empty diff.");
    tester.expect_near(diff(empty).rows() == 0 && cumsum(empty).rows() == 0, true, 0, "empty vector");
    const auto bytes = make_DenseMatrix<1, 2>(static_cast<unsigned char>(1), static_cast<unsigned char>(0));
    const auto diffs = diff(bytes);
    tester.expect_near(diffs(0, 0) == std::numeric_limits<unsigned char>::max(), true, 0, "unsigned subtraction");
    static_assert(std::is_same<decltype(cumsum(bytes)), DenseMatrix_Type<std::size_t, 1, 2>>::value,
        "Unsigned byte cumulative sum must promote to size_t.");
    const auto signed_bytes = make_DenseMatrix<1, 2>(static_cast<signed char>(100), static_cast<signed char>(100));
    static_assert(std::is_same<decltype(cumsum(signed_bytes)), DenseMatrix_Type<std::ptrdiff_t, 1, 2>>::value,
        "Signed byte cumulative sum must promote to ptrdiff_t.");
    expect_matrix(tester, cumsum(signed_bytes), {{100, 200}}, "narrow cumulative sum after promotion");
    const auto max_value = std::numeric_limits<std::ptrdiff_t>::max();
    const auto min_value = std::numeric_limits<std::ptrdiff_t>::min();
    const auto overflow = make_DenseMatrix<1, 2>(max_value, std::ptrdiff_t(1));
    tester.expect_near(cumsum(overflow)(0, 1) == min_value, true, 0, "signed sum wraps");
    tester.expect_near(diff(make_DenseMatrix<1, 2>(max_value, min_value))(0, 0) == 1,
        true, 0, "signed difference wraps");
    tester.throw_error_if_test_failed();
}

template <typename T>
void CheckPythonNumpy<T>::check_interp(void) {
    using namespace PythonNumpy;
    using NumpyFunctionTests::expect_matrix;
    MCAPTester<double> tester;
    const T inf = std::numeric_limits<T>::infinity();
    const T nan = std::numeric_limits<T>::quiet_NaN();
    const auto xp = make_DenseMatrix<1, 3>(-2, 0, 4);
    const auto fp = make_DenseMatrix<3, 1>(T(8), T(2), T(5));
    const auto x = make_DenseMatrix<2, 3>(T(-3), T(0), T(1), T(4), T(-1), T(9));

    static_assert(std::is_same<decltype(interp(T(1), xp, fp)), double>::value,
        "Real interpolation returns double.");
    static_assert(std::is_same<decltype(interp(x, xp, fp)), DenseMatrix_Type<double, 2, 3>>::value,
        "Interpolated matrices have the shape of the queries.");
    expect_matrix(tester, interp(x, xp, fp), {{8.0, 2.0, 2.75}, {5.0, 5.0, 5.0}},
        "unsorted queries, exact knots, and endpoint extension");
    tester.expect_near(interp(-1, xp.transpose(), fp.transpose()), 5.0, 0,
        "column coordinates and row values");
    const auto integer_xp = make_DenseMatrix<1, 2>(0, 4);
    const auto unsigned_fp = make_DenseMatrix<1, 2>(4u, 1u);
    tester.expect_near(interp(1, integer_xp, unsigned_fp), 3.25, 0,
        "integer inputs with a decreasing unsigned sample value");
    tester.expect_near(interp(T(1), make_DenseMatrix<1, 2>(T(0), T(3)),
        make_DenseMatrix<1, 2>(T(0), T(1))) == 1.0 / 3.0, true, 0,
        "interpolation uses double precision for float inputs");

    expect_matrix(tester, interp(make_DiagMatrix<2>(T(-1), T(1)), xp, fp),
        {{5.0, 2.0}, {2.0, 2.75}}, "interpolated structural zeros in a diagonal matrix");
    using Pattern = SparseAvailable<ColumnAvailable<false, true>, ColumnAvailable<false, false>>;
    expect_matrix(tester, interp(make_SparseMatrix<Pattern>(T(1)), xp, fp),
        {{2.0, 2.75}, {2.0, 2.0}}, "interpolated structural zeros in a sparse matrix");
    const DenseMatrix_Type<T, 0, 1> empty;
    tester.expect_near(interp(empty, xp, fp).size() == 0, true, 0, "empty query vector");

    tester.expect_near(interp(-inf, xp, fp) == 8 && interp(inf, xp, fp) == 5 &&
        PythonNumpy::isnan(interp(nan, xp, fp)), true, 0, "infinite and NaN queries");
    const auto single_xp = make_DenseMatrix<1, 1>(T(2));
    const auto single_fp = make_DenseMatrix<1, 1>(T(-3));
    expect_matrix(tester, interp(make_DenseMatrix<1, 4>(-inf, T(2), inf, nan), single_xp, single_fp),
        {{-3, -3, -3, -3}}, "one sample gives a constant including for a NaN query");
    const auto nan_neighbors = make_DenseMatrix<1, 3>(nan, T(7), nan);
    tester.expect_near(interp(0, xp, nan_neighbors) == 7 && PythonNumpy::isnan(interp(1, xp, nan_neighbors)),
        true, 0, "exact knot beside a NaN sample");
    const auto infinite_fp = make_DenseMatrix<1, 2>(inf, T(4));
    tester.expect_near(interp(1, integer_xp, infinite_fp) == inf &&
        interp(1, integer_xp, make_DenseMatrix<1, 2>(inf, inf)) == inf,
        true, 0, "interpolation with infinite sample values");
    tester.expect_near(interp(0, make_DenseMatrix<1, 2>(-inf, T(4)), unsigned_fp) == 1,
        true, 0, "interpolation from a negative infinite coordinate");

    const auto complex_fp = make_DenseMatrix<1, 2>(Complex<T>(1, 2), Complex<T>(9, -2));
    static_assert(std::is_same<decltype(interp(1, integer_xp, complex_fp)), Complex<double>>::value,
        "Complex interpolation returns Complex<double>.");
    const auto complex_x = make_DenseMatrix<2, 1>(T(1), nan);
    const auto result = interp(complex_x, integer_xp, complex_fp);
    static_assert(std::is_same<typename std::decay<decltype(result)>::type,
        DenseMatrix_Type<Complex<double>, 2, 1>>::value, "Complex matrix result has the query shape.");
    tester.expect_near(result(0, 0).real == 3 && result(0, 0).imag == 1 &&
        PythonNumpy::isnan(result(1, 0).real) && result(1, 0).imag == 0,
        true, 0, "complex interpolation and NaN query");
    const auto partial_nan = make_DenseMatrix<1, 2>(Complex<T>(nan, 2), Complex<T>(9, -2));
    const auto between = interp(1, integer_xp, partial_nan);
    tester.expect_near(PythonNumpy::isnan(between.real) && between.imag == 1, true, 0,
        "a NaN real sample preserves interpolation of the imaginary component");
    tester.throw_error_if_test_failed();
}

template <typename T>
void CheckPythonNumpy<T>::check_search_and_selection(void) {
    using namespace PythonNumpy;
    using NumpyFunctionTests::expect_matrix;
    MCAPTester<T> tester;
    const T inf = std::numeric_limits<T>::infinity();
    const T nan = std::numeric_limits<T>::quiet_NaN();
    const auto sorted = make_DenseMatrix<1, 5>(-inf, T(1), T(1), inf, nan);
    const auto queries = make_DenseMatrix<2, 3>(T(1), nan, T(0), inf, -inf, T(3));
    static_assert(std::is_same<decltype(searchsorted(sorted, nan)), std::size_t>::value,
        "Expected a scalar insertion index.");
    static_assert(std::is_same<decltype(searchsorted(sorted, queries)), DenseMatrix_Type<std::size_t, 2, 3>>::value,
        "Expected a matrix of insertion indices.");
    expect_matrix(tester, searchsorted(sorted, queries), {{1, 4, 1}, {3, 0, 3}}, "left insertion positions");
    expect_matrix(tester, searchsorted_right(sorted.transpose(), queries),
        {{3, 5, 1}, {4, 1, 3}}, "right insertion positions");
    const auto single = make_DenseMatrix<1, 1>(T(2));
    tester.expect_near(searchsorted(single, T(1)) == 0 && searchsorted(single, T(3)) == 1,
        true, 0, "insertion outside sorted range");
    const DenseMatrix_Type<T, 0, 1> empty;
    tester.expect_near(searchsorted(empty, nan) == 0 && searchsorted_right(empty, T(0)) == 0,
        true, 0, "insertion into empty vector");

    const auto condition = make_DenseMatrix<2, 3>(T(0), T(3), -T(0), T(2), T(0), T(-5));
    const auto positions = nonzero(condition);
    static_assert(std::tuple_size<decltype(positions.rows)>::value == 6, "Dense index capacity.");
    tester.expect_near(positions.count == 3
        && positions.rows[0] == 0 && positions.cols[0] == 1
        && positions.rows[1] == 1 && positions.cols[1] == 0
        && positions.rows[2] == 1 && positions.cols[2] == 2, true, 0, "row-major nonzero indices");
    const auto diagonal = make_DiagMatrix<2>(T(0), T(2));
    const auto diag_positions = nonzero(diagonal);
    static_assert(std::tuple_size<decltype(diag_positions.cols)>::value == 2, "Diagonal index capacity.");
    tester.expect_near(diag_positions.count == 1 && diag_positions.rows[0] == 1 && diag_positions.cols[0] == 1,
        true, 0, "nonzero diagonal coordinates");
    using Pattern = SparseAvailable<ColumnAvailable<true, false, true>, ColumnAvailable<false, true, false>>;
    const auto sparse = make_SparseMatrix<Pattern>(T(0), nan, T(7));
    const auto sparse_positions = nonzero(sparse);
    static_assert(std::tuple_size<decltype(sparse_positions.rows)>::value == 3, "Sparse index capacity.");
    tester.expect_near(sparse_positions.count == 2 && sparse_positions.rows[0] == 0 && sparse_positions.cols[0] == 2
        && sparse_positions.rows[1] == 1 && sparse_positions.cols[1] == 1, true, 0, "sparse indices with stored zero and NaN");
    const auto booleans = make_DenseMatrix<1, 3>(true, false, true);
    const auto bool_positions = nonzero(booleans);
    tester.expect_near(bool_positions.count == 2 && bool_positions.indices[0] == 0 && bool_positions.indices[1] == 2,
        true, 0, "boolean vector positions");
    const auto complex = make_DenseMatrix<3, 1>(Complex<T>(), Complex<T>(0, 2), Complex<T>(nan, 0));
    const auto complex_positions = nonzero(complex);
    tester.expect_near(complex_positions.count == 2 && complex_positions.indices[0] == 1 && complex_positions.indices[1] == 2,
        true, 0, "complex column vector positions");
    tester.expect_near(nonzero(empty).count == 0 && nonzero(make_SparseMatrixEmpty<T, 2, 3>()).count == 0,
        true, 0, "empty index results");
    tester.expect_near(nonzero(make_DenseMatrixOnes<T, 2, 3>()).count == 6, true, 0, "full index result");

    expect_matrix(tester, where(booleans, T(8), T(4)), {{8, 4, 8}}, "where with two scalars");
    expect_matrix(tester, where(complex, T(8), T(4)), {{4}, {8}, {8}}, "complex truth condition");
    expect_matrix(tester, where(PythonNumpy::isfinite(sparse), sparse, T(-1)),
        {{0, 0, -1}, {0, 7, 0}}, "where consumes isfinite mask");
    expect_matrix(tester, where(sparse, T(5), condition), {{0, 3, 5}, {2, 5, -5}},
        "where with scalar on the left");
    expect_matrix(tester, where(condition, condition, make_DenseMatrixOnes<T, 2, 3>()),
        {{1, 3, 1}, {2, 1, -5}}, "where selects two matrices");
    tester.throw_error_if_test_failed();
}

/**
 * @brief Checks the first extremum indices for flat and axis-wise reductions.
 *
 * @tparam T Floating-point type used for real and complex test inputs.
 */
template <typename T>
void CheckPythonNumpy<T>::check_extremum_indices(void) {
    using namespace PythonNumpy;
    using NumpyFunctionTests::expect_matrix;
    MCAPTester<T> tester;
    const auto a = make_DenseMatrix<3, 4>(4, 4, 10, -7, 10, -7, 4, -7, 10, 1, 0, 2);
    static_assert(std::is_same<decltype(argmax(a)), std::size_t>::value &&
        std::is_same<decltype(argmin(a)), std::size_t>::value, "Expected scalar indices.");
    static_assert(std::is_same<decltype(argmax_axis0(a)), DenseMatrix_Type<std::size_t, 1, 4>>::value &&
        std::is_same<decltype(argmin_axis1(a)), DenseMatrix_Type<std::size_t, 3, 1>>::value,
        "Axis reductions must return dense index vectors.");
    tester.expect_near(argmax(a) == 2 && argmin(a) == 3, true, 0, "first row-major extremum");
    expect_matrix(tester, argmax_axis0(a), {{1, 0, 0, 2}}, "first maximum in each column");
    expect_matrix(tester, argmin_axis0(a), {{0, 1, 2, 0}}, "first minimum in each column");
    expect_matrix(tester, argmax_axis1(a), {{2}, {0}, {0}}, "first maximum in each row");
    expect_matrix(tester, argmin_axis1(a), {{3}, {1}, {2}}, "first minimum in each row");

    const T nan = std::numeric_limits<T>::quiet_NaN();
    const T inf = std::numeric_limits<T>::infinity();
    const auto mixed = make_DenseMatrix<2, 4>(-inf, T(1), nan, nan, nan, inf, -inf, inf);
    tester.expect_near(argmax(mixed) == 2 && argmin(mixed) == 2, true, 0, "first NaN in row-major order");
    expect_matrix(tester, argmax_axis0(mixed), {{1, 1, 0, 0}}, "maximum with NaN and infinity");
    expect_matrix(tester, argmin_axis0(mixed), {{1, 0, 0, 0}}, "minimum with NaN and infinity");
    expect_matrix(tester, argmax_axis1(mixed), {{2}, {0}}, "first NaN in each row for argmax");
    expect_matrix(tester, argmin_axis1(mixed), {{2}, {0}}, "first NaN in each row for argmin");
    const auto row = make_DenseMatrix<1, 4>(false, true, false, true);
    tester.expect_near(argmax(row) == 1 && argmin(row) == 0 && argmax(row.transpose()) == 1,
        true, 0, "boolean row and column vectors");
    expect_matrix(tester, argmin_axis0(row), {{0, 0, 0, 0}}, "reducing singleton rows");
    expect_matrix(tester, argmax_axis1(row.transpose()), {{0}, {0}, {0}, {0}}, "reducing singleton columns");
    const auto signed_zeros = make_DenseMatrix<2, 1>(-T(0), T(0));
    tester.expect_near(argmax(signed_zeros) == 0 && argmin(signed_zeros) == 0, true, 0, "signed zero tie");
    const auto limit = (std::numeric_limits<unsigned long long>::max)();
    const auto unsigned_values = make_DenseMatrix<1, 3>(limit - 1, limit, limit - 2);
    tester.expect_near(argmax(unsigned_values) == 1 && argmin(unsigned_values) == 2,
        true, 0, "wide integer extrema preserve adjacent values");
    const auto wide_nan = make_DenseMatrix<1, 2>(1.0L, std::numeric_limits<long double>::quiet_NaN());
    tester.expect_near(argmax(wide_nan) == 1 && argmin(wide_nan) == 1, true, 0, "long double NaN");
    const auto singleton = make_DenseMatrix<1, 1>(nan);
    tester.expect_near(argmax(singleton) == 0 && argmin(singleton) == 0, true, 0, "singleton NaN");

    const auto diagonal = make_DiagMatrix<3>(T(3), T(6), T(4));
    tester.expect_near(argmax(diagonal) == 4 && argmin(diagonal) == 1, true, 0, "implicit diagonal zeros");
    expect_matrix(tester, argmin_axis0(diagonal), {{1, 0, 0}}, "first off-diagonal zeros per column");
    using Pattern = SparseAvailable<ColumnAvailable<true, false, true, false>,
        ColumnAvailable<false, false, false, false>, ColumnAvailable<true, true, false, false>>;
    const auto sparse = make_SparseMatrix<Pattern>(T(-3), T(0), T(-6), T(-2));
    tester.expect_near(argmax(sparse) == 1 && argmin(sparse) == 8, true, 0, "implicit and stored CSR zeros");
    expect_matrix(tester, argmax_axis1(sparse), {{1}, {0}, {2}}, "CSR row with no stored entries");
    expect_matrix(tester, argmin_axis0(sparse), {{2, 2, 0, 0}}, "CSR column with no stored entries");
    const auto empty_pattern = make_SparseMatrixEmpty<T, 2, 3>();
    tester.expect_near(argmax(empty_pattern) == 0 && argmin(empty_pattern) == 0,
        true, 0, "all entries are structural zeros");

    const auto complex = make_DenseMatrix<1, 6>(Complex<T>(-8, 100), Complex<T>(3, -2),
        Complex<T>(3, 5), Complex<T>(-8, -3), Complex<T>(-8, -3), Complex<T>(3, 5));
    tester.expect_near(argmax(complex) == 2 && argmin(complex) == 3, true, 0, "lexicographic complex extrema");
    const auto complex_nan = make_DenseMatrix<2, 3>(Complex<T>(10), Complex<T>(-4, nan), Complex<T>(nan, 2),
        Complex<T>(5), Complex<T>(0), Complex<T>(nan, 3));
    expect_matrix(tester, argmax_axis1(complex_nan), {{1}, {2}}, "first complex NaN in either component");
    expect_matrix(tester, argmin_axis1(complex_nan), {{1}, {2}}, "first complex NaN in either component");

    const DenseMatrix_Type<T, 2, 0> no_columns;
    const DenseMatrix_Type<T, 0, 3> no_rows;
    const auto empty_row = argmax_axis0(no_columns);
    const auto empty_column = argmin_axis1(no_rows);
    static_assert(decltype(empty_row)::ROWS == 1 && decltype(empty_row)::COLS == 0 &&
        decltype(empty_column)::ROWS == 0 && decltype(empty_column)::COLS == 1, "Empty result dimensions.");
    tester.throw_error_if_test_failed();
}

namespace GeneratorTests {

/** @brief Compares a fixed-shape draw to consecutive scalar draws in NumPy C order. */
template <class MatrixType, class Draw>
bool matches_scalar_draws(const MatrixType &matrix, const Draw &draw) {
    for (std::size_t row = 0; row < MatrixType::ROWS; ++row) {
        for (std::size_t col = 0; col < MatrixType::COLS; ++col) {
            if (matrix(row, col) != draw()) {
                return false;
            }
        }
    }
    return true;
}

/** @brief Checks the seeded PCG stream, unbiased integer rejection, and signed endpoints. */
template <class T> void check_stream(MCAPTester<T> &tester) {
    using namespace PythonNumpy;
    Random_Generator single(42), twice(42);
    // Canonical PCG32 seed 42 / stream 54 begins with a15c02b7 and 7b47f409.
    tester.expect_near(single.random<float>() == 10574850.0f / 16777216.0f, true, 0, "PCG 24-bit float draw");
    tester.expect_near(twice.random() == 5677329731624912.0 / 9007199254740992.0, true, 0, "PCG 53-bit double draw");
    Random_Generator wider_seed(42ULL + (1ULL << 32));
    Random_Generator seeded(42);
    tester.expect_near(seeded.random() != wider_seed.random(), true, 0, "upper seed bits affect the stream");
    tester.expect_near(default_rng().random() == Random_Generator(0).random(), true, 0, "default seed is reproducible");

    // A width of 2^31+1 rejects roughly half of the raw words, including the first.
    Random_Generator bounded(42);
    const std::int32_t reference[] = {-39585276, 487496088, 636923959};
    for (const auto expected : reference) {
        tester.expect_near(bounded.integers(-1073741824, 1073741825) == expected, true, 0,
            "multiply-high bounded integer after rejection");
    }
    const auto low = (std::numeric_limits<std::int32_t>::min)();
    const auto high = (std::numeric_limits<std::int32_t>::max)();
    Random_Generator full_width(42);
    tester.expect_near(full_width.integers(low, high, true) ==
        static_cast<std::int64_t>(low) + 0xa15c02b7LL, true, 0, "full signed 32-bit inclusive interval");
    bool saw_min = false, saw_min_plus_one = false, saw_max = false, saw_max_minus_one = false;
    for (std::size_t i = 0; i < 128; ++i) {
        const auto at_min = bounded.integers(low, low + 2);
        const auto at_max = bounded.integers(high - 1, high, true);
        saw_min |= at_min == low;
        saw_min_plus_one |= at_min == low + 1;
        saw_max |= at_max == high;
        saw_max_minus_one |= at_max == high - 1;
    }
    tester.expect_near(saw_min && saw_min_plus_one && saw_max && saw_max_minus_one, true, 0,
        "inclusive and exclusive bounds next to int32 limits");

    bool floats_in_range = true;
    const T max_real = (std::numeric_limits<T>::max)();
    for (std::size_t i = 0; i < 64; ++i) {
        const T wide = bounded.uniform<T>(-max_real, max_real);
        const T adjacent = bounded.uniform<T>(T(1), T(1) + std::numeric_limits<T>::epsilon());
        floats_in_range &= wide >= -max_real && wide < max_real && adjacent == T(1);
    }
    tester.expect_near(floats_in_range, true, 0, "finite extreme bounds and rounded exclusive endpoint");

    // This seed starts with a zero unit variate at either supported precision.
    constexpr auto zero_seed = UINT64_C(18396926780031676754);
    Random_Generator at_left(zero_seed), at_origin(zero_seed);
    tester.expect_near(at_left.triangular<T>(T(1), T(1), max_real) == T(1), true, 0,
        "zero draw reaches the exact left endpoint with a very wide triangular interval");
    tester.expect_near(at_origin.rayleigh<T>() == T(0), true, 0, "Rayleigh origin when the uniform draw is zero");

    // right == round(max_real + left), yet right - left rounds to infinity.
    // Scaling all three parameters by a power of two must preserve the quantile.
    const T epsilon = std::numeric_limits<T>::epsilon();
    const T scale = max_real / (T(2) - epsilon);
    const T spacing = scale * epsilon;
    const T left = T(-1.5) * spacing, right = max_real - spacing;
    Random_Generator wide_seed(42), scaled_seed(42);
    const T wide = wide_seed.triangular<T>(left, right, right);
    const T scaled = scaled_seed.triangular<T>(left / scale, right / scale, right / scale);
    tester.expect_near(wide / scale, scaled, T(1e-5), "triangular quantile at the width overflow threshold");
}

/** @brief Checks support and the first two moments against the analytical distributions. */
template <class T> void check_distributions(MCAPTester<T> &tester) {
    using namespace PythonNumpy;
    Random_Generator gen(872);
    constexpr std::size_t count = 8192;
    double uniform_sum = 0, uniform_squares = 0, normal_sum = 0, normal_squares = 0;
    double exponential_sum = 0, exponential_squares = 0;
    double laplace_sum = 0, laplace_deviation = 0, rayleigh_squares = 0, triangular_sum = 0;
    std::size_t normal_tail = 0;
    std::array<unsigned int, 7> histogram{};
    bool in_range = true;
    for (std::size_t i = 0; i < count; ++i) {
        const double u = (gen.uniform<T>(T(-2), T(4)) + 2.0) / 6.0;
        const double z = (gen.normal<T>(T(3), T(2)) - 3.0) / 2.0;
        const double e = gen.exponential<T>(T(2)) / 2.0;
        const double l = gen.laplace<T>(T(1.5), T(0.5)) - 1.5;
        const double r = gen.rayleigh<T>(T(2)) / 2.0;
        const double t = gen.triangular<T>(T(-4), T(-3), T(2));
        const auto integer = gen.integers(7);
        in_range &= u >= 0 && u < 1 && e >= 0 && r >= 0 && t >= -4 && t <= 2 && integer >= 0 && integer < 7;
        if (integer >= 0 && integer < 7) {
            ++histogram[static_cast<std::size_t>(integer)];
        }
        uniform_sum += u;
        uniform_squares += u * u;
        normal_sum += z;
        normal_squares += z * z;
        normal_tail += z < -2 || z > 2;
        exponential_sum += e;
        exponential_squares += e * e;
        laplace_sum += l;
        laplace_deviation += l < 0 ? -l : l;
        rayleigh_squares += r * r;
        triangular_sum += t;
    }
    tester.expect_near(in_range, true, 0, "continuous and discrete supports");
    for (const auto frequency : histogram) {
        tester.expect_near(T(frequency), T(count / 7.0), T(190), "discrete uniform frequency");
    }
    tester.expect_near(T(uniform_sum / count), T(0.5), T(0.025), "uniform mean");
    tester.expect_near(T(uniform_squares / count), T(1.0 / 3.0), T(0.025), "uniform second moment");
    tester.expect_near(T(normal_sum / count), T(0), T(0.075), "normal mean");
    tester.expect_near(T(normal_squares / count), T(1), T(0.09), "normal second moment");
    tester.expect_near(T(normal_tail) / T(count), T(0.0455), T(0.016), "normal mass beyond two standard deviations");
    tester.expect_near(T(exponential_sum / count), T(1), T(0.075), "exponential mean");
    tester.expect_near(T(exponential_squares / count), T(2), T(0.30), "exponential second moment");
    tester.expect_near(T(laplace_sum / count), T(0), T(0.06), "Laplace distribution centered on its location");
    tester.expect_near(T(laplace_deviation / count), T(0.5), T(0.038), "Laplace mean absolute deviation");
    tester.expect_near(T(rayleigh_squares / count), T(2), T(0.15), "Rayleigh second moment");
    tester.expect_near(T(triangular_sum / count), T(-5.0 / 3.0), T(0.08), "asymmetric triangular mean");
}

/** @brief Checks sampling without replacement, preservation of rows, and byte streams. */
template <class T> void check_sampling(MCAPTester<T> &tester) {
    using namespace PythonNumpy;
    const std::array<int, 5> population = {{2, 5, 8, 11, 14}};
    Random_Generator gen(81), same(81);
    tester.expect_near(gen.bytes<7>() == same.bytes<7>(), true, 0, "seven bytes from a seeded stream");
    const std::array<std::uint8_t, 7> pcg_bytes = {{0xb7, 0x02, 0x5c, 0xa1, 0x09, 0xf4, 0x47}};
    tester.expect_near(Random_Generator(42).bytes<7>() == pcg_bytes, true, 0, "PCG words emitted low byte first");
    static_cast<void>(gen.bytes<0>());
    auto shuffled = population;
    gen.shuffle(shuffled);
    tester.expect_near(shuffled == same.permutation(population), true, 0, "copy and in-place permutation");
    auto ordered = shuffled;
    std::sort(ordered.begin(), ordered.end());
    tester.expect_near(ordered == population, true, 0, "shuffle preserves every input element");

    auto indices = gen.permutation<9>();
    std::sort(indices.begin(), indices.end());
    for (std::size_t i = 0; i < indices.size(); ++i) {
        tester.expect_near(indices[i] == i, true, 0, "permutation of indices");
    }
    auto subset = gen.choice_without_replacement<3>(population);
    std::sort(subset.begin(), subset.end());
    tester.expect_near(subset[0] < subset[1] && subset[1] < subset[2], true, 0, "choice without repeats");
    for (const int value : subset) {
        tester.expect_near(std::find(population.begin(), population.end(), value) != population.end(),
            true, 0, "choice without replacement selects only input elements");
    }
    Random_Generator batch(93), scalar(93);
    tester.expect_near(matches_scalar_draws(batch.choice<4, 3>(population), [&] { return scalar.choice(population); }),
        true, 0, "sample array values with replacement in row-major order");
    tester.expect_near(matches_scalar_draws(batch.choice<3, 4>(5), [&] { return scalar.choice(5); }),
        true, 0, "sample from five indices with replacement");

    auto rows = make_DenseMatrix<5, 2>(2, -2, 5, -5, 8, -8, 11, -11, 14, -14);
    const auto chosen_rows = batch.choice<7>(rows);
    for (std::size_t i = 0; i < chosen_rows.rows(); ++i) {
        const auto row = scalar.choice(rows);
        tester.expect_near(chosen_rows(i, 0) == row(0, 0) && chosen_rows(i, 1) == row(0, 1)
            && row(0, 0) == -row(0, 1), true, 0, "choice from matrix draws complete rows");
    }
    auto permuted = batch.permutation(rows);
    bool preserved = true;
    for (std::size_t i = 0; i < population.size(); ++i) {
        preserved &= rows(i, 0) == population[i] && rows(i, 1) == -population[i];
    }
    scalar.shuffle(rows);
    for (std::size_t i = 0; i < population.size(); ++i) {
        preserved &= rows(i, 0) == permuted(i, 0) && rows(i, 1) == permuted(i, 1) && rows(i, 1) == -rows(i, 0);
        ordered[i] = rows(i, 0);
    }
    std::sort(ordered.begin(), ordered.end());
    tester.expect_near(preserved && ordered == population, true, 0, "matrix permutation moves whole rows");
}

} // namespace GeneratorTests

/** @brief Verifies Random_Generator ordering, state transitions, distribution parameters and fixed shapes. */
template <typename T> void CheckPythonNumpy<T>::check_random_generator(void) {
    using namespace PythonNumpy;
    using GeneratorTests::matches_scalar_draws;
    MCAPTester<T> tester;
    GeneratorTests::check_stream(tester);
    GeneratorTests::check_distributions(tester);
    GeneratorTests::check_sampling(tester);

    Random_Generator batch(17), scalar(17);
    static_assert(std::is_same<decltype(batch.random<3>()), DenseMatrix_Type<double, 3, 1>>::value,
        "A single extent produces a double column vector.");
    static_assert(std::is_same<decltype(batch.integers<2, 3>(4)), DenseMatrix_Type<std::int32_t, 2, 3>>::value,
        "Integer samples use signed 32-bit elements.");
    tester.expect_near(matches_scalar_draws(batch.random<2, 3, T>(), [&] { return scalar.random<T>(); }),
        true, 0, "random matrix C-order stream");
    DenseMatrix_Type<T, 3, 2> output;
    batch.random(output);
    tester.expect_near(matches_scalar_draws(output, [&] { return scalar.random<T>(); }),
        true, 0, "fill caller-owned uniform output in C order");
    batch.standard_normal(output);
    tester.expect_near(matches_scalar_draws(output, [&] { return scalar.standard_normal<T>(); }),
        true, 0, "fill caller-owned normal output in C order");
    tester.expect_near(matches_scalar_draws(batch.uniform<2, 3, T>(T(-3), T(-1)),
        [&] { return scalar.uniform<T>(T(-3), T(-1)); }), true, 0, "uniform matrix C-order stream");
    tester.expect_near(matches_scalar_draws(batch.integers<2, 3>(-12, 3, true),
        [&] { return scalar.integers(-12, 3, true); }), true, 0, "integer matrix C-order stream");
    tester.expect_near(matches_scalar_draws(batch.standard_normal<3, 3, T>(),
        [&] { return scalar.standard_normal<T>(); }), true, 0, "odd-sized standard normal matrix");
    Random_Generator copy = batch;
    tester.expect_near(copy.standard_normal<T>() == scalar.standard_normal<T>(), true, 0,
        "copied generator retains a cached normal draw");
    batch = copy;
    tester.expect_near(matches_scalar_draws(batch.normal<2, 3, T>(T(-2), T(0.5)),
        [&] { return scalar.normal<T>(T(-2), T(0.5)); }), true, 0, "normal matrix C-order stream");
    tester.expect_near(matches_scalar_draws(batch.standard_exponential<2, 3, T>(),
        [&] { return scalar.standard_exponential<T>(); }), true, 0, "standard exponential matrix");
    tester.expect_near(matches_scalar_draws(batch.exponential<2, 3, T>(T(4)),
        [&] { return scalar.exponential<T>(T(4)); }), true, 0, "scaled exponential matrix");
    tester.expect_near(matches_scalar_draws(batch.laplace<2, 3, T>(T(1), T(3)),
        [&] { return scalar.laplace<T>(T(1), T(3)); }), true, 0, "Laplace matrix C-order stream");
    tester.expect_near(matches_scalar_draws(batch.rayleigh<2, 3, T>(T(2)),
        [&] { return scalar.rayleigh<T>(T(2)); }), true, 0, "Rayleigh matrix C-order stream");
    tester.expect_near(matches_scalar_draws(batch.triangular<2, 3, T>(T(0), T(4), T(9)),
        [&] { return scalar.triangular<T>(T(0), T(4), T(9)); }), true, 0, "triangular matrix C-order stream");

    static_cast<void>(batch.random<0, 3, T>());
    static_cast<void>(batch.integers<2, 0>(123));
    tester.expect_near(batch.uniform<T>(T(5), T(5)) == T(5) && batch.normal<T>(T(9), T(0)) == T(9)
        && batch.exponential<T>(T(0)) == T(0) && batch.laplace<T>(T(-3), T(0)) == T(-3)
        && batch.rayleigh<T>(T(0)) == T(0) && batch.integers(-7, -6) == -7
        && batch.integers(8, 8, true) == 8, true, 0, "constant outcomes");
    const T inf = std::numeric_limits<T>::infinity();
    tester.expect_near(PythonNumpy::isnan(batch.uniform<T>(T(3), T(2)))
        && PythonNumpy::isnan(batch.uniform<T>(T(0), inf))
        && PythonNumpy::isnan(batch.normal<T>(T(0), T(-1)))
        && PythonNumpy::isnan(batch.exponential<T>(T(-2)))
        && PythonNumpy::isnan(batch.rayleigh<T>(T(-1)))
        && PythonNumpy::isnan(batch.laplace<T>(T(0), inf))
        && PythonNumpy::isnan(batch.triangular<T>(T(0), T(3), T(2)))
        && batch.integers(5, 2) == 5, true, 0, "invalid parameter fallbacks");
    tester.expect_near(batch.random() == scalar.random(), true, 0, "empty, constant and invalid draws preserve state");
    tester.throw_error_if_test_failed();
}

template <typename T>
void CheckPythonNumpy<T>::check_dot(void) {
    using namespace PythonNumpy;
    using NumpyFunctionTests::expect_matrix;
    MCAPTester<T> tester;
    const auto a = make_DenseMatrix<2, 3>(T(1), T(4), T(9), T(2), T(7), T(11));
    const auto row = make_DenseMatrix<1, 3>(T(1), T(2), T(3));
    const auto column = row.transpose();
    static_assert(std::is_same<decltype(dot(row, column)), T>::value, "Vector dot must be scalar.");
    tester.expect_near(dot(row, row) == 14 && dot(row, column) == 14
        && dot(column, row) == 14 && dot(column, column) == 14, true, 0, "dot vector orientations");
    const T large = (std::numeric_limits<T>::max)();
    const auto cancellation = make_DenseMatrix<1, 3>(large, -large, T(1));
    tester.expect_near(dot(cancellation, make_DenseMatrixOnes<T, 3, 1>()), T(1), T(0),
        "vector dot accumulates in ascending index order");
    expect_matrix(tester, dot(a, row), {{36}, {49}}, "matrix dot row vector");
    expect_matrix(tester, dot(a, column), {{36}, {49}}, "matrix dot column vector");
    const auto factors = make_DenseMatrix<2, 1>(T(2), T(3));
    expect_matrix(tester, dot(factors, a), {{8, 29, 51}}, "column vector dot matrix");
    expect_matrix(tester, dot(factors.transpose(), a), {{8, 29, 51}}, "row vector dot matrix");
    expect_matrix(tester, dot(a, a.transpose()), {{98, 129}, {129, 174}}, "rectangular matrix multiplication");
    const DenseMatrix_Type<T, 0, 1> empty;
    tester.expect_near(dot(empty, empty), 0, 0, "empty dot");
    const auto regular = make_DiagMatrix<2>(T(2), T(3));
    static_assert(std::is_same<decltype(dot(regular, regular)), decltype(regular * regular)>::value,
        "Matrix dot must preserve product storage.");
    expect_matrix(tester, dot(regular, regular), {{4, 0}, {0, 9}}, "diagonal dot");
    using Pattern = SparseAvailable<ColumnAvailable<true>, ColumnAvailable<false>, ColumnAvailable<true>>;
    const auto sparse = make_SparseMatrix<Pattern>(T(5), T(2));
    tester.expect_near(dot(row, sparse), 11, 0, "sparse vector contraction");
    const auto x = make_DenseMatrix<1, 1>(Complex<T>(1, 2));
    const auto y = make_DenseMatrix<1, 1>(Complex<T>(3, 4));
    const auto product = dot(x, y);
    tester.expect_near(product.real == -5 && product.imag == 10, true, 0, "unconjugated complex dot");
    const auto complex_a = make_DenseMatrix<2, 2>(Complex<T>(0, 1), Complex<T>(2), Complex<T>(3), Complex<T>(4));
    const auto complex_col = make_DenseMatrix<1, 2>(Complex<T>(0, 2), Complex<T>(0, 3));
    const auto complex_result = dot(complex_a, complex_col);
    tester.expect_near(complex_result(0, 0).real == -2 && complex_result(0, 0).imag == 6
        && complex_result(1, 0).real == 0 && complex_result(1, 0).imag == 18, true, 0,
        "complex matrix dot row vector without conjugation");
    const auto max_int = std::numeric_limits<int>::max();
    const auto wrap = make_DenseMatrix<1, 2>(max_int, max_int);
    tester.expect_near(dot(wrap, wrap) == 2, true, 0, "signed multiply accumulate wraps");
    const auto max_short = std::numeric_limits<unsigned short>::max();
    const auto short_matrix = make_DenseMatrix<2, 2>(max_short, max_short, max_short, max_short);
    expect_matrix(tester, dot(short_matrix, short_matrix), {{2, 2}, {2, 2}}, "narrow integer matrix dot wraps");
    tester.throw_error_if_test_failed();
}

#ifndef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
/**
 * @brief Checks large NumPy traversals at pack and matrix boundaries.
 *
 * Covers row-major scans, floating-point accumulation order, convolution and
 * structural zeros across adjacent blocks.
 */
inline void check_large_numpy_traversal() {
    using namespace PythonNumpy;
    MCAPTester<double> tester;
    DenseMatrix_Type<float, 2, 257> a;
    a.fill(0.0f);
    a(0, 256) = 3.0f;
    a(1, 0) = -2.0f;
    a(1, 256) = 4.0f;
    const auto cumulative = cumsum(a);
    const auto across = cumsum_axis1(a);
    const auto down = diff_axis0(a);
    const auto locations = nonzero(a);
    tester.expect_near(argmax(a) == 513 && argmin(a) == 257, true, 0,
                       "Packed row-major extremum indices across two rows");
    tester.expect_near(cumulative(256, 0) == 3 && cumulative(257, 0) == 1 && cumulative(513, 0) == 5 &&
                           across(1, 256) == 2 && down(0, 0) == -2 && down(0, 256) == 1,
                       true, 0, "Packed row boundaries");
    tester.expect_near(locations.count == 3 && locations.rows[0] == 0 && locations.cols[0] == 256 &&
                           locations.rows[1] == 1 && locations.cols[1] == 0 && locations.cols[2] == 256,
                       true, 0, "Packed nonzero visits logical row order");
    const auto columns = all_axis0(a);
    tester.expect_near(!columns(0, 0) && columns(0, 256) && any_axis1(a)(0, 0),
                       true, 0, "Packed logical reductions include the last column");

    DiagMatrix_Type<float, 65> diagonal;
    diagonal.fill(-2.0f);
    const auto bounded = clip(diagonal, 1.0f, 3.0f);
    const auto selected = where(diagonal, diagonal, 7.0f);
    tester.expect_near(bounded(0, 64) == 1 && bounded(64, 64) == 1 && selected(64, 64) == -2 &&
                           selected(0, 64) == 7,
                       true, 0, "Packed structural zeros");

    DenseMatrix_Type<float, 257, 1> values, ones;
    values.fill(0.0f);
    ones.fill(1.0f);
    values(0, 0) = 1e20f;
    values(1, 0) = -1e20f;
    values(256, 0) = 1.0f;
    tester.expect_near(dot(values, ones) == 1 && inner_product(values, ones) == 0, true, 0,
                       "Packed dot and inner_product retain their respective sum orders");
    const auto kernel = make_DenseMatrix<3, 1>(1.0f, -2.0f, 3.0f);
    const auto full = convolve_full(ones, kernel);
    tester.expect_near(full(0, 0) == 1 && full(1, 0) == -1 && full(256, 0) == 2 && full(257, 0) == 1 &&
                           full(258, 0) == 3,
                       true, 0, "Packed partial convolution spans");
    values(0, 0) = values(1, 0) = 0.0f;
    tester.expect_near(any(values) && all(ones), true, 0, "Packed logical reductions include the final element");
    ones(256, 0) = 0.0f;
    tester.expect_near(!all(ones), true, 0, "Packed all stops at the final zero");
    using TopLeft = DiagMatrix_Type<float, 2>;
    using TopRight = DenseMatrix_Type<float, 2, 255>;
    using BottomLeft = DenseMatrix_Type<float, 1, 2>;
    using Corner = DenseMatrix_Type<float, 1, 255>;
    using Blocks = AugmentedMatrix<std::tuple<TopLeft, TopRight, BottomLeft, Corner>, 2, 2>;
    Blocks blocks(make_DiagMatrix<2>(-2.0f, -2.0f), make_DenseMatrixFull<2, 255>(3.0f),
                  make_DenseMatrixFull<1, 2>(4.0f), make_DenseMatrixFull<1, 255>(5.0f));
    auto assembled = blocks.to_matrix<DenseMatrix_Type<float, 3, 257>>();
    tester.expect_near(assembled(0, 1) == 0 && assembled(1, 1) == -2 && assembled(1, 256) == 3 &&
                           assembled(2, 1) == 4 && assembled(2, 256) == 5,
                       true, 0, "Mixed augmented blocks at both row and column boundaries");
    assembled.fill(6.0f);
    substitute_matrix(blocks, assembled);
    const auto negated = (-blocks).to_matrix<DenseMatrix_Type<float, 3, 257>>();
    tester.expect_near(negated(0, 1) == 0 && negated(1, 1) == -6 && negated(1, 256) == -6 &&
                           negated(2, 1) == -6 && negated(2, 256) == -6,
                       true, 0, "Augmented writes respect each block's structural zeros");
    tester.throw_error_if_test_failed();
}
#endif

#endif // CHECK_PYTHON_NUMPY_HPP_
