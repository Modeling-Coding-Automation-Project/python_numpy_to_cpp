#include "check_base_matrix.hpp"
#include "check_complex_eigen.hpp"
#include "check_complex_lu.hpp"
#include "check_complex_svd.hpp"
#include "check_python_numpy.hpp"
#include "check_singular_value_decomposition.hpp"
#include "check_sorting_searching_and_counting.hpp"
#include "check_static_sparse.hpp"


int main() {

    CheckBaseMatrix<double> check_base_matrix_double;
    check_base_matrix_double.calc();

    CheckBaseMatrix<float> check_base_matrix_float;
    check_base_matrix_float.calc();

    CheckBaseMatrix<int>().check_dense_diag_integral_arithmetic();
    CheckBaseMatrix<bool>().check_dense_diag_integral_arithmetic();
    check_dense_diag_custom_scalar();
    check_gmres_ekf_inverse();

    CheckPythonNumpy<double> check_python_numpy_double;
    check_python_numpy_double.calc();

    CheckPythonNumpy<float> check_python_numpy_float;
    check_python_numpy_float.calc();
#ifndef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
    check_large_numpy_traversal();
#endif

    ComplexLUTests::run_all();
    ComplexEigenTests::run_all();
    ComplexSVDTests::run_all();
    SingularValueDecompositionTests::run_all();
    SortingSearchingAndCountingTests::run_all();
    StaticSparseTests::run_all();


    return 0;
}
