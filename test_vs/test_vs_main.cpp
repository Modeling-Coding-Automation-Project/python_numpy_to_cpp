#include "check_base_matrix.hpp"
#include "check_python_numpy.hpp"
#include "check_static_sparse.hpp"


int main() {

    CheckBaseMatrix<double> check_base_matrix_double;
    check_base_matrix_double.calc();

    CheckBaseMatrix<float> check_base_matrix_float;
    check_base_matrix_float.calc();

    CheckBaseMatrix<int>().check_dense_diag_integral_arithmetic();
    CheckBaseMatrix<bool>().check_dense_diag_integral_arithmetic();
    check_dense_diag_custom_scalar();

    CheckPythonNumpy<double> check_python_numpy_double;
    check_python_numpy_double.calc();

    CheckPythonNumpy<float> check_python_numpy_float;
    check_python_numpy_float.calc();

    StaticSparseTests::run_all();


    return 0;
}
