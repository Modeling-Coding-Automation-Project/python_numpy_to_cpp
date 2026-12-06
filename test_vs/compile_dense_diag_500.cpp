/**
 * @file compile_dense_diag_500.cpp
 * @brief Instantiate the public 500 x 500 binary operators in a compile-only
 * test.
 */
#include "python_numpy.hpp"

#include <type_traits>

namespace DenseDiagCompileTest {

using Dense = PythonNumpy::DenseMatrix_Type<double, 500, 500>;
using Diag = PythonNumpy::DiagMatrix_Type<double, 500>;

/** @brief Check the public return types and emit each operator into the object. */
template <typename Left, typename Right, typename Result> struct Operators {
  static Result add(const Left &a, const Right &b) {
    static_assert(std::is_same<decltype(a + b), Result>::value, "addition result");
    return a + b;
  }
  static Result subtract(const Left &a, const Right &b) {
    static_assert(std::is_same<decltype(a - b), Result>::value, "subtraction result");
    return a - b;
  }
  static Result multiply(const Left &a, const Right &b) {
    static_assert(std::is_same<decltype(a * b), Result>::value, "multiplication result");
    return a * b;
  }
};

template struct Operators<Dense, Dense, Dense>;
template struct Operators<Diag, Diag, Diag>;
template struct Operators<Diag, Dense, Dense>;
template struct Operators<Dense, Diag, Dense>;

} // namespace DenseDiagCompileTest
