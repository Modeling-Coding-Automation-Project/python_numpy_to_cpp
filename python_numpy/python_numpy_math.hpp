#ifndef PYTHON_NUMPY_MATH_HPP_
#define PYTHON_NUMPY_MATH_HPP_

#include "base_matrix.hpp"
#include "python_math.hpp"

#include "python_numpy_augmented_matrix.hpp"
#include "python_numpy_base.hpp"

#include <cstdint>
#include <limits>
#include <type_traits>

namespace PythonNumpy {

/* Constants */

constexpr double PI = Base::Matrix::PI;
constexpr double TWO_PI = Base::Matrix::TWO_PI;
constexpr double HALF_PI = Base::Matrix::HALF_PI;
constexpr double TAU = Base::Matrix::TAU;

constexpr double E = Base::Matrix::E;

constexpr double LN_2 = Base::Matrix::LN_2;
constexpr double LN_10 = Base::Matrix::LN_10;

/* abs */

using PythonMath::abs;

/**
 * @brief Computes the element-wise absolute value of a Matrix.
 *
 * This function takes a constant reference to a Matrix of type T and size M x
 * N, and returns a new Matrix where each element is the absolute value of the
 * corresponding element in the input matrix. The absolute value is computed
 * using Base::Matrix::abs.
 *
 * @tparam T The type of the elements in the matrix.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param matrix The input Matrix whose elements' absolute values are to be
 * computed.
 * @return Matrix<T, M, N> A new Matrix containing the absolute values of the
 * input matrix's elements.
 */
template <typename T, std::size_t M, std::size_t N>
inline auto abs(const Matrix<DefDense, T, M, N> &matrix)
    -> Matrix<DefDense, T, M, N> {
  Matrix<DefDense, T, M, N> result;

  result.matrix = Base::Matrix::abs(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise absolute value of a DiagMatrix.
 *
 * This function takes a constant reference to a DiagMatrix of type T and size
 * M, and returns a new DiagMatrix where each diagonal element is the absolute
 * value of the corresponding diagonal element in the input matrix. The
 * absolute value is computed using Base::Matrix::abs.
 *
 * @tparam T The type of the elements in the diagonal matrix.
 * @tparam M The size of the diagonal matrix (number of rows and columns).
 * @param matrix The input DiagMatrix whose diagonal elements' absolute values
 * are to be computed.
 * @return Matrix<DefDiag, T, M> A new DiagMatrix containing the absolute values
 * of the input matrix's diagonal elements.
 */
template <typename T, std::size_t M>
inline auto abs(const Matrix<DefDiag, T, M> &matrix) -> Matrix<DefDiag, T, M> {
  Matrix<DefDiag, T, M> result;

  result.matrix = Base::Matrix::abs(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise absolute value of a SparseMatrix.
 *
 * This function takes a constant reference to a SparseMatrix of type T and size
 * M x N, and returns a new SparseMatrix where each element is the absolute
 * value of the corresponding element in the input matrix. The absolute value is
 * computed using Base::Matrix::abs.
 *
 * @tparam T The type of the elements in the sparse matrix.
 * @tparam M The number of rows in the sparse matrix.
 * @tparam N The number of columns in the sparse matrix.
 * @tparam SparseAvailable A type trait indicating whether sparse operations
 * are available for this matrix type.
 * @param matrix The input SparseMatrix whose elements' absolute values are to
 * be computed.
 * @return Matrix<DefSparse, T, M, N, SparseAvailable> A new SparseMatrix
 * containing the absolute values of the input matrix's elements.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto abs(const Matrix<DefSparse, T, M, N, SparseAvailable> &matrix)
    -> Matrix<DefSparse, T, M, N, SparseAvailable> {
  Matrix<DefSparse, T, M, N, SparseAvailable> result;

  result.matrix = Base::Matrix::abs(matrix.matrix);

  return result;
}

namespace AugmentedMath {

/**
 * @brief Starts a blockwise operation at the last element of a nonempty tuple.
 *
 * @tparam Core Operation indexed by tuple type and the last block to process.
 * @tparam Tuple Tuple of matrix blocks in the augmented matrix.
 */
template <template <typename, std::size_t> class Core, typename Tuple>
struct AllBlocks : Core<Tuple, std::tuple_size<Tuple>::value - 1> {};

/**
 * @brief Terminates a blockwise operation on an empty tuple.
 *
 * @tparam Core Operation indexed by tuple type and the last block to process.
 */
template <template <typename, std::size_t> class Core>
struct AllBlocks<Core, std::tuple<>> {
  /**
   * @brief Completes the operation without accessing any tuple element.
   *
   * @tparam Args Argument types accepted by the corresponding nonempty
   *     operation.
   */
  template <typename... Args> static void compute(Args &...) {}
};

#ifndef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_

/**
 * @brief Applies an operation to matching input blocks and stores one result.
 *
 * @tparam I Zero-based index shared by all tuples.
 * @tparam Tuple Destination tuple of matrix blocks.
 * @tparam Operation Callable on the underlying matrices of corresponding input
 *     blocks.
 * @tparam Inputs Source tuple types, each containing a block at the selected
 *     indices.
 * @param[out] out Tuple receiving the transformed blocks.
 * @param op Operation to apply to the underlying matrices.
 * @param inputs Source tuples whose block layouts match the destination.
 */
template <std::size_t I, typename Tuple, typename Operation, typename... Inputs>
inline void transform_block(Tuple &out, const Operation &op,
                            const Inputs &...inputs) {
  std::get<I>(out).matrix = op(std::get<I>(inputs).matrix...);
}

/**
 * @brief Transforms tuple blocks from the highest selected index down to zero.
 *
 * The initializer list sequences writes in the same order as the recursive
 * tuple operation. An empty pack performs no writes.
 *
 * @tparam I Index pack spanning zero through the number of selected blocks
 *     minus one.
 * @tparam Tuple Destination tuple of matrix blocks.
 * @tparam Operation Callable on the underlying matrices of corresponding input
 *     blocks.
 * @tparam Inputs Source tuple types, each containing a block at the selected
 *     indices.
 * @param[out] out Tuple receiving the transformed blocks.
 * @param op Operation to apply to the underlying matrices.
 * @param inputs Source tuples whose block layouts match the destination.
 */
template <std::size_t... I, typename Tuple, typename Operation,
          typename... Inputs>
inline void
transform(Base::Matrix::TemplatesOperation::SparseDetail::IndexPack<I...>,
          Tuple &out, const Operation &op, const Inputs &...inputs) {
  const int ordered[] = {
      0, (transform_block<sizeof...(I) - 1 - I>(out, op, inputs...), 0)...};
  static_cast<void>(ordered);
  static_cast<void>(out);
  static_cast<void>(op);
}

/**
 * @brief Builds the compile-time index pack for a tuple block operation.
 *
 * @tparam Count Number of blocks to process.
 */
template <std::size_t Count>
using BlockIndices =
    typename Base::Matrix::TemplatesOperation::SparseDetail::MakeIndexPack<
        Count>::type;
#endif

} // namespace AugmentedMath

namespace AbsAugmentedMatrixAction {

#ifdef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
/**
 * @brief Helper struct to apply abs to each element of a std::tuple
 * using template metaprogramming.
 *
 * This struct recursively applies Base::Matrix::abs to each element of
 * the input tuple. Uses index-based recursion for C++11 compatibility.
 *
 * @tparam Tuple_Type The type of the tuple.
 * @tparam Index The current index in the tuple (decremented recursively).
 */
template <typename Tuple_Type, std::size_t Index> struct ApplyAbsTupleCore {
  /**
   * @brief Recursively applies abs to tuple elements.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where abs results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<Index>(output).matrix =
        Base::Matrix::abs(std::get<Index>(input).matrix);
    ApplyAbsTupleCore<Tuple_Type, Index - 1>::compute(input, output);
  }
};

/**
 * @brief Base case specialization for index 0.
 *
 * @tparam Tuple_Type The type of the tuple.
 */
template <typename Tuple_Type> struct ApplyAbsTupleCore<Tuple_Type, 0> {
  /**
   * @brief Base case: processes the first (index 0) element.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where abs results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<0>(output).matrix = Base::Matrix::abs(std::get<0>(input).matrix);
  }
};
#else
/**
 * @brief Adapts Base::Matrix::abs to the blockwise tuple transform.
 */
struct Operation {
  /**
   * @brief Computes the absolute value for one matrix block.
   *
   * @tparam MatrixType Underlying base matrix type of the block.
   * @param input Matrix block supplying the input values.
   * @return A block of the same matrix type containing the absolute values.
   */
  template <typename MatrixType>
  MatrixType operator()(const MatrixType &input) const {
    return Base::Matrix::abs(input);
  }
};

/**
 * @brief Applies abs to the selected prefix of an augmented matrix's block
 * tuple.
 *
 * A single index pack visits each block from Index down to zero.
 *
 * @tparam Tuple_Type Tuple of matrix blocks for the operands and result.
 * @tparam Index Last block index to include in the expansion.
 */
template <typename Tuple_Type, std::size_t Index> struct ApplyAbsTupleCore {
  /**
   * @brief Writes the absolute value results for blocks Index through zero.
   *
   * @param input Tuple supplying the input blocks.
   * @param[out] output Tuple receiving the abs results at the corresponding
   *     block indices.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    AugmentedMath::transform(AugmentedMath::BlockIndices<Index + 1>{}, output,
                             Operation{}, input);
  }
};
#endif

/**
 * @brief Wrapper function to apply abs to all elements of a tuple.
 *
 * @tparam Tuple_Type The type of the tuple.
 * @param input The input tuple.
 * @param output The output tuple where abs results are stored.
 */
template <typename Tuple_Type>
inline void compute(const Tuple_Type &input, Tuple_Type &output) {
  AugmentedMath::AllBlocks<ApplyAbsTupleCore, Tuple_Type>::compute(input,
                                                                   output);
}

} // namespace AbsAugmentedMatrixAction

/**
 * @brief Computes the element-wise absolute value of an AugmentedMatrix.
 *
 * This function takes a constant reference to an AugmentedMatrix and returns a
 * new AugmentedMatrix where each element is the absolute value of the
 * corresponding element in the input augmented matrix. The absolute value is
 * computed using Base::Matrix::abs for each nested matrix.
 *
 * @tparam Tuple_Type The type of the tuple containing the nested matrices.
 * @tparam Row_Blocks The number of row blocks in the augmented matrix (default
 * is 0).
 * @tparam Col_Blocks The number of column blocks in the augmented matrix
 * (default is 0).
 * @param augmented_matrix The input AugmentedMatrix whose elements' absolute
 * values are to be computed.
 * @return AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> A new
 * AugmentedMatrix containing the absolute values of the input augmented
 * matrix's elements.
 */
template <typename Tuple_Type, std::size_t Row_Blocks = 0,
          std::size_t Col_Blocks = 0>
inline auto
abs(const AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> &augmented_matrix)
    -> AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> {
  AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> result;

  AbsAugmentedMatrixAction::compute(augmented_matrix.matrix, result.matrix);

  return result;
}

/* fmod */

using PythonMath::fmod;

/**
 * @brief Computes the element-wise floating-point modulus of a Matrix with
 * respect to a divisor.
 *
 * This function takes a constant reference to a Matrix of type T and size M x
 * N, and a divisor y, and returns a new Matrix where each element is the
 * floating-point modulus of the corresponding element in the input matrix with
 * respect to y. The modulus is computed using Base::Matrix::fmod.
 *
 * @tparam T The type of the elements in the matrix.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param matrix The input Matrix whose elements' floating-point modulus is to
 * be computed.
 * @param y The divisor for the modulus operation.
 * @return Matrix<T, M, N> A new Matrix containing the floating-point modulus of
 * the input matrix's elements with respect to y.
 */
template <typename T, std::size_t M, std::size_t N>
inline auto fmod(const Matrix<DefDense, T, M, N> &matrix, const T &y)
    -> Matrix<DefDense, T, M, N> {
  Matrix<DefDense, T, M, N> result;

  result.matrix = Base::Matrix::fmod(matrix.matrix, y);

  return result;
}

/**
 * @brief Computes the element-wise floating-point modulus of a DiagMatrix with
 * respect to a divisor.
 *
 * This function takes a constant reference to a DiagMatrix of type T and size
 * M, and a divisor y, and returns a new DiagMatrix where each diagonal element
 * is the floating-point modulus of the corresponding diagonal element in the
 * input matrix with respect to y. The modulus is computed using
 * Base::Matrix::fmod.
 *
 * @tparam T The type of the elements in the diagonal matrix.
 * @tparam M The size of the diagonal matrix (number of rows and columns).
 * @param matrix The input DiagMatrix whose diagonal elements' floating-point
 * modulus is to be computed.
 * @param y The divisor for the modulus operation.
 * @return Matrix<DefDiag, T, M> A new DiagMatrix containing the floating-point
 * modulus of the input matrix's diagonal elements with respect to y.
 */
template <typename T, std::size_t M>
inline auto fmod(const Matrix<DefDiag, T, M> &matrix, const T &y)
    -> Matrix<DefDiag, T, M> {
  Matrix<DefDiag, T, M> result;

  result.matrix = Base::Matrix::fmod(matrix.matrix, y);

  return result;
}

/**
 * @brief Computes the element-wise floating-point modulus of a SparseMatrix
 * with respect to a divisor.
 *
 * This function takes a constant reference to a SparseMatrix of type T and size
 * M x N, and a divisor y, and returns a new SparseMatrix where each element is
 * the floating-point modulus of the corresponding element in the input matrix
 * with respect to y. The modulus is computed using Base::Matrix::fmod.
 *
 * @tparam T The type of the elements in the sparse matrix.
 * @tparam M The number of rows in the sparse matrix.
 * @tparam N The number of columns in the sparse matrix.
 * @tparam SparseAvailable A type trait indicating whether sparse operations
 * are available for this matrix type.
 * @param matrix The input SparseMatrix whose elements' floating-point modulus
 * is to be computed.
 * @param y The divisor for the modulus operation.
 * @return Matrix<DefSparse, T, M, N, SparseAvailable> A new SparseMatrix
 * containing the floating-point modulus of the input matrix's elements with
 * respect to y.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto fmod(const Matrix<DefSparse, T, M, N, SparseAvailable> &matrix,
                 const T &y) -> Matrix<DefSparse, T, M, N, SparseAvailable> {
  Matrix<DefSparse, T, M, N, SparseAvailable> result;

  result.matrix = Base::Matrix::fmod(matrix.matrix, y);

  return result;
}

namespace FmodAugmentedMatrixAction {

#ifdef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
template <typename Tuple_Type, std::size_t Index> struct ApplyFmodTupleCore {
  /**
   * @brief Recursively applies fmod to tuple elements.
   *
   * @tparam T The type of the divisor for the modulus operation.
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where fmod results are stored.
   * @param y The divisor for the modulus operation.
   */
  template <typename T>
  static void compute(const Tuple_Type &input, Tuple_Type &output, const T &y) {
    std::get<Index>(output).matrix =
        Base::Matrix::fmod(std::get<Index>(input).matrix, y);
    ApplyFmodTupleCore<Tuple_Type, Index - 1>::compute(input, output, y);
  }
};

template <typename Tuple_Type> struct ApplyFmodTupleCore<Tuple_Type, 0> {
  /**
   * @brief Base case: processes the first (index 0) element.
   *
   * @tparam T The type of the divisor for the modulus operation.
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where fmod results are stored.
   * @param y The divisor for the modulus operation.
   */
  template <typename T>
  static void compute(const Tuple_Type &input, Tuple_Type &output, const T &y) {
    std::get<0>(output).matrix =
        Base::Matrix::fmod(std::get<0>(input).matrix, y);
  }
};
#else
/**
 * @brief Adapts Base::Matrix::fmod to the blockwise tuple transform.
 *
 * The adapter holds a reference to the divisor for the duration of the
 * transform.
 *
 * @tparam T Type of the scalar divisor shared by all blocks.
 */
template <typename T> struct Operation {
  const T &value;
  /**
   * @brief Computes the floating-point remainder for one matrix block.
   *
   * @tparam MatrixType Underlying base matrix type of the block.
   * @param input Matrix block supplying the input values.
   * @return A block of the same matrix type containing the remainders after
   *     division by the stored divisor.
   */
  template <typename MatrixType>
  MatrixType operator()(const MatrixType &input) const {
    return Base::Matrix::fmod(input, value);
  }
};

/**
 * @brief Applies fmod to the selected prefix of an augmented matrix's block
 * tuple.
 *
 * A single index pack visits each block from Index down to zero with the same
 * divisor.
 *
 * @tparam Tuple_Type Tuple of matrix blocks for the operands and result.
 * @tparam Index Last block index to include in the expansion.
 */
template <typename Tuple_Type, std::size_t Index> struct ApplyFmodTupleCore {
  /**
   * @brief Writes the floating-point remainder results for blocks Index
   * through zero.
   *
   * @tparam T Type of the scalar divisor.
   * @param input Tuple supplying the input blocks.
   * @param[out] output Tuple receiving the fmod results at the corresponding
   *     block indices.
   * @param y Scalar divisor applied to every selected block.
   */
  template <typename T>
  static void compute(const Tuple_Type &input, Tuple_Type &output, const T &y) {
    AugmentedMath::transform(AugmentedMath::BlockIndices<Index + 1>{}, output,
                             Operation<T>{y}, input);
  }
};
#endif

template <typename Tuple_Type, typename T>
inline void compute(const Tuple_Type &input, Tuple_Type &output, const T &y) {
  AugmentedMath::AllBlocks<ApplyFmodTupleCore, Tuple_Type>::compute(input,
                                                                    output, y);
}

} // namespace FmodAugmentedMatrixAction

/**
 * @brief Computes the element-wise floating-point modulus of an AugmentedMatrix
 * with respect to a divisor.
 *
 * This function takes a constant reference to an AugmentedMatrix and a divisor
 * y, and returns a new AugmentedMatrix where each element is the
 * floating-point modulus of the corresponding element in the input augmented
 * matrix with respect to y. The modulus is computed using Base::Matrix::fmod
 * for each nested matrix.
 *
 * @tparam Tuple_Type The type of the tuple containing the nested matrices.
 * @tparam T The type of the divisor for the modulus operation.
 * @tparam Row_Blocks The number of row blocks in the augmented matrix (default
 * is 0).
 * @tparam Col_Blocks The number of column blocks in the augmented matrix
 * (default is 0).
 * @param augmented_matrix The input AugmentedMatrix whose elements' floating-
 * point modulus is to be computed.
 * @param y The divisor for the modulus operation.
 * @return AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> A new
 * AugmentedMatrix containing the floating-point modulus of the input augmented
 * matrix's elements with respect to y.
 */
template <typename Tuple_Type, typename T, std::size_t Row_Blocks = 0,
          std::size_t Col_Blocks = 0>
inline auto fmod(
    const AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> &augmented_matrix,
    const T &y) -> AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> {
  AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> result;

  FmodAugmentedMatrixAction::compute(augmented_matrix.matrix, result.matrix, y);

  return result;
}

/* sqrt */

using PythonMath::sqrt;

/**
 * @brief Computes the element-wise square root of a Matrix.
 *
 * This function takes a constant reference to a Matrix of type T and size M x
 * N, and returns a new Matrix where each element is the square root of the
 * corresponding element in the input matrix. The square root is computed using
 * Base::Matrix::sqrt.
 *
 * @tparam T The type of the elements in the matrix.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param matrix The input Matrix whose elements' square roots are to be
 * computed.
 * @return Matrix<T, M, N> A new Matrix containing the square roots of the input
 * matrix's elements.
 */
template <typename T, std::size_t M, std::size_t N>
inline auto sqrt(const Matrix<DefDense, T, M, N> &matrix)
    -> Matrix<DefDense, T, M, N> {
  Matrix<DefDense, T, M, N> result;

  result.matrix = Base::Matrix::sqrt(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise square root of a DiagMatrix.
 *
 * This function takes a constant reference to a DiagMatrix of type T and size
 * M, and returns a new DiagMatrix where each diagonal element is the square
 * root of the corresponding diagonal element in the input matrix. The square
 * root is computed using Base::Matrix::sqrt.
 *
 * @tparam T The type of the elements in the diagonal matrix.
 * @tparam M The size of the diagonal matrix (number of rows and columns).
 * @param matrix The input DiagMatrix whose diagonal elements' square roots are
 * to be computed.
 * @return Matrix<DefDiag, T, M> A new DiagMatrix containing the square roots of
 * the input matrix's diagonal elements.
 */
template <typename T, std::size_t M>
inline auto sqrt(const Matrix<DefDiag, T, M> &matrix) -> Matrix<DefDiag, T, M> {
  Matrix<DefDiag, T, M> result;

  result.matrix = Base::Matrix::sqrt(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise square root of a SparseMatrix.
 *
 * This function takes a constant reference to a SparseMatrix of type T and size
 * M x N, and returns a new SparseMatrix where each element is the square root
 * of the corresponding element in the input matrix. The square root is computed
 * using Base::Matrix::sqrt.
 *
 * @tparam T The type of the elements in the sparse matrix.
 * @tparam M The number of rows in the sparse matrix.
 * @tparam N The number of columns in the sparse matrix.
 * @tparam SparseAvailable A type trait indicating whether sparse operations
 * are available for this matrix type.
 * @param matrix The input SparseMatrix whose elements' square roots are to be
 * computed.
 * @return Matrix<DefSparse, T, M, N, SparseAvailable> A new SparseMatrix
 * containing the square roots of the input matrix's elements.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto sqrt(const Matrix<DefSparse, T, M, N, SparseAvailable> &matrix)
    -> Matrix<DefSparse, T, M, N, SparseAvailable> {
  Matrix<DefSparse, T, M, N, SparseAvailable> result;

  result.matrix = Base::Matrix::sqrt(matrix.matrix);

  return result;
}

namespace SqrtAugmentedMatrixAction {

#ifdef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
template <typename Tuple_Type, std::size_t Index> struct ApplySqrtTupleCore {
  /**
   * @brief Recursively applies sqrt to tuple elements.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where sqrt results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<Index>(output).matrix =
        Base::Matrix::sqrt(std::get<Index>(input).matrix);
    ApplySqrtTupleCore<Tuple_Type, Index - 1>::compute(input, output);
  }
};

template <typename Tuple_Type> struct ApplySqrtTupleCore<Tuple_Type, 0> {
  /**
   * @brief Base case: processes the first (index 0) element.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where sqrt results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<0>(output).matrix = Base::Matrix::sqrt(std::get<0>(input).matrix);
  }
};
#else
/**
 * @brief Adapts Base::Matrix::sqrt to the blockwise tuple transform.
 */
struct Operation {
  /**
   * @brief Computes the square root for one matrix block.
   *
   * @tparam MatrixType Underlying base matrix type of the block.
   * @param input Matrix block supplying the input values.
   * @return A block of the same matrix type containing the square roots.
   */
  template <typename MatrixType>
  MatrixType operator()(const MatrixType &input) const {
    return Base::Matrix::sqrt(input);
  }
};

/**
 * @brief Applies sqrt to the selected prefix of an augmented matrix's block
 * tuple.
 *
 * A single index pack visits each block from Index down to zero.
 *
 * @tparam Tuple_Type Tuple of matrix blocks for the operands and result.
 * @tparam Index Last block index to include in the expansion.
 */
template <typename Tuple_Type, std::size_t Index> struct ApplySqrtTupleCore {
  /**
   * @brief Writes the square root results for blocks Index through zero.
   *
   * @param input Tuple supplying the input blocks.
   * @param[out] output Tuple receiving the sqrt results at the corresponding
   *     block indices.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    AugmentedMath::transform(AugmentedMath::BlockIndices<Index + 1>{}, output,
                             Operation{}, input);
  }
};
#endif

/**
 * @brief Wrapper function to apply sqrt to all elements of a tuple.
 *
 * @tparam Tuple_Type The type of the tuple.
 * @param input The input tuple.
 * @param output The output tuple where sqrt results are stored.
 */
template <typename Tuple_Type>
inline void compute(const Tuple_Type &input, Tuple_Type &output) {
  AugmentedMath::AllBlocks<ApplySqrtTupleCore, Tuple_Type>::compute(input,
                                                                    output);
}

} // namespace SqrtAugmentedMatrixAction

/**
 * @brief Computes the element-wise square root of an AugmentedMatrix.
 *
 * This function takes a constant reference to an AugmentedMatrix and returns a
 * new AugmentedMatrix where each element is the square root of the
 * corresponding element in the input augmented matrix. The square root is
 * computed using Base::Matrix::sqrt for each nested matrix.
 *
 * @tparam Tuple_Type The type of the tuple containing the nested matrices.
 * @tparam Row_Blocks The number of row blocks in the augmented matrix (default
 * is 0).
 * @tparam Col_Blocks The number of column blocks in the augmented matrix
 * (default is 0).
 * @param augmented_matrix The input AugmentedMatrix whose elements' square
 * roots are to be computed.
 * @return AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> A new
 * AugmentedMatrix containing the square roots of the input augmented matrix's
 * elements.
 */
template <typename Tuple_Type, std::size_t Row_Blocks = 0,
          std::size_t Col_Blocks = 0>
inline auto sqrt(
    const AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> &augmented_matrix)
    -> AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> {
  AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> result;

  SqrtAugmentedMatrixAction::compute(augmented_matrix.matrix, result.matrix);

  return result;
}

/* exp */

using PythonMath::exp;

/**
 * @brief Computes the element-wise exponential of a Matrix.
 *
 * This function takes a constant reference to a Matrix of type T and size M x
 * N, and returns a new Matrix where each element is the exponential of the
 * corresponding element in the input matrix. The exponential is computed using
 * Base::Matrix::exp.
 *
 * @tparam T The type of the elements in the matrix.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param matrix The input Matrix whose elements' exponentials are to be
 * computed.
 * @return Matrix<T, M, N> A new Matrix containing the exponentials of the input
 * matrix's elements.
 */
template <typename T, std::size_t M, std::size_t N>
inline auto exp(const Matrix<DefDense, T, M, N> &matrix)
    -> Matrix<DefDense, T, M, N> {
  Matrix<DefDense, T, M, N> result;

  result.matrix = Base::Matrix::exp(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise exponential of a DiagMatrix.
 *
 * This function takes a constant reference to a DiagMatrix of type T and size
 * M, and returns a new DiagMatrix where each diagonal element is the
 * exponential of the corresponding diagonal element in the input matrix. The
 * exponential is computed using Base::Matrix::exp.
 *
 * @tparam T The type of the elements in the diagonal matrix.
 * @tparam M The size of the diagonal matrix (number of rows and columns).
 * @param matrix The input DiagMatrix whose diagonal elements' exponentials are
 * to be computed.
 * @return Matrix<DefDiag, T, M> A new DiagMatrix containing the exponentials of
 * the input matrix's diagonal elements.
 */
template <typename T, std::size_t M>
inline auto exp(const Matrix<DefDiag, T, M> &matrix) -> Matrix<DefDiag, T, M> {
  Matrix<DefDiag, T, M> result;

  result.matrix = Base::Matrix::exp(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise exponential of a SparseMatrix.
 *
 * This function takes a constant reference to a SparseMatrix of type T and size
 * M x N, and returns a new SparseMatrix where each element is the exponential
 * of the corresponding element in the input matrix. The exponential is computed
 * using Base::Matrix::exp.
 *
 * @tparam T The type of the elements in the sparse matrix.
 * @tparam M The number of rows in the sparse matrix.
 * @tparam N The number of columns in the sparse matrix.
 * @tparam SparseAvailable A type trait indicating whether sparse operations
 * are available for this matrix type.
 * @param matrix The input SparseMatrix whose elements' exponentials are to be
 * computed.
 * @return Matrix<DefSparse, T, M, N, SparseAvailable> A new SparseMatrix
 * containing the exponentials of the input matrix's elements.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto exp(const Matrix<DefSparse, T, M, N, SparseAvailable> &matrix)
    -> Matrix<DefSparse, T, M, N, SparseAvailable> {
  Matrix<DefSparse, T, M, N, SparseAvailable> result;

  result.matrix = Base::Matrix::exp(matrix.matrix);

  return result;
}

namespace ExpAugmentedMatrixAction {

#ifdef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
template <typename Tuple_Type, std::size_t Index> struct ApplyExpTupleCore {
  /**
   * @brief Recursively applies exp to tuple elements.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where exp results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<Index>(output).matrix =
        Base::Matrix::exp(std::get<Index>(input).matrix);
    ApplyExpTupleCore<Tuple_Type, Index - 1>::compute(input, output);
  }
};

template <typename Tuple_Type> struct ApplyExpTupleCore<Tuple_Type, 0> {
  /**
   * @brief Base case: processes the first (index 0) element.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where exp results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<0>(output).matrix = Base::Matrix::exp(std::get<0>(input).matrix);
  }
};
#else
/**
 * @brief Adapts Base::Matrix::exp to the blockwise tuple transform.
 */
struct Operation {
  /**
   * @brief Computes the natural exponential for one matrix block.
   *
   * @tparam MatrixType Underlying base matrix type of the block.
   * @param input Matrix block supplying the input values.
   * @return A block of the same matrix type containing the base-e
   *     exponentials.
   */
  template <typename MatrixType>
  MatrixType operator()(const MatrixType &input) const {
    return Base::Matrix::exp(input);
  }
};

/**
 * @brief Applies exp to the selected prefix of an augmented matrix's block
 * tuple.
 *
 * A single index pack visits each block from Index down to zero.
 *
 * @tparam Tuple_Type Tuple of matrix blocks for the operands and result.
 * @tparam Index Last block index to include in the expansion.
 */
template <typename Tuple_Type, std::size_t Index> struct ApplyExpTupleCore {
  /**
   * @brief Writes the natural exponential results for blocks Index through
   * zero.
   *
   * @param input Tuple supplying the input blocks.
   * @param[out] output Tuple receiving the exp results at the corresponding
   *     block indices.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    AugmentedMath::transform(AugmentedMath::BlockIndices<Index + 1>{}, output,
                             Operation{}, input);
  }
};
#endif

/**
 * @brief Wrapper function to apply exp to all elements of a tuple.
 *
 * @tparam Tuple_Type The type of the tuple.
 * @param input The input tuple.
 * @param output The output tuple where exp results are stored.
 */
template <typename Tuple_Type>
inline void compute(const Tuple_Type &input, Tuple_Type &output) {
  AugmentedMath::AllBlocks<ApplyExpTupleCore, Tuple_Type>::compute(input,
                                                                   output);
}

} // namespace ExpAugmentedMatrixAction

/* @brief Computes the element-wise exponential of an AugmentedMatrix.
 *
 * This function takes a constant reference to an AugmentedMatrix and returns a
 * new AugmentedMatrix where each element is the exponential of the
 * corresponding element in the input augmented matrix. The exponential is
 * computed using Base::Matrix::exp for each nested matrix.
 *
 * @tparam Tuple_Type The type of the tuple containing the nested matrices.
 * @tparam Row_Blocks The number of row blocks in the augmented matrix (default
 * is 0).
 * @tparam Col_Blocks The number of column blocks in the augmented matrix
 * (default is 0).
 * @param augmented_matrix The input AugmentedMatrix whose elements'
 * exponentials are to be computed.
 * @return AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> A new
 * AugmentedMatrix containing the exponentials of the input augmented matrix's
 * elements.
 */
template <typename Tuple_Type, std::size_t Row_Blocks = 0,
          std::size_t Col_Blocks = 0>
inline auto
exp(const AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> &augmented_matrix)
    -> AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> {
  AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> result;

  ExpAugmentedMatrixAction::compute(augmented_matrix.matrix, result.matrix);

  return result;
}

/* exp2 */

using PythonMath::exp2;

/**
 * @brief Computes the element-wise base-2 exponential of a Matrix.
 *
 * This function takes a constant reference to a Matrix of type T and size M x
 * N, and returns a new Matrix where each element is the base-2 exponential of
 * the corresponding element in the input matrix. The base-2 exponential is
 * computed using Base::Matrix::exp2.
 *
 * @tparam T The type of the elements in the matrix.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param matrix The input Matrix whose elements' base-2 exponentials are to be
 * computed.
 * @return Matrix<T, M, N> A new Matrix containing the base-2 exponentials of
 * the input matrix's elements.
 */
template <typename T, std::size_t M, std::size_t N>
inline auto exp2(const Matrix<DefDense, T, M, N> &matrix)
    -> Matrix<DefDense, T, M, N> {
  Matrix<DefDense, T, M, N> result;

  result.matrix = Base::Matrix::exp2(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise base-2 exponential of a DiagMatrix.
 *
 * This function takes a constant reference to a DiagMatrix of type T and size
 * M, and returns a new DiagMatrix where each diagonal element is the base-2
 * exponential of the corresponding diagonal element in the input matrix. The
 * base-2 exponential is computed using Base::Matrix::exp2.
 *
 * @tparam T The type of the elements in the diagonal matrix.
 * @tparam M The size of the diagonal matrix (number of rows and columns).
 * @param matrix The input DiagMatrix whose diagonal elements' base-2
 * exponentials are to be computed.
 * @return Matrix<DefDiag, T, M> A new DiagMatrix containing the base-2
 * exponentials of the input matrix's diagonal elements.
 */
template <typename T, std::size_t M>
inline auto exp2(const Matrix<DefDiag, T, M> &matrix) -> Matrix<DefDiag, T, M> {
  Matrix<DefDiag, T, M> result;

  result.matrix = Base::Matrix::exp2(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise base-2 exponential of a SparseMatrix.
 *
 * This function takes a constant reference to a SparseMatrix of type T and size
 * M x N, and returns a new SparseMatrix where each element is the base-2
 * exponential of the corresponding element in the input matrix. The base-2
 * exponential is computed using Base::Matrix::exp2.
 *
 * @tparam T The type of the elements in the sparse matrix.
 * @tparam M The number of rows in the sparse matrix.
 * @tparam N The number of columns in the sparse matrix.
 * @tparam SparseAvailable A type trait indicating whether sparse operations
 * are available for this matrix type.
 * @param matrix The input SparseMatrix whose elements' base-2 exponentials are
 * to be computed.
 * @return Matrix<DefSparse, T, M, N, SparseAvailable> A new SparseMatrix
 * containing the base-2 exponentials of the input matrix's elements.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto exp2(const Matrix<DefSparse, T, M, N, SparseAvailable> &matrix)
    -> Matrix<DefSparse, T, M, N, SparseAvailable> {
  Matrix<DefSparse, T, M, N, SparseAvailable> result;

  result.matrix = Base::Matrix::exp2(matrix.matrix);

  return result;
}

namespace Exp2AugmentedMatrixAction {

#ifdef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
template <typename Tuple_Type, std::size_t Index> struct ApplyExp2TupleCore {
  /**
   * @brief Recursively applies exp2 to tuple elements.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where exp2 results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<Index>(output).matrix =
        Base::Matrix::exp2(std::get<Index>(input).matrix);
    ApplyExp2TupleCore<Tuple_Type, Index - 1>::compute(input, output);
  }
};

template <typename Tuple_Type> struct ApplyExp2TupleCore<Tuple_Type, 0> {
  /**
   * @brief Base case: processes the first (index 0) element.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where exp2 results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<0>(output).matrix = Base::Matrix::exp2(std::get<0>(input).matrix);
  }
};
#else
/**
 * @brief Adapts Base::Matrix::exp2 to the blockwise tuple transform.
 */
struct Operation {
  /**
   * @brief Computes the base-two exponential for one matrix block.
   *
   * @tparam MatrixType Underlying base matrix type of the block.
   * @param input Matrix block supplying the input values.
   * @return A block of the same matrix type containing the base-two
   *     exponentials.
   */
  template <typename MatrixType>
  MatrixType operator()(const MatrixType &input) const {
    return Base::Matrix::exp2(input);
  }
};

/**
 * @brief Applies exp2 to the selected prefix of an augmented matrix's block
 * tuple.
 *
 * A single index pack visits each block from Index down to zero.
 *
 * @tparam Tuple_Type Tuple of matrix blocks for the operands and result.
 * @tparam Index Last block index to include in the expansion.
 */
template <typename Tuple_Type, std::size_t Index> struct ApplyExp2TupleCore {
  /**
   * @brief Writes the base-two exponential results for blocks Index through
   * zero.
   *
   * @param input Tuple supplying the input blocks.
   * @param[out] output Tuple receiving the exp2 results at the corresponding
   *     block indices.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    AugmentedMath::transform(AugmentedMath::BlockIndices<Index + 1>{}, output,
                             Operation{}, input);
  }
};
#endif

/**
 * @brief Wrapper function to apply exp2 to all elements of a tuple.
 *
 * @tparam Tuple_Type The type of the tuple.
 * @param input The input tuple.
 * @param output The output tuple where exp2 results are stored.
 */
template <typename Tuple_Type>
inline void compute(const Tuple_Type &input, Tuple_Type &output) {
  AugmentedMath::AllBlocks<ApplyExp2TupleCore, Tuple_Type>::compute(input,
                                                                    output);
}

} // namespace Exp2AugmentedMatrixAction

/**
 * @brief Computes the element-wise base-2 exponential of an AugmentedMatrix.
 *
 * This function takes a constant reference to an AugmentedMatrix and returns a
 * new AugmentedMatrix where each element is the base-2 exponential of the
 * corresponding element in the input augmented matrix. The base-2 exponential
 * is computed using Base::Matrix::exp2 for each nested matrix.
 *
 * @tparam Tuple_Type The type of the tuple containing the nested matrices.
 * @tparam Row_Blocks The number of row blocks in the augmented matrix (default
 * is 0).
 * @tparam Col_Blocks The number of column blocks in the augmented matrix
 * (default is 0).
 * @param augmented_matrix The input AugmentedMatrix whose elements' base-2
 * exponentials are to be computed.
 * @return AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> A new
 * AugmentedMatrix containing the base-2 exponentials of the input augmented
 * matrix's elements.
 */
template <typename Tuple_Type, std::size_t Row_Blocks = 0,
          std::size_t Col_Blocks = 0>
inline auto exp2(
    const AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> &augmented_matrix)
    -> AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> {
  AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> result;

  Exp2AugmentedMatrixAction::compute(augmented_matrix.matrix, result.matrix);

  return result;
}

/* log */

using PythonMath::log;

/**
 * @brief Computes the element-wise natural logarithm of a Matrix.
 *
 * This function takes a constant reference to a Matrix of type T and size M x
 * N, and returns a new Matrix where each element is the natural logarithm of
 * the corresponding element in the input matrix. The natural logarithm is
 * computed using Base::Matrix::log.
 *
 * @tparam T The type of the elements in the matrix.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param matrix The input Matrix whose elements' natural logarithms are to be
 * computed.
 * @return Matrix<T, M, N> A new Matrix containing the natural logarithms of
 * the input matrix's elements.
 */
template <typename T, std::size_t M, std::size_t N>
inline auto log(const Matrix<DefDense, T, M, N> &matrix)
    -> Matrix<DefDense, T, M, N> {
  Matrix<DefDense, T, M, N> result;

  result.matrix = Base::Matrix::log(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise natural logarithm of a DiagMatrix.
 *
 * This function takes a constant reference to a DiagMatrix of type T and size
 * M, and returns a new DiagMatrix where each diagonal element is the natural
 * logarithm of the corresponding diagonal element in the input matrix. The
 * natural logarithm is computed using Base::Matrix::log.
 *
 * @tparam T The type of the elements in the diagonal matrix.
 * @tparam M The size of the diagonal matrix (number of rows and columns).
 * @param matrix The input DiagMatrix whose diagonal elements' natural
 * logarithms are to be computed.
 * @return Matrix<DefDiag, T, M> A new DiagMatrix containing the natural
 * logarithms of the input matrix's diagonal elements.
 */
template <typename T, std::size_t M>
inline auto log(const Matrix<DefDiag, T, M> &matrix) -> Matrix<DefDiag, T, M> {
  Matrix<DefDiag, T, M> result;

  result.matrix = Base::Matrix::log(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise natural logarithm of a SparseMatrix.
 *
 * This function takes a constant reference to a SparseMatrix of type T and size
 * M x N, and returns a new SparseMatrix where each element is the natural
 * logarithm of the corresponding element in the input matrix. The natural
 * logarithm is computed using Base::Matrix::log.
 *
 * @tparam T The type of the elements in the sparse matrix.
 * @tparam M The number of rows in the sparse matrix.
 * @tparam N The number of columns in the sparse matrix.
 * @tparam SparseAvailable A type trait indicating whether sparse operations
 * are available for this matrix type.
 * @param matrix The input SparseMatrix whose elements' natural logarithms are
 * to be computed.
 * @return Matrix<DefSparse, T, M, N, SparseAvailable> A new SparseMatrix
 * containing the natural logarithms of the input matrix's elements.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto log(const Matrix<DefSparse, T, M, N, SparseAvailable> &matrix)
    -> Matrix<DefSparse, T, M, N, SparseAvailable> {
  Matrix<DefSparse, T, M, N, SparseAvailable> result;

  result.matrix = Base::Matrix::log(matrix.matrix);

  return result;
}

namespace LogAugmentedMatrixAction {

#ifdef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
template <typename Tuple_Type, std::size_t Index> struct ApplyLogTupleCore {
  /**
   * @brief Recursively applies log to tuple elements.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where log results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<Index>(output).matrix =
        Base::Matrix::log(std::get<Index>(input).matrix);
    ApplyLogTupleCore<Tuple_Type, Index - 1>::compute(input, output);
  }
};

template <typename Tuple_Type> struct ApplyLogTupleCore<Tuple_Type, 0> {
  /**
   * @brief Base case: processes the first (index 0) element.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where log results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<0>(output).matrix = Base::Matrix::log(std::get<0>(input).matrix);
  }
};
#else
/**
 * @brief Adapts Base::Matrix::log to the blockwise tuple transform.
 */
struct Operation {
  /**
   * @brief Computes the natural logarithm for one matrix block.
   *
   * @tparam MatrixType Underlying base matrix type of the block.
   * @param input Matrix block supplying the input values.
   * @return A block of the same matrix type containing the natural logarithms.
   */
  template <typename MatrixType>
  MatrixType operator()(const MatrixType &input) const {
    return Base::Matrix::log(input);
  }
};

/**
 * @brief Applies log to the selected prefix of an augmented matrix's block
 * tuple.
 *
 * A single index pack visits each block from Index down to zero.
 *
 * @tparam Tuple_Type Tuple of matrix blocks for the operands and result.
 * @tparam Index Last block index to include in the expansion.
 */
template <typename Tuple_Type, std::size_t Index> struct ApplyLogTupleCore {
  /**
   * @brief Writes the natural logarithm results for blocks Index through zero.
   *
   * @param input Tuple supplying the input blocks.
   * @param[out] output Tuple receiving the log results at the corresponding
   *     block indices.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    AugmentedMath::transform(AugmentedMath::BlockIndices<Index + 1>{}, output,
                             Operation{}, input);
  }
};
#endif

/**
 * @brief Wrapper function to apply log to all elements of a tuple.
 *
 * @tparam Tuple_Type The type of the tuple.
 * @param input The input tuple.
 * @param output The output tuple where log results are stored.
 */
template <typename Tuple_Type>
inline void compute(const Tuple_Type &input, Tuple_Type &output) {
  AugmentedMath::AllBlocks<ApplyLogTupleCore, Tuple_Type>::compute(input,
                                                                   output);
}

} // namespace LogAugmentedMatrixAction

/**
 * @brief Computes the element-wise natural logarithm of an AugmentedMatrix.
 *
 * This function takes a constant reference to an AugmentedMatrix and returns a
 * new AugmentedMatrix where each element is the natural logarithm of the
 * corresponding element in the input augmented matrix. The natural logarithm
 * is computed using Base::Matrix::log for each nested matrix.
 *
 * @tparam Tuple_Type The type of the tuple containing the nested matrices.
 * @tparam Row_Blocks The number of row blocks in the augmented matrix (default
 * is 0).
 * @tparam Col_Blocks The number of column blocks in the augmented matrix
 * (default is 0).
 * @param augmented_matrix The input AugmentedMatrix whose elements' natural
 * logarithms are to be computed.
 * @return AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> A new
 * AugmentedMatrix containing the natural logarithms of the input augmented
 * matrix's elements.
 */
template <typename Tuple_Type, std::size_t Row_Blocks = 0,
          std::size_t Col_Blocks = 0>
inline auto
log(const AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> &augmented_matrix)
    -> AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> {
  AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> result;

  LogAugmentedMatrixAction::compute(augmented_matrix.matrix, result.matrix);

  return result;
}

/* log2 */

using PythonMath::log2;

/**
 * @brief Computes the element-wise base-2 logarithm of a Matrix.
 *
 * This function takes a constant reference to a Matrix of type T and size M x
 * N, and returns a new Matrix where each element is the base-2 logarithm of
 * the corresponding element in the input matrix. The base-2 logarithm is
 * computed using Base::Matrix::log2.
 *
 * @tparam T The type of the elements in the matrix.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param matrix The input Matrix whose elements' base-2 logarithms are to be
 * computed.
 * @return Matrix<T, M, N> A new Matrix containing the base-2 logarithms of
 * the input matrix's elements.
 */
template <typename T, std::size_t M, std::size_t N>
inline auto log2(const Matrix<DefDense, T, M, N> &matrix)
    -> Matrix<DefDense, T, M, N> {
  Matrix<DefDense, T, M, N> result;

  result.matrix = Base::Matrix::log2(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise base-2 logarithm of a DiagMatrix.
 *
 * This function takes a constant reference to a DiagMatrix of type T and size
 * M, and returns a new DiagMatrix where each diagonal element is the base-2
 * logarithm of the corresponding diagonal element in the input matrix. The
 * base-2 logarithm is computed using Base::Matrix::log2.
 *
 * @tparam T The type of the elements in the diagonal matrix.
 * @tparam M The size of the diagonal matrix (number of rows and columns).
 * @param matrix The input DiagMatrix whose diagonal elements' base-2
 * logarithms are to be computed.
 * @return Matrix<DefDiag, T, M> A new DiagMatrix containing the base-2
 * logarithms of the input matrix's diagonal elements.
 */
template <typename T, std::size_t M>
inline auto log2(const Matrix<DefDiag, T, M> &matrix) -> Matrix<DefDiag, T, M> {
  Matrix<DefDiag, T, M> result;

  result.matrix = Base::Matrix::log2(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise base-2 logarithm of a SparseMatrix.
 *
 * This function takes a constant reference to a SparseMatrix of type T and size
 * M x N, and returns a new SparseMatrix where each element is the base-2
 * logarithm of the corresponding element in the input matrix. The base-2
 * logarithm is computed using Base::Matrix::log2.
 *
 * @tparam T The type of the elements in the sparse matrix.
 * @tparam M The number of rows in the sparse matrix.
 * @tparam N The number of columns in the sparse matrix.
 * @tparam SparseAvailable A type trait indicating whether sparse operations
 * are available for this matrix type.
 * @param matrix The input SparseMatrix whose elements' base-2 logarithms are
 * to be computed.
 * @return Matrix<DefSparse, T, M, N, SparseAvailable> A new SparseMatrix
 * containing the base-2 logarithms of the input matrix's elements.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto log2(const Matrix<DefSparse, T, M, N, SparseAvailable> &matrix)
    -> Matrix<DefSparse, T, M, N, SparseAvailable> {
  Matrix<DefSparse, T, M, N, SparseAvailable> result;

  result.matrix = Base::Matrix::log2(matrix.matrix);

  return result;
}

namespace Log2AugmentedMatrixAction {

#ifdef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
template <typename Tuple_Type, std::size_t Index> struct ApplyLog2TupleCore {
  /**
   * @brief Recursively applies log2 to tuple elements.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where log2 results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<Index>(output).matrix =
        Base::Matrix::log2(std::get<Index>(input).matrix);
    ApplyLog2TupleCore<Tuple_Type, Index - 1>::compute(input, output);
  }
};

template <typename Tuple_Type> struct ApplyLog2TupleCore<Tuple_Type, 0> {
  /**
   * @brief Base case: processes the first (index 0) element.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where log2 results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<0>(output).matrix = Base::Matrix::log2(std::get<0>(input).matrix);
  }
};
#else
/**
 * @brief Adapts Base::Matrix::log2 to the blockwise tuple transform.
 */
struct Operation {
  /**
   * @brief Computes the base-two logarithm for one matrix block.
   *
   * @tparam MatrixType Underlying base matrix type of the block.
   * @param input Matrix block supplying the input values.
   * @return A block of the same matrix type containing the base-two
   *     logarithms.
   */
  template <typename MatrixType>
  MatrixType operator()(const MatrixType &input) const {
    return Base::Matrix::log2(input);
  }
};

/**
 * @brief Applies log2 to the selected prefix of an augmented matrix's block
 * tuple.
 *
 * A single index pack visits each block from Index down to zero.
 *
 * @tparam Tuple_Type Tuple of matrix blocks for the operands and result.
 * @tparam Index Last block index to include in the expansion.
 */
template <typename Tuple_Type, std::size_t Index> struct ApplyLog2TupleCore {
  /**
   * @brief Writes the base-two logarithm results for blocks Index through
   * zero.
   *
   * @param input Tuple supplying the input blocks.
   * @param[out] output Tuple receiving the log2 results at the corresponding
   *     block indices.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    AugmentedMath::transform(AugmentedMath::BlockIndices<Index + 1>{}, output,
                             Operation{}, input);
  }
};
#endif

/**
 * @brief Wrapper function to apply log2 to all elements of a tuple.
 *
 * @tparam Tuple_Type The type of the tuple.
 * @param input The input tuple.
 * @param output The output tuple where log2 results are stored.
 */
template <typename Tuple_Type>
inline void compute(const Tuple_Type &input, Tuple_Type &output) {
  AugmentedMath::AllBlocks<ApplyLog2TupleCore, Tuple_Type>::compute(input,
                                                                    output);
}

} // namespace Log2AugmentedMatrixAction

/**
 * @brief Computes the element-wise base-2 logarithm of an AugmentedMatrix.
 *
 * This function takes a constant reference to an AugmentedMatrix and returns a
 * new AugmentedMatrix where each element is the base-2 logarithm of the
 * corresponding element in the input augmented matrix. The base-2 logarithm is
 * computed using Base::Matrix::log2 for each nested matrix.
 *
 * @tparam Tuple_Type The type of the tuple containing the nested matrices.
 * @tparam Row_Blocks The number of row blocks in the augmented matrix (default
 * is 0).
 * @tparam Col_Blocks The number of column blocks in the augmented matrix
 * (default is 0).
 * @param augmented_matrix The input AugmentedMatrix whose elements' base-2
 * logarithms are to be computed.
 * @return AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> A new
 * AugmentedMatrix containing the base-2 logarithms of the input augmented
 * matrix's elements.
 */
template <typename Tuple_Type, std::size_t Row_Blocks = 0,
          std::size_t Col_Blocks = 0>
inline auto log2(
    const AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> &augmented_matrix)
    -> AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> {
  AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> result;

  Log2AugmentedMatrixAction::compute(augmented_matrix.matrix, result.matrix);

  return result;
}

/* log10 */

using PythonMath::log10;

/**
 * @brief Computes the element-wise base-10 logarithm of a Matrix.
 *
 * This function takes a constant reference to a Matrix of type T and size M x
 * N, and returns a new Matrix where each element is the base-10 logarithm of
 * the corresponding element in the input matrix. The base-10 logarithm is
 * computed using Base::Matrix::log10.
 *
 * @tparam T The type of the elements in the matrix.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param matrix The input Matrix whose elements' base-10 logarithms are to be
 * computed.
 * @return Matrix<T, M, N> A new Matrix containing the base-10 logarithms of
 * the input matrix's elements.
 */
template <typename T, std::size_t M, std::size_t N>
inline auto log10(const Matrix<DefDense, T, M, N> &matrix)
    -> Matrix<DefDense, T, M, N> {
  Matrix<DefDense, T, M, N> result;

  result.matrix = Base::Matrix::log10(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise base-10 logarithm of a DiagMatrix.
 *
 * This function takes a constant reference to a DiagMatrix of type T and size
 * M, and returns a new DiagMatrix where each diagonal element is the base-10
 * logarithm of the corresponding diagonal element in the input matrix. The
 * base-10 logarithm is computed using Base::Matrix::log10.
 *
 * @tparam T The type of the elements in the diagonal matrix.
 * @tparam M The size of the diagonal matrix (number of rows and columns).
 * @param matrix The input DiagMatrix whose diagonal elements' base-10
 * logarithms are to be computed.
 * @return Matrix<DefDiag, T, M> A new DiagMatrix containing the base-10
 * logarithms of the input matrix's diagonal elements.
 */
template <typename T, std::size_t M>
inline auto log10(const Matrix<DefDiag, T, M> &matrix)
    -> Matrix<DefDiag, T, M> {
  Matrix<DefDiag, T, M> result;

  result.matrix = Base::Matrix::log10(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise base-10 logarithm of a SparseMatrix.
 *
 * This function takes a constant reference to a SparseMatrix of type T and size
 * M x N, and returns a new SparseMatrix where each element is the base-10
 * logarithm of the corresponding element in the input matrix. The base-10
 * logarithm is computed using Base::Matrix::log10.
 *
 * @tparam T The type of the elements in the sparse matrix.
 * @tparam M The number of rows in the sparse matrix.
 * @tparam N The number of columns in the sparse matrix.
 * @tparam SparseAvailable A type trait indicating whether sparse operations
 * are available for this matrix type.
 * @param matrix The input SparseMatrix whose elements' base-10 logarithms are
 * to be computed.
 * @return Matrix<DefSparse, T, M, N, SparseAvailable> A new SparseMatrix
 * containing the base-10 logarithms of the input matrix's elements.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto log10(const Matrix<DefSparse, T, M, N, SparseAvailable> &matrix)
    -> Matrix<DefSparse, T, M, N, SparseAvailable> {
  Matrix<DefSparse, T, M, N, SparseAvailable> result;

  result.matrix = Base::Matrix::log10(matrix.matrix);

  return result;
}

namespace Log10AugmentedMatrixAction {

#ifdef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
template <typename Tuple_Type, std::size_t Index> struct ApplyLog10TupleCore {
  /**
   * @brief Recursively applies log10 to tuple elements.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where log10 results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<Index>(output).matrix =
        Base::Matrix::log10(std::get<Index>(input).matrix);
    ApplyLog10TupleCore<Tuple_Type, Index - 1>::compute(input, output);
  }
};

template <typename Tuple_Type> struct ApplyLog10TupleCore<Tuple_Type, 0> {
  /**
   * @brief Base case: processes the first (index 0) element.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where log10 results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<0>(output).matrix = Base::Matrix::log10(std::get<0>(input).matrix);
  }
};
#else
/**
 * @brief Adapts Base::Matrix::log10 to the blockwise tuple transform.
 */
struct Operation {
  /**
   * @brief Computes the base-ten logarithm for one matrix block.
   *
   * @tparam MatrixType Underlying base matrix type of the block.
   * @param input Matrix block supplying the input values.
   * @return A block of the same matrix type containing the base-ten
   *     logarithms.
   */
  template <typename MatrixType>
  MatrixType operator()(const MatrixType &input) const {
    return Base::Matrix::log10(input);
  }
};

/**
 * @brief Applies log10 to the selected prefix of an augmented matrix's block
 * tuple.
 *
 * A single index pack visits each block from Index down to zero.
 *
 * @tparam Tuple_Type Tuple of matrix blocks for the operands and result.
 * @tparam Index Last block index to include in the expansion.
 */
template <typename Tuple_Type, std::size_t Index> struct ApplyLog10TupleCore {
  /**
   * @brief Writes the base-ten logarithm results for blocks Index through
   * zero.
   *
   * @param input Tuple supplying the input blocks.
   * @param[out] output Tuple receiving the log10 results at the corresponding
   *     block indices.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    AugmentedMath::transform(AugmentedMath::BlockIndices<Index + 1>{}, output,
                             Operation{}, input);
  }
};
#endif

/**
 * @brief Wrapper function to apply log10 to all elements of a tuple.
 *
 * @tparam Tuple_Type The type of the tuple.
 * @param input The input tuple.
 * @param output The output tuple where log10 results are stored.
 */
template <typename Tuple_Type>
inline void compute(const Tuple_Type &input, Tuple_Type &output) {
  AugmentedMath::AllBlocks<ApplyLog10TupleCore, Tuple_Type>::compute(input,
                                                                     output);
}

} // namespace Log10AugmentedMatrixAction

/**
 * @brief Computes the element-wise base-10 logarithm of an AugmentedMatrix.
 *
 * This function takes a constant reference to an AugmentedMatrix and returns a
 * new AugmentedMatrix where each element is the base-10 logarithm of the
 * corresponding element in the input augmented matrix. The base-10 logarithm
 * is computed using Base::Matrix::log10 for each nested matrix.
 *
 * @tparam Tuple_Type The type of the tuple containing the nested matrices.
 * @tparam Row_Blocks The number of row blocks in the augmented matrix (default
 * is 0).
 * @tparam Col_Blocks The number of column blocks in the augmented matrix
 * (default is 0).
 * @param augmented_matrix The input AugmentedMatrix whose elements' base-10
 * logarithms are to be computed.
 * @return AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> A new
 * AugmentedMatrix containing the base-10 logarithms of the input augmented
 * matrix's elements.
 */
template <typename Tuple_Type, std::size_t Row_Blocks = 0,
          std::size_t Col_Blocks = 0>
inline auto log10(
    const AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> &augmented_matrix)
    -> AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> {
  AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> result;

  Log10AugmentedMatrixAction::compute(augmented_matrix.matrix, result.matrix);

  return result;
}

/* pow */

using PythonMath::pow;

/**
 * @brief Computes the element-wise power of a Matrix raised to a specified
 * exponent.
 *
 * This function takes a constant reference to a Matrix of type T and size M x
 * N, and returns a new Matrix where each element is raised to the power of y.
 * The power operation is computed using Base::Matrix::pow.
 *
 * @tparam T The type of the elements in the matrix.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param matrix The input Matrix whose elements are to be raised to the power
 * of y.
 * @param y The exponent value.
 * @return Matrix<T, M, N> A new Matrix containing the elements of the input
 * matrix raised to the power of y.
 */
template <typename T, std::size_t M, std::size_t N>
inline auto pow(const Matrix<DefDense, T, M, N> &matrix, const T &y)
    -> Matrix<DefDense, T, M, N> {
  Matrix<DefDense, T, M, N> result;

  result.matrix = Base::Matrix::pow(matrix.matrix, y);

  return result;
}

/**
 * @brief Computes the element-wise power of a DiagMatrix raised to a specified
 * exponent.
 *
 * This function takes a constant reference to a DiagMatrix of type T and size
 * M, and returns a new DiagMatrix where each diagonal element is raised to the
 * power of y. The power operation is computed using Base::Matrix::pow.
 *
 * @tparam T The type of the elements in the diagonal matrix.
 * @tparam M The size of the diagonal matrix (number of rows and columns).
 * @param matrix The input DiagMatrix whose diagonal elements are to be raised
 * to the power of y.
 * @param y The exponent value.
 * @return Matrix<DefDiag, T, M> A new DiagMatrix containing the diagonal
 * elements of the input matrix raised to the power of y.
 */
template <typename T, std::size_t M>
inline auto pow(const Matrix<DefDiag, T, M> &matrix, const T &y)
    -> Matrix<DefDiag, T, M> {
  Matrix<DefDiag, T, M> result;

  result.matrix = Base::Matrix::pow(matrix.matrix, y);

  return result;
}

/**
 * @brief Computes the element-wise power of a SparseMatrix raised to a
 * specified exponent.
 *
 * This function takes a constant reference to a SparseMatrix of type T and size
 * M x N, and returns a new SparseMatrix where each element is raised to the
 * power of y. The power operation is computed using Base::Matrix::pow.
 *
 * @tparam T The type of the elements in the sparse matrix.
 * @tparam M The number of rows in the sparse matrix.
 * @tparam N The number of columns in the sparse matrix.
 * @tparam SparseAvailable A type trait indicating whether sparse operations
 * are available for this matrix type.
 * @param matrix The input SparseMatrix whose elements are to be raised to the
 * power of y.
 * @param y The exponent value.
 * @return Matrix<DefSparse, T, M, N, SparseAvailable> A new SparseMatrix
 * containing the elements of the input matrix raised to the power of y.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto pow(const Matrix<DefSparse, T, M, N, SparseAvailable> &matrix,
                const T &y) -> Matrix<DefSparse, T, M, N, SparseAvailable> {
  Matrix<DefSparse, T, M, N, SparseAvailable> result;

  result.matrix = Base::Matrix::pow(matrix.matrix, y);

  return result;
}

namespace PowAugmentedMatrixAction {

#ifdef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
template <typename Tuple_Type, std::size_t Index> struct ApplyPowTupleCore {
  /**
   * @brief Recursively applies pow to tuple elements.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where pow results are stored.
   * @param y The exponent value to which each element is raised.
   */
  template <typename T>
  static void compute(const Tuple_Type &input, Tuple_Type &output, const T &y) {
    std::get<Index>(output).matrix =
        Base::Matrix::pow(std::get<Index>(input).matrix, y);
    ApplyPowTupleCore<Tuple_Type, Index - 1>::compute(input, output, y);
  }
};

template <typename Tuple_Type> struct ApplyPowTupleCore<Tuple_Type, 0> {
  /**
   * @brief Base case: processes the first (index 0) element.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where pow results are stored.
   * @param y The exponent value to which the element is raised.
   */
  template <typename T>
  static void compute(const Tuple_Type &input, Tuple_Type &output, const T &y) {
    std::get<0>(output).matrix =
        Base::Matrix::pow(std::get<0>(input).matrix, y);
  }
};
#else
/**
 * @brief Adapts Base::Matrix::pow to the blockwise tuple transform.
 *
 * The adapter holds a reference to the exponent for the duration of the
 * transform.
 *
 * @tparam T Type of the scalar exponent shared by all blocks.
 */
template <typename T> struct Operation {
  const T &value;
  /**
   * @brief Computes the power for one matrix block.
   *
   * @tparam MatrixType Underlying base matrix type of the block.
   * @param input Matrix block supplying the input values.
   * @return A block of the same matrix type containing the values raised to
   *     the stored exponent.
   */
  template <typename MatrixType>
  MatrixType operator()(const MatrixType &input) const {
    return Base::Matrix::pow(input, value);
  }
};

/**
 * @brief Applies pow to the selected prefix of an augmented matrix's block
 * tuple.
 *
 * A single index pack visits each block from Index down to zero with the same
 * exponent.
 *
 * @tparam Tuple_Type Tuple of matrix blocks for the operands and result.
 * @tparam Index Last block index to include in the expansion.
 */
template <typename Tuple_Type, std::size_t Index> struct ApplyPowTupleCore {
  /**
   * @brief Writes the power results for blocks Index through zero.
   *
   * @tparam T Type of the scalar exponent.
   * @param input Tuple supplying the input blocks.
   * @param[out] output Tuple receiving the pow results at the corresponding
   *     block indices.
   * @param y Scalar exponent applied to every selected block.
   */
  template <typename T>
  static void compute(const Tuple_Type &input, Tuple_Type &output, const T &y) {
    AugmentedMath::transform(AugmentedMath::BlockIndices<Index + 1>{}, output,
                             Operation<T>{y}, input);
  }
};
#endif

/**
 * @brief Wrapper function to apply pow to all elements of a tuple.
 *
 * @tparam Tuple_Type The type of the tuple.
 * @tparam T The type of the exponent value.
 * @param input The input tuple.
 * @param output The output tuple where pow results are stored.
 * @param y The exponent value to which each element is raised.
 */
template <typename Tuple_Type, typename T>
inline void compute(const Tuple_Type &input, Tuple_Type &output, const T &y) {
  AugmentedMath::AllBlocks<ApplyPowTupleCore, Tuple_Type>::compute(input,
                                                                   output, y);
}

} // namespace PowAugmentedMatrixAction

/**
 * @brief Computes the element-wise power of an AugmentedMatrix raised to a
 * specified exponent.
 *
 * This function takes a constant reference to an AugmentedMatrix and returns a
 * new AugmentedMatrix where each element is raised to the power of y. The
 * power operation is computed using Base::Matrix::pow for each nested matrix.
 *
 * @tparam Tuple_Type The type of the tuple containing the nested matrices.
 * @tparam T The type of the exponent value.
 * @tparam Row_Blocks The number of row blocks in the augmented matrix (default
 * is 0).
 * @tparam Col_Blocks The number of column blocks in the augmented matrix
 * (default is 0).
 * @param augmented_matrix The input AugmentedMatrix whose elements are to be
 * raised to the power of y.
 * @param y The exponent value.
 * @return AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> A new
 * AugmentedMatrix containing the elements of the input augmented matrix raised
 * to the power of y.
 */
template <typename Tuple_Type, typename T, std::size_t Row_Blocks = 0,
          std::size_t Col_Blocks = 0>
inline auto
pow(const AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> &augmented_matrix,
    const T &y) -> AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> {
  AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> result;

  PowAugmentedMatrixAction::compute(augmented_matrix.matrix, result.matrix, y);

  return result;
}

/* sin */

using PythonMath::sin;

/**
 * @brief Computes the element-wise sine of a Matrix.
 *
 * This function takes a constant reference to a Matrix of type T and size M x
 * N, and returns a new Matrix where each element is the sine of the
 * corresponding element in the input matrix. The sine operation is computed
 * using Base::Matrix::sin.
 *
 * @tparam T The type of the elements in the matrix.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param matrix The input Matrix whose elements' sines are to be computed.
 * @return Matrix<T, M, N> A new Matrix containing the sines of the input
 * matrix's elements.
 */
template <typename T, std::size_t M, std::size_t N>
inline auto sin(const Matrix<DefDense, T, M, N> &matrix)
    -> Matrix<DefDense, T, M, N> {
  Matrix<DefDense, T, M, N> result;

  result.matrix = Base::Matrix::sin(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise sine of a DiagMatrix.
 *
 * This function takes a constant reference to a DiagMatrix of type T and size
 * M, and returns a new DiagMatrix where each diagonal element is the sine of
 * the corresponding diagonal element in the input matrix. The sine operation
 * is computed using Base::Matrix::sin.
 *
 * @tparam T The type of the elements in the diagonal matrix.
 * @tparam M The size of the diagonal matrix (number of rows and columns).
 * @param matrix The input DiagMatrix whose diagonal elements' sines are to be
 * computed.
 * @return Matrix<DefDiag, T, M> A new DiagMatrix containing the sines of the
 * input matrix's diagonal elements.
 */
template <typename T, std::size_t M>
inline auto sin(const Matrix<DefDiag, T, M> &matrix) -> Matrix<DefDiag, T, M> {
  Matrix<DefDiag, T, M> result;

  result.matrix = Base::Matrix::sin(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise sine of a SparseMatrix.
 *
 * This function takes a constant reference to a SparseMatrix of type T and size
 * M x N, and returns a new SparseMatrix where each element is the sine of the
 * corresponding element in the input matrix. The sine operation is computed
 * using Base::Matrix::sin.
 *
 * @tparam T The type of the elements in the sparse matrix.
 * @tparam M The number of rows in the sparse matrix.
 * @tparam N The number of columns in the sparse matrix.
 * @tparam SparseAvailable A type trait indicating whether sparse operations
 * are available for this matrix type.
 * @param matrix The input SparseMatrix whose elements' sines are to be
 * computed.
 * @return Matrix<DefSparse, T, M, N, SparseAvailable> A new SparseMatrix
 * containing the sines of the input matrix's elements.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto sin(const Matrix<DefSparse, T, M, N, SparseAvailable> &matrix)
    -> Matrix<DefSparse, T, M, N, SparseAvailable> {
  Matrix<DefSparse, T, M, N, SparseAvailable> result;

  result.matrix = Base::Matrix::sin(matrix.matrix);

  return result;
}

namespace SinAugmentedMatrixAction {

#ifdef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
template <typename Tuple_Type, std::size_t Index> struct ApplySinTupleCore {
  /**
   * @brief Recursively applies sin to tuple elements.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where sin results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<Index>(output).matrix =
        Base::Matrix::sin(std::get<Index>(input).matrix);
    ApplySinTupleCore<Tuple_Type, Index - 1>::compute(input, output);
  }
};

template <typename Tuple_Type> struct ApplySinTupleCore<Tuple_Type, 0> {
  /**
   * @brief Base case: processes the first (index 0) element.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where sin results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<0>(output).matrix = Base::Matrix::sin(std::get<0>(input).matrix);
  }
};
#else
/**
 * @brief Adapts Base::Matrix::sin to the blockwise tuple transform.
 */
struct Operation {
  /**
   * @brief Computes the sine for one matrix block.
   *
   * @tparam MatrixType Underlying base matrix type of the block.
   * @param input Block of angles in radians.
   * @return A block of the same matrix type containing the sines of the input
   *     angles.
   */
  template <typename MatrixType>
  MatrixType operator()(const MatrixType &input) const {
    return Base::Matrix::sin(input);
  }
};

/**
 * @brief Applies sin to the selected prefix of an augmented matrix's block
 * tuple.
 *
 * A single index pack visits each block from Index down to zero.
 *
 * @tparam Tuple_Type Tuple of matrix blocks for the operands and result.
 * @tparam Index Last block index to include in the expansion.
 */
template <typename Tuple_Type, std::size_t Index> struct ApplySinTupleCore {
  /**
   * @brief Writes the sine results for blocks Index through zero.
   *
   * @param input Tuple supplying the input blocks.
   * @param[out] output Tuple receiving the sin results at the corresponding
   *     block indices.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    AugmentedMath::transform(AugmentedMath::BlockIndices<Index + 1>{}, output,
                             Operation{}, input);
  }
};
#endif

/**
 * @brief Wrapper function to apply sin to all elements of a tuple.
 *
 * @tparam Tuple_Type The type of the tuple.
 * @param input The input tuple.
 * @param output The output tuple where sin results are stored.
 */
template <typename Tuple_Type>
inline void compute(const Tuple_Type &input, Tuple_Type &output) {
  AugmentedMath::AllBlocks<ApplySinTupleCore, Tuple_Type>::compute(input,
                                                                   output);
}

} // namespace SinAugmentedMatrixAction

/**
 * @brief Computes the element-wise sine of an AugmentedMatrix.
 *
 * This function takes a constant reference to an AugmentedMatrix and returns a
 * new AugmentedMatrix where each element is the sine of the corresponding
 * element in the input augmented matrix. The sine operation is computed using
 * Base::Matrix::sin for each nested matrix.
 *
 * @tparam Tuple_Type The type of the tuple containing the nested matrices.
 * @tparam Row_Blocks The number of row blocks in the augmented matrix (default
 * is 0).
 * @tparam Col_Blocks The number of column blocks in the augmented matrix
 * (default is 0).
 * @param augmented_matrix The input AugmentedMatrix whose elements' sines are
 * to be computed.
 * @return AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> A new
 * AugmentedMatrix containing the sines of the input augmented matrix's
 * elements.
 */
template <typename Tuple_Type, std::size_t Row_Blocks = 0,
          std::size_t Col_Blocks = 0>
inline auto
sin(const AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> &augmented_matrix)
    -> AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> {
  AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> result;

  SinAugmentedMatrixAction::compute(augmented_matrix.matrix, result.matrix);

  return result;
}

/* cos */

using PythonMath::cos;

/**
 * @brief Computes the element-wise cosine of a Matrix.
 *
 * This function takes a constant reference to a Matrix of type T and size M x
 * N, and returns a new Matrix where each element is the cosine of the
 * corresponding element in the input matrix. The cosine operation is computed
 * using Base::Matrix::cos.
 *
 * @tparam T The type of the elements in the matrix.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param matrix The input Matrix whose elements' cosines are to be computed.
 * @return Matrix<T, M, N> A new Matrix containing the cosines of the input
 * matrix's elements.
 */
template <typename T, std::size_t M, std::size_t N>
inline auto cos(const Matrix<DefDense, T, M, N> &matrix)
    -> Matrix<DefDense, T, M, N> {
  Matrix<DefDense, T, M, N> result;

  result.matrix = Base::Matrix::cos(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise cosine of a DiagMatrix.
 *
 * This function takes a constant reference to a DiagMatrix of type T and size
 * M, and returns a new DiagMatrix where each diagonal element is the cosine of
 * the corresponding diagonal element in the input matrix. The cosine operation
 * is computed using Base::Matrix::cos.
 *
 * @tparam T The type of the elements in the diagonal matrix.
 * @tparam M The size of the diagonal matrix (number of rows and columns).
 * @param matrix The input DiagMatrix whose diagonal elements' cosines are to be
 * computed.
 * @return Matrix<DefDiag, T, M> A new DiagMatrix containing the cosines of the
 * input matrix's diagonal elements.
 */
template <typename T, std::size_t M>
inline auto cos(const Matrix<DefDiag, T, M> &matrix) -> Matrix<DefDiag, T, M> {
  Matrix<DefDiag, T, M> result;

  result.matrix = Base::Matrix::cos(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise cosine of a SparseMatrix.
 *
 * This function takes a constant reference to a SparseMatrix of type T and size
 * M x N, and returns a new SparseMatrix where each element is the cosine of the
 * corresponding element in the input matrix. The cosine operation is computed
 * using Base::Matrix::cos.
 *
 * @tparam T The type of the elements in the sparse matrix.
 * @tparam M The number of rows in the sparse matrix.
 * @tparam N The number of columns in the sparse matrix.
 * @tparam SparseAvailable A type trait indicating whether sparse operations
 * are available for this matrix type.
 * @param matrix The input SparseMatrix whose elements' cosines are to be
 * computed.
 * @return Matrix<DefSparse, T, M, N, SparseAvailable> A new SparseMatrix
 * containing the cosines of the input matrix's elements.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto cos(const Matrix<DefSparse, T, M, N, SparseAvailable> &matrix)
    -> Matrix<DefSparse, T, M, N, SparseAvailable> {
  Matrix<DefSparse, T, M, N, SparseAvailable> result;

  result.matrix = Base::Matrix::cos(matrix.matrix);

  return result;
}

namespace CosAugmentedMatrixAction {

#ifdef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
template <typename Tuple_Type, std::size_t Index> struct ApplyCosTupleCore {
  /**
   * @brief Recursively applies cos to tuple elements.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where cos results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<Index>(output).matrix =
        Base::Matrix::cos(std::get<Index>(input).matrix);
    ApplyCosTupleCore<Tuple_Type, Index - 1>::compute(input, output);
  }
};

template <typename Tuple_Type> struct ApplyCosTupleCore<Tuple_Type, 0> {
  /**
   * @brief Base case: processes the first (index 0) element.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where cos results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<0>(output).matrix = Base::Matrix::cos(std::get<0>(input).matrix);
  }
};
#else
/**
 * @brief Adapts Base::Matrix::cos to the blockwise tuple transform.
 */
struct Operation {
  /**
   * @brief Computes the cosine for one matrix block.
   *
   * @tparam MatrixType Underlying base matrix type of the block.
   * @param input Block of angles in radians.
   * @return A block of the same matrix type containing the cosines of the
   *     input angles.
   */
  template <typename MatrixType>
  MatrixType operator()(const MatrixType &input) const {
    return Base::Matrix::cos(input);
  }
};

/**
 * @brief Applies cos to the selected prefix of an augmented matrix's block
 * tuple.
 *
 * A single index pack visits each block from Index down to zero.
 *
 * @tparam Tuple_Type Tuple of matrix blocks for the operands and result.
 * @tparam Index Last block index to include in the expansion.
 */
template <typename Tuple_Type, std::size_t Index> struct ApplyCosTupleCore {
  /**
   * @brief Writes the cosine results for blocks Index through zero.
   *
   * @param input Tuple supplying the input blocks.
   * @param[out] output Tuple receiving the cos results at the corresponding
   *     block indices.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    AugmentedMath::transform(AugmentedMath::BlockIndices<Index + 1>{}, output,
                             Operation{}, input);
  }
};
#endif

/**
 * @brief Wrapper function to apply cos to all elements of a tuple.
 *
 * @tparam Tuple_Type The type of the tuple.
 * @param input The input tuple.
 * @param output The output tuple where cos results are stored.
 */
template <typename Tuple_Type>
inline void compute(const Tuple_Type &input, Tuple_Type &output) {
  AugmentedMath::AllBlocks<ApplyCosTupleCore, Tuple_Type>::compute(input,
                                                                   output);
}

} // namespace CosAugmentedMatrixAction

/**
 * @brief Computes the element-wise cosine of an AugmentedMatrix.
 *
 * This function takes a constant reference to an AugmentedMatrix and returns a
 * new AugmentedMatrix where each element is the cosine of the corresponding
 * element in the input augmented matrix. The cosine operation is computed using
 * Base::Matrix::cos for each nested matrix.
 *
 * @tparam Tuple_Type The type of the tuple containing the nested matrices.
 * @tparam Row_Blocks The number of row blocks in the augmented matrix (default
 * is 0).
 * @tparam Col_Blocks The number of column blocks in the augmented matrix
 * (default is 0).
 * @param augmented_matrix The input AugmentedMatrix whose elements' cosines are
 * to be computed.
 * @return AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> A new
 * AugmentedMatrix containing the cosines of the input augmented matrix's
 * elements.
 */
template <typename Tuple_Type, std::size_t Row_Blocks = 0,
          std::size_t Col_Blocks = 0>
inline auto
cos(const AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> &augmented_matrix)
    -> AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> {
  AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> result;

  CosAugmentedMatrixAction::compute(augmented_matrix.matrix, result.matrix);

  return result;
}

/* tan */

using PythonMath::tan;

/**
 * @brief Computes the element-wise tangent of a Matrix.
 *
 * This function takes a constant reference to a Matrix of type T and size M x
 * N, and returns a new Matrix where each element is the tangent of the
 * corresponding element in the input matrix. The tangent operation is computed
 * using Base::Matrix::tan.
 *
 * @tparam T The type of the elements in the matrix.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param matrix The input Matrix whose elements' tangents are to be computed.
 * @return Matrix<T, M, N> A new Matrix containing the tangents of the input
 * matrix's elements.
 */
template <typename T, std::size_t M, std::size_t N>
inline auto tan(const Matrix<DefDense, T, M, N> &matrix)
    -> Matrix<DefDense, T, M, N> {
  Matrix<DefDense, T, M, N> result;

  result.matrix = Base::Matrix::tan(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise tangent of a DiagMatrix.
 *
 * This function takes a constant reference to a DiagMatrix of type T and size
 * M, and returns a new DiagMatrix where each diagonal element is the tangent of
 * the corresponding diagonal element in the input matrix. The tangent operation
 * is computed using Base::Matrix::tan.
 *
 * @tparam T The type of the elements in the diagonal matrix.
 * @tparam M The size of the diagonal matrix (number of rows and columns).
 * @param matrix The input DiagMatrix whose diagonal elements' tangents are to
 * be computed.
 * @return Matrix<DefDiag, T, M> A new DiagMatrix containing the tangents of the
 * input matrix's diagonal elements.
 */
template <typename T, std::size_t M>
inline auto tan(const Matrix<DefDiag, T, M> &matrix) -> Matrix<DefDiag, T, M> {
  Matrix<DefDiag, T, M> result;

  result.matrix = Base::Matrix::tan(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise tangent of a SparseMatrix.
 *
 * This function takes a constant reference to a SparseMatrix of type T and size
 * M x N, and returns a new SparseMatrix where each element is the tangent of
 * the corresponding element in the input matrix. The tangent operation is
 * computed using Base::Matrix::tan.
 *
 * @tparam T The type of the elements in the sparse matrix.
 * @tparam M The number of rows in the sparse matrix.
 * @tparam N The number of columns in the sparse matrix.
 * @tparam SparseAvailable A type trait indicating whether sparse operations
 * are available for this matrix type.
 * @param matrix The input SparseMatrix whose elements' tangents are to be
 * computed.
 * @return Matrix<DefSparse, T, M, N, SparseAvailable> A new SparseMatrix
 * containing the tangents of the input matrix's elements.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto tan(const Matrix<DefSparse, T, M, N, SparseAvailable> &matrix)
    -> Matrix<DefSparse, T, M, N, SparseAvailable> {
  Matrix<DefSparse, T, M, N, SparseAvailable> result;

  result.matrix = Base::Matrix::tan(matrix.matrix);

  return result;
}

namespace TanAugmentedMatrixAction {

#ifdef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
template <typename Tuple_Type, std::size_t Index> struct ApplyTanTupleCore {
  /**
   * @brief Recursively applies tan to tuple elements.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where tan results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<Index>(output).matrix =
        Base::Matrix::tan(std::get<Index>(input).matrix);
    ApplyTanTupleCore<Tuple_Type, Index - 1>::compute(input, output);
  }
};

template <typename Tuple_Type> struct ApplyTanTupleCore<Tuple_Type, 0> {
  /**
   * @brief Base case: processes the first (index 0) element.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where tan results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<0>(output).matrix = Base::Matrix::tan(std::get<0>(input).matrix);
  }
};
#else
/**
 * @brief Adapts Base::Matrix::tan to the blockwise tuple transform.
 */
struct Operation {
  /**
   * @brief Computes the tangent for one matrix block.
   *
   * @tparam MatrixType Underlying base matrix type of the block.
   * @param input Block of angles in radians.
   * @return A block of the same matrix type containing the tangents of the
   *     input angles.
   */
  template <typename MatrixType>
  MatrixType operator()(const MatrixType &input) const {
    return Base::Matrix::tan(input);
  }
};

/**
 * @brief Applies tan to the selected prefix of an augmented matrix's block
 * tuple.
 *
 * A single index pack visits each block from Index down to zero.
 *
 * @tparam Tuple_Type Tuple of matrix blocks for the operands and result.
 * @tparam Index Last block index to include in the expansion.
 */
template <typename Tuple_Type, std::size_t Index> struct ApplyTanTupleCore {
  /**
   * @brief Writes the tangent results for blocks Index through zero.
   *
   * @param input Tuple supplying the input blocks.
   * @param[out] output Tuple receiving the tan results at the corresponding
   *     block indices.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    AugmentedMath::transform(AugmentedMath::BlockIndices<Index + 1>{}, output,
                             Operation{}, input);
  }
};
#endif

/**
 * @brief Wrapper function to apply tan to all elements of a tuple.
 *
 * @tparam Tuple_Type The type of the tuple.
 * @param input The input tuple.
 * @param output The output tuple where tan results are stored.
 */
template <typename Tuple_Type>
inline void compute(const Tuple_Type &input, Tuple_Type &output) {
  AugmentedMath::AllBlocks<ApplyTanTupleCore, Tuple_Type>::compute(input,
                                                                   output);
}

} // namespace TanAugmentedMatrixAction

/**
 * @brief Computes the element-wise tangent of an AugmentedMatrix.
 *
 * This function takes a constant reference to an AugmentedMatrix and returns a
 * new AugmentedMatrix where each element is the tangent of the corresponding
 * element in the input augmented matrix. The tangent operation is computed
 * using Base::Matrix::tan for each nested matrix.
 *
 * @tparam Tuple_Type The type of the tuple containing the nested matrices.
 * @tparam Row_Blocks The number of row blocks in the augmented matrix (default
 * is 0).
 * @tparam Col_Blocks The number of column blocks in the augmented matrix
 * (default is 0).
 * @param augmented_matrix The input AugmentedMatrix whose elements' tangents
 * are to be computed.
 * @return AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> A new
 * AugmentedMatrix containing the tangents of the input augmented matrix's
 * elements.
 */
template <typename Tuple_Type, std::size_t Row_Blocks = 0,
          std::size_t Col_Blocks = 0>
inline auto
tan(const AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> &augmented_matrix)
    -> AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> {
  AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> result;

  TanAugmentedMatrixAction::compute(augmented_matrix.matrix, result.matrix);

  return result;
}

/* asin */

using PythonMath::asin;

/**
 * @brief Computes the element-wise arcsine of a Matrix.
 *
 * This function takes a constant reference to a Matrix of type T and size M x
 * N, and returns a new Matrix where each element is the arcsine of the
 * corresponding element in the input matrix. The arcsine operation is computed
 * using Base::Matrix::asin.
 *
 * @tparam T The type of the elements in the matrix.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param matrix The input Matrix whose elements' arcsines are to be computed.
 * @return Matrix<T, M, N> A new Matrix containing the arcsines of the input
 * matrix's elements.
 */
template <typename T, std::size_t M, std::size_t N>
inline auto asin(const Matrix<DefDense, T, M, N> &matrix)
    -> Matrix<DefDense, T, M, N> {
  Matrix<DefDense, T, M, N> result;

  result.matrix = Base::Matrix::asin(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise arcsine of a DiagMatrix.
 *
 * This function takes a constant reference to a DiagMatrix of type T and size
 * M, and returns a new DiagMatrix where each diagonal element is the arcsine of
 * the corresponding diagonal element in the input matrix. The arcsine operation
 * is computed using Base::Matrix::asin.
 *
 * @tparam T The type of the elements in the diagonal matrix.
 * @tparam M The size of the diagonal matrix (number of rows and columns).
 * @param matrix The input DiagMatrix whose diagonal elements' arcsines are to
 * be computed.
 * @return Matrix<DefDiag, T, M> A new DiagMatrix containing the arcsines of the
 * input matrix's diagonal elements.
 */
template <typename T, std::size_t M>
inline auto asin(const Matrix<DefDiag, T, M> &matrix) -> Matrix<DefDiag, T, M> {
  Matrix<DefDiag, T, M> result;

  result.matrix = Base::Matrix::asin(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise arcsine of a SparseMatrix.
 *
 * This function takes a constant reference to a SparseMatrix of type T and size
 * M x N, and returns a new SparseMatrix where each element is the arcsine of
 * the corresponding element in the input matrix. The arcsine operation is
 * computed using Base::Matrix::asin.
 *
 * @tparam T The type of the elements in the sparse matrix.
 * @tparam M The number of rows in the sparse matrix.
 * @tparam N The number of columns in the sparse matrix.
 * @tparam SparseAvailable A type trait indicating whether sparse operations
 * are available for this matrix type.
 * @param matrix The input SparseMatrix whose elements' arcsines are to be
 * computed.
 * @return Matrix<DefSparse, T, M, N, SparseAvailable> A new SparseMatrix
 * containing the arcsines of the input matrix's elements.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto asin(const Matrix<DefSparse, T, M, N, SparseAvailable> &matrix)
    -> Matrix<DefSparse, T, M, N, SparseAvailable> {
  Matrix<DefSparse, T, M, N, SparseAvailable> result;

  result.matrix = Base::Matrix::asin(matrix.matrix);

  return result;
}

namespace AsinAugmentedMatrixAction {

#ifdef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
template <typename Tuple_Type, std::size_t Index> struct ApplyAsinTupleCore {
  /**
   * @brief Recursively applies asin to tuple elements.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where asin results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<Index>(output).matrix =
        Base::Matrix::asin(std::get<Index>(input).matrix);
    ApplyAsinTupleCore<Tuple_Type, Index - 1>::compute(input, output);
  }
};

template <typename Tuple_Type> struct ApplyAsinTupleCore<Tuple_Type, 0> {
  /**
   * @brief Base case: processes the first (index 0) element.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where asin results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<0>(output).matrix = Base::Matrix::asin(std::get<0>(input).matrix);
  }
};
#else
/**
 * @brief Adapts Base::Matrix::asin to the blockwise tuple transform.
 */
struct Operation {
  /**
   * @brief Computes the inverse sine for one matrix block.
   *
   * @tparam MatrixType Underlying base matrix type of the block.
   * @param input Matrix block supplying the input values.
   * @return A block of the same matrix type containing the inverse sines in
   *     radians.
   */
  template <typename MatrixType>
  MatrixType operator()(const MatrixType &input) const {
    return Base::Matrix::asin(input);
  }
};

/**
 * @brief Applies asin to the selected prefix of an augmented matrix's block
 * tuple.
 *
 * A single index pack visits each block from Index down to zero.
 *
 * @tparam Tuple_Type Tuple of matrix blocks for the operands and result.
 * @tparam Index Last block index to include in the expansion.
 */
template <typename Tuple_Type, std::size_t Index> struct ApplyAsinTupleCore {
  /**
   * @brief Writes the inverse sine results for blocks Index through zero.
   *
   * @param input Tuple supplying the input blocks.
   * @param[out] output Tuple receiving the asin results at the corresponding
   *     block indices.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    AugmentedMath::transform(AugmentedMath::BlockIndices<Index + 1>{}, output,
                             Operation{}, input);
  }
};
#endif

/**
 * @brief Wrapper function to apply asin to all elements of a tuple.
 *
 * @tparam Tuple_Type The type of the tuple.
 * @param input The input tuple.
 * @param output The output tuple where asin results are stored.
 */
template <typename Tuple_Type>
inline void compute(const Tuple_Type &input, Tuple_Type &output) {
  AugmentedMath::AllBlocks<ApplyAsinTupleCore, Tuple_Type>::compute(input,
                                                                    output);
}

} // namespace AsinAugmentedMatrixAction

/**
 * @brief Computes the element-wise arcsine of an AugmentedMatrix.
 *
 * This function takes a constant reference to an AugmentedMatrix and returns a
 * new AugmentedMatrix where each element is the arcsine of the corresponding
 * element in the input augmented matrix. The arcsine operation is computed
 * using Base::Matrix::asin for each nested matrix.
 *
 * @tparam Tuple_Type The type of the tuple containing the nested matrices.
 * @tparam Row_Blocks The number of row blocks in the augmented matrix (default
 * is 0).
 * @tparam Col_Blocks The number of column blocks in the augmented matrix
 * (default is 0).
 * @param augmented_matrix The input AugmentedMatrix whose elements' arcsines
 * are to be computed.
 * @return AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> A new
 * AugmentedMatrix containing the arcsines of the input augmented matrix's
 * elements.
 */
template <typename Tuple_Type, std::size_t Row_Blocks = 0,
          std::size_t Col_Blocks = 0>
inline auto asin(
    const AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> &augmented_matrix)
    -> AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> {
  AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> result;

  AsinAugmentedMatrixAction::compute(augmented_matrix.matrix, result.matrix);

  return result;
}

/* acos */

using PythonMath::acos;

/**
 * @brief Computes the element-wise arccosine of a Matrix.
 *
 * This function takes a constant reference to a Matrix of type T and size M x
 * N, and returns a new Matrix where each element is the arccosine of the
 * corresponding element in the input matrix. The arccosine operation is
 * computed using Base::Matrix::acos.
 *
 * @tparam T The type of the elements in the matrix.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param matrix The input Matrix whose elements' arccosines are to be computed.
 * @return Matrix<T, M, N> A new Matrix containing the arccosines of the input
 * matrix's elements.
 */
template <typename T, std::size_t M, std::size_t N>
inline auto acos(const Matrix<DefDense, T, M, N> &matrix)
    -> Matrix<DefDense, T, M, N> {
  Matrix<DefDense, T, M, N> result;

  result.matrix = Base::Matrix::acos(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise arccosine of a DiagMatrix.
 *
 * This function takes a constant reference to a DiagMatrix of type T and size
 * M, and returns a new DiagMatrix where each diagonal element is the arccosine
 * of the corresponding diagonal element in the input matrix. The arccosine
 * operation is computed using Base::Matrix::acos.
 *
 * @tparam T The type of the elements in the diagonal matrix.
 * @tparam M The size of the diagonal matrix (number of rows and columns).
 * @param matrix The input DiagMatrix whose diagonal elements' arccosines are
 * to be computed.
 * @return Matrix<DefDiag, T, M> A new DiagMatrix containing the arccosines of
 * the input matrix's diagonal elements.
 */
template <typename T, std::size_t M>
inline auto acos(const Matrix<DefDiag, T, M> &matrix) -> Matrix<DefDiag, T, M> {
  Matrix<DefDiag, T, M> result;

  result.matrix = Base::Matrix::acos(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise arccosine of a SparseMatrix.
 *
 * This function takes a constant reference to a SparseMatrix of type T and size
 * M x N, and returns a new SparseMatrix where each element is the arccosine of
 * the corresponding element in the input matrix. The arccosine operation is
 * computed using Base::Matrix::acos.
 *
 * @tparam T The type of the elements in the sparse matrix.
 * @tparam M The number of rows in the sparse matrix.
 * @tparam N The number of columns in the sparse matrix.
 * @tparam SparseAvailable A type trait indicating whether sparse operations
 * are available for this matrix type.
 * @param matrix The input SparseMatrix whose elements' arccosines are to be
 * computed.
 * @return Matrix<DefSparse, T, M, N, SparseAvailable> A new SparseMatrix
 * containing the arccosines of the input matrix's elements.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto acos(const Matrix<DefSparse, T, M, N, SparseAvailable> &matrix)
    -> Matrix<DefSparse, T, M, N, SparseAvailable> {
  Matrix<DefSparse, T, M, N, SparseAvailable> result;

  result.matrix = Base::Matrix::acos(matrix.matrix);

  return result;
}

namespace AcosAugmentedMatrixAction {

#ifdef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
template <typename Tuple_Type, std::size_t Index> struct ApplyAcosTupleCore {
  /**
   * @brief Recursively applies acos to tuple elements.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where acos results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<Index>(output).matrix =
        Base::Matrix::acos(std::get<Index>(input).matrix);
    ApplyAcosTupleCore<Tuple_Type, Index - 1>::compute(input, output);
  }
};

template <typename Tuple_Type> struct ApplyAcosTupleCore<Tuple_Type, 0> {
  /**
   * @brief Base case: processes the first (index 0) element.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where acos results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<0>(output).matrix = Base::Matrix::acos(std::get<0>(input).matrix);
  }
};
#else
/**
 * @brief Adapts Base::Matrix::acos to the blockwise tuple transform.
 */
struct Operation {
  /**
   * @brief Computes the inverse cosine for one matrix block.
   *
   * @tparam MatrixType Underlying base matrix type of the block.
   * @param input Matrix block supplying the input values.
   * @return A block of the same matrix type containing the inverse cosines in
   *     radians.
   */
  template <typename MatrixType>
  MatrixType operator()(const MatrixType &input) const {
    return Base::Matrix::acos(input);
  }
};

/**
 * @brief Applies acos to the selected prefix of an augmented matrix's block
 * tuple.
 *
 * A single index pack visits each block from Index down to zero.
 *
 * @tparam Tuple_Type Tuple of matrix blocks for the operands and result.
 * @tparam Index Last block index to include in the expansion.
 */
template <typename Tuple_Type, std::size_t Index> struct ApplyAcosTupleCore {
  /**
   * @brief Writes the inverse cosine results for blocks Index through zero.
   *
   * @param input Tuple supplying the input blocks.
   * @param[out] output Tuple receiving the acos results at the corresponding
   *     block indices.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    AugmentedMath::transform(AugmentedMath::BlockIndices<Index + 1>{}, output,
                             Operation{}, input);
  }
};
#endif

/**
 * @brief Wrapper function to apply acos to all elements of a tuple.
 *
 * @tparam Tuple_Type The type of the tuple.
 * @param input The input tuple.
 * @param output The output tuple where acos results are stored.
 */
template <typename Tuple_Type>
inline void compute(const Tuple_Type &input, Tuple_Type &output) {
  AugmentedMath::AllBlocks<ApplyAcosTupleCore, Tuple_Type>::compute(input,
                                                                    output);
}

} // namespace AcosAugmentedMatrixAction

/**
 * @brief Computes the element-wise arccosine of an AugmentedMatrix.
 *
 * This function takes a constant reference to an AugmentedMatrix and returns a
 * new AugmentedMatrix where each element is the arccosine of the corresponding
 * element in the input augmented matrix. The arccosine operation is computed
 * using Base::Matrix::acos for each nested matrix.
 *
 * @tparam Tuple_Type The type of the tuple containing the nested matrices.
 * @tparam Row_Blocks The number of row blocks in the augmented matrix (default
 * is 0).
 * @tparam Col_Blocks The number of column blocks in the augmented matrix
 * (default is 0).
 * @param augmented_matrix The input AugmentedMatrix whose elements' arccosines
 * are to be computed.
 * @return AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> A new
 * AugmentedMatrix containing the arccosines of the input augmented matrix's
 * elements.
 */
template <typename Tuple_Type, std::size_t Row_Blocks = 0,
          std::size_t Col_Blocks = 0>
inline auto acos(
    const AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> &augmented_matrix)
    -> AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> {
  AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> result;

  AcosAugmentedMatrixAction::compute(augmented_matrix.matrix, result.matrix);

  return result;
}

/* atan */

using PythonMath::atan;

/**
 * @brief Computes the element-wise arctangent of a Matrix.
 *
 * This function takes a constant reference to a Matrix of type T and size M x
 * N, and returns a new Matrix where each element is the arctangent of the
 * corresponding element in the input matrix. The arctangent operation is
 * computed using Base::Matrix::atan.
 *
 * @tparam T The type of the elements in the matrix.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param matrix The input Matrix whose elements' arctangents are to be
 * computed.
 * @return Matrix<T, M, N> A new Matrix containing the arctangents of the input
 * matrix's elements.
 */
template <typename T, std::size_t M, std::size_t N>
inline auto atan(const Matrix<DefDense, T, M, N> &matrix)
    -> Matrix<DefDense, T, M, N> {
  Matrix<DefDense, T, M, N> result;

  result.matrix = Base::Matrix::atan(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise arctangent of a DiagMatrix.
 *
 * This function takes a constant reference to a DiagMatrix of type T and size
 * M, and returns a new DiagMatrix where each diagonal element is the
 * arctangent of the corresponding diagonal element in the input matrix. The
 * arctangent operation is computed using Base::Matrix::atan.
 *
 * @tparam T The type of the elements in the diagonal matrix.
 * @tparam M The size of the diagonal matrix (number of rows and columns).
 * @param matrix The input DiagMatrix whose diagonal elements' arctangents are
 * to be computed.
 * @return Matrix<DefDiag, T, M> A new DiagMatrix containing the arctangents of
 * the input matrix's diagonal elements.
 */
template <typename T, std::size_t M>
inline auto atan(const Matrix<DefDiag, T, M> &matrix) -> Matrix<DefDiag, T, M> {
  Matrix<DefDiag, T, M> result;

  result.matrix = Base::Matrix::atan(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise arctangent of a SparseMatrix.
 *
 * This function takes a constant reference to a SparseMatrix of type T and size
 * M x N, and returns a new SparseMatrix where each element is the arctangent of
 * the corresponding element in the input matrix. The arctangent operation is
 * computed using Base::Matrix::atan.
 *
 * @tparam T The type of the elements in the sparse matrix.
 * @tparam M The number of rows in the sparse matrix.
 * @tparam N The number of columns in the sparse matrix.
 * @tparam SparseAvailable A type trait indicating whether sparse operations
 * are available for this matrix type.
 * @param matrix The input SparseMatrix whose elements' arctangents are to be
 * computed.
 * @return Matrix<DefSparse, T, M, N, SparseAvailable> A new SparseMatrix
 * containing the arctangents of the input matrix's elements.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto atan(const Matrix<DefSparse, T, M, N, SparseAvailable> &matrix)
    -> Matrix<DefSparse, T, M, N, SparseAvailable> {
  Matrix<DefSparse, T, M, N, SparseAvailable> result;

  result.matrix = Base::Matrix::atan(matrix.matrix);

  return result;
}

namespace AtanAugmentedMatrixAction {

#ifdef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
template <typename Tuple_Type, std::size_t Index> struct ApplyAtanTupleCore {
  /**
   * @brief Recursively applies atan to tuple elements.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where atan results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<Index>(output).matrix =
        Base::Matrix::atan(std::get<Index>(input).matrix);
    ApplyAtanTupleCore<Tuple_Type, Index - 1>::compute(input, output);
  }
};

template <typename Tuple_Type> struct ApplyAtanTupleCore<Tuple_Type, 0> {
  /**
   * @brief Base case: processes the first (index 0) element.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where atan results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<0>(output).matrix = Base::Matrix::atan(std::get<0>(input).matrix);
  }
};
#else
/**
 * @brief Adapts Base::Matrix::atan to the blockwise tuple transform.
 */
struct Operation {
  /**
   * @brief Computes the inverse tangent for one matrix block.
   *
   * @tparam MatrixType Underlying base matrix type of the block.
   * @param input Matrix block supplying the input values.
   * @return A block of the same matrix type containing the inverse tangents in
   *     radians.
   */
  template <typename MatrixType>
  MatrixType operator()(const MatrixType &input) const {
    return Base::Matrix::atan(input);
  }
};

/**
 * @brief Applies atan to the selected prefix of an augmented matrix's block
 * tuple.
 *
 * A single index pack visits each block from Index down to zero.
 *
 * @tparam Tuple_Type Tuple of matrix blocks for the operands and result.
 * @tparam Index Last block index to include in the expansion.
 */
template <typename Tuple_Type, std::size_t Index> struct ApplyAtanTupleCore {
  /**
   * @brief Writes the inverse tangent results for blocks Index through zero.
   *
   * @param input Tuple supplying the input blocks.
   * @param[out] output Tuple receiving the atan results at the corresponding
   *     block indices.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    AugmentedMath::transform(AugmentedMath::BlockIndices<Index + 1>{}, output,
                             Operation{}, input);
  }
};
#endif

/**
 * @brief Wrapper function to apply atan to all elements of a tuple.
 *
 * @tparam Tuple_Type The type of the tuple.
 * @param input The input tuple.
 * @param output The output tuple where atan results are stored.
 */
template <typename Tuple_Type>
inline void compute(const Tuple_Type &input, Tuple_Type &output) {
  AugmentedMath::AllBlocks<ApplyAtanTupleCore, Tuple_Type>::compute(input,
                                                                    output);
}

} // namespace AtanAugmentedMatrixAction

/**
 * @brief Computes the element-wise arctangent of an AugmentedMatrix.
 *
 * This function takes a constant reference to an AugmentedMatrix and returns a
 * new AugmentedMatrix where each element is the arctangent of the corresponding
 * element in the input augmented matrix. The arctangent operation is computed
 * using Base::Matrix::atan for each nested matrix.
 *
 * @tparam Tuple_Type The type of the tuple containing the nested matrices.
 * @tparam Row_Blocks The number of row blocks in the augmented matrix (default
 * is 0).
 * @tparam Col_Blocks The number of column blocks in the augmented matrix
 * (default is 0).
 * @param augmented_matrix The input AugmentedMatrix whose elements' arctangents
 * are to be computed.
 * @return AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> A new
 * AugmentedMatrix containing the arctangents of the input augmented matrix's
 * elements.
 */
template <typename Tuple_Type, std::size_t Row_Blocks = 0,
          std::size_t Col_Blocks = 0>
inline auto atan(
    const AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> &augmented_matrix)
    -> AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> {
  AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> result;

  AtanAugmentedMatrixAction::compute(augmented_matrix.matrix, result.matrix);

  return result;
}

/* atan2 */

using PythonMath::atan2;

/**
 * @brief Computes the element-wise arctangent of the quotient of two matrices.
 *
 * This function computes the arctangent of the quotient of two matrices,
 * `matrix_y` and `matrix_x`, and returns a matrix containing the angles in
 * radians. It is a wrapper around the Base::Matrix::atan2 function, which
 * handles both dense and sparse matrix inputs.
 *
 * @tparam T The type of the elements in the matrices (must be arithmetic).
 * @tparam M The number of rows in the matrices.
 * @tparam N The number of columns in the matrices.
 * @param matrix_y The numerator matrix.
 * @param matrix_x The denominator matrix.
 * @return A matrix containing the angles in radians, with the same dimensions
 *         as the input matrices.
 */
template <typename T, std::size_t M, std::size_t N>
inline auto atan2(const Matrix<DefDense, T, M, N> &matrix_y,
                  const Matrix<DefDense, T, M, N> &matrix_x)
    -> Matrix<DefDense, T, M, N> {
  Matrix<DefDense, T, M, N> result;

  result.matrix = Base::Matrix::atan2(matrix_y.matrix, matrix_x.matrix);

  return result;
}

/**
 * @brief Computes the element-wise arctangent of the quotient of two diagonal
 * matrices.
 *
 * This function computes the arctangent of the quotient of two diagonal
 * matrices, `matrix_y` and `matrix_x`, and returns a diagonal matrix containing
 * the angles in radians. It is a wrapper around the Base::Matrix::atan2
 * function, which handles both dense and sparse matrix inputs.
 *
 * @tparam T The type of the elements in the matrices (must be arithmetic).
 * @tparam M The number of rows (and columns) in the diagonal matrices.
 * @param matrix_y The numerator diagonal matrix.
 * @param matrix_x The denominator diagonal matrix.
 * @return A diagonal matrix containing the angles in radians, with the same
 *         dimensions as the input matrices.
 */
template <typename T, std::size_t M>
inline auto atan2(const Matrix<DefDiag, T, M> &matrix_y,
                  const Matrix<DefDiag, T, M> &matrix_x)
    -> Matrix<DefDiag, T, M> {
  Matrix<DefDiag, T, M> result;

  result.matrix = Base::Matrix::atan2(matrix_y.matrix, matrix_x.matrix);

  return result;
}

/**
 * @brief Computes the element-wise arctangent of the quotient of two sparse
 * matrices.
 *
 * This function computes the arctangent of the quotient of two sparse
 * matrices, `matrix_y` and `matrix_x`, and returns a sparse matrix containing
 * the angles in radians. It is a wrapper around the Base::Matrix::atan2
 * function, which handles both dense and sparse matrix inputs.
 *
 * @tparam T The type of the elements in the matrices (must be arithmetic).
 * @tparam M The number of rows in the matrices.
 * @tparam N The number of columns in the matrices.
 * @tparam SparseAvailable A type trait indicating whether sparse storage is
 * available for the matrices.
 * @param matrix_y The numerator sparse matrix.
 * @param matrix_x The denominator sparse matrix.
 * @return A sparse matrix containing the angles in radians, with the same
 *         dimensions as the input matrices.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto atan2(const Matrix<DefSparse, T, M, N, SparseAvailable> &matrix_y,
                  const Matrix<DefSparse, T, M, N, SparseAvailable> &matrix_x)
    -> Matrix<DefSparse, T, M, N, SparseAvailable> {
  Matrix<DefSparse, T, M, N, SparseAvailable> result;

  result.matrix = Base::Matrix::atan2(matrix_y.matrix, matrix_x.matrix);

  return result;
}

namespace Atan2AugmentedMatrixAction {

#ifdef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
/**
 * @brief Helper struct to apply atan2 to each element of two std::tuples
 * using template metaprogramming.
 *
 * This struct recursively applies Base::Matrix::atan2 to each element pair of
 * the input tuples. Uses index-based recursion for C++11 compatibility.
 *
 * @tparam Tuple_Type The type of the tuples.
 * @tparam Index The current index in the tuples (decremented recursively).
 */
template <typename Tuple_Type, std::size_t Index> struct ApplyAtan2TupleCore {
  /**
   * @brief Recursively applies atan2 to tuple elements.
   *
   * @param input_y The input numerator tuple (const reference).
   * @param output The output tuple (reference) where atan2 results are stored.
   * @param input_x The input denominator tuple (const reference).
   */
  static void compute(const Tuple_Type &input_y, Tuple_Type &output,
                      const Tuple_Type &input_x) {
    std::get<Index>(output).matrix = Base::Matrix::atan2(
        std::get<Index>(input_y).matrix, std::get<Index>(input_x).matrix);
    ApplyAtan2TupleCore<Tuple_Type, Index - 1>::compute(input_y, output,
                                                        input_x);
  }
};

/**
 * @brief Base case specialization for index 0.
 *
 * @tparam Tuple_Type The type of the tuples.
 */
template <typename Tuple_Type> struct ApplyAtan2TupleCore<Tuple_Type, 0> {
  /**
   * @brief Base case: processes the first (index 0) element pair.
   *
   * @param input_y The input numerator tuple (const reference).
   * @param output The output tuple (reference) where atan2 results are stored.
   * @param input_x The input denominator tuple (const reference).
   */
  static void compute(const Tuple_Type &input_y, Tuple_Type &output,
                      const Tuple_Type &input_x) {
    std::get<0>(output).matrix = Base::Matrix::atan2(
        std::get<0>(input_y).matrix, std::get<0>(input_x).matrix);
  }
};
#else
/**
 * @brief Adapts Base::Matrix::atan2 to the blockwise tuple transform.
 */
struct Operation {
  /**
   * @brief Computes the two-argument inverse tangent for one pair of
   * corresponding blocks.
   *
   * @tparam MatrixType Underlying base matrix type of the block.
   * @param y Block of vertical coordinates.
   * @param x Corresponding block of horizontal coordinates.
   * @return A block of the same matrix type containing the quadrant-aware
   *     angles in radians.
   */
  template <typename MatrixType>
  MatrixType operator()(const MatrixType &y, const MatrixType &x) const {
    return Base::Matrix::atan2(y, x);
  }
};

/**
 * @brief Applies atan2 to the selected prefix of an augmented matrix's block
 * tuple.
 *
 * A single index pack visits each block from Index down to zero.
 *
 * @tparam Tuple_Type Tuple of matrix blocks for the operands and result.
 * @tparam Index Last block index to include in the expansion.
 */
template <typename Tuple_Type, std::size_t Index> struct ApplyAtan2TupleCore {
  /**
   * @brief Writes the two-argument inverse tangent results for blocks Index
   * through zero.
   *
   * @param input Tuple of vertical-coordinate blocks.
   * @param[out] output Tuple receiving the atan2 results at the corresponding
   *     block indices.
   * @param x Tuple of matching horizontal-coordinate blocks.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output,
                      const Tuple_Type &x) {
    AugmentedMath::transform(AugmentedMath::BlockIndices<Index + 1>{}, output,
                             Operation{}, input, x);
  }
};
#endif

/**
 * @brief Wrapper function to apply atan2 to all element pairs of two tuples.
 *
 * @tparam Tuple_Type The type of the tuples.
 * @param input_y The input numerator tuple.
 * @param output The output tuple where atan2 results are stored.
 * @param input_x The input denominator tuple.
 */
template <typename Tuple_Type>
inline void compute(const Tuple_Type &input_y, Tuple_Type &output,
                    const Tuple_Type &input_x) {
  AugmentedMath::AllBlocks<ApplyAtan2TupleCore, Tuple_Type>::compute(
      input_y, output, input_x);
}

} // namespace Atan2AugmentedMatrixAction

/**
 * @brief Computes the element-wise arctangent of the quotient of two
 * AugmentedMatrix objects.
 *
 * This function computes the arctangent of the quotient of two
 * AugmentedMatrix objects, `augmented_matrix_y` and `augmented_matrix_x`, and
 * returns an AugmentedMatrix containing the angles in radians. It is a wrapper
 * around the Base::Matrix::atan2 function, which handles both dense and sparse
 * matrix inputs.
 *
 * @tparam Tuple_Type The type of the elements in the AugmentedMatrix (must be
 * arithmetic).
 * @tparam Row_Blocks The number of row blocks in the AugmentedMatrix.
 * @tparam Col_Blocks The number of column blocks in the AugmentedMatrix.
 * @param augmented_matrix_y The numerator AugmentedMatrix.
 * @param augmented_matrix_x The denominator AugmentedMatrix.
 * @return An AugmentedMatrix containing the angles in radians, with the same
 *         dimensions as the input AugmentedMatrix objects.
 */
template <typename Tuple_Type, std::size_t Row_Blocks = 0,
          std::size_t Col_Blocks = 0>
inline auto atan2(const AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks>
                      &augmented_matrix_y,
                  const AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks>
                      &augmented_matrix_x)
    -> AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> {
  AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> result;

  Atan2AugmentedMatrixAction::compute(augmented_matrix_y.matrix, result.matrix,
                                      augmented_matrix_x.matrix);

  return result;
}

/* sinh */

using PythonMath::sinh;

template <typename T, std::size_t M, std::size_t N>
inline auto sinh(const Matrix<DefDense, T, M, N> &matrix)
    -> Matrix<DefDense, T, M, N> {
  Matrix<DefDense, T, M, N> result;

  result.matrix = Base::Matrix::sinh(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise hyperbolic sine of a DiagMatrix.
 *
 * This function takes a constant reference to a DiagMatrix of type T and size
 * M, and returns a new DiagMatrix where each diagonal element is the hyperbolic
 * sine of the corresponding diagonal element in the input matrix. The
 * hyperbolic sine operation is computed using Base::Matrix::sinh.
 *
 * @tparam T The type of the elements in the diagonal matrix.
 * @tparam M The size of the diagonal matrix (number of rows and columns).
 * @param matrix The input DiagMatrix whose diagonal elements' hyperbolic sines
 * are to be computed.
 * @return Matrix<DefDiag, T, M> A new DiagMatrix containing the hyperbolic
 * sines of the input matrix's diagonal elements.
 */
template <typename T, std::size_t M>
inline auto sinh(const Matrix<DefDiag, T, M> &matrix) -> Matrix<DefDiag, T, M> {
  Matrix<DefDiag, T, M> result;

  result.matrix = Base::Matrix::sinh(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise hyperbolic sine of a SparseMatrix.
 *
 * This function takes a constant reference to a SparseMatrix of type T and size
 * M x N, and returns a new SparseMatrix where each element is the hyperbolic
 * sine of the corresponding element in the input matrix. The hyperbolic sine
 * operation is computed using Base::Matrix::sinh.
 *
 * @tparam T The type of the elements in the sparse matrix.
 * @tparam M The number of rows in the sparse matrix.
 * @tparam N The number of columns in the sparse matrix.
 * @tparam SparseAvailable A type trait indicating whether sparse operations
 * are available for this matrix type.
 * @param matrix The input SparseMatrix whose elements' hyperbolic sines are to
 * be computed.
 * @return Matrix<DefSparse, T, M, N, SparseAvailable> A new SparseMatrix
 * containing the hyperbolic sines of the input matrix's elements.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto sinh(const Matrix<DefSparse, T, M, N, SparseAvailable> &matrix)
    -> Matrix<DefSparse, T, M, N, SparseAvailable> {
  Matrix<DefSparse, T, M, N, SparseAvailable> result;

  result.matrix = Base::Matrix::sinh(matrix.matrix);

  return result;
}

namespace SinhAugmentedMatrixAction {

#ifdef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
template <typename Tuple_Type, std::size_t Index> struct ApplySinhTupleCore {
  /**
   * @brief Recursively applies sinh to tuple elements.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where sinh results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<Index>(output).matrix =
        Base::Matrix::sinh(std::get<Index>(input).matrix);
    ApplySinhTupleCore<Tuple_Type, Index - 1>::compute(input, output);
  }
};

template <typename Tuple_Type> struct ApplySinhTupleCore<Tuple_Type, 0> {
  /**
   * @brief Base case: processes the first (index 0) element.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where sinh results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<0>(output).matrix = Base::Matrix::sinh(std::get<0>(input).matrix);
  }
};
#else
/**
 * @brief Adapts Base::Matrix::sinh to the blockwise tuple transform.
 */
struct Operation {
  /**
   * @brief Computes the hyperbolic sine for one matrix block.
   *
   * @tparam MatrixType Underlying base matrix type of the block.
   * @param input Matrix block supplying the input values.
   * @return A block of the same matrix type containing the hyperbolic sines.
   */
  template <typename MatrixType>
  MatrixType operator()(const MatrixType &input) const {
    return Base::Matrix::sinh(input);
  }
};

/**
 * @brief Applies sinh to the selected prefix of an augmented matrix's block
 * tuple.
 *
 * A single index pack visits each block from Index down to zero.
 *
 * @tparam Tuple_Type Tuple of matrix blocks for the operands and result.
 * @tparam Index Last block index to include in the expansion.
 */
template <typename Tuple_Type, std::size_t Index> struct ApplySinhTupleCore {
  /**
   * @brief Writes the hyperbolic sine results for blocks Index through zero.
   *
   * @param input Tuple supplying the input blocks.
   * @param[out] output Tuple receiving the sinh results at the corresponding
   *     block indices.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    AugmentedMath::transform(AugmentedMath::BlockIndices<Index + 1>{}, output,
                             Operation{}, input);
  }
};
#endif

/**
 * @brief Wrapper function to apply sinh to all elements of a tuple.
 *
 * @tparam Tuple_Type The type of the tuple.
 * @param input The input tuple.
 * @param output The output tuple where sinh results are stored.
 */
template <typename Tuple_Type>
inline void compute(const Tuple_Type &input, Tuple_Type &output) {
  AugmentedMath::AllBlocks<ApplySinhTupleCore, Tuple_Type>::compute(input,
                                                                    output);
}

} // namespace SinhAugmentedMatrixAction

/**
 * @brief Computes the element-wise hyperbolic sine of an AugmentedMatrix.
 *
 * This function takes a constant reference to an AugmentedMatrix and returns a
 * new AugmentedMatrix where each element is the hyperbolic sine of the
 * corresponding element in the input augmented matrix. The hyperbolic sine
 * operation is computed using Base::Matrix::sinh for each nested matrix.
 *
 * @tparam Tuple_Type The type of the tuple containing the nested matrices.
 * @tparam Row_Blocks The number of row blocks in the augmented matrix (default
 * is 0).
 * @tparam Col_Blocks The number of column blocks in the augmented matrix
 * (default is 0).
 * @param augmented_matrix The input AugmentedMatrix whose elements' hyperbolic
 * sines are to be computed.
 * @return AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> A new
 * AugmentedMatrix containing the hyperbolic sines of the input augmented
 * matrix's elements.
 */
template <typename Tuple_Type, std::size_t Row_Blocks = 0,
          std::size_t Col_Blocks = 0>
inline auto sinh(
    const AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> &augmented_matrix)
    -> AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> {
  AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> result;

  SinhAugmentedMatrixAction::compute(augmented_matrix.matrix, result.matrix);

  return result;
}

/* cosh */

using PythonMath::cosh;

template <typename T, std::size_t M, std::size_t N>
inline auto cosh(const Matrix<DefDense, T, M, N> &matrix)
    -> Matrix<DefDense, T, M, N> {
  Matrix<DefDense, T, M, N> result;

  result.matrix = Base::Matrix::cosh(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise hyperbolic cosine of a DiagMatrix.
 *
 * This function takes a constant reference to a DiagMatrix of type T and size
 * M, and returns a new DiagMatrix where each diagonal element is the hyperbolic
 * cosine of the corresponding diagonal element in the input matrix. The
 * hyperbolic cosine operation is computed using Base::Matrix::cosh.
 *
 * @tparam T The type of the elements in the diagonal matrix.
 * @tparam M The size of the diagonal matrix (number of rows and columns).
 * @param matrix The input DiagMatrix whose diagonal elements' hyperbolic
 * cosines are to be computed.
 * @return Matrix<DefDiag, T, M> A new DiagMatrix containing the hyperbolic
 * cosines of the input matrix's diagonal elements.
 */
template <typename T, std::size_t M>
inline auto cosh(const Matrix<DefDiag, T, M> &matrix) -> Matrix<DefDiag, T, M> {
  Matrix<DefDiag, T, M> result;

  result.matrix = Base::Matrix::cosh(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise hyperbolic cosine of a SparseMatrix.
 *
 * This function takes a constant reference to a SparseMatrix of type T and size
 * M x N, and returns a new SparseMatrix where each element is the hyperbolic
 * cosine of the corresponding element in the input matrix. The hyperbolic
 * cosine operation is computed using Base::Matrix::cosh.
 *
 * @tparam T The type of the elements in the sparse matrix.
 * @tparam M The number of rows in the sparse matrix.
 * @tparam N The number of columns in the sparse matrix.
 * @tparam SparseAvailable A type trait indicating whether sparse operations
 * are available for this matrix type.
 * @param matrix The input SparseMatrix whose elements' hyperbolic cosines are
 * to be computed.
 * @return Matrix<DefSparse, T, M, N, SparseAvailable> A new SparseMatrix
 * containing the hyperbolic cosines of the input matrix's elements.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto cosh(const Matrix<DefSparse, T, M, N, SparseAvailable> &matrix)
    -> Matrix<DefSparse, T, M, N, SparseAvailable> {
  Matrix<DefSparse, T, M, N, SparseAvailable> result;

  result.matrix = Base::Matrix::cosh(matrix.matrix);

  return result;
}

namespace CoshAugmentedMatrixAction {

#ifdef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
template <typename Tuple_Type, std::size_t Index> struct ApplyCoshTupleCore {
  /**
   * @brief Recursively applies cosh to tuple elements.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where cosh results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<Index>(output).matrix =
        Base::Matrix::cosh(std::get<Index>(input).matrix);
    ApplyCoshTupleCore<Tuple_Type, Index - 1>::compute(input, output);
  }
};

template <typename Tuple_Type> struct ApplyCoshTupleCore<Tuple_Type, 0> {
  /**
   * @brief Base case: processes the first (index 0) element.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where cosh results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<0>(output).matrix = Base::Matrix::cosh(std::get<0>(input).matrix);
  }
};
#else
/**
 * @brief Adapts Base::Matrix::cosh to the blockwise tuple transform.
 */
struct Operation {
  /**
   * @brief Computes the hyperbolic cosine for one matrix block.
   *
   * @tparam MatrixType Underlying base matrix type of the block.
   * @param input Matrix block supplying the input values.
   * @return A block of the same matrix type containing the hyperbolic cosines.
   */
  template <typename MatrixType>
  MatrixType operator()(const MatrixType &input) const {
    return Base::Matrix::cosh(input);
  }
};

/**
 * @brief Applies cosh to the selected prefix of an augmented matrix's block
 * tuple.
 *
 * A single index pack visits each block from Index down to zero.
 *
 * @tparam Tuple_Type Tuple of matrix blocks for the operands and result.
 * @tparam Index Last block index to include in the expansion.
 */
template <typename Tuple_Type, std::size_t Index> struct ApplyCoshTupleCore {
  /**
   * @brief Writes the hyperbolic cosine results for blocks Index through zero.
   *
   * @param input Tuple supplying the input blocks.
   * @param[out] output Tuple receiving the cosh results at the corresponding
   *     block indices.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    AugmentedMath::transform(AugmentedMath::BlockIndices<Index + 1>{}, output,
                             Operation{}, input);
  }
};
#endif

/**
 * @brief Wrapper function to apply cosh to all elements of a tuple.
 *
 * @tparam Tuple_Type The type of the tuple.
 * @param input The input tuple.
 * @param output The output tuple where cosh results are stored.
 */
template <typename Tuple_Type>
inline void compute(const Tuple_Type &input, Tuple_Type &output) {
  AugmentedMath::AllBlocks<ApplyCoshTupleCore, Tuple_Type>::compute(input,
                                                                    output);
}

} // namespace CoshAugmentedMatrixAction

/**
 * @brief Computes the element-wise hyperbolic cosine of an AugmentedMatrix.
 *
 * This function takes a constant reference to an AugmentedMatrix and returns a
 * new AugmentedMatrix where each element is the hyperbolic cosine of the
 * corresponding element in the input augmented matrix. The hyperbolic cosine
 * operation is computed using Base::Matrix::cosh for each nested matrix.
 *
 * @tparam Tuple_Type The type of the tuple containing the nested matrices.
 * @tparam Row_Blocks The number of row blocks in the augmented matrix (default
 * is 0).
 * @tparam Col_Blocks The number of column blocks in the augmented matrix
 * (default is 0).
 * @param augmented_matrix The input AugmentedMatrix whose elements' hyperbolic
 * cosines are to be computed.
 * @return AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> A new
 * AugmentedMatrix containing the hyperbolic cosines of the input augmented
 * matrix's elements.
 */
template <typename Tuple_Type, std::size_t Row_Blocks = 0,
          std::size_t Col_Blocks = 0>
inline auto cosh(
    const AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> &augmented_matrix)
    -> AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> {
  AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> result;

  CoshAugmentedMatrixAction::compute(augmented_matrix.matrix, result.matrix);

  return result;
}

/* tanh */

using PythonMath::tanh;

/**
 * @brief Computes the element-wise hyperbolic tangent of a Matrix.
 *
 * This function takes a constant reference to a Matrix of type T and size M x
 * N, and returns a new Matrix where each element is the hyperbolic tangent of
 * the corresponding element in the input matrix. The hyperbolic tangent
 * operation is computed using Base::Matrix::tanh.
 *
 * @tparam T The type of the elements in the matrix.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param matrix The input Matrix whose elements' hyperbolic tangents are to be
 * computed.
 * @return Matrix<T, M, N> A new Matrix containing the hyperbolic tangents of
 * the input matrix's elements.
 */
template <typename T, std::size_t M, std::size_t N>
inline auto tanh(const Matrix<DefDense, T, M, N> &matrix)
    -> Matrix<DefDense, T, M, N> {
  Matrix<DefDense, T, M, N> result;

  result.matrix = Base::Matrix::tanh(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise hyperbolic tangent of a DiagMatrix.
 *
 * This function takes a constant reference to a DiagMatrix of type T and size
 * M, and returns a new DiagMatrix where each diagonal element is the
 * hyperbolic tangent of the corresponding diagonal element in the input matrix.
 * The hyperbolic tangent operation is computed using Base::Matrix::tanh.
 *
 * @tparam T The type of the elements in the diagonal matrix.
 * @tparam M The size of the diagonal matrix (number of rows and columns).
 * @param matrix The input DiagMatrix whose diagonal elements' hyperbolic
 * tangents are to be computed.
 * @return Matrix<DefDiag, T, M> A new DiagMatrix containing the hyperbolic
 * tangents of the input matrix's diagonal elements.
 */
template <typename T, std::size_t M>
inline auto tanh(const Matrix<DefDiag, T, M> &matrix) -> Matrix<DefDiag, T, M> {
  Matrix<DefDiag, T, M> result;

  result.matrix = Base::Matrix::tanh(matrix.matrix);

  return result;
}

/**
 * @brief Computes the element-wise hyperbolic tangent of a SparseMatrix.
 *
 * This function takes a constant reference to a SparseMatrix of type T and size
 * M x N, and returns a new SparseMatrix where each element is the hyperbolic
 * tangent of the corresponding element in the input matrix. The hyperbolic
 * tangent operation is computed using Base::Matrix::tanh.
 *
 * @tparam T The type of the elements in the sparse matrix.
 * @tparam M The number of rows in the sparse matrix.
 * @tparam N The number of columns in the sparse matrix.
 * @tparam SparseAvailable A type trait indicating whether sparse operations
 * are available for this matrix type.
 * @param matrix The input SparseMatrix whose elements' hyperbolic tangents are
 * to be computed.
 * @return Matrix<DefSparse, T, M, N, SparseAvailable> A new SparseMatrix
 * containing the hyperbolic tangents of the input matrix's elements.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailable>
inline auto tanh(const Matrix<DefSparse, T, M, N, SparseAvailable> &matrix)
    -> Matrix<DefSparse, T, M, N, SparseAvailable> {
  Matrix<DefSparse, T, M, N, SparseAvailable> result;

  result.matrix = Base::Matrix::tanh(matrix.matrix);

  return result;
}

namespace TanhAugmentedMatrixAction {

#ifdef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
template <typename Tuple_Type, std::size_t Index> struct ApplyTanhTupleCore {
  /**
   * @brief Recursively applies tanh to tuple elements.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where tanh results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<Index>(output).matrix =
        Base::Matrix::tanh(std::get<Index>(input).matrix);
    ApplyTanhTupleCore<Tuple_Type, Index - 1>::compute(input, output);
  }
};

template <typename Tuple_Type> struct ApplyTanhTupleCore<Tuple_Type, 0> {
  /**
   * @brief Base case: processes the first (index 0) element.
   *
   * @param input The input tuple (const reference).
   * @param output The output tuple (reference) where tanh results are stored.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    std::get<0>(output).matrix = Base::Matrix::tanh(std::get<0>(input).matrix);
  }
};
#else
/**
 * @brief Adapts Base::Matrix::tanh to the blockwise tuple transform.
 */
struct Operation {
  /**
   * @brief Computes the hyperbolic tangent for one matrix block.
   *
   * @tparam MatrixType Underlying base matrix type of the block.
   * @param input Matrix block supplying the input values.
   * @return A block of the same matrix type containing the hyperbolic
   *     tangents.
   */
  template <typename MatrixType>
  MatrixType operator()(const MatrixType &input) const {
    return Base::Matrix::tanh(input);
  }
};

/**
 * @brief Applies tanh to the selected prefix of an augmented matrix's block
 * tuple.
 *
 * A single index pack visits each block from Index down to zero.
 *
 * @tparam Tuple_Type Tuple of matrix blocks for the operands and result.
 * @tparam Index Last block index to include in the expansion.
 */
template <typename Tuple_Type, std::size_t Index> struct ApplyTanhTupleCore {
  /**
   * @brief Writes the hyperbolic tangent results for blocks Index through
   * zero.
   *
   * @param input Tuple supplying the input blocks.
   * @param[out] output Tuple receiving the tanh results at the corresponding
   *     block indices.
   */
  static void compute(const Tuple_Type &input, Tuple_Type &output) {
    AugmentedMath::transform(AugmentedMath::BlockIndices<Index + 1>{}, output,
                             Operation{}, input);
  }
};
#endif

/**
 * @brief Wrapper function to apply tanh to all elements of a tuple.
 *
 * @tparam Tuple_Type The type of the tuple.
 * @param input The input tuple.
 * @param output The output tuple where tanh results are stored.
 */
template <typename Tuple_Type>
inline void compute(const Tuple_Type &input, Tuple_Type &output) {
  AugmentedMath::AllBlocks<ApplyTanhTupleCore, Tuple_Type>::compute(input,
                                                                    output);
}

} // namespace TanhAugmentedMatrixAction

/**
 * @brief Computes the element-wise hyperbolic tangent of an AugmentedMatrix.
 *
 * This function takes a constant reference to an AugmentedMatrix and returns a
 * new AugmentedMatrix where each element is the hyperbolic tangent of the
 * corresponding element in the input augmented matrix. The hyperbolic tangent
 * operation is computed using Base::Matrix::tanh for each nested matrix.
 *
 * @tparam Tuple_Type The type of the tuple containing the nested matrices.
 * @tparam Row_Blocks The number of row blocks in the augmented matrix (default
 * is 0).
 * @tparam Col_Blocks The number of column blocks in the augmented matrix
 * (default is 0).
 * @param augmented_matrix The input AugmentedMatrix whose elements' hyperbolic
 * tangents are to be computed.
 * @return AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> A new
 * AugmentedMatrix containing the hyperbolic tangents of the input augmented
 * matrix's elements.
 */
template <typename Tuple_Type, std::size_t Row_Blocks = 0,
          std::size_t Col_Blocks = 0>
inline auto tanh(
    const AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> &augmented_matrix)
    -> AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> {
  AugmentedMatrix<Tuple_Type, Row_Blocks, Col_Blocks> result;

  TanhAugmentedMatrixAction::compute(augmented_matrix.matrix, result.matrix);

  return result;
}

namespace NumpyMathDetail {

/**
 * @brief Calls a templated operation for each index, in ascending order.
 * @param args References shared by each invocation of Operation::apply<I>.
 * A leading zero makes an empty pack valid in C++11.
 */
template <class Operation, std::size_t... I, class... Args>
inline void
apply_indices(Base::Matrix::TemplatesOperation::SparseDetail::IndexPack<I...>,
              Args &...args) {
  const int sequenced[] = {0, (Operation::template apply<I>(args...), 0)...};
  static_cast<void>(sequenced);
}

/**
 * @brief Expands the fixed interval [0, Count) without a runtime loop.
 * @tparam Count Number of invocations. Zero performs no access.
 * @tparam Operation Supplies a static apply<I> member.
 * @param args Read-only inputs and mutable output or accumulation state.
 */
template <std::size_t Count, class Operation, class... Args>
inline void for_indices(Args &...args) {
  using Indices =
      typename Base::Matrix::TemplatesOperation::SparseDetail::MakeIndexPack<
          Count>::type;
  apply_indices<Operation>(Indices{}, args...);
}

/**
 * @brief Reads a logical coordinate through the matrix's compile-time getter.
 * @tparam Row Zero-based row.
 * @tparam Col Zero-based column.
 * @param a Input matrix.
 * @return The value, including a structural zero.
 */
template <std::size_t Row, std::size_t Col, class A>
inline auto value_at(const A &a) -> decltype(a.template get<Row, Col>()) {
  return a.template get<Row, Col>();
}

/**
 * @brief Resolves a fixed CSR coordinate before accessing the stored values.
 * @param a Sparse input.
 * @return Its stored element or zero for a missing entry.
 */
template <std::size_t Row, std::size_t Col, class T, std::size_t M,
          std::size_t N, class S>
inline T value_at(const Matrix<DefSparse, T, M, N, S> &a) {
  static_assert(Row < M && Col < N, "Sparse coordinate is outside the matrix.");
  using Pointers = CSRPointersFromSparseAvailable<S>;
  using Indices = CSRIndicesFromSparseAvailable<S>;
  constexpr std::size_t index = Base::Matrix::StaticSparseLookup::last<Indices>(
      Col, Pointers::list[Row], Pointers::list[Row + 1]);
  T value{};
  Base::Matrix::StaticSparseLookup::Read<index>::apply(a.matrix, value);
  return value;
}

/**
 * @brief Reads a known dense or diagonal entry by value, including bool.
 * @param a Input matrix.
 * @return The element at (Row, Col), read by value from either storage backend.
 */
template <std::size_t Row, std::size_t Col, std::size_t Index, class A>
inline typename A::Value_Complex_Type read_stored(const A &a) {
  return a.template get<Row, Col>();
}

/**
 * @brief Reads an already resolved CSR position without looking it up again.
 * @param a Sparse input.
 * @return The value at the compile-time storage index.
 */
template <std::size_t Row, std::size_t Col, std::size_t Index, class T,
          std::size_t M, std::size_t N, class S>
inline T read_stored(const Matrix<DefSparse, T, M, N, S> &a) {
  return a.template get<Index>();
}

/**
 * @brief Writes a known dense or diagonal entry.
 * @param out Destination matrix.
 * @param value Value assigned to (Row, Col).
 */
template <std::size_t Row, std::size_t Col, std::size_t Index, class A>
inline void write_stored(A &out, typename A::Value_Complex_Type value) {
  out.template set<Row, Col>(value);
}

/**
 * @brief Writes directly to an already resolved CSR position.
 * @param out Destination sparse matrix.
 * @param value Value assigned at Index in the CSR values array.
 */
template <std::size_t Row, std::size_t Col, std::size_t Index, class T,
          std::size_t M, std::size_t N, class S>
inline void write_stored(Matrix<DefSparse, T, M, N, S> &out, T value) {
  out.template set<Index>(value);
}

/**
 * @brief Identifies a stored entry by its logical row, column, and traversal
 * slot.
 *
 * Rows and columns are zero-based. The slot is the row-major ordinal for dense
 * matrices, the diagonal index for diagonal matrices, or the offset in the CSR
 * values array for sparse matrices.
 */
struct Position {
  std::size_t row, col, slot;
};

/**
 * @brief Reads a dense matrix entry by its row and column.
 *
 * @tparam T Stored element type.
 * @tparam M Number of matrix rows.
 * @tparam N Number of matrix columns.
 * @tparam S Storage descriptor of the matrix type.
 * @param a Input dense matrix.
 * @param p Position of the stored entry in the array of columns.
 * @return The stored element by value.
 */
template <class T, std::size_t M, std::size_t N, class S>
inline T read_stored(const Matrix<DefDense, T, M, N, S> &a, Position p) {
  return a.matrix.data[p.col][p.row];
}
/**
 * @brief Reads a diagonal matrix entry by its diagonal index.
 *
 * @tparam T Stored element type.
 * @tparam M Length of the diagonal.
 * @tparam N Column extent encoded by the diagonal matrix type.
 * @tparam S Storage descriptor of the matrix type.
 * @param a Input diagonal matrix.
 * @param p Position of the stored entry in the diagonal array.
 * @return The stored element by value.
 */
template <class T, std::size_t M, std::size_t N, class S>
inline T read_stored(const Matrix<DefDiag, T, M, N, S> &a, Position p) {
  return a.matrix.data[p.row];
}
/**
 * @brief Reads a sparse matrix entry by its CSR slot.
 *
 * @tparam T Stored element type.
 * @tparam M Number of matrix rows.
 * @tparam N Number of matrix columns.
 * @tparam S Compile-time sparsity pattern.
 * @param a Input sparse matrix.
 * @param p Position of the stored entry in the values array.
 * @return The stored element by value.
 */
template <class T, std::size_t M, std::size_t N, class S>
inline T read_stored(const Matrix<DefSparse, T, M, N, S> &a, Position p) {
  return a.matrix.values[p.slot];
}
/**
 * @brief Assigns a stored dense entry by its row and column.
 *
 * @tparam T Stored element type.
 * @tparam M Number of matrix rows.
 * @tparam N Number of matrix columns.
 * @tparam S Storage descriptor of the matrix type.
 * @param[in,out] a Matrix containing the target array of columns.
 * @param p Position of the entry to update.
 * @param value Value to store.
 */
template <class T, std::size_t M, std::size_t N, class S>
inline void write_stored(Matrix<DefDense, T, M, N, S> &a, Position p, T value) {
  a.matrix.data[p.col][p.row] = value;
}
/**
 * @brief Assigns a stored diagonal entry by its diagonal index.
 *
 * @tparam T Stored element type.
 * @tparam M Length of the diagonal.
 * @tparam N Column extent encoded by the diagonal matrix type.
 * @tparam S Storage descriptor of the matrix type.
 * @param[in,out] a Matrix containing the target diagonal array.
 * @param p Position of the entry to update.
 * @param value Value to store.
 */
template <class T, std::size_t M, std::size_t N, class S>
inline void write_stored(Matrix<DefDiag, T, M, N, S> &a, Position p, T value) {
  a.matrix.data[p.row] = value;
}
/**
 * @brief Assigns a stored sparse entry by its CSR slot.
 *
 * @tparam T Stored element type.
 * @tparam M Number of matrix rows.
 * @tparam N Number of matrix columns.
 * @tparam S Compile-time sparsity pattern.
 * @param[in,out] a Matrix containing the target values array.
 * @param p Position of the entry to update.
 * @param value Value to store.
 */
template <class T, std::size_t M, std::size_t N, class S>
inline void write_stored(Matrix<DefSparse, T, M, N, S> &a, Position p,
                         T value) {
  a.matrix.values[p.slot] = value;
}

/**
 * @brief Enumerates the logical coordinates of a dense matrix in row-major
 * order.
 *
 * The slot is row * A::COLS + col, independent of how the dense matrix stores
 * its columns.
 *
 * @tparam Reverse True to visit the positions in reverse order.
 * @tparam A Input dense matrix type.
 * @tparam F Callable accepting a Position.
 * @param f Callback invoked once for each visited entry.
 */
template <bool Reverse = false, class A, class F>
inline void stored_positions(DefDense, const A &, const F &f) {
  Base::Matrix::IndexRange::apply<A::ROWS>([&](std::size_t r) {
    const auto row = Reverse ? A::ROWS - 1 - r : r;
    Base::Matrix::IndexRange::apply<A::COLS>([&](std::size_t c) {
      const auto col = Reverse ? A::COLS - 1 - c : c;
      f(Position{row, col, row * A::COLS + col});
    });
  });
}
/**
 * @brief Enumerates the stored diagonal of a matrix.
 *
 * For diagonal entry i, the row, column, and storage slot are all i.
 *
 * @tparam Reverse True to visit the positions in reverse order.
 * @tparam A Input diagonal matrix type.
 * @tparam F Callable accepting a Position.
 * @param f Callback invoked once for each visited entry.
 */
template <bool Reverse = false, class A, class F>
inline void stored_positions(DefDiag, const A &, const F &f) {
  Base::Matrix::IndexRange::apply<A::ROWS>([&](std::size_t offset) {
    const auto i = Reverse ? A::ROWS - 1 - offset : offset;
    f(Position{i, i, i});
  });
}
/**
 * @brief Enumerates stored CSR entries in row and slot order.
 *
 * Row pointers delimit each range of slots. The column comes from the index
 * array at that slot, so empty rows generate no callback.
 *
 * @tparam Reverse True to visit the positions in reverse order.
 * @tparam A Input sparse matrix type.
 * @tparam F Callable accepting a Position.
 * @param f Callback invoked once for each visited entry.
 */
template <bool Reverse = false, class A, class F>
inline void stored_positions(DefSparse, const A &, const F &f) {
  using P = CSRPointersFromSparseAvailable<typename A::SparseAvailable_Type>;
  using I = CSRIndicesFromSparseAvailable<typename A::SparseAvailable_Type>;
  Base::Matrix::IndexRange::apply<A::ROWS>([&](std::size_t r) {
    const auto row = Reverse ? A::ROWS - 1 - r : r;
    const auto first = P::list[row], end = P::list[row + 1];
    Base::Matrix::IndexRange::apply_span<A::COLS>(
        0, end - first, [&](std::size_t offset) {
          const auto slot = Reverse ? end - 1 - offset : first + offset;
          f(Position{row, I::list[slot], slot});
        });
  });
}

/**
 * @brief Selects the sequence of stored coordinates for a storage category.
 *
 * @tparam Storage Dense, diagonal, or sparse storage tag.
 * @tparam Operation Callback accepting the logical row, column, and storage
 * index as template arguments.
 */
template <class Storage, class Operation> struct StoredTraversal;

/**
 * @brief Visits every dense cell in logical row-major order.
 */
template <class Operation> struct StoredTraversal<DefDense, Operation> {
  /**
   * @brief Converts a flat index to a compile-time row and column.
   */
  template <std::size_t I, class A, class... Args>
  static void apply(A &a, Args &...args) {
    Operation::template apply<I / A::COLS, I % A::COLS, I>(a, args...);
  }
  /**
   * @brief Expands the dense shape, including zero-element results.
   */
  template <class A, class... Args> static void run(A &a, Args &...args) {
    for_indices<A::ROWS * A::COLS, StoredTraversal>(a, args...);
  }
};

/**
 * @brief Visits only the diagonal cells, in increasing index order.
 */
template <class Operation> struct StoredTraversal<DefDiag, Operation> {
  /**
   * @brief Passes the diagonal index as both logical coordinates.
   */
  template <std::size_t I, class A, class... Args>
  static void apply(A &a, Args &...args) {
    Operation::template apply<I, I, I>(a, args...);
  }
  /**
   * @brief Expands one callback per diagonal entry.
   */
  template <class A, class... Args> static void run(A &a, Args &...args) {
    for_indices<A::ROWS, StoredTraversal>(a, args...);
  }
};

/**
 * @brief Visits sparse storage in CSR row and column order, skipping gaps.
 */
template <class Operation> struct StoredTraversal<DefSparse, Operation> {
  /**
   * @brief Translates a row-local ordinal into its CSR index and column.
   */
  template <std::size_t Row> struct Entry {
    /**
     * @brief Invokes the callback for a stored position in Row.
     */
    template <std::size_t Offset, class A, class... Args>
    static void apply(A &a, Args &...args) {
      using S = typename A::SparseAvailable_Type;
      constexpr std::size_t i =
          CSRPointersFromSparseAvailable<S>::list[Row] + Offset;
      constexpr std::size_t col = CSRIndicesFromSparseAvailable<S>::list[i];
      Operation::template apply<Row, col, i>(a, args...);
    }
  };
  /**
   * @brief Expands precisely the stored entries of one row.
   */
  template <std::size_t Row, class A, class... Args>
  static void apply(A &a, Args &...args) {
    using Pointers =
        CSRPointersFromSparseAvailable<typename A::SparseAvailable_Type>;
    for_indices<Pointers::list[Row + 1] - Pointers::list[Row], Entry<Row>>(
        a, args...);
  }
  /**
   * @brief Expands all rows, including rows with no stored values.
   */
  template <class A, class... Args> static void run(A &a, Args &...args) {
    for_indices<A::ROWS, StoredTraversal>(a, args...);
  }
};

/**
 * @brief Invokes an operation on each stored position using shared index
 * packs.
 *
 * @tparam Operation Callback type exposing apply(Position, matrix, args...).
 * @tparam A Matrix type, with its input const qualification preserved.
 * @tparam Args Types of the additional callback arguments.
 * @param a Matrix whose stored entries are visited.
 * @param args Additional arguments passed by reference to each invocation.
 */
template <class Operation, class A, class... Args>
inline void visit_stored_implement(std::true_type, A &a, Args &...args) {
  stored_positions(typename A::Matrix_Type{}, a,
                   [&](Position p) { Operation::apply(p, a, args...); });
}

/**
 * @brief Expands the stored coordinates as template arguments to the
 * operation.
 *
 * @tparam Operation Callback type exposing apply<Row, Col, Index>(matrix,
 *     args...).
 * @tparam A Matrix type, with its input const qualification preserved.
 * @tparam Args Types of the additional callback arguments.
 * @param a Matrix whose stored entries are visited.
 * @param args Additional arguments passed by reference to each invocation.
 */
template <class Operation, class A, class... Args>
inline void visit_stored_implement(std::false_type, A &a, Args &...args) {
  StoredTraversal<typename A::Matrix_Type, Operation>::run(a, args...);
}

/**
 * @brief Visits the entries present in the storage category of the input
 * matrix.
 *
 * @tparam Operation Callback type implementing the selected form of apply.
 * @tparam A Matrix type, with its input const qualification preserved.
 * @tparam Args Types of the additional callback arguments.
 * @param a Matrix whose stored entries are visited.
 * @param args Additional arguments passed by reference to each invocation.
 */
template <class Operation, class A, class... Args>
inline void visit_stored(A &a, Args &...args) {
  using Native = typename std::remove_cv<A>::type;
  using Shared = MatrixTraversal::Share<Native, Native, A::ROWS, A::COLS>;
  visit_stored_implement<Operation>(Shared{}, a, args...);
}

/**
 * @brief Extracts the signless IEEE 754 binary32 encoding.
 * @param x Floating-point value whose representation is inspected.
 * @return Exponent and significand bits, with the sign bit cleared.
 */
template <class T>
inline
    typename std::enable_if<std::is_same<T, float>::value, std::uint32_t>::type
    magnitude_bits(T x) {
  static_assert(std::numeric_limits<T>::is_iec559 &&
                    sizeof(T) == sizeof(std::uint32_t) &&
                    std::numeric_limits<T>::digits == 24,
                "float classification requires IEEE 754 binary32.");
  return Base::Math::bitcast_u32(x) & 0x7fffffffu;
}

/**
 * @brief Extracts the signless IEEE 754 binary64 encoding.
 * @param x Floating-point value whose representation is inspected.
 * @return Exponent and significand bits, with the sign bit cleared.
 */
template <class T>
inline
    typename std::enable_if<std::is_same<T, double>::value, std::uint64_t>::type
    magnitude_bits(T x) {
  static_assert(std::numeric_limits<T>::is_iec559 &&
                    sizeof(T) == sizeof(std::uint64_t) &&
                    std::numeric_limits<T>::digits == 53,
                "double classification requires IEEE 754 binary64.");
  return Base::Math::bitcast_u64(x) & 0x7fffffffffffffffULL;
}

/**
 * @brief Tests an integer or boolean condition for a nonzero value.
 * @param x Condition value.
 * @return True if x differs from zero.
 */
template <class T>
inline typename std::enable_if<std::is_integral<T>::value, bool>::type
nonzero_value(T x) {
  return x != 0;
}
/**
 * @brief Tests a floating-point condition by its signless bits, including NaN.
 * @param x Floating-point condition value.
 * @return False for either signed zero, and true for every other encoding.
 */
template <class T>
inline auto nonzero_value(T x) -> decltype(magnitude_bits(x) != 0) {
  return magnitude_bits(x) != 0;
}

/** @brief Tests extended precision without assuming a specific bit layout. */
inline bool nonzero_value(long double x) { return x != 0; }

/**
 * @brief Returns true if at least one component of a complex condition is
 * nonzero.
 * @param x Complex condition value.
 * @return False only when both components are zero.
 */
template <class T> inline bool nonzero_value(const Complex<T> &x) {
  return nonzero_value(x.real) || nonzero_value(x.imag);
}

/**
 * @brief Implements arithmetic modulo the width of an integral element.
 * @tparam T Integer result type. The unsigned work type avoids signed integer
 * promotions when multiplying narrow inputs.
 */
template <class T> struct Modular {
  using U = typename std::make_unsigned<T>::type;
  using Work = typename std::common_type<U, unsigned int>::type;
  /**
   * @brief Restores a signed two's complement value without an out-of-range
   * cast.
   * @param bits Truncated unsigned representation.
   * @return The corresponding signed value, including the signed minimum.
   */
  static T restore(U bits, std::true_type) {
    static_assert(
        (std::numeric_limits<T>::min)() + (std::numeric_limits<T>::max)() < 0,
        "Signed modular arithmetic requires two's complement.");
    if (bits > static_cast<U>((std::numeric_limits<T>::max)())) {
      const T complement = static_cast<T>(static_cast<U>(~bits));
      return static_cast<T>(-1 - complement);
    }
    return static_cast<T>(bits);
  }
  /**
   * @brief Returns the low bits directly for an unsigned result.
   * @param bits Truncated unsigned representation.
   * @return The unsigned value in the element type.
   */
  static T restore(U bits, std::false_type) { return bits; }
  /**
   * @brief Narrows a work result modulo the bit width of T.
   * @param value Unsigned arithmetic result.
   * @return Its low bits interpreted as T.
   */
  static T from_bits(Work value) {
    return restore(static_cast<U>(value), std::is_signed<T>{});
  }
  /**
   * @brief Widens the bit representation to an unsigned arithmetic operand.
   * @param x Input element.
   * @return Its low bits in the unsigned working type.
   */
  static Work widen(T x) { return static_cast<Work>(static_cast<U>(x)); }
};

/**
 * @brief Adds modulo the operand width.
 * @param a Left operand.
 * @param b Right operand.
 * @return The result in the operand type.
 */
template <class T>
inline typename std::enable_if<std::is_integral<T>::value, T>::type add(T a,
                                                                        T b) {
  return Modular<T>::from_bits(Modular<T>::widen(a) + Modular<T>::widen(b));
}
/**
 * @brief Subtracts modulo the operand width.
 * @param a Left operand.
 * @param b Right operand.
 * @return The result in the operand type.
 */
template <class T>
inline typename std::enable_if<std::is_integral<T>::value, T>::type
subtract(T a, T b) {
  return Modular<T>::from_bits(Modular<T>::widen(a) - Modular<T>::widen(b));
}
/**
 * @brief Multiplies modulo the operand width.
 * @param a Left operand.
 * @param b Right operand.
 * @return The result in the operand type.
 */
template <class T>
inline typename std::enable_if<std::is_integral<T>::value, T>::type
multiply(T a, T b) {
  return Modular<T>::from_bits(Modular<T>::widen(a) * Modular<T>::widen(b));
}
/**
 * @brief Combines boolean terms in a dot product with logical OR.
 * @param a Accumulated boolean value.
 * @param b Boolean term to add.
 * @return True if either term is true.
 */
inline bool add(bool a, bool b) { return a || b; }
/**
 * @brief Reports a change between adjacent boolean values.
 * @param a Next element.
 * @param b Previous element.
 * @return True when the two values differ.
 */
inline bool subtract(bool a, bool b) { return a != b; }
/**
 * @brief Combines boolean factors with logical AND.
 * @param a Left factor.
 * @param b Right factor.
 * @return True when both factors are true.
 */
inline bool multiply(bool a, bool b) { return a && b; }

/**
 * @brief Adds real or complex operands.
 * @param a Left operand.
 * @param b Right operand.
 * @return The result in the operand type.
 */
template <class T>
inline typename std::enable_if<!std::is_integral<T>::value, T>::type add(T a,
                                                                         T b) {
  return a + b;
}
/**
 * @brief Subtracts real or complex operands.
 * @param a Left operand.
 * @param b Right operand.
 * @return The result in the operand type.
 */
template <class T>
inline typename std::enable_if<!std::is_integral<T>::value, T>::type
subtract(T a, T b) {
  return a - b;
}
/**
 * @brief Multiplies real or complex operands without conjugation.
 * @param a Left operand.
 * @param b Right operand.
 * @return The result in the operand type.
 */
template <class T>
inline typename std::enable_if<!std::is_integral<T>::value, T>::type
multiply(T a, T b) {
  return a * b;
}

/**
 * @brief Identifies the requested IEEE floating-point classification.
 */
enum class Predicate { finite, infinite, nan };

/**
 * @brief Encodes the predicate as a type for compile-time dispatch.
 */
template <Predicate P>
using PredicateTag = std::integral_constant<Predicate, P>;

/**
 * @brief Tests whether a signless IEEE magnitude is finite.
 * @param magnitude Signless input bits.
 * @param infinity Positive infinity encoding of the same width.
 * @return True for magnitudes below infinity.
 */
template <class U>
inline bool classify_bits(U magnitude, U infinity,
                          PredicateTag<Predicate::finite>) {
  return magnitude < infinity;
}

/**
 * @brief Tests whether a signless IEEE magnitude is infinite.
 * @param magnitude Signless input bits.
 * @param infinity Positive infinity encoding of the same width.
 * @return True for the infinity encoding.
 */
template <class U>
inline bool classify_bits(U magnitude, U infinity,
                          PredicateTag<Predicate::infinite>) {
  return magnitude == infinity;
}

/**
 * @brief Identifies NaN encodings above the positive infinity bit pattern.
 * @param magnitude Signless input bits.
 * @param infinity Positive infinity encoding of the same width.
 * @return True for encodings above infinity.
 */
template <class U>
inline bool classify_bits(U magnitude, U infinity,
                          PredicateTag<Predicate::nan>) {
  return magnitude > infinity;
}

/**
 * @brief Classifies a float from its unsigned magnitude and infinity encoding.
 * @tparam P Requested predicate.
 * @param x Floating-point input.
 * @return Whether x satisfies P.
 */
template <Predicate P, class T>
inline typename std::enable_if<std::is_same<T, float>::value, bool>::type
classify(T x) {
  return classify_bits<std::uint32_t>(magnitude_bits(x), 0x7f800000u,
                                      PredicateTag<P>{});
}

/**
 * @brief Classifies a double from its unsigned magnitude and infinity encoding.
 * @tparam P Requested predicate.
 * @param x Floating-point input.
 * @return Whether x satisfies P.
 */
template <Predicate P, class T>
inline typename std::enable_if<std::is_same<T, double>::value, bool>::type
classify(T x) {
  return classify_bits<std::uint64_t>(magnitude_bits(x), 0x7ff0000000000000ULL,
                                      PredicateTag<P>{});
}

/**
 * @brief Selects the constant classification of an integer at compile time.
 * @tparam P Requested predicate.
 * @return True for the finite predicate.
 */
template <Predicate P, class T>
inline typename std::enable_if<std::is_integral<T>::value, bool>::type
classify(T) {
  return P == Predicate::finite;
}
/**
 * @brief A finite complex number must have two finite components.
 * @param x Complex input.
 * @return True when the real and imaginary parts are finite.
 */
template <Predicate P, class T>
inline bool classify_complex(const Complex<T> &x, std::true_type) {
  return classify<P>(x.real) && classify<P>(x.imag);
}

/**
 * @brief For NaN and infinity either component can satisfy the predicate.
 * @param x Complex input.
 * @return True when either component satisfies the requested classification.
 */
template <Predicate P, class T>
inline bool classify_complex(const Complex<T> &x, std::false_type) {
  return classify<P>(x.real) || classify<P>(x.imag);
}

/**
 * @brief Applies the component rule selected for the complex predicate.
 * @param x Complex input.
 * @return The result of applying the predicate to its components.
 */
template <Predicate P, class T> inline bool classify(const Complex<T> &x) {
  return classify_complex<P>(
      x, std::integral_constant<bool, P == Predicate::finite>{});
}

/**
 * @brief Assigns one precomputed fill value to each output coordinate.
 */
struct FillEntry {
  /**
   * @brief Writes the fill value at a position in the output.
   *
   * @tparam Out Destination matrix type.
   * @tparam T Type of the converted fill value.
   * @param p Position supplied by the output traversal.
   * @param[in,out] out Matrix containing the entry to fill.
   * @param value Value to assign.
   */
  template <class Out, class T>
  static void apply(Position p, Out &out, const T &value) {
    write_stored(out, p, value);
  }

  /**
   * @brief Writes the fill value to a dense output cell.
   */
  template <std::size_t Row, std::size_t Col, std::size_t Index, class Out,
            class T>
  static void apply(Out &out, const T &value) {
    out.template set<Row, Col>(value);
  }
};

/**
 * @brief Dense input supplies every output cell during the mapping pass.
 */
template <class A, class Out, class F>
inline void fill_gaps(Out &, F &, std::true_type) {}

/**
 * @brief Seeds all output coordinates with the image of structural zero.
 * @param out Dense output.
 * @param f Scalar mapping applied once to the input zero.
 */
template <class A, class Out, class F>
inline void fill_gaps(Out &out, F &f, std::false_type) {
  const typename Out::Value_Complex_Type value =
      f(typename A::Value_Complex_Type{});
  visit_stored<FillEntry>(out, value);
}

/**
 * @brief Maps a stored input directly to the corresponding output cell.
 */
struct MapEntry {
  /**
   * @brief Maps a stored input entry and writes the result at its logical
   * coordinates.
   *
   * @tparam A Source matrix type.
   * @tparam Out Destination matrix type.
   * @tparam F Unary scalar mapping.
   * @param p Logical coordinates and storage slot in the source.
   * @param a Input matrix.
   * @param[in,out] out Dense matrix receiving the mapped value.
   * @param f Function applied to the stored value.
   */
  template <class A, class Out, class F>
  static void apply(Position p, const A &a, Out &out, F &f) {
    const typename Out::Value_Complex_Type value = f(read_stored(a, p));
    write_stored(out, p, value);
  }

  /**
   * @brief Reads one stored value, applies f, and writes the result.
   */
  template <std::size_t Row, std::size_t Col, std::size_t Index, class A,
            class Out, class F>
  static void apply(const A &a, Out &out, F &f) {
    const typename Out::Value_Complex_Type value =
        f(read_stored<Row, Col, Index>(a));
    write_stored<Row, Col, Index>(out, value);
  }
};

/**
 * @brief Materializes an element-wise operation with a dense result.
 * @tparam R Result element type.
 * @param a Input matrix.
 * @param f Unary scalar function.
 * @return A dense matrix of the input shape.
 */
template <class R, class A, class F>
inline Matrix<DefDense, R, A::ROWS, A::COLS> map_dense(const A &a, F f) {
  Matrix<DefDense, R, A::ROWS, A::COLS> out;
  fill_gaps<A>(out, f, Is_Dense_Matrix<A>{});
  visit_stored<MapEntry>(a, out, f);
  return out;
}

/**
 * @brief Builds an infinity or NaN mask with the input storage pattern.
 * @tparam P Predicate that maps each structural zero to false.
 * @param a Input matrix.
 * @return An unsigned byte mask in the same storage format.
 */
template <Predicate P, class C, class T, std::size_t M, std::size_t N, class S>
inline Matrix<C, unsigned char, M, N, S>
classification_mask(const Matrix<C, T, M, N, S> &a) {
  Matrix<C, unsigned char, M, N, S> out;
  auto test = [](T x) { return static_cast<unsigned char>(classify<P>(x)); };
  visit_stored<MapEntry>(a, out, test);
  return out;
}

/**
 * @brief Applies the lower bound before the upper bound to ordered values.
 * @param value Scalar to clamp.
 * @param lower Lower bound.
 * @param upper Upper bound.
 * @return The clamped value, or upper when the bounds are reversed.
 */
template <class T> inline T apply_bounds(T value, T lower, T upper) {
  const T above_lower = value < lower ? lower : value;
  return above_lower > upper ? upper : above_lower;
}

} // namespace NumpyMathDetail

/**
 * @brief Tests a scalar for finiteness.
 * @tparam T Integer, floating-point or complex element type.
 * @param x Scalar to classify.
 * @return True for integers, signed zeros, subnormals and other finite values.
 * For a complex number both components must be finite.
 */
template <class T>
inline auto isfinite(const T &x)
    -> decltype(NumpyMathDetail::classify<NumpyMathDetail::Predicate::finite>(
        x)) {
  return NumpyMathDetail::classify<NumpyMathDetail::Predicate::finite>(x);
}

/**
 * @brief Tests a scalar for positive or negative infinity.
 * @tparam T Integer, floating-point or complex element type.
 * @param x Scalar to classify.
 * @return True if the value or either complex component is infinite.
 */
template <class T>
inline auto isinf(const T &x)
    -> decltype(NumpyMathDetail::classify<NumpyMathDetail::Predicate::infinite>(
        x)) {
  return NumpyMathDetail::classify<NumpyMathDetail::Predicate::infinite>(x);
}

/**
 * @brief Tests a scalar for a NaN encoding.
 * @tparam T Integer, floating-point or complex element type.
 * @param x Scalar to classify.
 * @return True if the value or either complex component is NaN.
 */
template <class T>
inline auto isnan(const T &x)
    -> decltype(NumpyMathDetail::classify<NumpyMathDetail::Predicate::nan>(x)) {
  return NumpyMathDetail::classify<NumpyMathDetail::Predicate::nan>(x);
}

/**
 * @brief Builds an element-wise finite mask.
 * @tparam C Dense, diagonal or sparse storage category.
 * @tparam T Input element type.
 * @tparam M Number of rows.
 * @tparam N Column extent encoded in the matrix type.
 * @tparam S Compile-time sparse pattern, when applicable.
 * @param a Input matrix to classify.
 * @return A same-shaped dense byte mask. Structural zeros have value one.
 */
template <class C, class T, std::size_t M, std::size_t N, class S>
inline auto isfinite(const Matrix<C, T, M, N, S> &a)
    -> Matrix<DefDense, unsigned char, M, Matrix<C, T, M, N, S>::COLS> {
  return NumpyMathDetail::map_dense<unsigned char>(
      a, [](T x) { return PythonNumpy::isfinite(x); });
}

/**
 * @brief Builds an element-wise infinity mask.
 * @tparam C Dense, diagonal or sparse storage category.
 * @tparam T Input element type.
 * @tparam M Number of rows.
 * @tparam N Column extent encoded in the matrix type.
 * @tparam S Compile-time sparse pattern, when applicable.
 * @param a Input matrix to classify.
 * @return A byte mask in the input storage format. Structural zeros remain
 * false.
 */
template <class C, class T, std::size_t M, std::size_t N, class S>
inline Matrix<C, unsigned char, M, N, S> isinf(const Matrix<C, T, M, N, S> &a) {
  return NumpyMathDetail::classification_mask<
      NumpyMathDetail::Predicate::infinite>(a);
}

/**
 * @brief Builds an element-wise NaN mask.
 * @tparam C Dense, diagonal or sparse storage category.
 * @tparam T Input element type.
 * @tparam M Number of rows.
 * @tparam N Column extent encoded in the matrix type.
 * @tparam S Compile-time sparse pattern, when applicable.
 * @param a Input matrix to classify.
 * @return A byte mask in the input storage format. Structural zeros remain
 * false.
 */
template <class C, class T, std::size_t M, std::size_t N, class S>
inline Matrix<C, unsigned char, M, N, S> isnan(const Matrix<C, T, M, N, S> &a) {
  return NumpyMathDetail::classification_mask<NumpyMathDetail::Predicate::nan>(
      a);
}

/* any and all */

namespace NumpyMathDetail {

/**
 * @brief Reduces a fixed range with short-circuit evaluation.
 *
 * Splitting by length lets both halves reuse the same instantiations at
 * different offsets. The second half is only read if the first half still
 * has the identity value.
 *
 * @tparam All True for logical AND, false for logical OR.
 * @tparam Count Number of elements in the range.
 * @tparam Leaf Whether the remaining range fits in one index pack.
 */
template <bool All, std::size_t Count,
          bool Leaf = (Count <= Base::Matrix::IndexRange::MAX_LEAF_SIZE)>
struct LogicalRange {
  /**
   * @brief Tests consecutive indices starting at first.
   * @param test Callable returning the truth value of an indexed element.
   * @param first Offset of the first element in the range.
   * @return The combined truth value of the range.
   */
  template <class F> static bool run(const F &test, std::size_t first = 0) {
    constexpr std::size_t half = Count / 2;
    const bool left = LogicalRange<All, half>::run(test, first);
    return left == All
               ? LogicalRange<All, Count - half>::run(test, first + half)
               : left;
  }
};

/** @brief Expands a short run of tests, starting with the empty identity. */
template <bool All, std::size_t Count> struct LogicalRange<All, Count, true> {
  /**
   * @brief Applies the predicate only until the answer is known.
   * @param test Predicate on an absolute element index.
   * @param first Index of the first element in the pack.
   * @return False for an empty OR, true for an empty AND.
   */
  template <class F, std::size_t... I>
  static bool
  evaluate(const F &test, std::size_t first,
           Base::Matrix::TemplatesOperation::SparseDetail::IndexPack<I...>) {
    bool result = All;
    const int ordered[] = {0, (result = All ? result && test(first + I)
                                            : result || test(first + I),
                               0)...};
    static_cast<void>(ordered);
    static_cast<void>(first);
    static_cast<void>(test);
    return result;
  }

  /** @brief Creates the bounded index pack for one range leaf. */
  template <class F> static bool run(const F &test, std::size_t first = 0) {
    using Pack =
        typename Base::Matrix::TemplatesOperation::SparseDetail::MakeIndexPack<
            Count>::type;
    return evaluate(test, first, Pack{});
  }
};

/**
 * @brief Reduces one column or row using the input's logical coordinates.
 * @tparam All Selects all instead of any.
 * @tparam Axis0 True for a column, false for a row.
 * @param a Input matrix.
 * @param slice Index of the column or row to test.
 * @return Logical reduction along the selected axis.
 */
template <bool All, bool Axis0, class A>
inline bool logical_slice(const A &a, std::size_t slice) {
  constexpr std::size_t length = Axis0 ? A::ROWS : A::COLS;
  return LogicalRange<All, length>::run([&](std::size_t i) {
    return nonzero_value(
        MatrixTraversal::read(a, Axis0 ? i : slice, Axis0 ? slice : i));
  });
}

/** @brief Both reductions on a single scalar return its truth value. */
template <bool All, class T>
inline auto logical_reduce(const T &x) -> decltype(nonzero_value(x)) {
  return nonzero_value(x);
}

/**
 * @brief Reduces the entire matrix in column order for contiguous dense reads.
 * @param a Input matrix or vector.
 * @return Logical reduction over all columns, including empty ones.
 */
template <bool All, class A>
inline auto logical_reduce(const A &a) -> decltype(A::COLS, bool()) {
  return LogicalRange<All, A::COLS>::run(
      [&](std::size_t col) { return logical_slice<All, true>(a, col); });
}

/**
 * @brief Tests a contiguous run of stored values.
 *
 * Passing the storage alone keeps the full sparsity pattern out of the
 * range templates, even for very large matrices.
 *
 * @tparam All True for logical AND, false for logical OR.
 * @tparam Count Number of consecutive values to test.
 * @param values Diagonal or CSR value storage.
 * @param first Offset of the first element.
 * @return Logical reduction of the stored values.
 */
template <bool All, std::size_t Count, class Values>
inline bool logical_values(const Values &values, std::size_t first = 0) {
  return LogicalRange<All, Count>::run(
      [&](std::size_t i) { return nonzero_value(values[i]); }, first);
}

/**
 * @brief Tests only the diagonal. Off-diagonal zeros make all false for M > 1.
 * @param a Diagonal input matrix.
 * @return Logical reduction over the full square matrix.
 */
template <bool All, class T, std::size_t M>
inline bool logical_reduce(const Matrix<DefDiag, T, M> &a) {
  return (!All || M <= 1) && logical_values<All, M>(a.matrix.data);
}

/**
 * @brief Tests contiguous CSR values, accounting for omitted zeros at compile
 * time.
 * @param a Sparse input matrix.
 * @return False immediately for all if any coordinate is missing.
 */
template <bool All, class T, std::size_t M, std::size_t N, class S>
inline bool logical_reduce(const Matrix<DefSparse, T, M, N, S> &a) {
  constexpr std::size_t count = Matrix<DefSparse, T, M, N, S>::NumberOfValues;
  // The CSR pattern has at most one slot per coordinate. Avoid M * N overflow.
  constexpr bool complete = N == 0 || count / N == M;
  return (!All || complete) && logical_values<All, count>(a.matrix.values);
}

/** @brief Retains the reduced axis as a singleton dimension. */
template <bool Axis0, class A>
using LogicalResult =
    Matrix<DefDense, bool, Axis0 ? 1 : A::ROWS, Axis0 ? A::COLS : 1>;

/**
 * @brief Evaluates each output slice independently with bounded index packs.
 * @param a Input matrix.
 * @return One truth value per column for axis 0 or per row for axis 1.
 */
template <bool All, bool Axis0, class A>
inline LogicalResult<Axis0, A> logical_axis(const A &a) {
  LogicalResult<Axis0, A> out;
  Base::Matrix::IndexRange::apply<Axis0 ? A::COLS : A::ROWS>(
      [&](std::size_t i) {
        MatrixTraversal::write(out, Axis0 ? 0 : i, Axis0 ? i : 0,
                               logical_slice<All, Axis0>(a, i));
      });
  return out;
}

/**
 * @brief Reduces a diagonal matrix using at most one stored value per slice.
 * @param a Diagonal matrix with implicit zeros outside its diagonal.
 * @return An all-false vector for all when M exceeds one, otherwise the
 * truth values of the diagonal entries.
 */
template <bool All, bool Axis0, class T, std::size_t M>
inline auto logical_axis(const Matrix<DefDiag, T, M> &a)
    -> LogicalResult<Axis0, Matrix<DefDiag, T, M>> {
  LogicalResult<Axis0, Matrix<DefDiag, T, M>> out;
  Base::Matrix::IndexRange::apply<M>([&](std::size_t i) {
    MatrixTraversal::write(out, Axis0 ? 0 : i, Axis0 ? i : 0,
                           (!All || M <= 1) && nonzero_value(a.matrix.data[i]));
  });
  return out;
}

/**
 * @brief Initializes the columns that contain no implicit zeros.
 * @tparam M Number of rows in the input matrix.
 * @tparam P CSR row pointers of the transposed sparsity pattern.
 * @param[out] out Row vector indicating which columns are fully stored.
 */
template <std::size_t M, class P, class Out>
inline void full_columns(Out &out) {
  Base::Matrix::IndexRange::apply<Out::COLS>([&](std::size_t col) {
    out.matrix.data[col][0] = P::list[col + 1] - P::list[col] == M;
  });
}

/** @brief Leaves the zero-initialized result unchanged for any or no columns.
 */
template <class S, class Out>
inline void seed_columns(Out &, std::false_type) {}

/**
 * @brief Gets column lengths from the pattern without transposing values.
 * @tparam S Input sparsity pattern.
 * @param[out] out Initial result for a column-wise all reduction.
 */
template <class S, class Out>
inline void seed_columns(Out &out, std::true_type) {
  using P = CSRPointersFromSparseAvailable<SparseAvailableTranspose<S>>;
  full_columns<S::number_of_rows, P>(out);
}

/**
 * @brief Updates column results in a single pass over the CSR values.
 * @tparam All True for logical AND, false for logical OR.
 * @tparam Count Number of stored values.
 * @tparam I CSR column indices.
 * @param values Stored entries, including explicit zeros.
 * @param[in,out] out One flag per column, initialized for implicit zeros.
 */
template <bool All, std::size_t Count, class I, class Values, class Out>
inline void logical_columns(const Values &values, Out &out) {
  Base::Matrix::IndexRange::apply<Count>([&](std::size_t slot) {
    auto &&value = out.matrix.data[I::list[slot]][0];
    value = All ? value && nonzero_value(values[slot])
                : value || nonzero_value(values[slot]);
  });
}

/**
 * @brief Tests complete CSR rows, skipping rows with an implicit zero.
 * @tparam N Column count and length of each complete row.
 * @param values Stored entries in row order.
 * @param first First stored position of the row.
 * @param count Number of entries in the row.
 * @return True if every logical value in the row is nonzero.
 */
template <std::size_t N, class Values>
inline bool logical_row(const Values &values, std::size_t first,
                        std::size_t count, std::true_type) {
  return count == N && logical_values<true, N>(values, first);
}

/**
 * @brief Searches a bounded CSR span for a nonzero value.
 * @tparam N Maximum number of entries in a row.
 * @param values Stored entries in row order.
 * @param first First stored position of the row.
 * @param count Number of entries in the row.
 * @return True if at least one stored value is nonzero.
 */
template <std::size_t N, class Values>
inline bool logical_row(const Values &values, std::size_t first,
                        std::size_t count, std::false_type) {
  bool result = false;
  Base::Matrix::IndexRange::apply_span<N>(first, count, [&](std::size_t i) {
    result = result || nonzero_value(values[i]);
  });
  return result;
}

/**
 * @brief Reduces each CSR row using its two adjacent row pointers.
 * @tparam P CSR row pointers.
 * @tparam N Number of columns in the logical matrix.
 * @param values Stored entries in row order.
 * @param[out] out Boolean column vector receiving the results.
 */
template <bool All, std::size_t N, class P, class Values, class Out>
inline void logical_rows(const Values &values, Out &out) {
  Base::Matrix::IndexRange::apply<Out::ROWS>([&](std::size_t row) {
    const auto first = P::list[row];
    out.matrix.data[0][row] =
        logical_row<N>(values, first, P::list[row + 1] - first,
                       std::integral_constant<bool, All>{});
  });
}

/** @brief Reduces CSR columns using only the output vector as workspace. */
template <bool All, bool Axis0, class T, std::size_t M, std::size_t N, class S>
inline auto logical_axis(const Matrix<DefSparse, T, M, N, S> &a) ->
    typename std::enable_if<Axis0, Matrix<DefDense, bool, 1, N>>::type {
  Matrix<DefDense, bool, 1, N> out;
  using Seed = std::integral_constant<bool, All && N != 0>;
  seed_columns<S>(out, Seed{});
  logical_columns<All, Matrix<DefSparse, T, M, N, S>::NumberOfValues,
                  CSRIndicesFromSparseAvailable<S>>(a.matrix.values, out);
  return out;
}

/** @brief Reduces CSR rows without looking up any column indices. */
template <bool All, bool Axis0, class T, std::size_t M, std::size_t N, class S>
inline auto logical_axis(const Matrix<DefSparse, T, M, N, S> &a) ->
    typename std::enable_if<!Axis0, Matrix<DefDense, bool, M, 1>>::type {
  Matrix<DefDense, bool, M, 1> out;
  logical_rows<All, N, CSRPointersFromSparseAvailable<S>>(a.matrix.values, out);
  return out;
}

} // namespace NumpyMathDetail

/**
 * @brief Tests whether at least one element is nonzero.
 * @param a Scalar, vector or matrix. NaNs and infinities count as nonzero.
 * @return True at the first nonzero value, or false for an empty input.
 */
template <class A>
inline auto any(const A &a)
    -> decltype(NumpyMathDetail::logical_reduce<false>(a)) {
  return NumpyMathDetail::logical_reduce<false>(a);
}

/**
 * @brief Tests whether every element is nonzero.
 * @param a Scalar, vector or matrix, including any implicit zeros.
 * @return False at the first zero, or true for an empty input.
 */
template <class A>
inline auto all(const A &a)
    -> decltype(NumpyMathDetail::logical_reduce<true>(a)) {
  return NumpyMathDetail::logical_reduce<true>(a);
}

/**
 * @brief Reduces each column with logical OR.
 * @param a Input matrix of shape M by N.
 * @return A 1 by N boolean row vector. Empty columns yield false.
 */
template <class A>
inline auto any_axis0(const A &a) -> NumpyMathDetail::LogicalResult<true, A> {
  return NumpyMathDetail::logical_axis<false, true>(a);
}

/**
 * @brief Reduces each row with logical OR.
 * @param a Input matrix of shape M by N.
 * @return An M by 1 boolean column vector. Empty rows yield false.
 */
template <class A>
inline auto any_axis1(const A &a) -> NumpyMathDetail::LogicalResult<false, A> {
  return NumpyMathDetail::logical_axis<false, false>(a);
}

/**
 * @brief Reduces each column with logical AND.
 * @param a Input matrix of shape M by N.
 * @return A 1 by N boolean row vector. Empty columns yield true.
 */
template <class A>
inline auto all_axis0(const A &a) -> NumpyMathDetail::LogicalResult<true, A> {
  return NumpyMathDetail::logical_axis<true, true>(a);
}

/**
 * @brief Reduces each row with logical AND.
 * @param a Input matrix of shape M by N.
 * @return An M by 1 boolean column vector. Empty rows yield true.
 */
template <class A>
inline auto all_axis1(const A &a) -> NumpyMathDetail::LogicalResult<false, A> {
  return NumpyMathDetail::logical_axis<true, false>(a);
}

/**
 * @brief Applies an inclusive lower bound followed by an inclusive upper bound.
 * @tparam T Real floating-point type.
 * @param value Scalar to clamp.
 * @param lower Lower bound.
 * @param upper Upper bound.
 * @return A NaN if any argument is NaN. Otherwise returns the clamped value,
 * which equals upper when the bounds are reversed.
 */
template <class T>
inline typename std::enable_if<std::is_floating_point<T>::value, T>::type
clip(T value, T lower, T upper) {
  if (PythonNumpy::isnan(value)) {
    return value;
  }
  if (PythonNumpy::isnan(lower)) {
    return lower;
  }
  if (PythonNumpy::isnan(upper)) {
    return upper;
  }
  return NumpyMathDetail::apply_bounds(value, lower, upper);
}

/**
 * @brief Clips an integer directly using the ordering of its type.
 * @tparam T Integral element type.
 * @param value Scalar to clamp.
 * @param lower Inclusive lower bound.
 * @param upper Inclusive upper bound.
 * @return The clamped integer, or upper if lower exceeds upper.
 */
template <class T>
inline typename std::enable_if<std::is_integral<T>::value, T>::type
clip(T value, T lower, T upper) {
  return NumpyMathDetail::apply_bounds(value, lower, upper);
}

/**
 * @brief Clips each logical matrix element between two scalar bounds.
 * @tparam C Dense, diagonal or sparse storage category.
 * @tparam T Input element type.
 * @tparam M Number of rows.
 * @tparam N Column extent encoded in the matrix type.
 * @tparam S Compile-time sparse pattern, when applicable.
 * @param a Input matrix of real or integral values.
 * @param lower Lower bound for each element.
 * @param upper Upper bound for each element.
 * @return A dense matrix of the input shape and value type. Structural zeros
 * are clipped using the same bounds as stored elements.
 */
template <class C, class T, std::size_t M, std::size_t N, class S>
inline auto clip(const Matrix<C, T, M, N, S> &a, T lower, T upper)
    -> Matrix<DefDense, T, M, Matrix<C, T, M, N, S>::COLS> {
  return NumpyMathDetail::map_dense<T>(
      a, [=](T x) { return PythonNumpy::clip(x, lower, upper); });
}

namespace NumpyMathDetail {

/**
 * @brief Computes the direction and output shape for a first difference.
 * @tparam A Input matrix.
 * @tparam Axis0 Selects differences down matrix rows.
 * A zero- or one-element vector yields a zero-row column vector.
 */
template <class A, bool Axis0> struct DiffShape {
  static constexpr bool down = A::COLS == 1 || (Axis0 && A::ROWS != 1);
  static constexpr bool empty =
      A::ROWS == 0 || A::COLS == 0 || (A::ROWS == 1 && A::COLS == 1);
  using Result = Matrix<DefDense, typename A::Value_Complex_Type,
                        empty ? 0 : (down ? A::ROWS - 1 : A::ROWS),
                        empty ? 1 : (down ? A::COLS : A::COLS - 1)>;
};

/**
 * @brief Subtracts adjacent input cells along the chosen axis.
 */
template <bool Down> struct DifferenceEntry {
  /**
   * @brief Writes the difference between adjacent logical cells to one output
   * entry.
   *
   * Down selects the next row when true and the next column otherwise. Missing
   * sparse entries are read as zero.
   *
   * @tparam Out Dense difference matrix type.
   * @tparam A Input matrix type.
   * @param p Output coordinate and starting coordinate in the input.
   * @param[in,out] out Destination for the difference.
   * @param a Matrix supplying the adjacent values.
   */
  template <class Out, class A>
  static void apply(Position p, Out &out, const A &a) {
    const auto next = MatrixTraversal::read(a, p.row + (Down ? 1 : 0),
                                            p.col + (Down ? 0 : 1));
    write_stored(out, p,
                 subtract(next, MatrixTraversal::read(a, p.row, p.col)));
  }

  /**
   * @brief Fills one dense output cell from two fixed logical coordinates.
   */
  template <std::size_t Row, std::size_t Col, std::size_t Index, class Out,
            class A>
  static void apply(Out &out, const A &a) {
    const auto next = value_at<Row + (Down ? 1 : 0), Col + (Down ? 0 : 1)>(a);
    out.template set<Row, Col>(subtract(next, value_at<Row, Col>(a)));
  }
};

/**
 * @brief Expands the first-difference calculation over the output shape.
 * @param a Input vector or matrix.
 * @return Dense matrix of adjacent differences.
 */
template <bool Axis0, class A>
inline typename DiffShape<A, Axis0>::Result difference(const A &a) {
  using Shape = DiffShape<A, Axis0>;
  typename Shape::Result result;
  using Result = typename Shape::Result;
  using Shared = MatrixTraversal::Share<Result, A, Result::ROWS, Result::COLS>;
  visit_stored_implement<DifferenceEntry<Shape::down>>(Shared{}, result, a);
  return result;
}

/**
 * @brief Specifies the direction of a cumulative sum.
 */
enum class SumAxis { flat, axis0, axis1 };

/**
 * @brief Selects the element type used for prefix sums.
 * @tparam T Input element type. Narrow signed or unsigned integers widen to
 * the corresponding platform index width. Real and complex types keep their
 * precision.
 */
template <class T> struct Accumulator {
  using PlatformInt =
      typename std::conditional<std::is_signed<T>::value ||
                                    std::is_same<T, bool>::value,
                                std::ptrdiff_t, std::size_t>::type;
  using Type = typename std::conditional<std::is_integral<T>::value &&
                                             sizeof(T) < sizeof(PlatformInt),
                                         PlatformInt, T>::type;
};

/**
 * @brief Determines the shape and accumulator type of a cumulative sum.
 * @tparam A Input matrix type.
 * @tparam Axis Flattened, column-wise or row-wise traversal.
 */
template <class A, SumAxis Axis> struct CumsumShape {
  using T = typename Accumulator<typename A::Value_Complex_Type>::Type;
  static constexpr bool flatten = Axis == SumAxis::flat && A::ROWS != 1;
  using Result = Matrix<DefDense, T, flatten ? A::ROWS * A::COLS : A::ROWS,
                        flatten ? 1 : A::COLS>;
};

/**
 * @brief Adds the current value to the preceding prefix on its scan line.
 * @tparam First Whether this cell begins a scan line.
 */
template <bool First> struct PrefixSum {
  /**
   * @brief Reads a previously computed output and performs one addition.
   * @param out Matrix containing the preceding prefix.
   * @param value Current input in the accumulator type.
   * @return The updated prefix.
   */
  template <std::size_t Previous, class Out>
  static typename Out::Value_Complex_Type
  compute(const Out &out, typename Out::Value_Complex_Type value) {
    return add(out.template get<Previous / Out::COLS, Previous % Out::COLS>(),
               value);
  }
};

/**
 * @brief Starts a new scan line, preserving the first value and its zero sign.
 */
template <> struct PrefixSum<true> {
  /**
   * @brief Returns the input directly, without reading a predecessor.
   * @param value Initial element in the accumulator type.
   * @return The first prefix on this scan line.
   */
  template <std::size_t Previous, class Out>
  static typename Out::Value_Complex_Type
  compute(const Out &, typename Out::Value_Complex_Type value) {
    return value;
  }
};

/**
 * @brief Defines the input, output and predecessor coordinates of a prefix.
 * @tparam Axis Cumulative sum traversal direction.
 */
template <SumAxis Axis> struct CumsumEntry {
  /**
   * @brief Computes one prefix in logical row-major order.
   * @tparam I Flat input and output index.
   * @param a Input matrix.
   * @param out Dense output containing earlier prefixes.
   */
  template <std::size_t I, class A, class Out>
  static void apply(const A &a, Out &out) {
    constexpr std::size_t row = I / A::COLS;
    constexpr std::size_t col = I % A::COLS;
    constexpr bool first = Axis == SumAxis::axis0   ? row == 0
                           : Axis == SumAxis::axis1 ? col == 0
                                                    : I == 0;
    constexpr std::size_t stride = Axis == SumAxis::axis0 ? A::COLS : 1;
    constexpr std::size_t previous = first ? I : I - stride;
    using T = typename Out::Value_Complex_Type;
    const T value = static_cast<T>(value_at<row, col>(a));
    out.template set<I / Out::COLS, I % Out::COLS>(
        PrefixSum<first>::template compute<previous>(out, value));
  }
};

/**
 * @brief Accumulates prefix sums using shared row-major traversal.
 *
 * The first cell of each selected axis starts a new sum. Subsequent cells read
 * the preceding prefix from the output.
 *
 * @tparam Axis Direction of accumulation, or flat for a row-major prefix.
 * @tparam A Input matrix type.
 * @tparam Out Dense result matrix type with the promoted accumulator type.
 * @param a Matrix supplying values, including structural zeros.
 * @param[out] out Dense destination for the prefix sums.
 */
template <SumAxis Axis, class A, class Out>
inline void cumulative_entries(const A &a, Out &out, std::true_type) {
  using T = typename Out::Value_Complex_Type;
  stored_positions(DefDense{}, a, [&](Position p) {
    const std::size_t i = p.slot;
    const T value = static_cast<T>(MatrixTraversal::read(a, p.row, p.col));
    const bool first = Axis == SumAxis::axis0   ? p.row == 0
                       : Axis == SumAxis::axis1 ? p.col == 0
                                                : i == 0;
    const std::size_t stride = Axis == SumAxis::axis0 ? A::COLS : 1;
    const std::size_t prev = first ? i : i - stride;
    out.matrix.data[i % Out::COLS][i / Out::COLS] =
        first ? value
              : add(static_cast<T>(
                        out.matrix.data[prev % Out::COLS][prev / Out::COLS]),
                    value);
  });
}
/**
 * @brief Expands prefix sums with one compile-time index per input cell.
 *
 * @tparam Axis Direction of accumulation, or flat for a row-major prefix.
 * @tparam A Input matrix type.
 * @tparam Out Dense result matrix type with the promoted accumulator type.
 * @param a Matrix supplying the summands.
 * @param[out] out Dense destination for the cumulative sums.
 */
template <SumAxis Axis, class A, class Out>
inline void cumulative_entries(const A &a, Out &out, std::false_type) {
  for_indices<A::ROWS * A::COLS, CumsumEntry<Axis>>(a, out);
}

/**
 * @brief Computes cumulative sums along the selected axis.
 *
 * @tparam Axis Direction of accumulation, or flat for a row-major prefix.
 * @tparam A Input matrix type.
 * @param a Input matrix.
 * @return Dense matrix of promoted prefix sums with the shape specified by
 *     CumsumShape.
 */
template <SumAxis Axis, class A>
inline typename CumsumShape<A, Axis>::Result cumulative_sum(const A &a) {
  typename CumsumShape<A, Axis>::Result result;
  cumulative_entries<Axis>(a, result,
                           MatrixTraversal::Share<A, A, A::ROWS, A::COLS>{});
  return result;
}

} // namespace NumpyMathDetail

/**
 * @brief Computes first differences along a vector or across matrix columns.
 * @tparam A Dense, diagonal or sparse input matrix type.
 * @param a Vector or matrix to process.
 * @return A dense matrix of the input element type with one fewer column, or a
 * vector shortened by one in its original direction. Lengths zero and one
 * produce an empty 0-by-1 result.
 */
template <class A>
inline auto diff(const A &a) ->
    typename NumpyMathDetail::DiffShape<A, false>::Result {
  return NumpyMathDetail::difference<false>(a);
}

/**
 * @brief Computes first differences down matrix rows or along a vector.
 * @tparam A Dense, diagonal or sparse input matrix type.
 * @param a Vector or matrix to process.
 * @return A dense matrix of the input element type with one fewer row. A vector
 * retains its direction, and a length of zero or one yields an empty 0-by-1
 * result.
 */
template <class A>
inline auto diff_axis0(const A &a) ->
    typename NumpyMathDetail::DiffShape<A, true>::Result {
  return NumpyMathDetail::difference<true>(a);
}

/**
 * @brief Computes inclusive prefix sums in logical row-major order.
 * @tparam A Dense, diagonal or sparse input matrix type.
 * @param a Vector or matrix to process.
 * @return A dense column vector for a matrix, or a dense vector in the original
 * direction for vector input. Empty input yields an empty result. Narrow
 * integers widen to the corresponding platform index width.
 */
template <class A>
inline auto cumsum(const A &a)
    -> decltype(NumpyMathDetail::cumulative_sum<NumpyMathDetail::SumAxis::flat>(
        a)) {
  return NumpyMathDetail::cumulative_sum<NumpyMathDetail::SumAxis::flat>(a);
}

/**
 * @brief Computes inclusive prefix sums down each column.
 * @tparam A Dense, diagonal or sparse input matrix type.
 * @param a Vector or matrix to process.
 * @return A dense matrix of the original shape, with an independent sum for
 * each column. The element type follows the promotion rule of cumsum.
 */
template <class A>
inline auto cumsum_axis0(const A &a)
    -> decltype(NumpyMathDetail::cumulative_sum<
                NumpyMathDetail::SumAxis::axis0>(a)) {
  return NumpyMathDetail::cumulative_sum<NumpyMathDetail::SumAxis::axis0>(a);
}

/**
 * @brief Computes inclusive prefix sums across each row.
 * @tparam A Dense, diagonal or sparse input matrix type.
 * @param a Vector or matrix to process.
 * @return A dense matrix of the original shape, with an independent sum for
 * each row. The element type follows the promotion rule of cumsum.
 */
template <class A>
inline auto cumsum_axis1(const A &a)
    -> decltype(NumpyMathDetail::cumulative_sum<
                NumpyMathDetail::SumAxis::axis1>(a)) {
  return NumpyMathDetail::cumulative_sum<NumpyMathDetail::SumAxis::axis1>(a);
}

/* Sorted vector lookup for interpolation and insertion positions */

namespace SortedVectorOperation {

/**
 * @brief Reads a value from a dense row vector.
 * @tparam Vector Dense vector type.
 * @param vector Input values.
 * @param index Logical vector index.
 * @return The element at the index, by value for boolean storage as well.
 */
template <typename Vector>
inline auto element(const Vector &vector, std::size_t index, std::true_type) ->
    typename Vector::Value_Complex_Type {
  return vector.matrix.data[index][0];
}

/**
 * @brief Reads a value from a dense column vector.
 * @tparam Vector Dense vector type.
 * @param vector Input values.
 * @param index Logical vector index.
 * @return The element at the index.
 */
template <typename Vector>
inline auto element(const Vector &vector, std::size_t index, std::false_type) ->
    typename Vector::Value_Complex_Type {
  return vector.matrix.data[0][index];
}

/**
 * @brief Reads a dense vector in its compile-time orientation.
 * @param vector Dense row or column vector.
 * @param index Zero-based index along the vector.
 */
template <typename Vector>
inline auto element(const Vector &vector, std::size_t index) ->
    typename Vector::Value_Complex_Type {
  return element(vector, index,
                 std::integral_constant<bool, Vector::ROWS == 1>{});
}

/**
 * @brief Bisects a half-open search interval with a fixed length.
 * @tparam Length Number of elements in the remaining interval.
 * @note Only the start index and the selected half depend on input data.
 * Instantiations for intervals of equal length share the same function.
 */
template <std::size_t Length> struct Interval {
  /**
   * @brief Searches the half containing the requested insertion position.
   * @tparam Sorted Dense vector type.
   * @tparam Order Comparison specialized for the query type and side.
   * @param sorted Ascending search values.
   * @param first Index of the first element in this interval.
   * @param order Prepared comparison for this query.
   * @return An insertion index in the closed range from first to first +
   * Length.
   */
  template <typename Sorted, typename Order>
  static std::size_t find(const Sorted &sorted, std::size_t first,
                          const Order &order) {
    constexpr std::size_t half = Length / 2;
    const std::size_t mid = first + half;
    const auto entry = element(sorted, mid);
    if (order(entry)) {
      return Interval<Length - half - 1>::find(sorted, mid + 1, order);
    }
    return Interval<half>::find(sorted, first, order);
  }
};

/** @brief Terminates bisection at an empty interval. */
template <> struct Interval<0> {
  /**
   * @brief Returns the insertion index without reading the input.
   * @tparam Sorted Dense vector type.
   * @tparam Order Comparison specialized for the query type and side.
   * @param first Only insertion index in the empty interval.
   * @return The index first.
   */
  template <typename Sorted, typename Order>
  static std::size_t find(const Sorted &, std::size_t first, const Order &) {
    return first;
  }
};

} // namespace SortedVectorOperation

/* One-dimensional linear interpolation */

namespace InterpOperation {

/** @brief Promotes a real sample to the interpolation precision. */
inline double sample_value(double value) { return value; }

/** @brief Promotes both components of a complex sample to double. */
template <typename T>
inline Complex<double> sample_value(const Complex<T> &value) {
  return Complex<double>(value.real, value.imag);
}

/**
 * @brief Interpolates one component between adjacent samples.
 * @note When an infinite coordinate or value makes the first expression
 * indeterminate, evaluate from the other endpoint, as NumPy does.
 */
inline double evaluate_slope(double x, double x0, double x1, double y0,
                             double y1, double slope) {
  const double result = y0 + slope * (x - x0);
  if (!PythonNumpy::isnan(result)) {
    return result;
  }
  const double from_right = y1 + slope * (x - x1);
  return PythonNumpy::isnan(from_right) && y0 == y1 ? y0 : from_right;
}

/** @brief Interpolates a real sample using the slope of its interval. */
inline double linear(double x, double x0, double x1, double y0, double y1) {
  return evaluate_slope(x, x0, x1, y0, y1, (y1 - y0) / (x1 - x0));
}

/** @brief Interpolates the real and imaginary sample components independently.
 */
inline Complex<double> linear(double x, double x0, double x1,
                              const Complex<double> &y0,
                              const Complex<double> &y1) {
  const double inverse_width = 1.0 / (x1 - x0);
  return Complex<double>(evaluate_slope(x, x0, x1, y0.real, y1.real,
                                        (y1.real - y0.real) * inverse_width),
                         evaluate_slope(x, x0, x1, y0.imag, y1.imag,
                                        (y1.imag - y0.imag) * inverse_width));
}

/**
 * @brief Evaluates a fixed-length sample table without copying either vector.
 * @tparam XP Dense row or column vector of increasing real coordinates.
 * @tparam FP Dense row or column vector of corresponding real or complex
 * values.
 */
template <typename XP, typename FP> struct Table {
  static constexpr std::size_t SIZE = XP::ROWS * XP::COLS;
  static_assert(Is_Dense_Matrix<XP>::value && Is_Dense_Matrix<FP>::value &&
                    (XP::ROWS == 1 || XP::COLS == 1) &&
                    (FP::ROWS == 1 || FP::COLS == 1),
                "interp requires dense row or column vectors for xp and fp.");
  static_assert(SIZE > 0 && SIZE == FP::ROWS * FP::COLS,
                "interp requires nonempty xp and fp of equal length.");
  static_assert(std::is_arithmetic<typename XP::Value_Complex_Type>::value,
                "interp requires real sample coordinates.");

  using Result =
      typename std::conditional<FP::IS_COMPLEX, Complex<double>, double>::type;
  const XP &xp;
  const FP &fp;

  /** @brief Returns the sole sample for every query, including NaN. */
  Result evaluate(double, std::true_type) const {
    return sample_value(fp.template get<0, 0>());
  }

  /** @brief Finds the enclosing interval or returns the nearest endpoint. */
  Result evaluate(double x, std::false_type) const {
    if (PythonNumpy::isnan(x)) {
      return Result(x);
    }
    const std::size_t right = SortedVectorOperation::Interval<SIZE>::find(
        xp, 0, [x](double coordinate) { return coordinate <= x; });
    if (right == 0) {
      return sample_value(fp.template get<0, 0>());
    }
    const std::size_t left = right - 1;
    const Result y0 = sample_value(SortedVectorOperation::element(fp, left));
    if (right == SIZE) {
      return y0;
    }
    const double x0 = SortedVectorOperation::element(xp, left);
    if (x == x0) {
      return y0;
    }
    return linear(x, x0, SortedVectorOperation::element(xp, right), y0,
                  sample_value(SortedVectorOperation::element(fp, right)));
  }

  /** @brief Selects the calculation from the fixed number of samples. */
  Result operator()(double x) const {
    return evaluate(x, std::integral_constant<bool, SIZE == 1>{});
  }
};

} // namespace InterpOperation

/**
 * @brief Evaluates the one-dimensional piecewise-linear interpolant at x.
 * @param x Real query coordinate.
 * @param xp Nonempty dense vector of strictly increasing real coordinates.
 * @param fp Dense vector of corresponding sample values, in either orientation.
 * @return A double or Complex<double>. Queries outside the sample range
 * return the corresponding endpoint value.
 */
template <typename XP, typename FP>
inline auto interp(double x, const XP &xp, const FP &fp) ->
    typename InterpOperation::Table<XP, FP>::Result {
  return InterpOperation::Table<XP, FP>{xp, fp}(x);
}

/**
 * @brief Interpolates every coordinate in a real dense, diagonal or sparse
 * matrix.
 * @param x Query coordinates. Structural zeros are evaluated at zero.
 * @param xp Nonempty dense vector of strictly increasing real coordinates.
 * @param fp Dense vector of corresponding real or complex sample values.
 * @return A dense matrix with the shape of x and the scalar interp result type.
 */
template <typename C, typename T, std::size_t M, std::size_t N, typename S,
          typename XP, typename FP>
inline auto interp(const Matrix<C, T, M, N, S> &x, const XP &xp, const FP &fp)
    -> Matrix<DefDense, typename InterpOperation::Table<XP, FP>::Result, M,
              Matrix<C, T, M, N, S>::COLS> {
  static_assert(std::is_arithmetic<T>::value,
                "interp requires real query coordinates.");
  using Table = InterpOperation::Table<XP, FP>;
  return NumpyMathDetail::map_dense<typename Table::Result>(x, Table{xp, fp});
}

/* One-dimensional convolution */

/**
 * @brief Computes the full convolution of two dense matrices.
 *
 * @tparam T The type of the elements in the input matrices.
 * @tparam M The number of rows in the first dense input matrix.
 * @tparam N The number of columns in the first dense input matrix.
 * @tparam P The number of rows in the second dense input matrix.
 * @tparam Q The number of columns in the second dense input matrix.
 * @param a The first dense input matrix.
 * @param b The second dense input matrix.
 * @return A dense vector of length L1 + L2 - 1, oriented like a.
 *         L1 and L2 are the lengths of a and b, respectively.
 */
template <typename T, std::size_t M, std::size_t N, std::size_t P,
          std::size_t Q>
inline auto convolve_full(const Matrix<DefDense, T, M, N> &a,
                          const Matrix<DefDense, T, P, Q> &b)
    -> Matrix<DefDense, T, (M == 1 ? 1 : M + P - 1), (M == 1 ? N + Q - 1 : 1)> {

  return Matrix<DefDense, T, (M == 1 ? 1 : M + P - 1),
                (M == 1 ? N + Q - 1 : 1)>(
      Base::Matrix::convolve_full(a.matrix, b.matrix));
}

/**
 * @brief Computes the full convolution of a dense matrix with a sparse matrix.
 *
 * @tparam T The type of the elements in the input matrices.
 * @tparam M The number of rows in the dense input matrix.
 * @tparam N The number of columns in the dense input matrix.
 * @tparam P The number of rows in the sparse input matrix.
 * @tparam Q The number of columns in the sparse input matrix.
 * @tparam SparseAvailableB The type indicating the sparsity pattern of the
 * sparse input matrix.
 * @param a The dense input matrix.
 * @param b The sparse input matrix.
 * @return A dense vector of length L1 + L2 - 1, oriented like a.
 *         L1 and L2 are the lengths of a and b, respectively.
 */
template <typename T, std::size_t M, std::size_t N, std::size_t P,
          std::size_t Q, typename SparseAvailableB>
inline auto convolve_full(const Matrix<DefDense, T, M, N> &a,
                          const Matrix<DefSparse, T, P, Q, SparseAvailableB> &b)
    -> Matrix<DefDense, T, (M == 1 ? 1 : M + P - 1), (M == 1 ? N + Q - 1 : 1)> {

  return Matrix<DefDense, T, (M == 1 ? 1 : M + P - 1),
                (M == 1 ? N + Q - 1 : 1)>(
      Base::Matrix::convolve_full(a.matrix, b.matrix));
}

/**
 * @brief Computes the full convolution of a sparse matrix with a dense matrix.
 *
 * @tparam T The type of the elements in the input matrices.
 * @tparam M The number of rows in the sparse input matrix.
 * @tparam N The number of columns in the sparse input matrix.
 * @tparam SparseAvailableA The type indicating the sparsity pattern of the
 * sparse input matrix.
 * @tparam P The number of rows in the dense input matrix.
 * @tparam Q The number of columns in the dense input matrix.
 * @param a The sparse input matrix.
 * @param b The dense input matrix.
 * @return A dense vector of length L1 + L2 - 1, oriented like a.
 *         L1 and L2 are the lengths of a and b, respectively.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailableA,
          std::size_t P, std::size_t Q>
inline auto convolve_full(const Matrix<DefSparse, T, M, N, SparseAvailableA> &a,
                          const Matrix<DefDense, T, P, Q> &b)
    -> Matrix<DefDense, T, (M == 1 ? 1 : M + P - 1), (M == 1 ? N + Q - 1 : 1)> {

  return Matrix<DefDense, T, (M == 1 ? 1 : M + P - 1),
                (M == 1 ? N + Q - 1 : 1)>(
      Base::Matrix::convolve_full(a.matrix, b.matrix));
}

/**
 * @brief Computes the full convolution of two sparse matrices.
 *
 * @tparam T The type of the elements in the input matrices.
 * @tparam M The number of rows in the first sparse input matrix.
 * @tparam N The number of columns in the first sparse input matrix.
 * @tparam SparseAvailableA The type indicating the sparsity pattern of the
 * first sparse input matrix.
 * @tparam P The number of rows in the second sparse input matrix.
 * @tparam Q The number of columns in the second sparse input matrix.
 * @tparam SparseAvailableB The type indicating the sparsity pattern of the
 * second sparse input matrix.
 * @param a The first sparse input matrix.
 * @param b The second sparse input matrix.
 * @return A dense vector of length L1 + L2 - 1, oriented like a.
 *         L1 and L2 are the lengths of a and b, respectively.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailableA,
          std::size_t P, std::size_t Q, typename SparseAvailableB>
inline auto convolve_full(const Matrix<DefSparse, T, M, N, SparseAvailableA> &a,
                          const Matrix<DefSparse, T, P, Q, SparseAvailableB> &b)
    -> Matrix<DefDense, T, (M == 1 ? 1 : M + P - 1), (M == 1 ? N + Q - 1 : 1)> {

  return Matrix<DefDense, T, (M == 1 ? 1 : M + P - 1),
                (M == 1 ? N + Q - 1 : 1)>(
      Base::Matrix::convolve_full(a.matrix, b.matrix));
}

/**
 * @brief Computes the same convolution of two dense matrices.
 *
 * @tparam T The type of the elements in the input matrices.
 * @tparam M The number of rows in the first dense input matrix.
 * @tparam N The number of columns in the first dense input matrix.
 * @tparam P The number of rows in the second dense input matrix.
 * @tparam Q The number of columns in the second dense input matrix.
 * @param a The first dense input matrix.
 * @param b The second dense input matrix.
 * @return A dense vector of length max(L1, L2), oriented like a.
 *         L1 and L2 are the lengths of a and b, respectively.
 */
template <typename T, std::size_t M, std::size_t N, std::size_t P,
          std::size_t Q>
inline auto convolve_same(const Matrix<DefDense, T, M, N> &a,
                          const Matrix<DefDense, T, P, Q> &b)
    -> Matrix<DefDense, T, (M == 1 ? 1 : (M > P ? M : P)),
              (M == 1 ? (N > Q ? N : Q) : 1)> {

  return Matrix<DefDense, T, (M == 1 ? 1 : (M > P ? M : P)),
                (M == 1 ? (N > Q ? N : Q) : 1)>(
      Base::Matrix::convolve_same(a.matrix, b.matrix));
}

/**
 * @brief Computes the same convolution of a dense matrix with a sparse matrix.
 *
 * @tparam T The type of the elements in the input matrices.
 * @tparam M The number of rows in the dense input matrix.
 * @tparam N The number of columns in the dense input matrix.
 * @tparam P The number of rows in the sparse input matrix.
 * @tparam Q The number of columns in the sparse input matrix.
 * @tparam SparseAvailableB The type indicating the sparsity pattern of the
 * sparse input matrix.
 * @param a The dense input matrix.
 * @param b The sparse input matrix.
 * @return A dense vector of length max(L1, L2), oriented like a.
 *         L1 and L2 are the lengths of a and b, respectively.
 */
template <typename T, std::size_t M, std::size_t N, std::size_t P,
          std::size_t Q, typename SparseAvailableB>
inline auto convolve_same(const Matrix<DefDense, T, M, N> &a,
                          const Matrix<DefSparse, T, P, Q, SparseAvailableB> &b)
    -> Matrix<DefDense, T, (M == 1 ? 1 : (M > P ? M : P)),
              (M == 1 ? (N > Q ? N : Q) : 1)> {

  return Matrix<DefDense, T, (M == 1 ? 1 : (M > P ? M : P)),
                (M == 1 ? (N > Q ? N : Q) : 1)>(
      Base::Matrix::convolve_same(a.matrix, b.matrix));
}

/**
 * @brief Computes the same convolution of a sparse matrix with a dense matrix.
 *
 * @tparam T The type of the elements in the input matrices.
 * @tparam M The number of rows in the sparse input matrix.
 * @tparam N The number of columns in the sparse input matrix.
 * @tparam SparseAvailableA The type indicating the sparsity pattern of the
 * sparse input matrix.
 * @tparam P The number of rows in the dense input matrix.
 * @tparam Q The number of columns in the dense input matrix.
 * @param a The sparse input matrix.
 * @param b The dense input matrix.
 * @return A dense vector of length max(L1, L2), oriented like a.
 *         L1 and L2 are the lengths of a and b, respectively.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailableA,
          std::size_t P, std::size_t Q>
inline auto convolve_same(const Matrix<DefSparse, T, M, N, SparseAvailableA> &a,
                          const Matrix<DefDense, T, P, Q> &b)
    -> Matrix<DefDense, T, (M == 1 ? 1 : (M > P ? M : P)),
              (M == 1 ? (N > Q ? N : Q) : 1)> {

  return Matrix<DefDense, T, (M == 1 ? 1 : (M > P ? M : P)),
                (M == 1 ? (N > Q ? N : Q) : 1)>(
      Base::Matrix::convolve_same(a.matrix, b.matrix));
}

/**
 * @brief Computes the same convolution of two sparse matrices.
 *
 * @tparam T The type of the elements in the input matrices.
 * @tparam M The number of rows in the first sparse input matrix.
 * @tparam N The number of columns in the first sparse input matrix.
 * @tparam SparseAvailableA The type indicating the sparsity pattern of the
 * first sparse input matrix.
 * @tparam P The number of rows in the second sparse input matrix.
 * @tparam Q The number of columns in the second sparse input matrix.
 * @tparam SparseAvailableB The type indicating the sparsity pattern of the
 * second sparse input matrix.
 * @param a The first sparse input matrix.
 * @param b The second sparse input matrix.
 * @return A dense vector of length max(L1, L2), oriented like a.
 *         L1 and L2 are the lengths of a and b, respectively.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailableA,
          std::size_t P, std::size_t Q, typename SparseAvailableB>
inline auto convolve_same(const Matrix<DefSparse, T, M, N, SparseAvailableA> &a,
                          const Matrix<DefSparse, T, P, Q, SparseAvailableB> &b)
    -> Matrix<DefDense, T, (M == 1 ? 1 : (M > P ? M : P)),
              (M == 1 ? (N > Q ? N : Q) : 1)> {

  return Matrix<DefDense, T, (M == 1 ? 1 : (M > P ? M : P)),
                (M == 1 ? (N > Q ? N : Q) : 1)>(
      Base::Matrix::convolve_same(a.matrix, b.matrix));
}

/**
 * @brief Computes the valid convolution of two dense matrices.
 *
 * @tparam T The type of the elements in the input matrices.
 * @tparam M The number of rows in the first dense input matrix.
 * @tparam N The number of columns in the first dense input matrix.
 * @tparam P The number of rows in the second dense input matrix.
 * @tparam Q The number of columns in the second dense input matrix.
 * @param a The first dense input matrix.
 * @param b The second dense input matrix.
 * @return A dense vector of length max(L1, L2) - min(L1, L2) + 1, oriented like
 * a. L1 and L2 are the lengths of a and b, respectively.
 */
template <typename T, std::size_t M, std::size_t N, std::size_t P,
          std::size_t Q>
inline auto convolve_valid(const Matrix<DefDense, T, M, N> &a,
                           const Matrix<DefDense, T, P, Q> &b)
    -> Matrix<DefDense, T, (M == 1 ? 1 : (M > P ? M - P + 1 : P - M + 1)),
              (M == 1 ? (N > Q ? N - Q + 1 : Q - N + 1) : 1)> {

  return Matrix<DefDense, T, (M == 1 ? 1 : (M > P ? M - P + 1 : P - M + 1)),
                (M == 1 ? (N > Q ? N - Q + 1 : Q - N + 1) : 1)>(
      Base::Matrix::convolve_valid(a.matrix, b.matrix));
}

/**
 * @brief Computes the valid convolution of a dense matrix with a sparse matrix.
 *
 * @tparam T The type of the elements in the input matrices.
 * @tparam M The number of rows in the dense input matrix.
 * @tparam N The number of columns in the dense input matrix.
 * @tparam P The number of rows in the sparse input matrix.
 * @tparam Q The number of columns in the sparse input matrix.
 * @tparam SparseAvailableB The type indicating the sparsity pattern of the
 * sparse input matrix.
 * @param a The dense input matrix.
 * @param b The sparse input matrix.
 * @return A dense vector of length max(L1, L2) - min(L1, L2) + 1, oriented like
 * a. L1 and L2 are the lengths of a and b, respectively.
 */
template <typename T, std::size_t M, std::size_t N, std::size_t P,
          std::size_t Q, typename SparseAvailableB>
inline auto
convolve_valid(const Matrix<DefDense, T, M, N> &a,
               const Matrix<DefSparse, T, P, Q, SparseAvailableB> &b)
    -> Matrix<DefDense, T, (M == 1 ? 1 : (M > P ? M - P + 1 : P - M + 1)),
              (M == 1 ? (N > Q ? N - Q + 1 : Q - N + 1) : 1)> {

  return Matrix<DefDense, T, (M == 1 ? 1 : (M > P ? M - P + 1 : P - M + 1)),
                (M == 1 ? (N > Q ? N - Q + 1 : Q - N + 1) : 1)>(
      Base::Matrix::convolve_valid(a.matrix, b.matrix));
}

/**
 * @brief Computes the valid convolution of a sparse matrix with a dense matrix.
 *
 * @tparam T The type of the elements in the input matrices.
 * @tparam M The number of rows in the sparse input matrix.
 * @tparam N The number of columns in the sparse input matrix.
 * @tparam SparseAvailableA The type indicating the sparsity pattern of the
 * sparse input matrix.
 * @tparam P The number of rows in the dense input matrix.
 * @tparam Q The number of columns in the dense input matrix.
 * @param a The sparse input matrix.
 * @param b The dense input matrix.
 * @return A dense vector of length max(L1, L2) - min(L1, L2) + 1, oriented like
 * a. L1 and L2 are the lengths of a and b, respectively.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailableA,
          std::size_t P, std::size_t Q>
inline auto
convolve_valid(const Matrix<DefSparse, T, M, N, SparseAvailableA> &a,
               const Matrix<DefDense, T, P, Q> &b)
    -> Matrix<DefDense, T, (M == 1 ? 1 : (M > P ? M - P + 1 : P - M + 1)),
              (M == 1 ? (N > Q ? N - Q + 1 : Q - N + 1) : 1)> {

  return Matrix<DefDense, T, (M == 1 ? 1 : (M > P ? M - P + 1 : P - M + 1)),
                (M == 1 ? (N > Q ? N - Q + 1 : Q - N + 1) : 1)>(
      Base::Matrix::convolve_valid(a.matrix, b.matrix));
}

/**
 * @brief Computes the valid convolution of two sparse matrices.
 *
 * @tparam T The type of the elements in the sparse input matrices.
 * @tparam M The number of rows in the first sparse input matrix.
 * @tparam N The number of columns in the first sparse input matrix.
 * @tparam SparseAvailableA The type indicating the sparsity pattern of the
 * first sparse input matrix.
 * @tparam P The number of rows in the second sparse input matrix.
 * @tparam Q The number of columns in the second sparse input matrix.
 * @tparam SparseAvailableB The type indicating the sparsity pattern of the
 * second sparse input matrix.
 * @param a The first sparse input matrix.
 * @param b The second sparse input matrix.
 * @return A dense vector of length max(L1, L2) - min(L1, L2) + 1, oriented like
 * a. L1 and L2 are the lengths of a and b, respectively.
 */
template <typename T, std::size_t M, std::size_t N, typename SparseAvailableA,
          std::size_t P, std::size_t Q, typename SparseAvailableB>
inline auto
convolve_valid(const Matrix<DefSparse, T, M, N, SparseAvailableA> &a,
               const Matrix<DefSparse, T, P, Q, SparseAvailableB> &b)
    -> Matrix<DefDense, T, (M == 1 ? 1 : (M > P ? M - P + 1 : P - M + 1)),
              (M == 1 ? (N > Q ? N - Q + 1 : Q - N + 1) : 1)> {

  return Matrix<DefDense, T, (M == 1 ? 1 : (M > P ? M - P + 1 : P - M + 1)),
                (M == 1 ? (N > Q ? N - Q + 1 : Q - N + 1) : 1)>(
      Base::Matrix::convolve_valid(a.matrix, b.matrix));
}

} // namespace PythonNumpy

#endif // PYTHON_NUMPY_MATH_HPP_
