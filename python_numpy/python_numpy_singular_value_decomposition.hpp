/**
 * @file python_numpy_singular_value_decomposition.hpp
 * @brief Reduced singular value decomposition for real and complex matrices.
 *
 * The solver exposes the factors of numpy.linalg.svd(A, full_matrices=False)
 * or computes only the singular values. The input type selects the dense,
 * diagonal or compiled sparse algorithm at compile time.
 */
#ifndef PYTHON_NUMPY_SINGULAR_VALUE_DECOMPOSITION_HPP_
#define PYTHON_NUMPY_SINGULAR_VALUE_DECOMPOSITION_HPP_

#include "base_matrix.hpp"
#include "python_numpy_base.hpp"

#include <array>
#include <cstddef>
#include <type_traits>

namespace PythonNumpy {

using SVDStatus = Base::Matrix::SVDStatus;
/** @brief Compile-time sweep options for dense, diagonal and CSR inputs. */
using SVDMode = Base::Matrix::SVDMode;

namespace LinalgSVD_Operation {

/**
 * @brief Selects the one-sided Jacobi solver for dense matrices.
 *
 * @tparam A_Type Unqualified input matrix type.
 * @tparam ComputeVectors Whether to form the left and right singular vectors.
 * @tparam MaxSweeps Upper bound on the number of Jacobi sweeps.
 * @tparam WorkT Floating-point type for intermediate values.
 * @tparam Bits Number of extraction steps for square roots.
 * @tparam Mode Requested traversal for this solver.
 * @tparam Storage Matrix storage tag used to select the implementation.
 */
template <typename A_Type, bool ComputeVectors, std::size_t MaxSweeps,
          typename WorkT, int Bits, SVDMode Mode,
          typename Storage = typename A_Type::Matrix_Type>
struct Factorization {
  using Type = Base::Matrix::SingularValueDecomposition<
      typename A_Type::Value_Complex_Type, A_Type::ROWS, A_Type::COLS,
      ComputeVectors, MaxSweeps, WorkT, Bits, Mode>;
};

/** @brief Orders the absolute diagonal entries without Jacobi rotations. */
template <typename A_Type, bool ComputeVectors, std::size_t MaxSweeps,
          typename WorkT, int Bits, SVDMode Mode>
struct Factorization<A_Type, ComputeVectors, MaxSweeps, WorkT, Bits, Mode,
                     DefDiag> {
  static_assert(Mode == SVDMode::Automatic || Mode == SVDMode::Diagonal,
                "Diagonal SVD supports only Automatic or Diagonal.");
  using Type = Base::Matrix::DiagonalSVD<typename A_Type::Value_Complex_Type,
                                         A_Type::ROWS, ComputeVectors,
                                         MaxSweeps, WorkT, Bits>;
};

/** @brief Preserves the compile-time CSR pattern for sparse Jacobi sweeps. */
template <typename A_Type, bool ComputeVectors, std::size_t MaxSweeps,
          typename WorkT, int Bits, SVDMode Mode>
struct Factorization<A_Type, ComputeVectors, MaxSweeps, WorkT, Bits, Mode,
                     DefSparse> {
  using Type =
      Base::Matrix::CompiledSparseSVD<decltype(A_Type::matrix), ComputeVectors,
                                      MaxSweeps, WorkT, Bits, Mode>;
};

} // namespace LinalgSVD_Operation

/**
 * @brief Factors A into U * S * Vh with K = min(rows, columns).
 *
 * The solver owns its workspace and can be reused for inputs of the same
 * type. Check is_valid() before using a result. The factor getters write
 * zeros before the first successful solve and after an unsuccessful solve.
 *
 * @tparam A_Type Real or complex dense, diagonal or compiled sparse matrix.
 * @tparam ComputeVectors Set to false to omit U and Vt and their getters.
 * @tparam MaxSweeps Maximum number of cyclic Jacobi sweeps.
 * @tparam WorkT Internal component precision. Singular values are real.
 * @tparam Bits Extraction count passed to Base::Math::sqrt_extraction.
 * @tparam Mode Optional traversal override. Automatic preserves the configured
 * selection for the input shape and storage.
 */
template <typename A_Type, bool ComputeVectors = true,
          std::size_t MaxSweeps = 32, typename WorkT = double,
          int Bits = Base::Matrix::SVDDetail::DefaultBits<WorkT>::value,
          SVDMode Mode = SVDMode::Automatic>
class LinalgSolverSVD {
public:
  /* Type */
  using Input_Type = typename std::decay<A_Type>::type;
  using Value_Type = typename Input_Type::Value_Type;
  using Value_Complex_Type = typename Input_Type::Value_Complex_Type;
  using SparseAvailable_Type = typename Input_Type::SparseAvailable_Type;
  static constexpr bool IS_COMPLEX = Input_Type::IS_COMPLEX;
  static_assert(std::is_same<Value_Type, float>::value ||
                    std::is_same<Value_Type, double>::value,
                "SVD requires float or double components.");

  static constexpr std::size_t ROWS = Input_Type::ROWS;
  static constexpr std::size_t COLS = Input_Type::COLS;
  static constexpr std::size_t K = ROWS < COLS ? ROWS : COLS;
  static_assert(K > 0, "SVD requires positive matrix dimensions.");

  using Decomposition_Type = typename LinalgSVD_Operation::Factorization<
      Input_Type, ComputeVectors, MaxSweeps, WorkT, Bits, Mode>::Type;
  using U_Type = Matrix<DefDense, Value_Complex_Type, ROWS, K>;
  using S_Type = Matrix<DefDiag, Value_Type, K>;
  using Vt_Type = Matrix<DefDense, Value_Complex_Type, K, COLS>;
  using Vh_Type = Vt_Type;
  using SingularValues_Type = Matrix<DefDense, Value_Type, K, 1>;

  /**
   * @brief Replaces the previous decomposition without modifying A.
   * @param A Matrix matching the solver's dimensions and storage pattern.
   */
  template <typename Input>
  inline typename std::enable_if<std::is_same<Input, Input_Type>::value>::type
  solve(const Input &A) {
    this->SVD_decomposer_.solve(A.matrix);
  }

  /** @brief Returns true when the most recent decomposition succeeded. */
  inline bool is_valid() const { return this->SVD_decomposer_.is_valid(); }

  /** @brief Returns the termination reason or NotComputed before solve. */
  inline SVDStatus status() const { return this->SVD_decomposer_.status(); }

  /** @brief Returns the number of Jacobi sweeps performed by the last solve. */
  inline std::size_t sweeps() const { return this->SVD_decomposer_.sweeps(); }

  /** @brief Counts singular values above the input-precision rank threshold. */
  inline std::size_t numerical_rank() const {
    return this->SVD_decomposer_.numerical_rank();
  }

  /** @brief Writes the K left singular vectors into the columns of out. */
  template <bool Enabled = ComputeVectors>
  inline typename std::enable_if<Enabled && ComputeVectors>::type
  get_U(U_Type &out) const {
    this->SVD_decomposer_.get_U(out.matrix);
  }

  /** @brief Returns the ROWS by K matrix of left singular vectors. */
  template <bool Enabled = ComputeVectors>
  inline typename std::enable_if<Enabled && ComputeVectors, U_Type>::type
  get_U() const {
    U_Type result;
    this->get_U(result);
    return result;
  }

  /** @brief Writes the descending singular values into a diagonal matrix. */
  inline void get_S(S_Type &out) const {
    this->SVD_decomposer_.get_S(out.matrix);
  }

  /** @brief Returns the K by K diagonal factor for U * S * Vt. */
  inline S_Type get_S() const {
    S_Type result;
    this->get_S(result);
    return result;
  }

  /** @brief Writes the conjugated right singular vectors into the rows of out.
   */
  template <bool Enabled = ComputeVectors>
  inline typename std::enable_if<Enabled && ComputeVectors>::type
  get_Vt(Vt_Type &out) const {
    this->SVD_decomposer_.get_Vt(out.matrix);
  }

  /** @brief Returns V^H for complex input and V^T for real input. */
  template <bool Enabled = ComputeVectors>
  inline typename std::enable_if<Enabled && ComputeVectors, Vt_Type>::type
  get_Vt() const {
    Vt_Type result;
    this->get_Vt(result);
    return result;
  }

  /** @brief Writes the reduced adjoint right factor into existing storage. */
  template <bool Enabled = ComputeVectors>
  inline typename std::enable_if<Enabled && ComputeVectors>::type
  get_Vh(Vh_Type &out) const {
    this->get_Vt(out);
  }

  /** @brief Returns the Vh factor of numpy.linalg.svd, also called Vt here. */
  template <bool Enabled = ComputeVectors>
  inline typename std::enable_if<Enabled && ComputeVectors, Vh_Type>::type
  get_Vh() const {
    return this->get_Vt();
  }

  /** @brief Writes all K singular values into an existing column vector. */
  inline void get_singular_values(SingularValues_Type &out) const {
    this->SVD_decomposer_.get_singular_values(out.matrix);
  }

  /** @brief Writes the sorted spectrum to a fixed array even in vector mode. */
  inline void get_singular_values(std::array<Value_Type, K> &out) const {
    this->SVD_decomposer_.get_singular_values(out);
  }

  /** @brief Returns the descending singular values as a K by 1 matrix. */
  inline SingularValues_Type get_singular_values() const {
    SingularValues_Type result;
    this->get_singular_values(result);
    return result;
  }

private:
  Decomposition_Type SVD_decomposer_;
};

/**
 * @brief Creates a reusable reduced SVD solver for matrices of type A_Type.
 * @tparam Mode Optional traversal after the existing precision arguments.
 * @return A solver with the requested vector, sweep and precision settings.
 */
template <typename A_Type, bool ComputeVectors = true,
          std::size_t MaxSweeps = 32, typename WorkT = double,
          int Bits = Base::Matrix::SVDDetail::DefaultBits<WorkT>::value,
          SVDMode Mode = SVDMode::Automatic>
inline LinalgSolverSVD<A_Type, ComputeVectors, MaxSweeps, WorkT, Bits, Mode>
make_LinalgSolverSVD() {
  return {};
}

/**
 * @brief Selects the traversal directly after the matrix type, as for LU.
 *
 * @tparam Mode Explicit scoped enum, distinct from the ComputeVectors flag.
 * @return A solver with the remaining options in their original order.
 */
template <typename A_Type, SVDMode Mode, bool ComputeVectors = true,
          std::size_t MaxSweeps = 32, typename WorkT = double,
          int Bits = Base::Matrix::SVDDetail::DefaultBits<WorkT>::value>
inline LinalgSolverSVD<A_Type, ComputeVectors, MaxSweeps, WorkT, Bits, Mode>
make_LinalgSolverSVD() {
  return {};
}

/** @brief Solver type corresponding to make_LinalgSolverSVD. */
template <typename A_Type, bool ComputeVectors = true,
          std::size_t MaxSweeps = 32, typename WorkT = double,
          int Bits = Base::Matrix::SVDDetail::DefaultBits<WorkT>::value,
          SVDMode Mode = SVDMode::Automatic>
using LinalgSolverSVD_Type =
    LinalgSolverSVD<A_Type, ComputeVectors, MaxSweeps, WorkT, Bits, Mode>;

} // namespace PythonNumpy

#endif // PYTHON_NUMPY_SINGULAR_VALUE_DECOMPOSITION_HPP_
