/**
 * @file base_matrix_matrix.hpp
 * @brief Provides a generic, fixed-size or dynamic matrix class and a suite of
 * matrix operations for numerical computing.
 *
 * This header defines the Base::Matrix::Matrix class template, which supports
 * both static (std::array) and dynamic (std::vector) storage for matrices of
 * arbitrary type and size. It includes a comprehensive set of matrix operations
 * such as addition, subtraction, scalar multiplication, matrix multiplication,
 * transpose, trace, row/column swapping, and conversions between real and
 * complex matrices. The implementation leverages template metaprogramming for
 * compile-time recursion as well as runtime for-loop alternatives, controlled
 * by macros.
 *
 * @note
 * tparam M is the number of rows in the matrix.
 * tparam N is the number of columns in the matrix.
 * Somehow Programming custom is vice versa,
 * but in this project, we use the mathematical custom.
 */
#ifndef BASE_MATRIX_MATRIX_HPP_
#define BASE_MATRIX_MATRIX_HPP_

#include "base_matrix_macros.hpp"

#include "base_matrix_complex.hpp"
#include "base_matrix_index_range.hpp"
#include "base_matrix_vector.hpp"
#include "base_utility.hpp"

#include <array>
#include <initializer_list>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace Base {
namespace Matrix {

/**
 * @brief A fixed-size Matrix class template supporting various storage
 backends.
 *
 * This Matrix class supports both std::vector and std::array as underlying
 storage,
 * controlled by the preprocessor macro BASE_MATRIX_USE_STD_VECTOR_.
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 */
template <typename T, std::size_t M, std::size_t N> class Matrix {
  // std::vector<bool> stores packed bits and returns a proxy for a mutable bit.
#ifdef BASE_MATRIX_USE_STD_VECTOR_
  using StorageColumn = std::vector<T>;
#else
  using StorageColumn = std::array<T, M>;
#endif

public:
  /* Constant */
  static constexpr std::size_t ROWS = M;
  static constexpr std::size_t COLS = N;

public:
  /* Constructor */
#ifdef BASE_MATRIX_USE_STD_VECTOR_

  Matrix() : data(N, std::vector<T>(M, static_cast<T>(0))) {}

  Matrix(const std::initializer_list<std::initializer_list<T>> &input)
      : data(N, std::vector<T>(M, static_cast<T>(0))) {

    auto outer_it = input.begin();
    for (std::size_t i = 0; i < M; i++) {
      auto inner_it = outer_it->begin();
      for (std::size_t j = 0; j < N; j++) {
        this->data[j][i] = *inner_it;
        ++inner_it;
      }
      ++outer_it;
    }
  }

  Matrix(const std::vector<T> &input)
      : data(N, std::vector<T>(M, static_cast<T>(0))) {
    // This may cause runtime error if the size of values is larger than M.
    for (std::size_t i = 0; i < input.size(); ++i) {
      this->data[0][i] = input[i];
    }
  }

  // An empty column extent reads no input. Keep the C array bound valid.
  Matrix(T input[][N == 0 ? 1 : N])
      : data(N, std::vector<T>(M, static_cast<T>(0))) {

    for (std::size_t i = 0; i < M; i++) {
      for (std::size_t j = 0; j < N; j++) {
        this->data[j][i] = input[i][j];
      }
    }
  }

#else // BASE_MATRIX_USE_STD_VECTOR_

  Matrix() : data{} {}

  Matrix(const std::initializer_list<std::initializer_list<T>> &input)
      : data{} {

    auto outer_it = input.begin();
    for (std::size_t i = 0; i < M; i++) {
      auto inner_it = outer_it->begin();
      for (std::size_t j = 0; j < N; j++) {
        this->data[j][i] = *inner_it;
        ++inner_it;
      }
      ++outer_it;
    }
  }

  Matrix(const std::array<std::array<T, N>, M> &input) : data(input) {}

  Matrix(const std::vector<T> &input) : data{} {
    // This may cause runtime error if the size of values is larger than M.
    for (std::size_t i = 0; i < input.size(); ++i) {
      this->data[0][i] = input[i];
    }
  }

  Matrix(const std::array<T, M> &input) : data{} {
    IndexRange::copy_column<T, M>(input, this->data[0]);
  }

  Matrix(T input[][N == 0 ? 1 : N]) : data{} {

    for (std::size_t i = 0; i < M; i++) {
      for (std::size_t j = 0; j < N; j++) {
        this->data[j][i] = input[i][j];
      }
    }
  }

#endif // BASE_MATRIX_USE_STD_VECTOR_

  /* Copy Constructor */
  Matrix(const Matrix<T, M, N> &other) : data(other.data) {}

  Matrix<T, M, N> &operator=(const Matrix<T, M, N> &other) {
    if (this != &other) {
      this->data = other.data;
    }
    return *this;
  }

  /* Move Constructor */
  Matrix(Matrix<T, M, N> &&other) noexcept : data(std::move(other.data)) {}

  Matrix<T, M, N> &operator=(Matrix<T, M, N> &&other) noexcept {
    if (this != &other) {
      this->data = std::move(other.data);
    }
    return *this;
  }

public:
  /* Function */

  /* Identity */

  // P_idx < P
  template <typename U, std::size_t P, std::size_t P_idx>
  struct CreateIdentityCore {
    /**
     * @brief Recursively sets the diagonal element of the identity matrix.
     *
     * This function sets the diagonal element at position (P_idx, P_idx) to 1
     * and recursively calls itself to set the next diagonal element.
     *
     * @param identity The identity matrix being constructed.
     */
    static void compute(Matrix<U, M, M> &identity) {

      identity.template set<P_idx, P_idx>(static_cast<U>(1));
      CreateIdentityCore<U, P, P_idx - 1>::compute(identity);
    }
  };

  // Termination condition: P_idx == 0
  template <typename U, std::size_t P> struct CreateIdentityCore<U, P, 0> {
    /**
     * @brief Sets the first diagonal element of the identity matrix to 1.
     *
     * This function is the base case for the recursive identity matrix
     * construction, setting the element at (0, 0) to 1.
     *
     * @param identity The identity matrix being constructed.
     */
    static void compute(Matrix<U, P, P> &identity) {

      identity.template set<0, 0>(static_cast<U>(1));
    }
  };

  /**
   * @brief Initializes the diagonal of a dense identity matrix.
   */
  struct SharedIdentity {
    /**
     * @brief Writes one to each diagonal entry.
     *
     * @tparam U Element type.
     * @tparam P Number of rows and columns.
     * @param identity Zero-initialized matrix whose diagonal is to be set.
     */
    template <typename U, std::size_t P>
    static void compute(Matrix<U, P, P> &identity) {
      IndexRange::apply<P>(
          [&](std::size_t i) { identity(i, i) = static_cast<U>(1); });
    }
  };

  /**
   * @brief Constructs an identity matrix of size P x P.
   *
   * This function uses template metaprogramming to recursively set the diagonal
   * elements of the identity matrix to 1.
   *
   * @tparam U The type of the matrix elements.
   * @tparam P The size of the identity matrix (P x P).
   * @param identity The identity matrix to be constructed.
   */
  template <typename U, std::size_t P>
  static inline void COMPILED_MATRIX_IDENTITY(Matrix<U, P, P> &identity) {
    using Kernel = IndexRange::SelectTraversal<U, P, 1, 1, SharedIdentity,
                                               CreateIdentityCore<U, P, P - 1>>;
    Kernel::compute(identity);
  }

  /**
   * @brief Creates an identity matrix of size M x M.
   *
   * This function constructs an identity matrix where all diagonal elements are
   * set to 1 and all off-diagonal elements are set to 0.
   *
   * @return Matrix<T, M, M> The identity matrix of size M x M.
   */
  static inline Matrix<T, M, M> identity() {
    Matrix<T, M, M> identity;

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

    for (std::size_t i = 0; i < M; i++) {
      identity(i, i) = static_cast<T>(1);
    }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

    COMPILED_MATRIX_IDENTITY<T, M>(identity);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

    return identity;
  }

  /* Full */
  // when J_idx < P
  template <typename U, std::size_t O, std::size_t P, std::size_t I,
            std::size_t J_idx>
  struct MatrixFullColumn {
    /**
     * @brief Recursively sets the elements of a full matrix.
     *
     * This function sets the element at position (I, J_idx) to the specified
     * value and recursively calls itself to set the next element in the column.
     *
     * @param Full The full matrix being constructed.
     * @param value The value to set in the matrix.
     */
    static void compute(Matrix<U, O, P> &Full, const U &value) {

      Full.template set<I, J_idx>(value);
      MatrixFullColumn<U, O, P, I, J_idx - 1>::compute(Full, value);
    }
  };

  // column recursion termination
  template <typename U, std::size_t O, std::size_t P, std::size_t I>
  struct MatrixFullColumn<U, O, P, I, 0> {
    /**
     * @brief Sets the first element of a full matrix column.
     *
     * This function is the base case for the recursive column setting,
     * setting the element at position (I, 0) to the specified value.
     *
     * @param Full The full matrix being constructed.
     * @param value The value to set in the matrix.
     */
    static void compute(Matrix<U, O, P> &Full, const U &value) {

      Full.template set<I, 0>(value);
    }
  };

  // when I_idx < M
  template <typename U, std::size_t O, std::size_t P, std::size_t I_idx>
  struct MatrixFullRow {
    /**
     * @brief Recursively sets the elements of a full matrix row.
     *
     * This function sets the elements of the row at index I_idx to the
     * specified value by calling MatrixFullColumn for each column.
     *
     * @param Full The full matrix being constructed.
     * @param value The value to set in the matrix.
     */
    static void compute(Matrix<U, O, P> &Full, const U &value) {
      MatrixFullColumn<U, O, P, I_idx, P - 1>::compute(Full, value);
      MatrixFullRow<U, O, P, I_idx - 1>::compute(Full, value);
    }
  };

  // row recursion termination
  template <typename U, std::size_t O, std::size_t P>
  struct MatrixFullRow<U, O, P, 0> {
    /**
     * @brief Sets the first column of a full matrix.
     *
     * This function is the base case for the recursive row setting,
     * setting all elements in the first column to the specified value.
     *
     * @param Full The full matrix being constructed.
     * @param value The value to set in the matrix.
     */
    static void compute(Matrix<U, O, P> &Full, const U &value) {
      MatrixFullColumn<U, O, P, 0, P - 1>::compute(Full, value);
    }
  };

  /**
   * @brief Fills dense matrices using bounded index packs.
   */
  struct SharedFull {
    /**
     * @brief Assigns the same value at every coordinate, visiting rows and
     * columns in descending order.
     *
     * @tparam U Element type.
     * @tparam O Number of output rows.
     * @tparam P Number of output columns.
     * @param Full Matrix to fill.
     * @param value Value assigned to each stored element.
     */
    template <typename U, std::size_t O, std::size_t P>
    static void compute(Matrix<U, O, P> &Full, const U &value) {
      IndexRange::apply_matrix_reverse<O, P>(
          [&](std::size_t i, std::size_t j) { Full(i, j) = value; });
    }
  };

  /**
   * @brief Constructs a full matrix of size O x P with all elements set to a
   * specified value.
   *
   * This function uses template metaprogramming to recursively set all elements
   * of the matrix to the given value.
   *
   * @tparam U The type of the matrix elements.
   * @tparam O The number of rows in the matrix.
   * @tparam P The number of columns in the matrix.
   * @param Full The full matrix to be constructed.
   * @param value The value to set in the matrix.
   */
  template <typename U, std::size_t O, std::size_t P>
  static inline void COMPILED_MATRIX_FULL(Matrix<U, O, P> &Full,
                                          const U &value) {
    using Kernel = IndexRange::SelectTraversal<U, O, P, 1, SharedFull,
                                               MatrixFullRow<U, O, P, O - 1>>;
    Kernel::compute(Full, value);
  }

  /**
   * @brief Creates a full matrix of size M x N with all elements set to 1.
   *
   * This function constructs a matrix where all elements are initialized to
   * the value 1.
   *
   * @return Matrix<T, M, N> The full matrix of size M x N with all elements set
   * to 1.
   */
  static inline Matrix<T, M, N> ones() {
    Matrix<T, M, N> Ones;

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

    for (std::size_t i = 0; i < M; i++) {
      for (std::size_t j = 0; j < N; j++) {
        Ones(i, j) = static_cast<T>(1);
      }
    }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

    COMPILED_MATRIX_FULL<T, M, N>(Ones, static_cast<T>(1));

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

    return Ones;
  }

  /**
   * @brief Creates a full matrix of size M x N with all elements set to a
   * specified value.
   *
   * This function constructs a matrix where all elements are initialized to the
   * given value.
   *
   * @param value The value to set in all elements of the matrix.
   * @return Matrix<T, M, N> The full matrix of size M x N with all elements set
   * to the specified value.
   */
  static inline Matrix<T, M, N> full(const T &value) {
    Matrix<T, M, N> Full;

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

    for (std::size_t i = 0; i < M; i++) {
      for (std::size_t j = 0; j < N; j++) {
        Full(i, j) = value;
      }
    }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

    COMPILED_MATRIX_FULL<T, M, N>(Full, value);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

    return Full;
  }

  /**
   * @brief Fills all elements of the matrix with the specified value.
   *
   * This method overwrites every element in the matrix with the given scalar
   * value.
   *
   * @param value The value to fill all elements with.
   */
  inline void fill(const T &value) {

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

    for (std::size_t i = 0; i < M; i++) {
      for (std::size_t j = 0; j < N; j++) {
        this->data[j][i] = value;
      }
    }
#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

    COMPILED_MATRIX_FULL<T, M, N>(*this, value);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_
  }

  /**
   * @brief Creates a row vector from a specified row of the matrix.
   *
   * This function extracts a row from the matrix and returns it as a Vector
   * object.
   *
   * @param row The index of the column to extract (0-based).
   * @return Vector<T, M> The extracted row vector.
   */
  inline Vector<T, M> create_row_vector(std::size_t row) const {
    Vector<T, M> result;

    if (row >= M) {
      row = M - 1;
    }

    IndexRange::copy_column<T, M>(this->data[row], result.data);

    return result;
  }

  /**
   * @brief Accesses an element at the specified row and column indices.
   *
   * This function provides access to the element at the specified row and
   * column indices, allowing both read and write operations.
   */
  typename StorageColumn::reference operator()(std::size_t row,
                                               std::size_t col) {

    return this->data[col][row];
  }

  /**
   * @brief Accesses an element at the specified row and column indices (const
   * version).
   *
   * This function provides const access to the element at the specified row and
   * column indices, allowing read-only operations.
   */
  typename StorageColumn::const_reference operator()(std::size_t row,
                                                     std::size_t col) const {

    return this->data[col][row];
  }

#ifdef BASE_MATRIX_USE_STD_VECTOR_

  /**
   * @brief Accesses a row of the matrix.
   *
   * This function provides access to a specific row of the matrix, returning a
   * reference to the vector representing that row. If the specified row index
   * is out of bounds, it defaults to the last row.
   *
   * @param row The index of the column to access (0-based).
   * @return std::vector<T>& Reference to the vector representing the specified
   * row.
   */
  std::vector<T> &operator()(std::size_t row) {
    if (row >= N) {
      row = N - 1;
    }

    return this->data[row];
  }

  /**
   * @brief Accesses a row of the matrix (const version).
   *
   * This function provides access to a specific row of the matrix, returning a
   * const reference to the vector representing that row. If the specified row
   * index is out of bounds, it defaults to the last row.
   *
   * @param row The index of the column to access (0-based).
   * @return const std::vector<T>& Const reference to the vector representing
   * the specified row.
   */
  const std::vector<T> &operator()(std::size_t row) const {
    if (row >= N) {
      row = N - 1;
    }

    return this->data[row];
  }

#else // BASE_MATRIX_USE_STD_VECTOR_

  /**
   * @brief Accesses a row of the matrix.
   *
   * This function provides access to a specific row of the matrix, returning a
   * reference to the array representing that row. If the specified row index is
   * out of bounds, it defaults to the last row.
   *
   * @param row The index of the column to access (0-based).
   * @return std::array<T, M>& Reference to the array representing the specified
   * row.
   */
  std::array<T, M> &operator()(std::size_t row) {
    if (row >= N) {
      row = N - 1;
    }

    return this->data[row];
  }

  /**
   * @brief Accesses a row of the matrix (const version).
   *
   * This function provides access to a specific row of the matrix, returning a
   * const reference to the array representing that row. If the specified row
   * index is out of bounds, it defaults to the last row.
   *
   * @param row The index of the column to access (0-based).
   * @return const std::array<T, M>& Const reference to the array representing
   * the specified row.
   */
  const std::array<T, M> &operator()(std::size_t row) const {
    if (row >= N) {
      row = N - 1;
    }

    return this->data[row];
  }

#endif // BASE_MATRIX_USE_STD_VECTOR_

  /**
   * @brief Returns the number of columns in the matrix.
   *
   * This function returns the number of columns in the matrix, which is a
   * compile-time constant.
   *
   * @return std::size_t The number of columns in the matrix.
   */
  constexpr std::size_t cols() const { return N; }

  /**
   * @brief Returns the number of rows in the matrix.
   *
   * This function returns the number of rows in the matrix, which is a
   * compile-time constant.
   *
   * @return std::size_t The number of rows in the matrix.
   */
  constexpr std::size_t rows() const { return M; }

  /**
   * @brief Returns the number of elements in the matrix.
   *
   * This function returns the total number of elements in the matrix, which is
   * the product of the number of columns and rows.
   *
   * @return std::size_t The total number of elements in the matrix.
   */
  inline Vector<T, M> get_row(std::size_t row) const {
    if (row >= N) {
      row = N - 1;
    }

    Vector<T, M> result;

    IndexRange::copy_column<T, M>(this->data[row], result.data);

    return result;
  }

  /**
   * @brief Sets a specific row of the matrix to the values from a Vector.
   *
   * This function copies the values from the provided Vector into the specified
   * row of the matrix. If the row index is out of bounds, it defaults to the
   * last row.
   *
   * @param row The index of the column to set (0-based).
   * @param row_vector The Vector containing the values to set in the row.
   */
  inline void set_row(std::size_t row, const Vector<T, M> &row_vector) {
    if (row >= N) {
      row = N - 1;
    }

    IndexRange::copy_column<T, M>(row_vector.data, this->data[row]);
  }

  /**
   * @brief Returns the number of elements in the matrix.
   *
   * This function returns the total number of elements in the matrix, which is
   * the product of the number of columns and rows.
   *
   * @return std::size_t The total number of elements in the matrix.
   */
  inline Matrix<T, M, M> inv() const {
    Matrix<T, M, M> X_temp = Matrix<T, M, M>::identity();
    std::array<T, M> rho;
    std::array<std::size_t, M> rep_num;

    Matrix<T, M, M> Inv;
    std::tie(Inv, rho, rep_num) = gmres_k_matrix_inv(
        *this, static_cast<T>(0.0), static_cast<T>(1.0e-10), X_temp);

    return Inv;
  }

  /* Get Dense Matrix value */

  /**
   * @brief Gets the value at the specified column and row indices.
   *
   * This function retrieves the value at the specified column and row indices
   * from the matrix. It performs compile-time checks to ensure that the indices
   * are within bounds.
   *
   * @tparam ROW The index of the row (0-based).
   * @tparam COL The index of the column (0-based).
   * @return T The value at the specified position in the matrix.
   */
  template <std::size_t ROW, std::size_t COL> inline T get() const {
    static_assert(ROW < M, "Row Index is out of range.");
    static_assert(COL < N, "Column Index is out of range.");

    return data[COL][ROW];
  }

  /* Set Dense Matrix value */

  /**
   * @brief Sets the value at the specified column and row indices.
   *
   * This function assigns a value to the specified column and row indices in
   * the matrix. It performs compile-time checks to ensure that the indices are
   * within bounds.
   *
   * @tparam ROW The index of the row (0-based).
   * @tparam COL The index of the column (0-based).
   * @param value The value to set at the specified position in the matrix.
   */
  template <std::size_t ROW, std::size_t COL> inline void set(const T &value) {
    static_assert(ROW < M, "Row Index is out of range.");
    static_assert(COL < N, "Column Index is out of range.");

    data[COL][ROW] = value;
  }

  /**
   * @brief Gets the trace of the matrix.
   *
   * This function calculates the trace of the matrix, which is the sum of the
   * diagonal elements. It performs a compile-time check to ensure that the
   * matrix is square (M == N).
   *
   * @return T The trace of the matrix.
   */
  inline T get_trace() const { return output_matrix_trace(*this); }

/* Variable */
#ifdef BASE_MATRIX_USE_STD_VECTOR_
  std::vector<StorageColumn> data;
#else  // BASE_MATRIX_USE_STD_VECTOR_
  std::array<StorageColumn, N> data;
#endif // BASE_MATRIX_USE_STD_VECTOR_
};

/* swap rows */
namespace MatrixSwapRows {

// Swap N_idx < N
template <typename T, std::size_t M, std::size_t N, std::size_t N_idx>
struct Core {
  /**
   * @brief Recursively swaps two rows in the matrix.
   *
   * This function swaps the elements of the specified rows in the matrix
   * for the current row index N_idx and recursively calls itself for the next
   * row index.
   *
   * @param row_1 The index of the first row to swap.
   * @param row_2 The index of the second row to swap.
   * @param mat The matrix in which the rows are swapped.
   * @param temp A temporary variable to hold values during swapping.
   */
  static void compute(std::size_t row_1, std::size_t row_2,
                      Matrix<T, M, N> &mat, T temp) {

    temp = mat.data[N_idx][row_1];
    mat.data[N_idx][row_1] = mat.data[N_idx][row_2];
    mat.data[N_idx][row_2] = temp;
    Core<T, M, N, N_idx - 1>::compute(row_1, row_2, mat, temp);
  }
};

// Termination condition: N_idx == 0
template <typename T, std::size_t M, std::size_t N> struct Core<T, M, N, 0> {
  /**
   * @brief Swaps two rows in the first column of the matrix.
   *
   * This function swaps the elements of the specified rows in the first column
   * of the matrix.
   *
   * @param row_1 The index of the first row to swap.
   * @param row_2 The index of the second row to swap.
   * @param mat The matrix in which the rows are swapped.
   * @param temp A temporary variable to hold values during swapping.
   */
  static void compute(std::size_t row_1, std::size_t row_2,
                      Matrix<T, M, N> &mat, T temp) {

    temp = mat.data[0][row_1];
    mat.data[0][row_1] = mat.data[0][row_2];
    mat.data[0][row_2] = temp;
  }
};

/**
 * @brief Swaps two rows in column-major storage.
 */
struct Shared {
  /**
   * @brief Exchanges the two entries in each column, starting at the last
   * column.
   *
   * @tparam T Scalar type of the matrix or vector elements.
   * @tparam M Number of rows.
   * @tparam N Number of columns.
   * @param row_1 Index of the first row.
   * @param row_2 Index of the second row.
   * @param mat Matrix whose rows are exchanged in place.
   * @param temp Scratch value holding one element during each exchange.
   */
  template <typename T, std::size_t M, std::size_t N>
  static void compute(std::size_t row_1, std::size_t row_2,
                      Matrix<T, M, N> &mat, T temp) {
    IndexRange::apply<N>([&](std::size_t offset) {
      const auto i = N - 1 - offset;
      temp = mat.data[i][row_1];
      mat.data[i][row_1] = mat.data[i][row_2];
      mat.data[i][row_2] = temp;
    });
  }
};

/**
 * @brief Computes the column swap operation for a matrix.
 *
 * This function uses template metaprogramming to recursively swap two rows
 * in the matrix, starting from the last row and moving upwards.
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param row_1 The index of the first row to swap.
 * @param row_2 The index of the second row to swap.
 * @param mat The matrix in which the rows are swapped.
 * @param temp A temporary variable to hold values during swapping.
 */
template <typename T, std::size_t M, std::size_t N>
inline void compute(std::size_t row_1, std::size_t row_2, Matrix<T, M, N> &mat,
                    T &temp) {
  using Kernel =
      IndexRange::SelectTraversal<T, N, 1, 1, Shared, Core<T, M, N, N - 1>>;
  Kernel::compute(row_1, row_2, mat, temp);
}

} // namespace MatrixSwapRows

/**
 * @brief Swaps two rows in a matrix.
 *
 * This function swaps the elements of two specified rows in the matrix.
 * If the column indices are out of bounds, they are adjusted to the last valid
 * index.
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param row_1 The index of the first row to swap (0-based).
 * @param row_2 The index of the second row to swap (0-based).
 * @param mat The matrix in which the rows are swapped.
 */
template <typename T, std::size_t M, std::size_t N>
inline void matrix_row_swap(std::size_t row_1, std::size_t row_2,
                            Matrix<T, M, N> &mat) {
  T temp = static_cast<T>(0);

  if (row_1 >= M) {
    row_1 = M - 1;
  }
  if (row_2 >= M) {
    row_2 = M - 1;
  }

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  for (std::size_t i = 0; i < N; i++) {

    temp = mat.data[i][row_1];
    mat.data[i][row_1] = mat.data[i][row_2];
    mat.data[i][row_2] = temp;
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  MatrixSwapRows::compute<T, M, N>(row_1, row_2, mat, temp);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_
}

/* swap cols */

/**
 * @brief Swaps two cols in a matrix.
 *
 * This function swaps the elements of two specified cols in the matrix.
 * If the row indices are out of bounds, they are adjusted to the last valid
 * index.
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param col_1 The index of the first column to swap (0-based).
 * @param col_2 The index of the second column to swap (0-based).
 * @param mat The matrix in which the cols are swapped.
 */
template <typename T, std::size_t M, std::size_t N>
inline void matrix_col_swap(std::size_t col_1, std::size_t col_2,
                            Matrix<T, M, N> &mat) {
  Vector<T, M> temp_vec;

  if (col_1 >= N) {
    col_1 = N - 1;
  }
  if (col_2 >= N) {
    col_2 = N - 1;
  }

  IndexRange::copy_column<T, M>(mat(col_1), temp_vec.data);
  IndexRange::copy_column<T, M>(mat(col_2), mat(col_1));
  IndexRange::copy_column<T, M>(temp_vec.data, mat(col_2));
}

/* Trace */
namespace MatrixTrace {

// calculate trace of matrix
template <typename T, std::size_t N, std::size_t I> struct Core {
  /**
   * @brief Recursively computes the trace of a square matrix.
   *
   * This function calculates the trace by summing the diagonal elements
   * of the matrix. It uses template metaprogramming to recursively access the
   * diagonal elements based on the current index I.
   *
   * @tparam T The type of the matrix elements.
   * @tparam N The size of the square matrix (N x N).
   * @tparam I The current index in the recursion (starting from N - 1).
   * @param mat The square matrix from which the trace is computed.
   * @return T The computed trace of the matrix.
   */
  static T compute(const Matrix<T, N, N> &mat) {
    return mat.template get<I, I>() + Core<T, N, I - 1>::compute(mat);
  }
};

// if I == 0
template <typename T, std::size_t N> struct Core<T, N, 0> {
  /**
   * @brief Base case for the trace computation.
   *
   * This function returns the first diagonal element of the matrix when the
   * recursion reaches the base case (I == 0).
   *
   * @tparam T The type of the matrix elements.
   * @tparam N The size of the square matrix (N x N).
   * @return T The first diagonal element of the matrix.
   */
  static T compute(const Matrix<T, N, N> &mat) {
    return mat.template get<0, 0>();
  }
};

/**
 * @brief Computes the trace of a square dense matrix.
 */
struct Shared {
  /**
   * @brief Sums the main diagonal in increasing index order.
   *
   * @tparam T Scalar type of the matrix or vector elements.
   * @tparam M Number of rows of the square matrix.
   * @tparam N Number of diagonal entries, equal to M.
   * @param mat Input matrix.
   * @return Sum of the diagonal entries in the matrix element type.
   */
  template <typename T, std::size_t M, std::size_t N>
  static T compute(const Matrix<T, M, N> &mat) {
    return IndexRange::sum_products<T, N>(
        [&](std::size_t k) { return mat(k, k); });
  }
};

/**
 * @brief Computes the trace of a square matrix.
 *
 * This function uses template metaprogramming to recursively calculate the
 * trace of a square matrix by summing its diagonal elements.
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of rows in the matrix (must be equal to N).
 * @tparam N The number of columns in the matrix (must be equal to M).
 * @param mat The square matrix from which the trace is computed.
 * @return T The computed trace of the matrix.
 */
template <typename T, std::size_t M, std::size_t N>
inline T compute(const Matrix<T, M, N> &mat) {
  using Kernel =
      IndexRange::SelectTraversal<T, N, 1, 1, Shared, Core<T, N, N - 1>>;
  return Kernel::compute(mat);
}

} // namespace MatrixTrace

/**
 * @brief Computes the trace of a square matrix.
 *
 * This function calculates the trace of a square matrix by summing its diagonal
 * elements. It performs a compile-time check to ensure that the matrix is
 * square (M == N).
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of rows in the matrix (must be equal to N).
 * @tparam N The number of columns in the matrix (must be equal to M).
 * @param mat The square matrix from which the trace is computed.
 * @return T The computed trace of the matrix.
 */
template <typename T, std::size_t M, std::size_t N>
inline T output_matrix_trace(const Matrix<T, M, N> &mat) {
  static_assert(M == N, "Matrix must be square matrix");
  T trace = static_cast<T>(0);

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  for (std::size_t i = 0; i < M; i++) {
    trace += mat(i, i);
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  trace = MatrixTrace::compute<T, M, N>(mat);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  return trace;
}

namespace MatrixElementwise {

/** @brief Applies a binary operation to contiguous rows within each column. */
template <typename T, std::size_t M, std::size_t N, typename Operation>
inline void compute(const Matrix<T, M, N> &A, const Matrix<T, M, N> &B,
                    Matrix<T, M, N> &result, const Operation &operation) {
  IndexRange::apply<N>([&](std::size_t j) {
    const auto &left = A.data[j];
    const auto &right = B.data[j];
    auto &dest = result.data[j];
    IndexRange::apply<M>(
        [&](std::size_t i) { dest[i] = operation(left[i], right[i]); });
  });
}

} // namespace MatrixElementwise

/* Matrix Addition */
namespace MatrixAddMatrix {

// when J_idx < N
template <typename T, std::size_t M, std::size_t N, std::size_t I,
          std::size_t J_idx>
struct Row {
  /**
   * @brief Recursively computes the sum of two matrices.
   *
   * This function adds the elements of two matrices at the specified indices
   * and stores the result in the result matrix. It uses template
   * metaprogramming to recursively access the elements based on the current
   * column index J_idx.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam I The current row index in the recursion.
   * @tparam J_idx The current column index in the recursion.
   * @param A The first matrix to add.
   * @param B The second matrix to add.
   * @param result The matrix where the result is stored.
   */
  static void compute(const Matrix<T, M, N> &A, const Matrix<T, M, N> &B,
                      Matrix<T, M, N> &result) {

    result.template set<I, J_idx>(A.template get<I, J_idx>() +
                                  B.template get<I, J_idx>());
    Row<T, M, N, I, J_idx - 1>::compute(A, B, result);
  }
};

// column recursion termination
template <typename T, std::size_t M, std::size_t N, std::size_t I>
struct Row<T, M, N, I, 0> {
  /**
   * @brief Base case for the column addition.
   *
   * This function adds the first element of the specified row in both matrices
   * and stores the result in the result matrix when the recursion reaches the
   * base case (J_idx == 0).
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam I The current row index in the recursion.
   * @param A The first matrix to add.
   * @param B The second matrix to add.
   * @param result The matrix where the result is stored.
   */
  static void compute(const Matrix<T, M, N> &A, const Matrix<T, M, N> &B,
                      Matrix<T, M, N> &result) {

    result.template set<I, 0>(A.template get<I, 0>() + B.template get<I, 0>());
  }
};

// when I_idx < M
template <typename T, std::size_t M, std::size_t N, std::size_t I_idx>
struct Column {
  /**
   * @brief Recursively computes the sum of two matrices row by row.
   *
   * This function adds the elements of two matrices for the current row index
   * I_idx and recursively calls itself for the next row index.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam I_idx The current row index in the recursion.
   * @param A The first matrix to add.
   * @param B The second matrix to add.
   * @param result The matrix where the result is stored.
   */
  static void compute(const Matrix<T, M, N> &A, const Matrix<T, M, N> &B,
                      Matrix<T, M, N> &result) {
    Row<T, M, N, I_idx, N - 1>::compute(A, B, result);
    Column<T, M, N, I_idx - 1>::compute(A, B, result);
  }
};

// row recursion termination
template <typename T, std::size_t M, std::size_t N> struct Column<T, M, N, 0> {
  /**
   * @brief Base case for the row addition.
   *
   * This function adds the elements of the first column in both matrices and
   * stores the result in the result matrix when the recursion reaches the base
   * case (I_idx == 0).
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @param A The first matrix to add.
   * @param B The second matrix to add.
   * @param result The matrix where the result is stored.
   */
  static void compute(const Matrix<T, M, N> &A, const Matrix<T, M, N> &B,
                      Matrix<T, M, N> &result) {
    Row<T, M, N, 0, N - 1>::compute(A, B, result);
  }
};

/**
 * @brief Computes the sum of two matrices.
 *
 * This function uses template metaprogramming to recursively add the elements
 * of two matrices and store the result in a third matrix.
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param A The first matrix to add.
 * @param B The second matrix to add.
 * @param result The matrix where the result is stored.
 */
template <typename T, std::size_t M, std::size_t N>
inline typename std::enable_if<
    !IndexRange::UseElementwisePack<T, M, N>::value>::type
compute(const Matrix<T, M, N> &A, const Matrix<T, M, N> &B,
        Matrix<T, M, N> &result) {
  Column<T, M, N, M - 1>::compute(A, B, result);
}

/** @brief Adds corresponding entries with a shared column-wise pack. */
template <typename T, std::size_t M, std::size_t N>
inline typename std::enable_if<
    IndexRange::UseElementwisePack<T, M, N>::value>::type
compute(const Matrix<T, M, N> &A, const Matrix<T, M, N> &B,
        Matrix<T, M, N> &result) {
  MatrixElementwise::compute(A, B, result, [](const T &left, const T &right) {
    return static_cast<T>(left + right);
  });
}

} // namespace MatrixAddMatrix

/**
 * @brief Adds two matrices of the same size.
 *
 * This function computes the element-wise sum of two matrices A and B, both of
 * size M x N, and returns the resulting matrix.
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of rows in the matrices.
 * @tparam N The number of columns in the matrices.
 * @param A The first matrix to add.
 * @param B The second matrix to add.
 * @return Matrix<T, M, N> The resulting matrix after addition.
 */
template <typename T, std::size_t M, std::size_t N>
inline Matrix<T, M, N> operator+(const Matrix<T, M, N> &A,
                                 const Matrix<T, M, N> &B) {
  Matrix<T, M, N> result;

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      result(i, j) = A(i, j) + B(i, j);
    }
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  MatrixAddMatrix::compute<T, M, N>(A, B, result);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  return result;
}

/* Matrix Subtraction */
namespace MatrixSubMatrix {

// when J_idx < N
template <typename T, std::size_t M, std::size_t N, std::size_t I,
          std::size_t J_idx>
struct Row {
  /**
   * @brief Recursively computes the difference of two matrices.
   *
   * This function subtracts the elements of two matrices at the specified
   * indices and stores the result in the result matrix. It uses template
   * metaprogramming to recursively access the elements based on the current
   * column index J_idx.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam I The current row index in the recursion.
   * @tparam J_idx The current column index in the recursion.
   * @param A The first matrix to subtract.
   * @param B The second matrix to subtract.
   * @param result The matrix where the result is stored.
   */
  static void compute(const Matrix<T, M, N> &A, const Matrix<T, M, N> &B,
                      Matrix<T, M, N> &result) {

    result.template set<I, J_idx>(A.template get<I, J_idx>() -
                                  B.template get<I, J_idx>());
    Row<T, M, N, I, J_idx - 1>::compute(A, B, result);
  }
};

// column recursion termination
template <typename T, std::size_t M, std::size_t N, std::size_t I>
struct Row<T, M, N, I, 0> {
  /**
   * @brief Base case for the column subtraction.
   *
   * This function subtracts the first element of the specified row in both
   * matrices and stores the result in the result matrix when the recursion
   * reaches the base case (J_idx == 0).
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam I The current row index in the recursion.
   * @param A The first matrix to subtract.
   * @param B The second matrix to subtract.
   * @param result The matrix where the result is stored.
   */
  static void compute(const Matrix<T, M, N> &A, const Matrix<T, M, N> &B,
                      Matrix<T, M, N> &result) {

    result.template set<I, 0>(A.template get<I, 0>() - B.template get<I, 0>());
  }
};

// when I_idx < M
template <typename T, std::size_t M, std::size_t N, std::size_t I_idx>
struct Column {
  /**
   * @brief Recursively computes the difference of two matrices row by row.
   *
   * This function subtracts the elements of two matrices for the current row
   * index I_idx and recursively calls itself for the next row index.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam I_idx The current row index in the recursion.
   * @param A The first matrix to subtract.
   * @param B The second matrix to subtract.
   * @param result The matrix where the result is stored.
   */
  static void compute(const Matrix<T, M, N> &A, const Matrix<T, M, N> &B,
                      Matrix<T, M, N> &result) {
    Row<T, M, N, I_idx, N - 1>::compute(A, B, result);
    Column<T, M, N, I_idx - 1>::compute(A, B, result);
  }
};

// row recursion termination
template <typename T, std::size_t M, std::size_t N> struct Column<T, M, N, 0> {
  /**
   * @brief Base case for the row subtraction.
   *
   * This function subtracts the elements of the first column in both matrices
   * and stores the result in the result matrix when the recursion reaches the
   * base case (I_idx == 0).
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @param A The first matrix to subtract.
   * @param B The second matrix to subtract.
   * @param result The matrix where the result is stored.
   */
  static void compute(const Matrix<T, M, N> &A, const Matrix<T, M, N> &B,
                      Matrix<T, M, N> &result) {
    Row<T, M, N, 0, N - 1>::compute(A, B, result);
  }
};

/**
 * @brief Computes the difference of two matrices.
 *
 * This function uses template metaprogramming to recursively subtract the
 * elements of two matrices and store the result in a third matrix.
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param A The first matrix to subtract.
 * @param B The second matrix to subtract.
 * @param result The matrix where the result is stored.
 */
template <typename T, std::size_t M, std::size_t N>
inline typename std::enable_if<
    !IndexRange::UseElementwisePack<T, M, N>::value>::type
compute(const Matrix<T, M, N> &A, const Matrix<T, M, N> &B,
        Matrix<T, M, N> &result) {
  Column<T, M, N, M - 1>::compute(A, B, result);
}

/** @brief Subtracts corresponding entries with a shared column-wise pack. */
template <typename T, std::size_t M, std::size_t N>
inline typename std::enable_if<
    IndexRange::UseElementwisePack<T, M, N>::value>::type
compute(const Matrix<T, M, N> &A, const Matrix<T, M, N> &B,
        Matrix<T, M, N> &result) {
  MatrixElementwise::compute(A, B, result, [](const T &left, const T &right) {
    return static_cast<T>(left - right);
  });
}

} // namespace MatrixSubMatrix

/**
 * @brief Subtracts two matrices of the same size.
 *
 * This function computes the element-wise difference of two matrices A and B,
 * both of size M x N, and returns the resulting matrix.
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of rows in the matrices.
 * @tparam N The number of columns in the matrices.
 * @param A The first matrix to subtract.
 * @param B The second matrix to subtract.
 * @return Matrix<T, M, N> The resulting matrix after subtraction.
 */
template <typename T, std::size_t M, std::size_t N>
inline Matrix<T, M, N> operator-(const Matrix<T, M, N> &A,
                                 const Matrix<T, M, N> &B) {
  Matrix<T, M, N> result;

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      result(i, j) = A(i, j) - B(i, j);
    }
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  MatrixSubMatrix::compute<T, M, N>(A, B, result);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  return result;
}

namespace MatrixMinus {

// when J_idx < N
template <typename T, std::size_t M, std::size_t N, std::size_t I,
          std::size_t J_idx>
struct Row {
  /**
   * @brief Recursively computes the negation of a matrix.
   *
   * This function negates the elements of a matrix at the specified indices
   * and stores the result in the result matrix. It uses template
   * metaprogramming to recursively access the elements based on the current
   * column index J_idx.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam I The current row index in the recursion.
   * @tparam J_idx The current column index in the recursion.
   * @param A The matrix to negate.
   * @param result The matrix where the result is stored.
   */
  static void compute(const Matrix<T, M, N> &A, Matrix<T, M, N> &result) {

    result.template set<I, J_idx>(-A.template get<I, J_idx>());
    Row<T, M, N, I, J_idx - 1>::compute(A, result);
  }
};

// column recursion termination
template <typename T, std::size_t M, std::size_t N, std::size_t I>
struct Row<T, M, N, I, 0> {
  /**
   * @brief Base case for the column negation.
   *
   * This function negates the first element of the specified row in the matrix
   * and stores the result in the result matrix when the recursion reaches the
   * base case (J_idx == 0).
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam I The current row index in the recursion.
   * @param A The matrix to negate.
   * @param result The matrix where the result is stored.
   */
  static void compute(const Matrix<T, M, N> &A, Matrix<T, M, N> &result) {

    result.template set<I, 0>(-A.template get<I, 0>());
  }
};

// when I_idx < M
template <typename T, std::size_t M, std::size_t N, std::size_t I_idx>
struct Column {
  /**
   * @brief Recursively computes the negation of a matrix row by row.
   *
   * This function negates the elements of a matrix for the current row index
   * I_idx and recursively calls itself for the next row index.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam I_idx The current row index in the recursion.
   * @param A The matrix to negate.
   * @param result The matrix where the result is stored.
   */
  static void compute(const Matrix<T, M, N> &A, Matrix<T, M, N> &result) {
    Row<T, M, N, I_idx, N - 1>::compute(A, result);
    Column<T, M, N, I_idx - 1>::compute(A, result);
  }
};

// row recursion termination
template <typename T, std::size_t M, std::size_t N> struct Column<T, M, N, 0> {
  /**
   * @brief Base case for the row negation.
   *
   * This function negates the elements of the first column in the matrix and
   * stores the result in the result matrix when the recursion reaches the base
   * case (I_idx == 0).
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @param A The matrix to negate.
   * @param result The matrix where the result is stored.
   */
  static void compute(const Matrix<T, M, N> &A, Matrix<T, M, N> &result) {
    Row<T, M, N, 0, N - 1>::compute(A, result);
  }
};

/**
 * @brief Computes the negation of a matrix.
 *
 * This function uses template metaprogramming to recursively negate the
 * elements of a matrix and store the result in another matrix.
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param A The matrix to negate.
 * @param result The matrix where the result is stored.
 */
template <typename T, std::size_t M, std::size_t N>
inline typename std::enable_if<
    !IndexRange::UseElementwisePack<T, M, N>::value>::type
compute(const Matrix<T, M, N> &A, Matrix<T, M, N> &result) {
  Column<T, M, N, M - 1>::compute(A, result);
}

/** @brief Negates each dense entry with bounded packs of contiguous rows. */
template <typename T, std::size_t M, std::size_t N>
inline typename std::enable_if<
    IndexRange::UseElementwisePack<T, M, N>::value>::type
compute(const Matrix<T, M, N> &A, Matrix<T, M, N> &result) {
  IndexRange::apply<N>([&](std::size_t j) {
    IndexRange::apply<M>([&](std::size_t i) {
      result.data[j][i] = static_cast<T>(-A.data[j][i]);
    });
  });
}

} // namespace MatrixMinus

/**
 * @brief Negates a matrix.
 *
 * This function computes the negation of a matrix A, which means it multiplies
 * each element of the matrix by -1, and returns the resulting matrix.
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param A The matrix to negate.
 * @return Matrix<T, M, N> The resulting negated matrix.
 */
template <typename T, std::size_t M, std::size_t N>
inline Matrix<T, M, N> operator-(const Matrix<T, M, N> &A) {
  Matrix<T, M, N> result;

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      result(i, j) = -A(i, j);
    }
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  MatrixMinus::compute<T, M, N>(A, result);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  return result;
}

/** @brief Converting a negated integer bit back to bool preserves its value. */
template <std::size_t M, std::size_t N>
inline Matrix<bool, M, N> operator-(const Matrix<bool, M, N> &A) {
  return A;
}

/* (Scalar) * (Matrix) */
namespace MatrixMultiplyScalar {

// when J_idx < N
template <typename T, std::size_t M, std::size_t N, std::size_t I,
          std::size_t J_idx>
struct Row {
  /**
   * @brief Recursively computes the product of a scalar and a matrix.
   *
   * This function multiplies the elements of a matrix by a scalar at the
   * specified indices and stores the result in the result matrix. It uses
   * template metaprogramming to recursively access the elements based on the
   * current column index J_idx.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam I The current row index in the recursion.
   * @tparam J_idx The current column index in the recursion.
   * @param scalar The scalar value to multiply with.
   * @param mat The matrix to multiply with the scalar.
   * @param result The matrix where the result is stored.
   */
  static void compute(const T &scalar, const Matrix<T, M, N> &mat,
                      Matrix<T, M, N> &result) {

    result.template set<I, J_idx>(scalar * mat.template get<I, J_idx>());
    Row<T, M, N, I, J_idx - 1>::compute(scalar, mat, result);
  }
};

// column recursion termination
template <typename T, std::size_t M, std::size_t N, std::size_t I>
struct Row<T, M, N, I, 0> {
  /**
   * @brief Base case for the column multiplication.
   *
   * This function multiplies the first element of the specified row in the
   * matrix by the scalar and stores the result in the result matrix when the
   * recursion reaches the base case (J_idx == 0).
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam I The current row index in the recursion.
   * @param scalar The scalar value to multiply with.
   * @param mat The matrix to multiply with the scalar.
   * @param result The matrix where the result is stored.
   */
  static void compute(const T &scalar, const Matrix<T, M, N> &mat,
                      Matrix<T, M, N> &result) {

    result.template set<I, 0>(scalar * mat.template get<I, 0>());
  }
};

// when I_idx < M
template <typename T, std::size_t M, std::size_t N, std::size_t I_idx>
struct Column {
  /**
   * @brief Recursively computes the product of a scalar and a matrix row by
   * row.
   *
   * This function multiplies the elements of a matrix for the current row index
   * I_idx by a scalar and recursively calls itself for the next row index.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam I_idx The current row index in the recursion.
   * @param scalar The scalar value to multiply with.
   * @param mat The matrix to multiply with the scalar.
   * @param result The matrix where the result is stored.
   */
  static void compute(const T &scalar, const Matrix<T, M, N> &mat,
                      Matrix<T, M, N> &result) {
    Row<T, M, N, I_idx, N - 1>::compute(scalar, mat, result);
    Column<T, M, N, I_idx - 1>::compute(scalar, mat, result);
  }
};

// row recursion termination
template <typename T, std::size_t M, std::size_t N> struct Column<T, M, N, 0> {
  /**
   * @brief Base case for the row multiplication.
   *
   * This function multiplies the elements of the first column in the matrix by
   * the scalar and stores the result in the result matrix when the recursion
   * reaches the base case (I_idx == 0).
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @param scalar The scalar value to multiply with.
   * @param mat The matrix to multiply with the scalar.
   * @param result The matrix where the result is stored.
   */
  static void compute(const T &scalar, const Matrix<T, M, N> &mat,
                      Matrix<T, M, N> &result) {
    Row<T, M, N, 0, N - 1>::compute(scalar, mat, result);
  }
};

/**
 * @brief Scales each element of a dense matrix by a left scalar operand.
 */
struct Shared {
  /**
   * @brief Stores the product of the scalar and each matrix entry.
   *
   * @tparam T Scalar type of the matrix or vector elements.
   * @tparam M Number of rows.
   * @tparam N Number of columns.
   * @param scalar Scalar operand applied to each element.
   * @param mat Input matrix.
   * @param result Destination for the computed values.
   */
  template <typename T, std::size_t M, std::size_t N>
  static void compute(const T &scalar, const Matrix<T, M, N> &mat,
                      Matrix<T, M, N> &result) {
    IndexRange::apply_matrix_reverse<M, N>([&](std::size_t i, std::size_t j) {
      result(i, j) = static_cast<T>(scalar * mat(i, j));
    });
  }
};

/**
 * @brief Computes the product of a scalar and a matrix.
 *
 * This function uses template metaprogramming to recursively multiply the
 * elements of a matrix by a scalar and store the result in another matrix.
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param scalar The scalar value to multiply with.
 * @param mat The matrix to multiply with the scalar.
 * @param result The matrix where the result is stored.
 */
template <typename T, std::size_t M, std::size_t N>
inline void compute(const T &scalar, const Matrix<T, M, N> &mat,
                    Matrix<T, M, N> &result) {
  using Kernel =
      IndexRange::SelectTraversal<T, M, N, 1, Shared, Column<T, M, N, M - 1>>;
  Kernel::compute(scalar, mat, result);
}

} // namespace MatrixMultiplyScalar

/**
 * @brief Multiplies a scalar with a matrix.
 *
 * This function computes the product of a scalar and a matrix, which means it
 * multiplies each element of the matrix by the scalar, and returns the
 * resulting matrix.
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param scalar The scalar value to multiply with.
 * @param mat The matrix to multiply with the scalar.
 * @return Matrix<T, M, N> The resulting matrix after multiplication.
 */
template <typename T, std::size_t M, std::size_t N>
inline Matrix<T, M, N> operator*(const T &scalar, const Matrix<T, M, N> &mat) {
  Matrix<T, M, N> result;

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  for (std::size_t j = 0; j < M; ++j) {
    for (std::size_t k = 0; k < N; ++k) {
      result(j, k) = scalar * mat(j, k);
    }
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  MatrixMultiplyScalar::compute<T, M, N>(scalar, mat, result);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  return result;
}

/**
 * @brief Multiplies a matrix with a scalar.
 *
 * This function computes the product of a matrix and a scalar, which means it
 * multiplies each element of the matrix by the scalar, and returns the
 * resulting matrix.
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param mat The matrix to multiply with the scalar.
 * @param scalar The scalar value to multiply with.
 * @return Matrix<T, M, N> The resulting matrix after multiplication.
 */
template <typename T, std::size_t M, std::size_t N>
inline Matrix<T, M, N> operator*(const Matrix<T, M, N> &mat, const T &scalar) {
  Matrix<T, M, N> result;

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  for (std::size_t j = 0; j < M; ++j) {
    for (std::size_t k = 0; k < N; ++k) {
      result(j, k) = scalar * mat(j, k);
    }
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  MatrixMultiplyScalar::compute<T, M, N>(scalar, mat, result);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  return result;
}

/* Matrix multiply Vector */
namespace MatrixMultiplyVector {

// when J_idx < N
template <typename T, std::size_t M, std::size_t N, std::size_t I,
          std::size_t J>
struct Core {
  /**
   * @brief Recursively computes the dot product of a matrix row and a vector.
   *
   * This function computes the dot product of the I-th row of the matrix with
   * the vector at index J and recursively calls itself for the next column
   * index J - 1.
   *
   * @tparam T The type of the matrix and vector elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam I The current row index in the recursion.
   * @tparam J The current column index in the recursion.
   * @param mat The matrix to multiply with the vector.
   * @param vec The vector to multiply with the matrix.
   * @return T The computed dot product for the specified row and column.
   */
  static T compute(const Matrix<T, M, N> &mat, const Vector<T, N> &vec) {

    return mat.template get<I, J>() * vec[J] +
           Core<T, M, N, I, J - 1>::compute(mat, vec);
  }
};

// if J == 0
template <typename T, std::size_t M, std::size_t N, std::size_t I>
struct Core<T, M, N, I, 0> {
  static T compute(const Matrix<T, M, N> &mat, const Vector<T, N> &vec) {
    return mat.template get<I, 0>() * vec[0];
  }
};

// column recursion
template <typename T, std::size_t M, std::size_t N, std::size_t I>
struct Column {
  /**
   * @brief Recursively computes the dot product of a matrix row and a vector.
   *
   * This function computes the dot product for the I-th row of the matrix and
   * recursively calls itself for the next row index I - 1.
   *
   * @tparam T The type of the matrix and vector elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam I The current row index in the recursion.
   * @param mat The matrix to multiply with the vector.
   * @param vec The vector to multiply with the matrix.
   * @param result The vector where the result is stored.
   */
  static void compute(const Matrix<T, M, N> &mat, const Vector<T, N> &vec,
                      Vector<T, M> &result) {
    result[I] = Core<T, M, N, I, N - 1>::compute(mat, vec);
    Column<T, M, N, I - 1>::compute(mat, vec, result);
  }
};

// if I == 0
template <typename T, std::size_t M, std::size_t N> struct Column<T, M, N, 0> {
  /**
   * @brief Base case for the row multiplication.
   *
   * This function computes the dot product for the first column of the matrix
   * and stores the result in the result vector when the recursion reaches the
   * base case (I == 0).
   *
   * @tparam T The type of the matrix and vector elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @param mat The matrix to multiply with the vector.
   * @param vec The vector to multiply with the matrix.
   * @param result The vector where the result is stored.
   */
  static void compute(const Matrix<T, M, N> &mat, const Vector<T, N> &vec,
                      Vector<T, M> &result) {
    result[0] = Core<T, M, N, 0, N - 1>::compute(mat, vec);
  }
};

/**
 * @brief Computes a dense matrix times a vector, one row at a time.
 */
struct Shared {
  /**
   * @brief Forms each output from the inner product of a matrix row and the
   * input vector.
   *
   * @tparam T Scalar type of the matrix or vector elements.
   * @tparam M Number of rows.
   * @tparam N Number of columns.
   * @param mat Input matrix.
   * @param vec Input vector.
   * @param result Vector of M row products.
   */
  template <typename T, std::size_t M, std::size_t N>
  static void compute(const Matrix<T, M, N> &mat, const Vector<T, N> &vec,
                      Vector<T, M> &result) {
    IndexRange::apply<M>([&](std::size_t offset) {
      const auto i = M - 1 - offset;
      result[i] = IndexRange::sum_products<T, N>(
          [&](std::size_t k) { return mat(i, k) * vec[k]; });
    });
  }
};

/**
 * @brief Computes the product of a matrix and a vector.
 *
 * This function uses template metaprogramming to recursively compute the dot
 * product of each row of the matrix with the vector and store the results in a
 * new vector.
 *
 * @tparam T The type of the matrix and vector elements.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param mat The matrix to multiply with the vector.
 * @param vec The vector to multiply with the matrix.
 * @param result The vector where the result is stored.
 */
template <typename T, std::size_t M, std::size_t N>
inline void compute(const Matrix<T, M, N> &mat, const Vector<T, N> &vec,
                    Vector<T, M> &result) {
  using Kernel =
      IndexRange::SelectTraversal<T, M, N, 1, Shared, Column<T, M, N, M - 1>>;
  Kernel::compute(mat, vec, result);
}

} // namespace MatrixMultiplyVector

/**
 * @brief Multiplies a matrix with a vector.
 *
 * This function computes the product of a matrix and a vector, which means it
 * performs the dot product of each row of the matrix with the vector, and
 * returns the resulting vector.
 *
 * @tparam T The type of the matrix and vector elements.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param mat The matrix to multiply with the vector.
 * @param vec The vector to multiply with the matrix.
 * @return Vector<T, M> The resulting vector after multiplication.
 */
template <typename T, std::size_t M, std::size_t N>
inline Vector<T, M> operator*(const Matrix<T, M, N> &mat,
                              const Vector<T, N> &vec) {
  Vector<T, M> result;

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  for (std::size_t i = 0; i < M; ++i) {
    T sum = 0;
    for (std::size_t j = 0; j < N; ++j) {
      sum += mat(i, j) * vec[j];
    }
    result[i] = sum;
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  MatrixMultiplyVector::compute<T, M, N>(mat, vec, result);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  return result;
}

namespace VectorMultiplyMatrix {

// calculate if K_idx > 0
template <typename T, std::size_t L, std::size_t N, std::size_t J,
          std::size_t K_idx>
struct Core {
  /**
   * @brief Recursively computes the product of a vector element and a matrix
   * column.
   *
   * This function multiplies the K_idx-th element of the vector with the J-th
   * column of the matrix and recursively calls itself for the next index K_idx
   * - 1.
   *
   * @tparam T The type of the vector and matrix elements.
   * @tparam L The size of the vector.
   * @tparam N The number of columns in the matrix.
   * @tparam J The current column index in the recursion.
   * @tparam K_idx The current index in the vector.
   * @param vec The vector to multiply with the matrix.
   * @param mat The matrix to multiply with the vector.
   * @param result The matrix where the result is stored.
   */
  static void compute(const Vector<T, L> &vec, const Matrix<T, 1, N> &mat,
                      Matrix<T, L, N> &result) {

    result.template set<K_idx, J>(vec[K_idx] * mat.template get<0, J>());
    Core<T, L, N, J, K_idx - 1>::compute(vec, mat, result);
  }
};

// if K_idx = 0
template <typename T, std::size_t L, std::size_t N, std::size_t J>
struct Core<T, L, N, J, 0> {
  /**
   * @brief Base case for the vector-matrix multiplication.
   *
   * This function multiplies the first element of the vector with the J-th
   * column of the matrix and stores the result in the result matrix when the
   * recursion reaches the base case (K_idx == 0).
   *
   * @tparam T The type of the vector and matrix elements.
   * @tparam L The size of the vector.
   * @tparam N The number of columns in the matrix.
   * @tparam J The current column index in the recursion.
   * @param vec The vector to multiply with the matrix.
   * @param mat The matrix to multiply with the vector.
   * @param result The matrix where the result is stored.
   */
  static void compute(const Vector<T, L> &vec, const Matrix<T, 1, N> &mat,
                      Matrix<T, L, N> &result) {
    result.template set<0, J>(vec[0] * mat.template get<0, J>());
  }
};

// row recursion
template <typename T, std::size_t L, std::size_t N, std::size_t J> struct Row {
  /**
   * @brief Recursively computes the product of a vector and a matrix column.
   *
   * This function computes the product for the J-th column of the matrix and
   * recursively calls itself for the next column index J - 1.
   *
   * @tparam T The type of the vector and matrix elements.
   * @tparam L The size of the vector.
   * @tparam N The number of columns in the matrix.
   * @tparam J The current column index in the recursion.
   * @param vec The vector to multiply with the matrix.
   * @param mat The matrix to multiply with the vector.
   * @param result The matrix where the result is stored.
   */
  static void compute(const Vector<T, L> &vec, const Matrix<T, 1, N> &mat,
                      Matrix<T, L, N> &result) {
    Core<T, L, N, J, L - 1>::compute(vec, mat, result);
    Row<T, L, N, J - 1>::compute(vec, mat, result);
  }
};

// if J = 0
template <typename T, std::size_t L, std::size_t N> struct Row<T, L, N, 0> {
  /**
   * @brief Base case for the column multiplication.
   *
   * This function computes the product for the first row of the matrix and
   * stores the result in the result matrix when the recursion reaches the base
   * case (J == 0).
   *
   * @tparam T The type of the vector and matrix elements.
   * @tparam L The size of the vector.
   * @tparam N The number of columns in the matrix.
   * @param vec The vector to multiply with the matrix.
   * @param mat The matrix to multiply with the vector.
   * @param result The matrix where the result is stored.
   */
  static void compute(const Vector<T, L> &vec, const Matrix<T, 1, N> &mat,
                      Matrix<T, L, N> &result) {
    Core<T, L, N, 0, L - 1>::compute(vec, mat, result);
  }
};

/**
 * @brief Forms the outer product of a vector and a one-row matrix.
 */
struct Shared {
  /**
   * @brief Multiplies each vector entry by every element in the input row.
   *
   * @tparam T Scalar type of the matrix or vector elements.
   * @tparam L Length of the input vector.
   * @tparam N Number of columns.
   * @param vec Input vector.
   * @param mat One-row matrix supplying the right factor.
   * @param result Destination L-by-N outer product.
   */
  template <typename T, std::size_t L, std::size_t N>
  static void compute(const Vector<T, L> &vec, const Matrix<T, 1, N> &mat,
                      Matrix<T, L, N> &result) {
    IndexRange::apply_matrix_reverse<N, L>([&](std::size_t j, std::size_t i) {
      result(i, j) = static_cast<T>(vec[i] * mat(0, j));
    });
  }
};

/**
 * @brief Computes the product of a vector and a matrix.
 *
 * This function uses template metaprogramming to recursively compute the
 * product of each element of the vector with the corresponding column of the
 * matrix and store the results in a new matrix.
 *
 * @tparam T The type of the vector and matrix elements.
 * @tparam L The size of the vector.
 * @tparam M The number of columns in the matrix (should be 1).
 * @tparam N The number of rows in the matrix.
 * @param vec The vector to multiply with the matrix.
 * @param mat The matrix to multiply with the vector.
 * @param result The matrix where the result is stored.
 */
template <typename T, std::size_t L, std::size_t M, std::size_t N>
inline void compute(const Vector<T, L> &vec, const Matrix<T, M, N> &mat,
                    Matrix<T, L, N> &result) {
  using Kernel =
      IndexRange::SelectTraversal<T, L, N, 1, Shared, Row<T, L, N, N - 1>>;
  Kernel::compute(vec, mat, result);
}

} // namespace VectorMultiplyMatrix

/**
 * @brief Multiplies a vector with a matrix.
 *
 * This function computes the product of a vector and a matrix, which means it
 * multiplies each element of the vector with the corresponding column of the
 * matrix, and returns the resulting matrix.
 *
 * @tparam T The type of the vector and matrix elements.
 * @tparam L The size of the vector.
 * @tparam M The number of rows in the matrix (should be 1).
 * @tparam N The number of columns in the matrix.
 * @param vec The vector to multiply with the matrix.
 * @param mat The matrix to multiply with the vector.
 * @return Matrix<T, L, N> The resulting matrix after multiplication.
 */
template <typename T, std::size_t L, std::size_t M, std::size_t N>
inline Matrix<T, L, N> operator*(const Vector<T, L> &vec,
                                 const Matrix<T, M, N> &mat) {
  static_assert(M == 1, "Invalid size.");
  Matrix<T, L, N> result;

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  for (std::size_t j = 0; j < N; ++j) {
    for (std::size_t k = 0; k < L; ++k) {
      result(k, j) = vec[k] * mat(0, j);
    }
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  VectorMultiplyMatrix::compute<T, L, M, N>(vec, mat, result);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  return result;
}

/* (Column Vector) * (Matrix) */
namespace ColumnVectorMultiplyMatrix {

// calculation when I > 0
template <typename T, std::size_t M, std::size_t N, std::size_t J,
          std::size_t I>
struct Core {
  /**
   * @brief Recursively computes the product of a column vector element and a
   * matrix row.
   *
   * This function multiplies the I-th element of the column vector with the
   * J-th row of the matrix and recursively calls itself for the next index I
   * - 1.
   *
   * @tparam T The type of the column vector and matrix elements.
   * @tparam M The size of the column vector.
   * @tparam N The number of columns in the matrix.
   * @tparam J The current row index in the recursion.
   * @tparam I The current index in the column vector.
   * @param vec The column vector to multiply with the matrix.
   * @param mat The matrix to multiply with the column vector.
   * @return T The computed product for the specified row and index.
   */
  static T compute(const ColVector<T, M> &vec, const Matrix<T, M, N> &mat) {
    return vec[I] * mat.template get<I, J>() +
           Core<T, M, N, J, I - 1>::compute(vec, mat);
  }
};

// if I = 0
template <typename T, std::size_t M, std::size_t N, std::size_t J>
struct Core<T, M, N, J, 0> {
  /**
   * @brief Base case for the column vector-matrix multiplication.
   *
   * This function multiplies the first element of the column vector with the
   * J-th row of the matrix and returns the result when the recursion reaches
   * the base case (I == 0).
   *
   * @tparam T The type of the column vector and matrix elements.
   * @tparam M The size of the column vector.
   * @tparam N The number of columns in the matrix.
   * @tparam J The current row index in the recursion.
   * @param vec The column vector to multiply with the matrix.
   * @param mat The matrix to multiply with the column vector.
   * @return T The computed product for the specified row and index.
   */
  static T compute(const ColVector<T, M> &vec, const Matrix<T, M, N> &mat) {
    return vec[0] * mat.template get<0, J>();
  }
};

// row recursion
template <typename T, std::size_t M, std::size_t N, std::size_t J> struct Row {
  /**
   * @brief Recursively computes the product of a column vector and a matrix
   * row by row.
   *
   * This function computes the product for the J-th row of the matrix and
   * recursively calls itself for the next row index J - 1.
   *
   * @tparam T The type of the column vector and matrix elements.
   * @tparam M The size of the column vector.
   * @tparam N The number of columns in the matrix.
   * @tparam J The current row index in the recursion.
   * @param vec The column vector to multiply with the matrix.
   * @param mat The matrix to multiply with the column vector.
   * @param result The column vector where the result is stored.
   */
  static void compute(const ColVector<T, M> &vec, const Matrix<T, M, N> &mat,
                      ColVector<T, N> &result) {
    result[J] = Core<T, M, N, J, M - 1>::compute(vec, mat);
    Row<T, M, N, J - 1>::compute(vec, mat, result);
  }
};

// if J = 0
template <typename T, std::size_t M, std::size_t N> struct Row<T, M, N, 0> {
  /**
   * @brief Base case for the column multiplication.
   *
   * This function computes the product for the first column of the matrix and
   * stores the result in the result column vector when the recursion reaches
   * the base case (J == 0).
   *
   * @tparam T The type of the column vector and matrix elements.
   * @tparam M The size of the column vector.
   * @tparam N The number of columns in the matrix.
   * @param vec The column vector to multiply with the matrix.
   * @param mat The matrix to multiply with the column vector.
   * @param result The column vector where the result is stored.
   */
  static void compute(const ColVector<T, M> &vec, const Matrix<T, M, N> &mat,
                      ColVector<T, N> &result) {
    result[0] = Core<T, M, N, 0, M - 1>::compute(vec, mat);
  }
};

/**
 * @brief Multiplies a ColVector on the left by a dense matrix.
 */
struct Shared {
  /**
   * @brief Computes one inner product with the input vector for each matrix
   * column.
   *
   * @tparam T Scalar type of the matrix or vector elements.
   * @tparam M Number of rows.
   * @tparam N Number of columns.
   * @param vec Vector of M left-hand coefficients.
   * @param mat Input matrix.
   * @param result Destination ColVector of length N.
   */
  template <typename T, std::size_t M, std::size_t N>
  static void compute(const ColVector<T, M> &vec, const Matrix<T, M, N> &mat,
                      ColVector<T, N> &result) {
    IndexRange::apply<N>([&](std::size_t offset) {
      const auto i = N - 1 - offset;
      result[i] = IndexRange::sum_products<T, M>(
          [&](std::size_t k) { return vec[k] * mat(k, i); });
    });
  }
};

/**
 * @brief Computes the product of a column vector and a matrix.
 *
 * This function uses template metaprogramming to recursively compute the
 * product of each element of the column vector with the corresponding row of
 * the matrix and store the results in a new column vector.
 *
 * @tparam T The type of the column vector and matrix elements.
 * @tparam M The size of the column vector.
 * @tparam N The number of columns in the matrix.
 * @param vec The column vector to multiply with the matrix.
 * @param mat The matrix to multiply with the column vector.
 * @param result The column vector where the result is stored.
 */
template <typename T, std::size_t M, std::size_t N>
inline void compute(const ColVector<T, M> &vec, const Matrix<T, M, N> &mat,
                    ColVector<T, N> &result) {
  using Kernel =
      IndexRange::SelectTraversal<T, M, N, 1, Shared, Row<T, M, N, N - 1>>;
  Kernel::compute(vec, mat, result);
}

} // namespace ColumnVectorMultiplyMatrix

/**
 * @brief Multiplies a column vector with a matrix.
 *
 * This function computes the product of a column vector and a matrix, which
 * means it multiplies each element of the column vector with the corresponding
 * row of the matrix, and returns the resulting column vector.
 *
 * @tparam T The type of the column vector and matrix elements.
 * @tparam M The size of the column vector.
 * @tparam N The number of columns in the matrix.
 * @param vec The column vector to multiply with the matrix.
 * @param mat The matrix to multiply with the column vector.
 * @return ColVector<T, N> The resulting column vector after multiplication.
 */
template <typename T, std::size_t M, std::size_t N>
inline ColVector<T, N> operator*(const ColVector<T, M> &vec,
                                 const Matrix<T, M, N> &mat) {
  ColVector<T, N> result;

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  for (std::size_t j = 0; j < N; ++j) {
    T sum = 0;
    for (std::size_t i = 0; i < M; ++i) {
      sum += vec[i] * mat(i, j);
    }
    result[j] = sum;
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  ColumnVectorMultiplyMatrix::compute<T, M, N>(vec, mat, result);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  return result;
}

/* Matrix Multiply Matrix */
namespace MatrixMultiplyMatrix {

// when K_idx < K
template <typename T, std::size_t M, std::size_t K, std::size_t N,
          std::size_t I, std::size_t J, std::size_t K_idx>
struct Core {
  /**
   * @brief Recursively computes the product of two matrices.
   *
   * This function computes the dot product of the I-th row of matrix A and the
   * J-th column of matrix B, and recursively calls itself for the next index
   * K_idx - 1.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in matrix A.
   * @tparam K The number of columns in matrix A and rows in matrix B.
   * @tparam N The number of columns in matrix B.
   * @tparam I The current row index in matrix A.
   * @tparam J The current column index in matrix B.
   * @tparam K_idx The current index in the multiplication.
   * @param A The first matrix to multiply.
   * @param B The second matrix to multiply.
   * @return T The computed product for the specified row and column.
   */
  static T compute(const Matrix<T, M, K> &A, const Matrix<T, K, N> &B) {

    return A.template get<I, K_idx>() * B.template get<K_idx, J>() +
           Core<T, M, K, N, I, J, K_idx - 1>::compute(A, B);
  }
};

// when K_idx reached 0
template <typename T, std::size_t M, std::size_t K, std::size_t N,
          std::size_t I, std::size_t J>
struct Core<T, M, K, N, I, J, 0> {
  /**
   * @brief Base case for the matrix multiplication.
   *
   * This function computes the product of the I-th row of matrix A and the
   * J-th column of matrix B when the recursion reaches the base case (K_idx ==
   * 0).
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in matrix A.
   * @tparam K The number of columns in matrix A and rows in matrix B.
   * @tparam N The number of columns in matrix B.
   * @tparam I The current row index in matrix A.
   * @tparam J The current column index in matrix B.
   * @param A The first matrix to multiply.
   * @param B The second matrix to multiply.
   * @return T The computed product for the specified row and column.
   */
  static T compute(const Matrix<T, M, K> &A, const Matrix<T, K, N> &B) {

    return A.template get<I, 0>() * B.template get<0, J>();
  }
};

/** @brief The first product of two bits is true when both bits are set. */
template <std::size_t M, std::size_t K, std::size_t N, std::size_t I,
          std::size_t J>
struct Core<bool, M, K, N, I, J, 0> {
  static bool compute(const Matrix<bool, M, K> &A,
                      const Matrix<bool, K, N> &B) {
    return A.template get<I, 0>() && B.template get<0, J>();
  }
};

// After completing the J column, go to the next row I
template <typename T, std::size_t M, std::size_t K, std::size_t N,
          std::size_t I, std::size_t J>
struct Row {
  /**
   * @brief Recursively computes the product of two matrices column by column.
   *
   * This function computes the product for the J-th column of matrix B and
   * recursively calls itself for the next column index J - 1.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in matrix A.
   * @tparam K The number of columns in matrix A and rows in matrix B.
   * @tparam N The number of columns in matrix B.
   * @tparam I The current row index in matrix A.
   * @tparam J The current column index in matrix B.
   * @param A The first matrix to multiply.
   * @param B The second matrix to multiply.
   * @param result The resulting matrix where the product is stored.
   */
  static void compute(const Matrix<T, M, K> &A, const Matrix<T, K, N> &B,
                      Matrix<T, M, N> &result) {

    result.template set<I, J>(Core<T, M, K, N, I, J, K - 1>::compute(A, B));
    Row<T, M, K, N, I, J - 1>::compute(A, B, result);
  }
};

// Row recursive termination
template <typename T, std::size_t M, std::size_t K, std::size_t N,
          std::size_t I>
struct Row<T, M, K, N, I, 0> {
  /**
   * @brief Base case for the column multiplication.
   *
   * This function computes the product for the first row of matrix B and
   * stores the result in the result matrix when the recursion reaches the base
   * case (J == 0).
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in matrix A.
   * @tparam K The number of columns in matrix A and rows in matrix B.
   * @tparam N The number of columns in matrix B.
   * @tparam I The current row index in matrix A.
   * @param A The first matrix to multiply.
   * @param B The second matrix to multiply.
   * @param result The resulting matrix where the product is stored.
   */
  static void compute(const Matrix<T, M, K> &A, const Matrix<T, K, N> &B,
                      Matrix<T, M, N> &result) {

    result.template set<I, 0>(Core<T, M, K, N, I, 0, K - 1>::compute(A, B));
  }
};

// proceed to the next row after completing the I row
template <typename T, std::size_t M, std::size_t K, std::size_t N,
          std::size_t I>
struct Column {
  /**
   * @brief Recursively computes the product of two matrices row by row.
   *
   * This function computes the product for the I-th row of matrix A and
   * recursively calls itself for the next row index I - 1.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in matrix A.
   * @tparam K The number of columns in matrix A and rows in matrix B.
   * @tparam N The number of columns in matrix B.
   * @tparam I The current row index in matrix A.
   * @param A The first matrix to multiply.
   * @param B The second matrix to multiply.
   * @param result The resulting matrix where the product is stored.
   */
  static void compute(const Matrix<T, M, K> &A, const Matrix<T, K, N> &B,
                      Matrix<T, M, N> &result) {
    Row<T, M, K, N, I, N - 1>::compute(A, B, result);
    Column<T, M, K, N, I - 1>::compute(A, B, result);
  }
};

// Column recursive termination
template <typename T, std::size_t M, std::size_t K, std::size_t N>
struct Column<T, M, K, N, 0> {
  /**
   * @brief Base case for the row multiplication.
   *
   * This function computes the product for the first column of matrix A and
   * stores the result in the result matrix when the recursion reaches the base
   * case (I == 0).
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in matrix A.
   * @tparam K The number of columns in matrix A and rows in matrix B.
   * @tparam N The number of columns in matrix B.
   * @param A The first matrix to multiply.
   * @param B The second matrix to multiply.
   * @param result The resulting matrix where the product is stored.
   */
  static void compute(const Matrix<T, M, K> &A, const Matrix<T, K, N> &B,
                      Matrix<T, M, N> &result) {
    Row<T, M, K, N, 0, N - 1>::compute(A, B, result);
  }
};

/**
 * @brief Computes the product of two matrices.
 *
 * This function uses template metaprogramming to recursively compute the
 * product of each row of matrix A with each column of matrix B and store the
 * results in a new matrix.
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of rows in matrix A.
 * @tparam K The number of columns in matrix A and rows in matrix B.
 * @tparam N The number of columns in matrix B.
 * @param A The first matrix to multiply.
 * @param B The second matrix to multiply.
 * @param result The resulting matrix where the product is stored.
 */
template <typename T, std::size_t M, std::size_t K, std::size_t N>
inline typename std::enable_if<
    !IndexRange::UseArithmeticPack<T, M, N, K>::value>::type
compute(const Matrix<T, M, K> &A, const Matrix<T, K, N> &B,
        Matrix<T, M, N> &result) {
  Column<T, M, K, N, M - 1>::compute(A, B, result);
}

/**
 * @brief Accumulates each output column in increasing inner-index order.
 *
 * The first product initializes each entry. Every subsequent product is
 * added on the left and the partial sum is converted back to the element type.
 */
template <typename T, std::size_t M, std::size_t K, std::size_t N>
inline typename std::enable_if<
    IndexRange::UseArithmeticPack<T, M, N, K>::value>::type
compute(const Matrix<T, M, K> &A, const Matrix<T, K, N> &B,
        Matrix<T, M, N> &result) {
  IndexRange::apply<(K == 0 ? 0 : N)>([&](std::size_t j) {
    auto &dest = result.data[j];
    const auto &right = B.data[j];
    IndexRange::apply<M>([&](std::size_t i) {
      const auto first = A.data[0][i] * right[0];
      dest[i] = static_cast<T>(first);
    });
    IndexRange::Range<(K == 0 ? 0 : K - 1)>::run(1, [&](std::size_t k) {
      const auto &left = A.data[k];
      const T factor = right[k];
      IndexRange::apply<M>([&](std::size_t i) {
        dest[i] = static_cast<T>(left[i] * factor + static_cast<T>(dest[i]));
      });
    });
  });
}

} // namespace MatrixMultiplyMatrix

/**
 * @brief Multiplies two matrices.
 *
 * This function computes the product of two matrices A and B, which means it
 * performs matrix multiplication, and returns the resulting matrix.
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of rows in matrix A.
 * @tparam K The number of columns in matrix A and rows in matrix B.
 * @tparam N The number of columns in matrix B.
 * @param A The first matrix to multiply.
 * @param B The second matrix to multiply.
 * @return Matrix<T, M, N> The resulting matrix after multiplication.
 */
template <typename T, std::size_t M, std::size_t K, std::size_t N>
inline Matrix<T, M, N> operator*(const Matrix<T, M, K> &A,
                                 const Matrix<T, K, N> &B) {
  Matrix<T, M, N> result;

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      T sum = 0;
      for (std::size_t k = 0; k < K; ++k) {
        IndexRange::Accumulate<std::is_arithmetic<T>::value>::run(
            sum, A(i, k) * B(k, j));
      }
      result(i, j) = sum;
    }
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  MatrixMultiplyMatrix::compute<T, M, K, N>(A, B, result);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  return result;
}

/* Transpose */
namespace MatrixTranspose {

// when J_idx < N
template <typename T, std::size_t M, std::size_t N, std::size_t I,
          std::size_t J_idx>
struct Row {
  /**
   * @brief Recursively computes the transpose of a matrix column by column.
   *
   * This function computes the J_idx-th column of the transposed matrix
   * and recursively calls itself for the next column index J_idx - 1.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam I The current row index in the matrix.
   * @tparam J_idx The current column index in the recursion.
   * @param A The matrix to transpose.
   * @param result The resulting transposed matrix where the product is stored.
   */
  static void compute(const Matrix<T, M, N> &A, Matrix<T, N, M> &result) {

    result.template set<J_idx, I>(A.template get<I, J_idx>());
    Row<T, M, N, I, J_idx - 1>::compute(A, result);
  }
};

// column recursion termination
template <typename T, std::size_t M, std::size_t N, std::size_t I>
struct Row<T, M, N, I, 0> {
  /**
   * @brief Base case for the column transposition.
   *
   * This function computes the first row of the transposed matrix
   * and stores the result in the result matrix when the recursion reaches
   * the base case (J_idx == 0).
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam I The current row index in the matrix.
   * @param A The matrix to transpose.
   * @param result The resulting transposed matrix where the product is stored.
   */
  static void compute(const Matrix<T, M, N> &A, Matrix<T, N, M> &result) {

    result.template set<0, I>(A.template get<I, 0>());
  }
};

// when I_idx < M
template <typename T, std::size_t M, std::size_t N, std::size_t I_idx>
struct Column {
  /**
   * @brief Recursively computes the transpose of a matrix row by row.
   *
   * This function computes the I_idx-th row of the transposed matrix
   * and recursively calls itself for the next row index I_idx - 1.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam I_idx The current row index in the recursion.
   * @param A The matrix to transpose.
   * @param result The resulting transposed matrix where the product is stored.
   */
  static void compute(const Matrix<T, M, N> &A, Matrix<T, N, M> &result) {
    Row<T, M, N, I_idx, N - 1>::compute(A, result);
    Column<T, M, N, I_idx - 1>::compute(A, result);
  }
};

// row recursion termination
template <typename T, std::size_t M, std::size_t N> struct Column<T, M, N, 0> {
  /**
   * @brief Base case for the row transposition.
   *
   * This function computes the first column of the transposed matrix
   * and stores the result in the result matrix when the recursion reaches
   * the base case (I_idx == 0).
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @param A The matrix to transpose.
   * @param result The resulting transposed matrix where the product is stored.
   */
  static void compute(const Matrix<T, M, N> &A, Matrix<T, N, M> &result) {
    Row<T, M, N, 0, N - 1>::compute(A, result);
  }
};

/**
 * @brief Transposes dense storage by exchanging row and column coordinates.
 */
struct Shared {
  /**
   * @brief Copies each source element to the corresponding transposed
   * coordinate.
   *
   * @tparam T Scalar type of the matrix or vector elements.
   * @tparam M Number of rows.
   * @tparam N Number of columns.
   * @param A Input M-by-N matrix.
   * @param result Destination N-by-M matrix.
   */
  template <typename T, std::size_t M, std::size_t N>
  static void compute(const Matrix<T, M, N> &A, Matrix<T, N, M> &result) {
    IndexRange::apply_matrix_reverse<M, N>(
        [&](std::size_t i, std::size_t j) { result(j, i) = A(i, j); });
  }
};

/**
 * @brief Computes the transpose of a matrix.
 *
 * This function uses template metaprogramming to recursively compute the
 * transpose of a matrix by swapping cols and rows, and store the results in
 * a new matrix.
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param A The matrix to transpose.
 * @param result The resulting transposed matrix where the product is stored.
 */
template <typename T, std::size_t M, std::size_t N>
inline void compute(const Matrix<T, M, N> &A, Matrix<T, N, M> &result) {
  using Kernel =
      IndexRange::SelectTraversal<T, M, N, 1, Shared, Column<T, M, N, M - 1>>;
  Kernel::compute(A, result);
}

} // namespace MatrixTranspose

/**
 * @brief Transposes a matrix.
 *
 * This function computes the transpose of a matrix A, which means it swaps its
 * cols and rows, and returns the resulting transposed matrix.
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of rows in the matrix A.
 * @tparam N The number of columns in the matrix A.
 * @param mat The matrix to transpose.
 * @return Matrix<T, N, M> The resulting transposed matrix.
 */
template <typename T, std::size_t M, std::size_t N>
inline Matrix<T, N, M> output_matrix_transpose(const Matrix<T, M, N> &mat) {
  Matrix<T, N, M> result;

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      result(j, i) = mat(i, j);
    }
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  MatrixTranspose::compute<T, M, N>(mat, result);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  return result;
}

/* Upper Triangular Matrix Multiply Matrix */
namespace UpperTriangularMultiplyMatrix {

// when K_idx >= I
template <typename T, std::size_t M, std::size_t K, std::size_t N,
          std::size_t I, std::size_t J, std::size_t K_idx>
struct Core {
  /**
   * @brief Recursively computes the product of two matrices for upper
   * triangular matrices.
   *
   * This function computes the dot product of the I-th row of matrix A and the
   * J-th column of matrix B, and recursively calls itself for the next index
   * K_idx - 1.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in matrix A.
   * @tparam K The number of columns in matrix A and rows in matrix B.
   * @tparam N The number of columns in matrix B.
   * @tparam I The current row index in matrix A.
   * @tparam J The current column index in matrix B.
   * @tparam K_idx The current index in the multiplication.
   * @param A The first matrix to multiply.
   * @param B The second matrix to multiply.
   * @return T The computed product for the specified row and column.
   */
  static T compute(const Matrix<T, M, K> &A, const Matrix<T, K, N> &B) {

    return (K_idx >= I)
               ? (A.template get<I, K_idx>() * B.template get<K_idx, J>() +
                  Core<T, M, K, N, I, J, K_idx - 1>::compute(A, B))
               : static_cast<T>(0);
  }
};

// recursion termination
template <typename T, std::size_t M, std::size_t K, std::size_t N,
          std::size_t I, std::size_t J>
struct Core<T, M, K, N, I, J, static_cast<std::size_t>(-1)> {
  /**
   * @brief Base case for the upper triangular matrix multiplication.
   *
   * This function returns 0 when K_idx is less than I, indicating that the
   * multiplication does not contribute to the result in the upper triangular
   * matrix context.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in matrix A.
   * @tparam K The number of columns in matrix A and rows in matrix B.
   * @tparam N The number of columns in matrix B.
   * @tparam I The current row index in matrix A.
   * @tparam J The current column index in matrix B.
   * @return T The computed product for the specified row and column, which is
   * 0.
   */
  static T compute(const Matrix<T, M, K> &, const Matrix<T, K, N> &) {

    return static_cast<T>(0);
  }
};

// when K_idx reaches I (base case)
template <typename T, std::size_t M, std::size_t K, std::size_t N,
          std::size_t I, std::size_t J>
struct Core<T, M, K, N, I, J, I> {
  /**
   * @brief Base case for the upper triangular matrix multiplication.
   *
   * This function computes the product of the I-th row of matrix A and the
   * J-th column of matrix B when K_idx reaches I, indicating that the
   * multiplication is valid in the upper triangular matrix context.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in matrix A.
   * @tparam K The number of columns in matrix A and rows in matrix B.
   * @tparam N The number of columns in matrix B.
   * @tparam I The current row index in matrix A.
   * @tparam J The current column index in matrix B.
   * @return T The computed product for the specified row and column.
   */
  static T compute(const Matrix<T, M, K> &A, const Matrix<T, K, N> &B) {

    return A.template get<I, I>() * B.template get<I, J>();
  }
};

// Column-wise computation
template <typename T, std::size_t M, std::size_t K, std::size_t N,
          std::size_t I, std::size_t J>
struct Row {
  /**
   * @brief Recursively computes the product of two matrices for upper
   * triangular matrices column by column.
   *
   * This function computes the product for the J-th column of matrix B and
   * recursively calls itself for the next column index J - 1.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in matrix A.
   * @tparam K The number of columns in matrix A and rows in matrix B.
   * @tparam N The number of columns in matrix B.
   * @tparam I The current row index in matrix A.
   * @tparam J The current column index in matrix B.
   * @param A The first matrix to multiply.
   * @param B The second matrix to multiply.
   * @param result The resulting matrix where the product is stored.
   */
  static void compute(const Matrix<T, M, K> &A, const Matrix<T, K, N> &B,
                      Matrix<T, M, N> &result) {

    result.template set<I, J>(Core<T, M, K, N, I, J, K - 1>::compute(A, B));
    Row<T, M, K, N, I, J - 1>::compute(A, B, result);
  }
};

// row recursion termination
template <typename T, std::size_t M, std::size_t K, std::size_t N,
          std::size_t I>
struct Row<T, M, K, N, I, 0> {
  /**
   * @brief Base case for the column multiplication in upper triangular matrix
   * context.
   *
   * This function computes the product for the first row of matrix B and
   * stores the result in the result matrix when the recursion reaches the base
   * case (J == 0).
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in matrix A.
   * @tparam K The number of columns in matrix A and rows in matrix B.
   * @tparam N The number of columns in matrix B.
   * @tparam I The current row index in matrix A.
   * @param A The first matrix to multiply.
   * @param B The second matrix to multiply.
   * @param result The resulting matrix where the product is stored.
   */
  static void compute(const Matrix<T, M, K> &A, const Matrix<T, K, N> &B,
                      Matrix<T, M, N> &result) {

    result.template set<I, 0>(Core<T, M, K, N, I, 0, K - 1>::compute(A, B));
  }
};

// Row-wise computation
template <typename T, std::size_t M, std::size_t K, std::size_t N,
          std::size_t I>
struct Column {
  /**
   * @brief Recursively computes the product of two matrices for upper
   * triangular matrices row by row.
   *
   * This function computes the product for the I-th row of matrix A and
   * recursively calls itself for the next row index I - 1.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in matrix A.
   * @tparam K The number of columns in matrix A and rows in matrix B.
   * @tparam N The number of columns in matrix B.
   * @tparam I The current row index in matrix A.
   * @param A The first matrix to multiply.
   * @param B The second matrix to multiply.
   * @param result The resulting matrix where the product is stored.
   */
  static void compute(const Matrix<T, M, K> &A, const Matrix<T, K, N> &B,
                      Matrix<T, M, N> &result) {
    Row<T, M, K, N, I, N - 1>::compute(A, B, result);
    Column<T, M, K, N, I - 1>::compute(A, B, result);
  }
};

// column recursion termination
template <typename T, std::size_t M, std::size_t K, std::size_t N>
struct Column<T, M, K, N, 0> {
  /**
   * @brief Base case for the row multiplication in upper triangular matrix
   * context.
   *
   * This function computes the product for the first column of matrix A and
   * stores the result in the result matrix when the recursion reaches the base
   * case (I == 0).
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in matrix A.
   * @tparam K The number of columns in matrix A and rows in matrix B.
   * @tparam N The number of columns in matrix B.
   * @param A The first matrix to multiply.
   * @param B The second matrix to multiply.
   * @param result The resulting matrix where the product is stored.
   */
  static void compute(const Matrix<T, M, K> &A, const Matrix<T, K, N> &B,
                      Matrix<T, M, N> &result) {
    Row<T, M, K, N, 0, N - 1>::compute(A, B, result);
  }
};

/**
 * @brief Multiplies an upper triangular left factor by a dense right factor.
 */
struct Shared {
  /**
   * @brief Starts each row product at its diagonal and sums the remaining terms
   * in increasing column order.
   *
   * @tparam T Scalar type of the matrix or vector elements.
   * @tparam M Number of result rows.
   * @tparam K Number of terms in each inner product.
   * @tparam N Number of result columns.
   * @param A Upper triangular left matrix.
   * @param B Right matrix operand.
   * @param result Destination for the computed values.
   */
  template <typename T, std::size_t M, std::size_t K, std::size_t N>
  static void compute(const Matrix<T, M, K> &A, const Matrix<T, K, N> &B,
                      Matrix<T, M, N> &result) {
    IndexRange::apply_matrix_reverse<M, N>([&](std::size_t i, std::size_t j) {
      T sum = static_cast<T>(0);
      IndexRange::apply<K>([&](std::size_t k) {
        if (k == i) {
          sum = static_cast<T>(A(i, k) * B(k, j));
        } else if (k > i) {
          sum = static_cast<T>(A(i, k) * B(k, j) + sum);
        }
      });
      result(i, j) = sum;
    });
  }
};

/**
 * @brief Computes the product of two matrices for upper triangular matrices.
 *
 * This function uses template metaprogramming to recursively compute the
 * product of each row of matrix A with each column of matrix B, considering
 * that A is an upper triangular matrix, and store the results in a new matrix.
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of rows in matrix A.
 * @tparam K The number of columns in matrix A and rows in matrix B.
 * @tparam N The number of columns in matrix B.
 * @param A The first matrix to multiply (upper triangular).
 * @param B The second matrix to multiply.
 * @param result The resulting matrix where the product is stored.
 */
template <typename T, std::size_t M, std::size_t K, std::size_t N>
inline void compute(const Matrix<T, M, K> &A, const Matrix<T, K, N> &B,
                    Matrix<T, M, N> &result) {
  using Kernel = IndexRange::SelectTraversal<T, M, N, K, Shared,
                                             Column<T, M, K, N, M - 1>>;
  Kernel::compute(A, B, result);
}

} // namespace UpperTriangularMultiplyMatrix

/**
 * @brief Multiplies an upper triangular matrix A with a matrix B.
 *
 * This function computes the product of an upper triangular matrix A and a
 * matrix B, which means it performs matrix multiplication while considering
 * that A is upper triangular, and returns the resulting matrix.
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of columns in matrix A.
 * @tparam K The number of rows in matrix A and cols in matrix B.
 * @tparam N The number of rows in matrix B.
 * @param A The upper triangular matrix to multiply.
 * @param B The matrix to multiply with the upper triangular matrix.
 * @return Matrix<T, M, N> The resulting matrix after multiplication.
 */
template <typename T, std::size_t M, std::size_t K, std::size_t N>
inline Matrix<T, M, N>
matrix_multiply_Upper_triangular_A_mul_B(const Matrix<T, M, K> &A,
                                         const Matrix<T, K, N> &B) {
  Matrix<T, M, N> result;

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      T sum = 0;
      for (std::size_t k = i; k < K; ++k) {
        sum += A(i, k) * B(k, j);
      }
      result(i, j) = sum;
    }
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  UpperTriangularMultiplyMatrix::compute<T, M, K, N>(A, B, result);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  return result;
}

/* Matrix Transpose Multiply Matrix */
namespace MatrixTransposeMultiplyMatrix {

// when K_idx < K
template <typename T, std::size_t M, std::size_t K, std::size_t N,
          std::size_t I, std::size_t J, std::size_t K_idx>
struct Core {
  /**
   * @brief Recursively computes the product of two matrices for matrix
   * transpose multiplication.
   *
   * This function computes the dot product of the I-th row of matrix A and the
   * J-th column of matrix B, and recursively calls itself for the next index
   * K_idx - 1.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in matrix A.
   * @tparam K The number of columns in matrix A and rows in matrix B.
   * @tparam N The number of columns in matrix B.
   * @tparam I The current row index in matrix A.
   * @tparam J The current column index in matrix B.
   * @tparam K_idx The current index in the multiplication.
   * @param A The first matrix to multiply.
   * @param B The second matrix to multiply.
   * @return T The computed product for the specified row and column.
   */
  static T compute(const Matrix<T, K, M> &A, const Matrix<T, K, N> &B) {

    return A.template get<K_idx, I>() * B.template get<K_idx, J>() +
           Core<T, M, K, N, I, J, K_idx - 1>::compute(A, B);
  }
};

// when K_idx reached 0
template <typename T, std::size_t M, std::size_t K, std::size_t N,
          std::size_t I, std::size_t J>
struct Core<T, M, K, N, I, J, 0> {
  /**
   * @brief Base case for the matrix transpose multiplication.
   *
   * This function computes the product of the first column of matrix A and the
   * first row of matrix B when K_idx reaches 0, indicating that the
   * multiplication is valid in the context of matrix transpose multiplication.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in matrix A.
   * @tparam K The number of columns in matrix A and rows in matrix B.
   * @tparam N The number of columns in matrix B.
   * @tparam I The current row index in matrix A.
   * @tparam J The current column index in matrix B.
   * @return T The computed product for the specified row and column.
   */
  static T compute(const Matrix<T, K, M> &A, const Matrix<T, K, N> &B) {

    return A.template get<0, I>() * B.template get<0, J>();
  }
};

// After completing the J column, go to the next row I
template <typename T, std::size_t M, std::size_t K, std::size_t N,
          std::size_t I, std::size_t J>
struct Row {
  /**
   * @brief Recursively computes the product of two matrices for matrix
   * transpose multiplication column by column.
   *
   * This function computes the product for the J-th column of matrix B and
   * recursively calls itself for the next column index J - 1.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in matrix A.
   * @tparam K The number of columns in matrix A and rows in matrix B.
   * @tparam N The number of columns in matrix B.
   * @tparam I The current row index in matrix A.
   * @tparam J The current column index in matrix B.
   * @param A The first matrix to multiply.
   * @param B The second matrix to multiply.
   * @param result The resulting matrix where the product is stored.
   */
  static void compute(const Matrix<T, K, M> &A, const Matrix<T, K, N> &B,
                      Matrix<T, M, N> &result) {

    result.template set<I, J>(Core<T, M, K, N, I, J, K - 1>::compute(A, B));
    Row<T, M, K, N, I, J - 1>::compute(A, B, result);
  }
};

// Row recursive termination
template <typename T, std::size_t M, std::size_t K, std::size_t N,
          std::size_t I>
struct Row<T, M, K, N, I, 0> {
  /**
   * @brief Base case for the column multiplication in matrix transpose
   * multiplication context.
   *
   * This function computes the product for the first row of matrix B and
   * stores the result in the result matrix when the recursion reaches the base
   * case (J == 0).
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in matrix A.
   * @tparam K The number of columns in matrix A and rows in matrix B.
   * @tparam N The number of columns in matrix B.
   * @tparam I The current row index in matrix A.
   * @param A The first matrix to multiply.
   * @param B The second matrix to multiply.
   * @param result The resulting matrix where the product is stored.
   */
  static void compute(const Matrix<T, K, M> &A, const Matrix<T, K, N> &B,
                      Matrix<T, M, N> &result) {

    result.template set<I, 0>(Core<T, M, K, N, I, 0, K - 1>::compute(A, B));
  }
};

// proceed to the next row after completing the I row
template <typename T, std::size_t M, std::size_t K, std::size_t N,
          std::size_t I>
struct Column {
  /**
   * @brief Recursively computes the product of two matrices for matrix
   * transpose multiplication row by row.
   *
   * This function computes the product for the I-th row of matrix A and
   * recursively calls itself for the next row index I - 1.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in matrix A.
   * @tparam K The number of columns in matrix A and rows in matrix B.
   * @tparam N The number of columns in matrix B.
   * @tparam I The current row index in matrix A.
   * @param A The first matrix to multiply.
   * @param B The second matrix to multiply.
   * @param result The resulting matrix where the product is stored.
   */
  static void compute(const Matrix<T, K, M> &A, const Matrix<T, K, N> &B,
                      Matrix<T, M, N> &result) {
    Row<T, M, K, N, I, N - 1>::compute(A, B, result);
    Column<T, M, K, N, I - 1>::compute(A, B, result);
  }
};

// Column recursive termination
template <typename T, std::size_t M, std::size_t K, std::size_t N>
struct Column<T, M, K, N, 0> {
  /**
   * @brief Base case for the row multiplication in matrix transpose
   * multiplication context.
   *
   * This function computes the product for the first column of matrix A and
   * stores the result in the result matrix when the recursion reaches the base
   * case (I == 0).
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in matrix A.
   * @tparam K The number of columns in matrix A and rows in matrix B.
   * @tparam N The number of columns in matrix B.
   * @param A The first matrix to multiply.
   * @param B The second matrix to multiply.
   * @param result The resulting matrix where the product is stored.
   */
  static void compute(const Matrix<T, K, M> &A, const Matrix<T, K, N> &B,
                      Matrix<T, M, N> &result) {
    Row<T, M, K, N, 0, N - 1>::compute(A, B, result);
  }
};

/**
 * @brief Computes a dense transpose product directly from pairs of columns.
 */
struct Shared {
  /**
   * @brief Evaluates A transposed times B, accumulating each pair of columns
   * over their shared rows.
   *
   * @tparam T Scalar type of the matrix or vector elements.
   * @tparam M Number of columns of A.
   * @tparam K Number of rows shared by both inputs.
   * @tparam N Number of columns of B.
   * @param A Left matrix operand.
   * @param B Right matrix operand.
   * @param result Destination for the computed values.
   */
  template <typename T, std::size_t M, std::size_t K, std::size_t N>
  static void compute(const Matrix<T, K, M> &A, const Matrix<T, K, N> &B,
                      Matrix<T, M, N> &result) {
    IndexRange::apply_matrix_reverse<M, N>([&](std::size_t i, std::size_t j) {
      result(i, j) = IndexRange::sum_products<T, K>(
          [&](std::size_t k) { return A(k, i) * B(k, j); });
    });
  }
};

/**
 * @brief Computes the product of two matrices for matrix transpose
 * multiplication.
 *
 * This function uses template metaprogramming to recursively compute the
 * product of each row of matrix A with each column of matrix B, considering
 * that A is transposed, and store the results in a new matrix.
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of rows in matrix A.
 * @tparam K The number of columns in matrix A and rows in matrix B.
 * @tparam N The number of columns in matrix B.
 * @param A The first matrix to multiply (transposed).
 * @param B The second matrix to multiply.
 * @param result The resulting matrix where the product is stored.
 */
template <typename T, std::size_t M, std::size_t K, std::size_t N>
inline void compute(const Matrix<T, K, M> &A, const Matrix<T, K, N> &B,
                    Matrix<T, M, N> &result) {
  using Kernel = IndexRange::SelectTraversal<T, M, N, K, Shared,
                                             Column<T, M, K, N, M - 1>>;
  Kernel::compute(A, B, result);
}

} // namespace MatrixTransposeMultiplyMatrix

/**
 * @brief Multiplies a transposed matrix A with a matrix B.
 *
 * This function computes the product of a transposed matrix A and a matrix B,
 * which means it performs matrix multiplication while considering that A is
 * transposed, and returns the resulting matrix.
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of columns in matrix A.
 * @tparam K The number of rows in matrix A and cols in matrix B.
 * @tparam N The number of rows in matrix B.
 * @param A The transposed matrix to multiply.
 * @param B The matrix to multiply with the transposed matrix.
 * @return Matrix<T, M, N> The resulting matrix after multiplication.
 */
template <typename T, std::size_t M, std::size_t K, std::size_t N>
inline Matrix<T, M, N> matrix_multiply_AT_mul_B(const Matrix<T, K, M> &A,
                                                const Matrix<T, K, N> &B) {
  Matrix<T, M, N> result;

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      T sum = 0;
      for (std::size_t k = 0; k < K; ++k) {
        sum += A(k, i) * B(k, j);
      }
      result(i, j) = sum;
    }
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  MatrixTransposeMultiplyMatrix::compute<T, M, K, N>(A, B, result);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  return result;
}

/* Transpose Matrix multiply Vector  */
namespace MatrixTransposeMultiplyVector {

// when M_idx < M
template <typename T, std::size_t M, std::size_t N, std::size_t N_idx,
          std::size_t M_idx>
struct Core {
  /**
   * @brief Recursively computes the product of a transposed matrix and a
   * vector.
   *
   * This function computes the dot product of the M_idx-th column of the
   * transposed matrix and the vector, and recursively calls itself for the
   * next index M_idx - 1.
   *
   * @tparam T The type of the matrix and vector elements.
   * @tparam M The number of rows of matrix A.
   * @tparam N The number of columns of matrix A.
   * @tparam N_idx The current column index in the transposed matrix.
   * @tparam M_idx The current row index in the transposed matrix.
   * @param mat The transposed matrix to multiply.
   * @param vec The vector to multiply with the transposed matrix.
   * @return T The computed product for the specified column and vector.
   */
  static T compute(const Matrix<T, M, N> &mat, const Vector<T, M> &vec) {

    return mat.template get<M_idx, N_idx>() * vec[M_idx] +
           Core<T, M, N, N_idx, M_idx - 1>::compute(mat, vec);
  }
};

// if M_idx == 0
template <typename T, std::size_t M, std::size_t N, std::size_t N_idx>
struct Core<T, M, N, N_idx, 0> {
  /**
   * @brief Base case for the product of a transposed matrix and a vector.
   *
   * This function computes the product of the first row of the transposed
   * matrix and the vector when M_idx reaches 0, indicating that the
   * multiplication is valid in the context of matrix transpose multiplication.
   *
   * @tparam T The type of the matrix and vector elements.
   * @tparam M The number of rows of matrix A.
   * @tparam N The number of columns of matrix A.
   * @tparam N_idx The current column index in the transposed matrix.
   * @return T The computed product for the specified column and vector.
   */
  static T compute(const Matrix<T, M, N> &mat, const Vector<T, M> &vec) {
    return mat.template get<0, N_idx>() * vec[0];
  }
};

// column recursion
template <typename T, std::size_t M, std::size_t N, std::size_t N_idx>
struct Row {
  /**
   * @brief Recursively computes the product of a transposed matrix and a vector
   * column by column.
   *
   * This function computes the product for the N_idx-th column of the
   * transposed matrix and recursively calls itself for the next column index
   * N_idx - 1.
   *
   * @tparam T The type of the matrix and vector elements.
   * @tparam M The number of rows of matrix A.
   * @tparam N The number of columns of matrix A.
   * @tparam N_idx The current column index in the transposed matrix.
   * @param mat The transposed matrix to multiply.
   * @param vec The vector to multiply with the transposed matrix.
   * @param result The resulting vector where the product is stored.
   */
  static void compute(const Matrix<T, M, N> &mat, const Vector<T, M> &vec,
                      Vector<T, N> &result) {
    result[N_idx] = Core<T, M, N, N_idx, M - 1>::compute(mat, vec);
    Row<T, M, N, N_idx - 1>::compute(mat, vec, result);
  }
};

// if N_idx == 0
template <typename T, std::size_t M, std::size_t N> struct Row<T, M, N, 0> {
  /**
   * @brief Base case for the column multiplication in matrix transpose
   * multiplication context.
   *
   * This function computes the product for the first row of the transposed
   * matrix and the vector, and stores the result in the result vector when the
   * recursion reaches the base case (N_idx == 0).
   *
   * @tparam T The type of the matrix and vector elements.
   * @tparam M The number of rows of matrix A.
   * @tparam N The number of columns of matrix A.
   * @param mat The transposed matrix to multiply.
   * @param vec The vector to multiply with the transposed matrix.
   * @param result The resulting vector where the product is stored.
   */
  static void compute(const Matrix<T, M, N> &mat, const Vector<T, M> &vec,
                      Vector<T, N> &result) {
    result[0] = Core<T, M, N, 0, M - 1>::compute(mat, vec);
  }
};

/**
 * @brief Multiplies a transposed dense matrix by a vector.
 */
struct Shared {
  /**
   * @brief Takes the inner product of each original column with the input
   * vector.
   *
   * @tparam T Scalar type of the matrix or vector elements.
   * @tparam M Number of rows.
   * @tparam N Number of columns.
   * @param mat Input matrix.
   * @param vec Vector of M coefficients.
   * @param result Destination vector of length N.
   */
  template <typename T, std::size_t M, std::size_t N>
  static void compute(const Matrix<T, M, N> &mat, const Vector<T, M> &vec,
                      Vector<T, N> &result) {
    IndexRange::apply<N>([&](std::size_t offset) {
      const auto i = N - 1 - offset;
      result[i] = IndexRange::sum_products<T, M>(
          [&](std::size_t k) { return mat(k, i) * vec[k]; });
    });
  }
};

/**
 * @brief Computes the product of a transposed matrix and a vector.
 *
 * This function uses template metaprogramming to recursively compute the
 * product of each column of the transposed matrix with the vector, and store
 * the results in a new vector.
 *
 * @tparam T The type of the matrix and vector elements.
 * @tparam M The number of rows of matrix A.
 * @tparam N The number of columns of matrix A.
 * @param mat The transposed matrix to multiply.
 * @param vec The vector to multiply with the transposed matrix.
 * @param result The resulting vector where the product is stored.
 */
template <typename T, std::size_t M, std::size_t N>
inline void compute(const Matrix<T, M, N> &mat, const Vector<T, M> &vec,
                    Vector<T, N> &result) {
  using Kernel =
      IndexRange::SelectTraversal<T, M, N, 1, Shared, Row<T, M, N, N - 1>>;
  Kernel::compute(mat, vec, result);
}

} // namespace MatrixTransposeMultiplyVector

/**
 * @brief Multiplies a transposed matrix A with a vector b.
 *
 * This function computes the product of a transposed matrix A and a vector b,
 * which means it performs matrix-vector multiplication while considering that
 * A is transposed, and returns the resulting vector.
 *
 * @tparam T The type of the matrix and vector elements.
 * @tparam M The number of rows in matrix A.
 * @tparam N The number of columns in matrix A.
 * @param A The transposed matrix to multiply.
 * @param b The vector to multiply with the transposed matrix.
 * @return Vector<T, N> The resulting vector after multiplication.
 */
template <typename T, std::size_t M, std::size_t N>
inline Vector<T, N> matrix_multiply_AT_mul_b(const Matrix<T, M, N> &A,
                                             const Vector<T, M> &b) {
  Vector<T, N> result;

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  for (std::size_t n = 0; n < N; ++n) {
    T sum = 0;
    for (std::size_t m = 0; m < M; ++m) {
      sum += A(m, n) * b[m];
    }
    result[n] = sum;
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  MatrixTransposeMultiplyVector::compute<T, M, N>(A, b, result);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  return result;
}

/* Matrix multiply Transpose Matrix */
namespace MatrixMultiplyTransposeMatrix {

// when K_idx < K
template <typename T, std::size_t M, std::size_t K, std::size_t N,
          std::size_t I, std::size_t J, std::size_t K_idx>
struct Core {
  /**
   * @brief Recursively computes the product of two matrices for matrix
   * multiplication with a transposed matrix.
   *
   * This function computes the dot product of the I-th row of matrix A and the
   * J-th column of matrix B, and recursively calls itself for the next index
   * K_idx - 1.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in matrix A.
   * @tparam K The number of columns in matrix A and cols in matrix B.
   * @tparam N The number of rows in matrix B.
   * @tparam I The current row index in matrix A.
   * @tparam J The current column index in matrix B.
   * @tparam K_idx The current index in the multiplication.
   * @param A The first matrix to multiply.
   * @param B The second matrix to multiply (transposed).
   * @return T The computed product for the specified row and column.
   */
  static T compute(const Matrix<T, M, K> &A, const Matrix<T, N, K> &B) {

    return A.template get<I, K_idx>() * B.template get<J, K_idx>() +
           Core<T, M, K, N, I, J, K_idx - 1>::compute(A, B);
  }
};

// when K_idx reached 0
template <typename T, std::size_t M, std::size_t K, std::size_t N,
          std::size_t I, std::size_t J>
struct Core<T, M, K, N, I, J, 0> {
  /**
   * @brief Base case for the matrix multiplication with a transposed matrix.
   *
   * This function computes the product of the first column of matrix A and the
   * first row of matrix B when K_idx reaches 0, indicating that the
   * multiplication is valid in the context of matrix multiplication with a
   * transposed matrix.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in matrix A.
   * @tparam K The number of columns in matrix A and cols in matrix B.
   * @tparam N The number of rows in matrix B.
   * @tparam I The current row index in matrix A.
   * @tparam J The current column index in matrix B.
   * @return T The computed product for the specified row and column.
   */
  static T compute(const Matrix<T, M, K> &A, const Matrix<T, N, K> &B) {

    return A.template get<I, 0>() * B.template get<J, 0>();
  }
};

// After completing the J column, go to the next row I
template <typename T, std::size_t M, std::size_t K, std::size_t N,
          std::size_t I, std::size_t J>
struct Row {
  /**
   * @brief Recursively computes the product of two matrices for matrix
   * multiplication with a transposed matrix column by column.
   *
   * This function computes the product for the J-th column of matrix B and
   * recursively calls itself for the next column index J - 1.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in matrix A.
   * @tparam K The number of columns in matrix A and cols in matrix B.
   * @tparam N The number of rows in matrix B.
   * @tparam I The current row index in matrix A.
   * @tparam J The current column index in matrix B.
   * @param A The first matrix to multiply.
   * @param B The second matrix to multiply (transposed).
   * @param result The resulting matrix where the product is stored.
   */
  static void compute(const Matrix<T, M, K> &A, const Matrix<T, N, K> &B,
                      Matrix<T, M, N> &result) {

    result.template set<I, J>(Core<T, M, K, N, I, J, K - 1>::compute(A, B));
    Row<T, M, K, N, I, J - 1>::compute(A, B, result);
  }
};

// Row recursive termination
template <typename T, std::size_t M, std::size_t K, std::size_t N,
          std::size_t I>
struct Row<T, M, K, N, I, 0> {
  /**
   * @brief Base case for the column multiplication in matrix multiplication
   * with a transposed matrix context.
   *
   * This function computes the product for the first row of matrix B and
   * stores the result in the result matrix when the recursion reaches the base
   * case (J == 0).
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in matrix A.
   * @tparam K The number of columns in matrix A and cols in matrix B.
   * @tparam N The number of rows in matrix B.
   * @tparam I The current row index in matrix A.
   * @param A The first matrix to multiply.
   * @param B The second matrix to multiply (transposed).
   * @param result The resulting matrix where the product is stored.
   */
  static void compute(const Matrix<T, M, K> &A, const Matrix<T, N, K> &B,
                      Matrix<T, M, N> &result) {

    result.template set<I, 0>(Core<T, M, K, N, I, 0, K - 1>::compute(A, B));
  }
};

// proceed to the next row after completing the I row
template <typename T, std::size_t M, std::size_t K, std::size_t N,
          std::size_t I>
struct Column {
  /**
   * @brief Recursively computes the product of two matrices for matrix
   * multiplication with a transposed matrix row by row.
   *
   * This function computes the product for the I-th row of matrix A and
   * recursively calls itself for the next row index I - 1.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in matrix A.
   * @tparam K The number of columns in matrix A and cols in matrix B.
   * @tparam N The number of rows in matrix B.
   * @tparam I The current row index in matrix A.
   * @param A The first matrix to multiply.
   * @param B The second matrix to multiply (transposed).
   * @param result The resulting matrix where the product is stored.
   */
  static void compute(const Matrix<T, M, K> &A, const Matrix<T, N, K> &B,
                      Matrix<T, M, N> &result) {
    Row<T, M, K, N, I, N - 1>::compute(A, B, result);
    Column<T, M, K, N, I - 1>::compute(A, B, result);
  }
};

// Column recursive termination
template <typename T, std::size_t M, std::size_t K, std::size_t N>
struct Column<T, M, K, N, 0> {
  /**
   * @brief Base case for the row multiplication in matrix multiplication with a
   * transposed matrix context.
   *
   * This function computes the product for the first column of matrix A and
   * stores the result in the result matrix when the recursion reaches the base
   * case (I == 0).
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in matrix A.
   * @tparam K The number of columns in matrix A and cols in matrix B.
   * @tparam N The number of rows in matrix B.
   * @param A The first matrix to multiply.
   * @param B The second matrix to multiply (transposed).
   * @param result The resulting matrix where the product is stored.
   */
  static void compute(const Matrix<T, M, K> &A, const Matrix<T, N, K> &B,
                      Matrix<T, M, N> &result) {
    Row<T, M, K, N, 0, N - 1>::compute(A, B, result);
  }
};

/**
 * @brief Computes a dense transpose product directly from pairs of rows.
 */
struct Shared {
  /**
   * @brief Evaluates A times B transposed by taking inner products of the input
   * rows.
   *
   * @tparam T Scalar type of the matrix or vector elements.
   * @tparam M Number of rows of A.
   * @tparam K Number of columns shared by both inputs.
   * @tparam N Number of rows of B.
   * @param A Left matrix operand.
   * @param B Right matrix operand.
   * @param result Destination for the computed values.
   */
  template <typename T, std::size_t M, std::size_t K, std::size_t N>
  static void compute(const Matrix<T, M, K> &A, const Matrix<T, N, K> &B,
                      Matrix<T, M, N> &result) {
    IndexRange::apply_matrix_reverse<M, N>([&](std::size_t i, std::size_t j) {
      result(i, j) = IndexRange::sum_products<T, K>(
          [&](std::size_t k) { return A(i, k) * B(j, k); });
    });
  }
};

/**
 * @brief Computes the product of two matrices for matrix multiplication with a
 * transposed matrix.
 *
 * This function uses template metaprogramming to recursively compute the
 * product of each row of matrix A with each column of matrix B, considering
 * that B is transposed, and store the results in a new matrix.
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of rows in matrix A.
 * @tparam K The number of columns in matrix A and cols in matrix B.
 * @tparam N The number of rows in matrix B.
 * @param A The first matrix to multiply.
 * @param B The second matrix to multiply (transposed).
 * @param result The resulting matrix where the product is stored.
 */
template <typename T, std::size_t M, std::size_t K, std::size_t N>
inline void compute(const Matrix<T, M, K> &A, const Matrix<T, N, K> &B,
                    Matrix<T, M, N> &result) {
  using Kernel = IndexRange::SelectTraversal<T, M, N, K, Shared,
                                             Column<T, M, K, N, M - 1>>;
  Kernel::compute(A, B, result);
}

} // namespace MatrixMultiplyTransposeMatrix

/**
 * @brief Multiplies a matrix A with the transposed matrix B.
 *
 * This function computes the product of a matrix A and the transposed matrix
 * B, which means it performs matrix multiplication while considering that B is
 * transposed, and returns the resulting matrix.
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of rows in matrix A.
 * @tparam K The number of columns in matrix A and cols in matrix B.
 * @tparam N The number of rows in matrix B.
 * @param A The matrix to multiply
 * @param B The transposed matrix to multiply with A.
 * @return Matrix<T, M, N> The resulting matrix after multiplication.
 */
template <typename T, std::size_t M, std::size_t K, std::size_t N>
inline Matrix<T, M, N>
matrix_multiply_A_mul_BTranspose(const Matrix<T, M, K> &A,
                                 const Matrix<T, N, K> &B) {
  Matrix<T, M, N> result;

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      T sum = 0;
      for (std::size_t k = 0; k < K; ++k) {
        sum += A(i, k) * B(j, k);
      }
      result(i, j) = sum;
    }
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  MatrixMultiplyTransposeMatrix::compute<T, M, K, N>(A, B, result);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  return result;
}

/* Matrix real from complex */
namespace MatrixRealToComplex {

// when J_idx < N
template <typename T, std::size_t M, std::size_t N, std::size_t I,
          std::size_t J_idx>
struct Row {
  /**
   * @brief Recursively computes the conversion from a real matrix to a complex
   * matrix column by column.
   *
   * This function computes the conversion for the J_idx-th column of the real
   * matrix and recursively calls itself for the next column index J_idx - 1.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam I The current row index in the matrix.
   * @tparam J_idx The current column index in the matrix.
   * @param From_matrix The real matrix to convert.
   * @param To_matrix The resulting complex matrix where the conversion is
   * stored.
   */
  static void compute(const Matrix<T, M, N> &From_matrix,
                      Matrix<Complex<T>, M, N> &To_matrix) {

    To_matrix(I, J_idx).real = From_matrix.template get<I, J_idx>();
    Row<T, M, N, I, J_idx - 1>::compute(From_matrix, To_matrix);
  }
};

// column recursion termination
template <typename T, std::size_t M, std::size_t N, std::size_t I>
struct Row<T, M, N, I, 0> {
  /**
   * @brief Base case for the column conversion in matrix real to complex
   * context.
   *
   * This function computes the conversion for the first row of the real
   * matrix and stores the result in the complex matrix when the recursion
   * reaches the base case (J_idx == 0).
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam I The current row index in the matrix.
   * @param From_matrix The real matrix to convert.
   * @param To_matrix The resulting complex matrix where the conversion is
   * stored.
   */
  static void compute(const Matrix<T, M, N> &From_matrix,
                      Matrix<Complex<T>, M, N> &To_matrix) {

    To_matrix(I, 0).real = From_matrix.template get<I, 0>();
  }
};

// when I_idx < M
template <typename T, std::size_t M, std::size_t N, std::size_t I_idx>
struct Column {
  /**
   * @brief Recursively computes the conversion from a real matrix to a complex
   * matrix row by row.
   *
   * This function computes the conversion for the I_idx-th row of the real
   * matrix and recursively calls itself for the next row index I_idx - 1.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam I_idx The current row index in the matrix.
   * @param From_matrix The real matrix to convert.
   * @param To_matrix The resulting complex matrix where the conversion is
   * stored.
   */
  static void compute(const Matrix<T, M, N> &From_matrix,
                      Matrix<Complex<T>, M, N> &To_matrix) {
    Row<T, M, N, I_idx, N - 1>::compute(From_matrix, To_matrix);
    Column<T, M, N, I_idx - 1>::compute(From_matrix, To_matrix);
  }
};

// row recursion termination
template <typename T, std::size_t M, std::size_t N> struct Column<T, M, N, 0> {
  /**
   * @brief Base case for the row conversion in matrix real to complex context.
   *
   * This function computes the conversion for the first column of the real
   * matrix and stores the result in the complex matrix when the recursion
   * reaches the base case (I_idx == 0).
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @param From_matrix The real matrix to convert.
   * @param To_matrix The resulting complex matrix where the conversion is
   * stored.
   */
  static void compute(const Matrix<T, M, N> &From_matrix,
                      Matrix<Complex<T>, M, N> &To_matrix) {
    Row<T, M, N, 0, N - 1>::compute(From_matrix, To_matrix);
  }
};

/**
 * @brief Copies real matrix entries into complex storage.
 */
struct Shared {
  /**
   * @brief Writes source values into the real components of the corresponding
   * destination entries.
   *
   * @tparam T Scalar type of the matrix or vector elements.
   * @tparam M Number of rows.
   * @tparam N Number of columns.
   * @param From_matrix Source matrix with real-valued entries.
   * @param To_matrix Complex destination whose real components are assigned.
   */
  template <typename T, std::size_t M, std::size_t N>
  static void compute(const Matrix<T, M, N> &From_matrix,
                      Matrix<Complex<T>, M, N> &To_matrix) {
    IndexRange::apply_matrix_reverse<M, N>([&](std::size_t i, std::size_t j) {
      To_matrix(i, j).real = From_matrix(i, j);
    });
  }
};

/**
 * @brief Computes the conversion from a real matrix to a complex matrix.
 *
 * This function uses template metaprogramming to recursively convert each
 * element of the real matrix to a complex number, where the imaginary part is
 * set to zero, and store the results in a new complex matrix.
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param From_matrix The real matrix to convert.
 * @param To_matrix The resulting complex matrix where the conversion is stored.
 */
template <typename T, std::size_t M, std::size_t N>
inline void compute(const Matrix<T, M, N> &From_matrix,
                    Matrix<Complex<T>, M, N> &To_matrix) {
  using Kernel =
      IndexRange::SelectTraversal<T, M, N, 1, Shared, Column<T, M, N, M - 1>>;
  Kernel::compute(From_matrix, To_matrix);
}

} // namespace MatrixRealToComplex

/**
 * @brief Converts a real matrix to a complex matrix.
 *
 * This function converts each element of the real matrix to a complex number,
 * where the imaginary part is set to zero, and returns the resulting complex
 * matrix.
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param From_matrix The real matrix to convert.
 * @return Matrix<Complex<T>, M, N> The resulting complex matrix after
 * conversion.
 */
template <typename T, std::size_t M, std::size_t N>
inline Matrix<Complex<T>, M, N>
convert_matrix_real_to_complex(const Matrix<T, M, N> &From_matrix) {

  Matrix<Complex<T>, M, N> To_matrix;

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      To_matrix(i, j).real = From_matrix(i, j);
    }
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  MatrixRealToComplex::compute<T, M, N>(From_matrix, To_matrix);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  return To_matrix;
}

/* Matrix real from complex */
namespace MatrixRealFromComplex {

// when J_idx < N
template <typename T, std::size_t M, std::size_t N, std::size_t I,
          std::size_t J_idx>
struct Row {
  /**
   * @brief Recursively computes the conversion from a complex matrix to a real
   * matrix column by column.
   *
   * This function computes the conversion for the J_idx-th column of the
   * complex matrix and recursively calls itself for the next column index J_idx
   * - 1.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam I The current row index in the matrix.
   * @tparam J_idx The current column index in the matrix.
   * @param From_matrix The complex matrix to convert.
   * @param To_matrix The resulting real matrix where the conversion is stored.
   */
  static void compute(const Matrix<Complex<T>, M, N> &From_matrix,
                      Matrix<T, M, N> &To_matrix) {

    To_matrix.template set<I, J_idx>(From_matrix(I, J_idx).real);
    Row<T, M, N, I, J_idx - 1>::compute(From_matrix, To_matrix);
  }
};

// column recursion termination
template <typename T, std::size_t M, std::size_t N, std::size_t I>
struct Row<T, M, N, I, 0> {
  /**
   * @brief Base case for the column conversion in matrix complex to real
   * context.
   *
   * This function computes the conversion for the first row of the complex
   * matrix and stores the result in the real matrix when the recursion reaches
   * the base case (J_idx == 0).
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam I The current row index in the matrix.
   * @param From_matrix The complex matrix to convert.
   * @param To_matrix The resulting real matrix where the conversion is stored.
   */
  static void compute(const Matrix<Complex<T>, M, N> &From_matrix,
                      Matrix<T, M, N> &To_matrix) {

    To_matrix.template set<I, 0>(From_matrix(I, 0).real);
  }
};

// when I_idx < M
template <typename T, std::size_t M, std::size_t N, std::size_t I_idx>
struct Column {
  /**
   * @brief Recursively computes the conversion from a complex matrix to a real
   * matrix row by row.
   *
   * This function computes the conversion for the I_idx-th row of the complex
   * matrix and recursively calls itself for the next row index I_idx - 1.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam I_idx The current row index in the matrix.
   * @param From_matrix The complex matrix to convert.
   * @param To_matrix The resulting real matrix where the conversion is stored.
   */
  static void compute(const Matrix<Complex<T>, M, N> &From_matrix,
                      Matrix<T, M, N> &To_matrix) {
    Row<T, M, N, I_idx, N - 1>::compute(From_matrix, To_matrix);
    Column<T, M, N, I_idx - 1>::compute(From_matrix, To_matrix);
  }
};

// row recursion termination
template <typename T, std::size_t M, std::size_t N> struct Column<T, M, N, 0> {
  /**
   * @brief Base case for the row conversion in matrix complex to real context.
   *
   * This function computes the conversion for the first column of the complex
   * matrix and stores the result in the real matrix when the recursion reaches
   * the base case (I_idx == 0).
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @param From_matrix The complex matrix to convert.
   * @param To_matrix The resulting real matrix where the conversion is stored.
   */
  static void compute(const Matrix<Complex<T>, M, N> &From_matrix,
                      Matrix<T, M, N> &To_matrix) {
    Row<T, M, N, 0, N - 1>::compute(From_matrix, To_matrix);
  }
};

/**
 * @brief Extracts the real component of each complex matrix entry.
 */
struct Shared {
  /**
   * @brief Stores the real components in the corresponding entries of the
   * real-valued output.
   *
   * @tparam T Scalar type of the matrix or vector elements.
   * @tparam M Number of rows.
   * @tparam N Number of columns.
   * @param From_matrix Complex input matrix.
   * @param To_matrix Real-valued destination for the extracted components.
   */
  template <typename T, std::size_t M, std::size_t N>
  static void compute(const Matrix<Complex<T>, M, N> &From_matrix,
                      Matrix<T, M, N> &To_matrix) {
    IndexRange::apply_matrix_reverse<M, N>([&](std::size_t i, std::size_t j) {
      To_matrix(i, j) = From_matrix(i, j).real;
    });
  }
};

/**
 * @brief Computes the conversion from a complex matrix to a real matrix.
 *
 * This function uses template metaprogramming to recursively convert each
 * element of the complex matrix to its real part and store the results in a new
 * real matrix.
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param From_matrix The complex matrix to convert.
 * @param To_matrix The resulting real matrix where the conversion is stored.
 */
template <typename T, std::size_t M, std::size_t N>
inline void compute(const Matrix<Complex<T>, M, N> &From_matrix,
                    Matrix<T, M, N> &To_matrix) {
  using Kernel =
      IndexRange::SelectTraversal<T, M, N, 1, Shared, Column<T, M, N, M - 1>>;
  Kernel::compute(From_matrix, To_matrix);
}

} // namespace MatrixRealFromComplex

/**
 * @brief Converts a complex matrix to a real matrix.
 *
 * This function extracts the real part of each element in the complex matrix
 * and returns the resulting real matrix.
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of rows in the complex matrix.
 * @tparam N The number of columns in the complex matrix.
 * @param From_matrix The complex matrix to convert.
 * @return Matrix<T, M, N> The resulting real matrix after conversion.
 */
template <typename T, std::size_t M, std::size_t N>
inline Matrix<T, M, N> get_real_matrix_from_complex_matrix(
    const Matrix<Complex<T>, M, N> &From_matrix) {

  Matrix<T, M, N> To_matrix;

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      To_matrix(i, j) = From_matrix(i, j).real;
    }
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  MatrixRealFromComplex::compute<T, M, N>(From_matrix, To_matrix);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  return To_matrix;
}

/* Matrix imag from complex */
namespace MatrixImagFromComplex {

// when J_idx < N
template <typename T, std::size_t M, std::size_t N, std::size_t I,
          std::size_t J_idx>
struct Row {
  /**
   * @brief Recursively computes the conversion from a complex matrix to an
   * imaginary part matrix column by column.
   *
   * This function computes the conversion for the J_idx-th column of the
   * complex matrix and recursively calls itself for the next column index J_idx
   * - 1.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam I The current row index in the matrix.
   * @tparam J_idx The current column index in the matrix.
   * @param From_matrix The complex matrix to convert.
   * @param To_matrix The resulting imaginary part matrix where the conversion
   * is stored.
   */
  static void compute(const Matrix<Complex<T>, M, N> &From_matrix,
                      Matrix<T, M, N> &To_matrix) {

    To_matrix.template set<I, J_idx>(From_matrix(I, J_idx).imag);
    Row<T, M, N, I, J_idx - 1>::compute(From_matrix, To_matrix);
  }
};

// column recursion termination
template <typename T, std::size_t M, std::size_t N, std::size_t I>
struct Row<T, M, N, I, 0> {
  /**
   * @brief Base case for the column conversion in matrix complex to imaginary
   * part context.
   *
   * This function computes the conversion for the first row of the complex
   * matrix and stores the result in the imaginary part matrix when the
   * recursion reaches the base case (J_idx == 0).
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam I The current row index in the matrix.
   * @param From_matrix The complex matrix to convert.
   * @param To_matrix The resulting imaginary part matrix where the conversion
   * is stored.
   */
  static void compute(const Matrix<Complex<T>, M, N> &From_matrix,
                      Matrix<T, M, N> &To_matrix) {

    To_matrix.template set<I, 0>(From_matrix(I, 0).imag);
  }
};

// when I_idx < M
template <typename T, std::size_t M, std::size_t N, std::size_t I_idx>
struct Column {
  /**
   * @brief Recursively computes the conversion from a complex matrix to an
   * imaginary part matrix row by row.
   *
   * This function computes the conversion for the I_idx-th row of the complex
   * matrix and recursively calls itself for the next row index I_idx - 1.
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @tparam I_idx The current row index in the matrix.
   * @param From_matrix The complex matrix to convert.
   * @param To_matrix The resulting imaginary part matrix where the conversion
   * is stored.
   */
  static void compute(const Matrix<Complex<T>, M, N> &From_matrix,
                      Matrix<T, M, N> &To_matrix) {
    Row<T, M, N, I_idx, N - 1>::compute(From_matrix, To_matrix);
    Column<T, M, N, I_idx - 1>::compute(From_matrix, To_matrix);
  }
};

// row recursion termination
template <typename T, std::size_t M, std::size_t N> struct Column<T, M, N, 0> {
  /**
   * @brief Base case for the row conversion in matrix complex to imaginary part
   * context.
   *
   * This function computes the conversion for the first column of the complex
   * matrix and stores the result in the imaginary part matrix when the
   * recursion reaches the base case (I_idx == 0).
   *
   * @tparam T The type of the matrix elements.
   * @tparam M The number of rows in the matrix.
   * @tparam N The number of columns in the matrix.
   * @param From_matrix The complex matrix to convert.
   * @param To_matrix The resulting imaginary part matrix where the conversion
   * is stored.
   */
  static void compute(const Matrix<Complex<T>, M, N> &From_matrix,
                      Matrix<T, M, N> &To_matrix) {
    Row<T, M, N, 0, N - 1>::compute(From_matrix, To_matrix);
  }
};

/**
 * @brief Extracts the imag component of each complex matrix entry.
 */
struct Shared {
  /**
   * @brief Stores the imag components in the corresponding entries of the
   * real-valued output.
   *
   * @tparam T Scalar type of the matrix or vector elements.
   * @tparam M Number of rows.
   * @tparam N Number of columns.
   * @param From_matrix Complex input matrix.
   * @param To_matrix Real-valued destination for the extracted components.
   */
  template <typename T, std::size_t M, std::size_t N>
  static void compute(const Matrix<Complex<T>, M, N> &From_matrix,
                      Matrix<T, M, N> &To_matrix) {
    IndexRange::apply_matrix_reverse<M, N>([&](std::size_t i, std::size_t j) {
      To_matrix(i, j) = From_matrix(i, j).imag;
    });
  }
};

/**
 * @brief Computes the conversion from a complex matrix to an imaginary part
 * matrix.
 *
 * This function uses template metaprogramming to recursively extract the
 * imaginary part of each element in the complex matrix and store the results
 * in a new imaginary part matrix.
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of rows in the matrix.
 * @tparam N The number of columns in the matrix.
 * @param From_matrix The complex matrix to convert.
 * @param To_matrix The resulting imaginary part matrix where the conversion is
 * stored.
 */
template <typename T, std::size_t M, std::size_t N>
inline void compute(const Matrix<Complex<T>, M, N> &From_matrix,
                    Matrix<T, M, N> &To_matrix) {
  using Kernel =
      IndexRange::SelectTraversal<T, M, N, 1, Shared, Column<T, M, N, M - 1>>;
  Kernel::compute(From_matrix, To_matrix);
}

} // namespace MatrixImagFromComplex

/**
 * @brief Converts a complex matrix to an imaginary part matrix.
 *
 * This function extracts the imaginary part of each element in the complex
 * matrix and returns the resulting imaginary part matrix.
 *
 * @tparam T The type of the matrix elements.
 * @tparam M The number of rows in the complex matrix.
 * @tparam N The number of columns in the complex matrix.
 * @param From_matrix The complex matrix to convert.
 * @return Matrix<T, M, N> The resulting imaginary part matrix after conversion.
 */
template <typename T, std::size_t M, std::size_t N>
inline Matrix<T, M, N> get_imag_matrix_from_complex_matrix(
    const Matrix<Complex<T>, M, N> &From_matrix) {

  Matrix<T, M, N> To_matrix;

#ifdef BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      To_matrix(i, j) = From_matrix(i, j).imag;
    }
  }

#else // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  MatrixImagFromComplex::compute<T, M, N>(From_matrix, To_matrix);

#endif // BASE_MATRIX_USE_FOR_LOOP_OPERATION_

  return To_matrix;
}

} // namespace Matrix
} // namespace Base

#endif // BASE_MATRIX_MATRIX_HPP_
