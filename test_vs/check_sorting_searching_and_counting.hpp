/**
 * @file check_sorting_searching_and_counting.hpp
 * @brief Checks fixed-shape sorting, index searches and counts against NumPy.
 */
#ifndef CHECK_SORTING_SEARCHING_AND_COUNTING_HPP_
#define CHECK_SORTING_SEARCHING_AND_COUNTING_HPP_

#include "check_python_numpy.hpp"

namespace SortingSearchingAndCountingTests {

using namespace PythonNumpy;
using NumpyFunctionTests::expect_matrix;
using Tester::MCAPTester;

/** @brief Checks row, column and flat ordering, stable ties and in-place writes. */
inline void check_ordering(MCAPTester<double> &tester) {
    const auto a = make_DenseMatrix<3, 4>(4, 1, 4, -1, 2, 3, 0, -1, 2, 1, 3, 4);
    const int rows[][4] = {{-1, 1, 4, 4}, {-1, 0, 2, 3}, {1, 2, 3, 4}};
    const int columns[][4] = {{2, 1, 0, -1}, {2, 1, 3, -1}, {4, 3, 4, 4}};
    static_assert(std::is_same<decltype(argsort(a)), DenseMatrix_Type<std::size_t, 3, 4>>::value,
        "argsort preserves shape and returns indices.");
    expect_matrix(tester, sort(a), rows, "default sort along rows");
    expect_matrix(tester, sort_axis0(a), columns, "sort along columns");
    expect_matrix(tester, sort_axis1(a), rows, "explicit last axis");
    expect_matrix(tester, argsort(a), {{3, 1, 0, 2}, {3, 2, 0, 1}, {1, 0, 2, 3}}, "stable row indices");
    expect_matrix(tester, argsort_axis0(a), {{1, 0, 1, 0}, {2, 2, 2, 1}, {0, 1, 0, 2}},
        "stable column indices");
    expect_matrix(tester, sort_descending(a), {{4, 4, 1, -1}, {3, 2, 0, -1}, {4, 3, 2, 1}},
        "descending values");
    expect_matrix(tester, argsort_descending(a), {{0, 2, 1, 3}, {1, 0, 2, 3}, {3, 2, 0, 1}},
        "descending order keeps ties stable");
    expect_matrix(tester, sort_flat(a), {{-1}, {-1}, {0}, {1}, {1}, {2}, {2}, {3}, {3}, {4}, {4}, {4}},
        "flat sorted values");
    expect_matrix(tester, argsort_flat(a), {{3}, {7}, {6}, {1}, {9}, {4}, {8}, {5}, {10}, {0}, {2}, {11}},
        "indices into the row-major flattened input");

    auto copy = a;
    copy.sort();
    expect_matrix(tester, copy, rows, "dense sort method");
    copy = a;
    sort_inplace_axis0(copy);
    expect_matrix(tester, copy, columns, "in-place column sort");
    copy = a;
    sort_inplace_axis1(copy);
    expect_matrix(tester, copy, rows, "in-place row sort");
    auto column = make_DenseMatrix<4, 1>(3, 2, 2, -1);
    expect_matrix(tester, argsort(column), {{3}, {1}, {2}, {0}}, "column vector index order");
    expect_matrix(tester, sort_axis1(column), {{3}, {2}, {2}, {-1}}, "sort singleton axis");
    sort_inplace(column);
    expect_matrix(tester, column, {{-1}, {2}, {2}, {3}}, "in-place column vector");
    auto mask = make_DenseMatrix<1, 4>(true, false, true, false);
    const auto ordered_mask = sort(mask);
    mask.sort();
    mask(0, 1) = true;
    tester.expect_near(!ordered_mask(0, 1) && ordered_mask(2) && mask(1) && !mask(0, 0),
        true, 0, "sorted boolean results support both read and write access");
    const auto key = make_DenseMatrix<3, 4>(1, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0);
    const auto primary = make_DenseMatrix<3, 4>(0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1);
    expect_matrix(tester, lexsort(a, key), {{3, 1, 0, 2}, {3, 0, 1, 2}, {2, 3, 1, 0}},
        "last key is primary, ties retain input order");
    expect_matrix(tester, lexsort_axis0(a, key), {{1, 0, 2, 0}, {2, 1, 1, 1}, {0, 2, 0, 2}},
        "column lexsort");
    expect_matrix(tester, lexsort_axis1(a, key, primary), {{3, 1, 0, 2}, {0, 2, 3, 1}, {1, 2, 3, 0}},
        "three lexicographic keys");
}

/** @brief Checks NumPy's finite, infinite and complex NaN ordering. */
template <class T> void check_special_values(MCAPTester<double> &tester) {
    const T nan = std::numeric_limits<T>::quiet_NaN();
    const T inf = std::numeric_limits<T>::infinity();
    const auto a = make_DenseMatrix<1, 7>(nan, inf, T(0), -inf, -T(0), T(-2), nan);
    expect_matrix(tester, argsort_axis1(a), {{3, 5, 2, 4, 1, 0, 6}}, "NaNs last and stable signed zeros");
    const auto ordered = sort(a);
    tester.expect_near(ordered(0, 0) == -inf && ordered(0, 4) == inf && PythonNumpy::isnan(ordered(0, 5))
        && PythonNumpy::isnan(ordered(0, 6)), true, 0, "ascending real order with NaNs");
    expect_matrix(tester, argsort_descending(a), {{1, 2, 4, 5, 3, 0, 6}}, "descending NaNs last and stable");
    const auto descending = sort_descending(a);
    tester.expect_near(descending(0, 0) == inf && descending(0, 4) == -inf &&
        PythonNumpy::isnan(descending(0, 5)) && PythonNumpy::isnan(descending(0, 6)),
        true, 0, "descending numeric prefix precedes NaNs");
    const T tiny = (std::numeric_limits<T>::denorm_min)();
    auto column = make_DenseMatrix<8, 1>(-nan, tiny, -T(0), -tiny, inf, T(0), -inf, nan);
    expect_matrix(tester, argsort(column), {{6}, {3}, {2}, {5}, {1}, {4}, {0}, {7}},
        "signed NaNs and zeros tie, subnormal keys remain distinct");
    column.sort();
    tester.expect_near(column(0, 0) == -inf && column(1, 0) == -tiny && column(4, 0) == tiny &&
        column(5, 0) == inf && PythonNumpy::isnan(column(6, 0)) && PythonNumpy::isnan(column(7, 0)),
        true, 0, "in-place column sort keeps both NaNs at the end");
    tester.expect_near(searchsorted(column, -T(0)) == 2 && searchsorted_right(column, T(0)) == 4 &&
        searchsorted(column, -nan) == 6 && searchsorted_right(column, nan) == 8,
        true, 0, "insertion bounds group signed zeros and signed NaNs");
    const auto numeric_rank = partition(a, -3);
    const auto nan_rank = partition(a, 5);
    const auto nan_indices = argpartition(a, -2);
    tester.expect_near(numeric_rank(0, 4) == inf && PythonNumpy::isnan(numeric_rank(0, 5)) &&
        PythonNumpy::isnan(nan_rank(0, 5)) && nan_indices(0, 5) < a.cols() && PythonNumpy::isnan(a(0, nan_indices(0, 5))),
        true, 0, "partition ranks straddle the NaN boundary");
    const auto z = make_DenseMatrix<1, 8>(Complex<T>(3, -2), Complex<T>(1), Complex<T>(nan, -1),
        Complex<T>(-4, nan), Complex<T>(-4, 8), Complex<T>(nan, nan), Complex<T>(1, -1), Complex<T>(nan, 1));
    expect_matrix(tester, argsort(z), {{4, 6, 1, 0, 3, 2, 7, 5}}, "complex NaN categories");
    const auto sorted = sort_complex(z);
    tester.expect_near(sorted(0, 0).real == -4 && sorted(0, 0).imag == 8 && sorted(0, 1).imag == -1 &&
        sorted(0, 4).real == -4 && PythonNumpy::isnan(sorted(0, 4).imag) && sorted(0, 6).imag == 1,
        true, 0, "sort_complex orders real then imaginary components");
    const auto queries = make_DenseMatrix<2, 2>(Complex<T>(1, -1), Complex<T>(-4, nan),
        Complex<T>(nan, 1), Complex<T>(nan, nan));
    expect_matrix(tester, searchsorted(sorted, queries), {{1, 4}, {6, 7}}, "complex left insertion positions");
    expect_matrix(tester, searchsorted_right(sorted.transpose(), queries), {{2, 5}, {7, 8}},
        "complex right insertion positions");
    static_assert(std::is_same<decltype(sort_complex(a)), DenseMatrix_Type<Complex<T>, 1, 7>>::value,
        "Real floating inputs preserve their precision.");
    const auto promoted = sort_complex(make_DenseMatrix<1, 2>(4, -3));
    static_assert(std::is_same<typename decltype(promoted)::Value_Complex_Type, Complex<double>>::value,
        "Integers promote to double precision complex values.");
    tester.expect_near(promoted(0, 0).real == -3 && promoted(0, 1).imag == 0,
        true, 0, "real inputs have zero imaginary parts");
    const auto wide = sort_complex(make_DenseMatrix<1, 2>(1ULL << 60, 3ULL));
    tester.expect_near(wide(0, 0).real == 3 && wide(0, 1).real == static_cast<double>(1ULL << 60),
        true, 0, "wide integer keys are explicitly promoted to complex components");
}

/** @brief Checks both partition contracts without prescribing order within either side. */
template <std::size_t N>
void check_rank(MCAPTester<double> &tester, const DenseMatrix_Type<int, 1, N> &input, int kth) {
    const std::size_t rank = static_cast<std::size_t>(kth < 0 ? static_cast<int>(N) + kth : kth);
    const auto values = partition(input, kth);
    const auto indices = argpartition(input, kth);
    std::array<int, N> ordered{}, direct{};
    std::array<bool, N> seen{};
    for (std::size_t i = 0; i < N; ++i) {
        ordered[i] = input(0, i);
        direct[i] = values(0, i);
    }
    std::sort(ordered.begin(), ordered.end());
    const int pivot = ordered[rank];
    for (std::size_t i = 0; i < N; ++i) {
        const std::size_t source = indices(0, i);
        if (source >= N || seen[source]) {
            tester.expect_near(false, true, 0, "argpartition must return a permutation");
            return;
        }
        seen[source] = true;
        const int indirect = input(0, source);
        tester.expect_near((i < rank || (direct[i] >= pivot && indirect >= pivot)) &&
            (i > rank || (direct[i] <= pivot && indirect <= pivot)), true, 0, "partition sides and pivot");
    }
    std::sort(direct.begin(), direct.end());
    tester.expect_near(direct == ordered, true, 0, "partition preserves all values");
}

/** @brief Checks boundary ranks, duplicates, both axes and invalid-rank fallbacks. */
inline void check_partitions(MCAPTester<double> &tester) {
    const auto row = make_DenseMatrix<1, 7>(4, -3, 5, -1, -3, 8, 4);
    check_rank(tester, row, 0);
    check_rank(tester, row, 3);
    check_rank(tester, row, -1);
    expect_matrix(tester, partition(row, 7), {{4, -3, 5, -1, -3, 8, 4}}, "out-of-range rank copies values");
    expect_matrix(tester, argpartition(row, -8), {{0, 1, 2, 3, 4, 5, 6}}, "invalid rank gives identity");
    const auto a = make_DenseMatrix<3, 3>(4, 2, 6, 1, 3, 8, 5, 9, 7);
    expect_matrix(tester, partition_axis0(a, -2), {{1, 2, 6}, {4, 3, 7}, {5, 9, 8}}, "column median");
    expect_matrix(tester, argpartition_axis0(a, 1), {{1, 0, 0}, {0, 1, 2}, {2, 2, 1}}, "column median indices");
    expect_matrix(tester, partition_axis1(a, 1), {{2, 4, 6}, {1, 3, 8}, {5, 7, 9}}, "row median");
    expect_matrix(tester, argpartition_axis1(a, -2), {{1, 0, 2}, {0, 1, 2}, {0, 2, 1}}, "row median indices");
}

#ifndef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
/** @brief Checks repeated keys and partitioning beyond the small-array and pack thresholds. */
inline void check_long_vector(MCAPTester<double> &tester) {
    DenseMatrix_Type<int, 1, 257> row;
    for (std::size_t i = 0; i < row.cols(); ++i) {
        row(0, i) = static_cast<int>((i * 73) % 19);
    }
    check_rank(tester, row, 124);
    check_rank(tester, row, -2);
    const auto ordered = sort(row);
    const auto indices = argsort(row);
    std::array<bool, 257> seen{};
    for (std::size_t i = 0; i < row.cols(); ++i) {
        const std::size_t source = indices(0, i);
        if (source >= row.cols() || seen[source]) {
            tester.expect_near(false, true, 0, "long argsort must return a permutation");
            return;
        }
        seen[source] = true;
        tester.expect_near(ordered(0, i) == row(0, source), true, 0, "long sort agrees with argsort");
        if (i > 0) {
            const int previous = ordered(0, i - 1);
            tester.expect_near(previous < ordered(0, i) ||
                (previous == ordered(0, i) && indices(0, i - 1) < source), true, 0, "stable long argsort");
        }
    }
}
#endif

/** @brief Checks first valid extrema, including empty valid sets and structural zeros. */
template <class T> void check_nan_extrema(MCAPTester<double> &tester) {
    const T nan = std::numeric_limits<T>::quiet_NaN();
    const T inf = std::numeric_limits<T>::infinity();
    const auto a = make_DenseMatrix<3, 4>(nan, nan, T(2), inf, -inf, nan, T(2), T(0), nan, nan, nan, nan);
    tester.expect_near(nanargmax(a) == 3 && nanargmin(a) == 4, true, 0, "row-major extrema ignore NaNs");
    expect_matrix(tester, nanargmax_axis0(a), {{1, 3, 0, 0}}, "column maxima skip NaNs before -infinity");
    expect_matrix(tester, nanargmin_axis0(a), {{1, 3, 0, 1}}, "column minima with an all-NaN column");
    expect_matrix(tester, nanargmax_axis1(a), {{3}, {2}, {4}}, "row maximum and all-NaN sentinel");
    expect_matrix(tester, nanargmin_axis1(a), {{2}, {0}, {4}}, "row minimum and all-NaN sentinel");
    const auto invalid = make_DenseMatrixFull<2, 3>(nan);
    tester.expect_near(nanargmax(invalid) == 6 && nanargmin(invalid) == 6, true, 0, "flat all-NaN sentinel");
    const auto z = make_DenseMatrix<1, 4>(Complex<T>(1, nan), Complex<T>(2, -1), Complex<T>(nan), Complex<T>(2, 3));
    tester.expect_near(nanargmin(z) == 1 && nanargmax(z) == 3, true, 0, "NaN in either complex component");
    const auto diagonal = make_DiagMatrix<3>(nan, T(-2), nan);
    tester.expect_near(nanargmax(diagonal) == 1 && nanargmin(diagonal) == 4, true, 0, "diagonal implicit zeros");
}

/** @brief Checks fixed capacities and element order for masks, indices and extracted values. */
template <class T> void check_selection(MCAPTester<double> &tester) {
    const T nan = std::numeric_limits<T>::quiet_NaN();
    using Pattern = SparseAvailable<ColumnAvailable<false, true, true>, ColumnAvailable<true, false, true>>;
    const auto sparse = make_SparseMatrix<Pattern>(T(2), T(0), nan, T(-1));
    const auto coordinates = argwhere(sparse);
    const auto flat = flatnonzero(sparse);
    const auto selected = where(sparse);
    static_assert(std::tuple_size<decltype(coordinates.indices)>::value == 4,
        "Sparse index storage only needs room for stored entries.");
    tester.expect_near(coordinates.count == 3 && coordinates.indices[0][0] == 0 && coordinates.indices[0][1] == 1 &&
        coordinates.indices[1][0] == 1 && coordinates.indices[1][1] == 0 && coordinates.indices[2][1] == 2,
        true, 0, "argwhere groups coordinates in logical row-major order");
    tester.expect_near(flat.count == 3 && flat.indices[0] == 1 && flat.indices[1] == 3 && flat.indices[2] == 5,
        true, 0, "flatnonzero uses logical offsets");
    tester.expect_near(selected.count == 3 && selected.rows[1] == 1 && selected.cols[1] == 0,
        true, 0, "one-argument where returns nonzero coordinates");
    const auto values = make_DenseMatrix<2, 3>(3, 7, 8, 9, -1, 0);
    const auto result = extract(sparse, values);
    tester.expect_near(result.count == 3 && result.values[0] == 7 && result.values[1] == 9 && result.values[2] == 0,
        true, 0, "extract selects by mask, including zero values");
    const auto mask = make_DenseMatrix<4, 1>(false, true, false, true);
    const auto vector_indices = argwhere(mask);
    tester.expect_near(vector_indices.count == 2 && vector_indices.indices[0][0] == 1 &&
        vector_indices.indices[1][0] == 3, true, 0, "vector argwhere has a single coordinate per hit");
    const auto prefix = extract(mask, values);
    tester.expect_near(prefix.count == 2 && prefix.values[0] == 7 && prefix.values[1] == 9,
        true, 0, "shorter mask selects from flattened prefix");
    const auto from_sparse = extract(make_DenseMatrix<1, 6>(1, 1, 0, 0, 0, 1), sparse);
    tester.expect_near(from_sparse.count == 3 && from_sparse.values[0] == 0 &&
        from_sparse.values[1] == 2 && from_sparse.values[2] == -1, true, 0, "extract includes implicit zeros");
    static_assert(std::is_same<decltype(count_nonzero(sparse)), std::size_t>::value,
        "The scalar count must hold an index.");
    tester.expect_near(count_nonzero(sparse) == 3, true, 0, "NaN counts as nonzero, stored zero does not");
    expect_matrix(tester, count_nonzero_axis0(sparse), {{1, 1, 1}}, "count by column");
    expect_matrix(tester, count_nonzero_axis1(sparse), {{1}, {2}}, "count by row");
    const auto diagonal = make_DiagMatrix<3>(T(2), T(0), T(-3));
    expect_matrix(tester, sort(diagonal), {{0, 0, 2}, {0, 0, 0}, {-3, 0, 0}}, "sort diagonal as dense rows");
    expect_matrix(tester, count_nonzero_axis0(diagonal), {{1, 0, 1}}, "diagonal count");
    expect_matrix(tester, argsort(sparse), {{0, 2, 1}, {2, 1, 0}}, "sparse sort handles zeros and NaN");
    const DenseMatrix_Type<T, 0, 1> empty;
    tester.expect_near(count_nonzero(empty) == 0 && argwhere(empty).count == 0 && flatnonzero(empty).count == 0 &&
        extract(empty, empty).count == 0 && nanargmax(empty) == 0 && nanargmin(empty) == 0 &&
        sort(empty).rows() == 0 && argsort(empty).rows() == 0,
        true, 0, "empty vector results");
    const auto complex = make_DenseMatrix<1, 3>(Complex<T>(), Complex<T>(0, 3), Complex<T>(nan, 0));
    const auto hits = extract(complex, complex);
    tester.expect_near(count_nonzero(complex) == 2 && hits.count == 2 && hits.values[0].imag == 3 &&
        PythonNumpy::isnan(hits.values[1].real), true, 0, "complex truth and extraction preserve components");
}

/** @brief Exercises fixed-size sorting and search APIs with both floating precisions. */
inline void run_all() {
    MCAPTester<double> tester;
    check_ordering(tester);
    check_special_values<float>(tester);
    check_special_values<double>(tester);
    check_partitions(tester);
#ifndef BASE_MATRIX_USE_CONVENTIONAL_TEMPLATE_PATTERN_
    check_long_vector(tester);
#endif
    check_nan_extrema<float>(tester);
    check_nan_extrema<double>(tester);
    check_selection<float>(tester);
    check_selection<double>(tester);
    tester.throw_error_if_test_failed();
}

} // namespace SortingSearchingAndCountingTests

#endif // CHECK_SORTING_SEARCHING_AND_COUNTING_HPP_
