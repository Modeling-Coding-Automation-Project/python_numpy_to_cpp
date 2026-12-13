"""NumPy counterparts to sorting_searching_and_counting.cpp."""

import numpy as np


def print_matrix(label, matrix):
    """Print each row using the same spacing as the C++ sample."""
    print(f"{label} =")
    for row in np.atleast_2d(matrix):
        print(" ".join(f"{value:g}" for value in row))


# Sort each row, keeping the original positions of tied values in argsort.
a = np.array([[3, 0, 2, 3], [0, -1, 4, 0]])
print_matrix("a", a)
print_matrix("sort", np.sort(a))
print_matrix("argsort", np.argsort(a, kind="stable"))
print_matrix("sort_axis0", np.sort(a, axis=0))
ordered = a.copy()
ordered.sort()
print_matrix("in place", ordered)

# The last key is primary. Break ties within each group using the score.
score = np.array([8, 4, 3, 4])
group = np.array([2, 1, 2, 1])
print_matrix("lexsort", np.lexsort((score, group)))
z = np.array([2 + 1j, 1 + 3j, 1 - 2j])
ordered_z = np.sort_complex(z)
print_matrix("sort_complex real", ordered_z.real)
print_matrix("sort_complex imag", ordered_z.imag)

# Only the kth position is fixed. The order on either side can vary.
v = np.array([30, 10, 50, 20, 40])
k = 2
print("third smallest =", np.partition(v, k)[k])
print("original index =", np.argpartition(v, k)[k])

# Whole-array indices follow row-major order. Keep one result per column.
print("argmax =", np.argmax(a))
print("argmin =", np.argmin(a))
print_matrix("argmax_axis0", np.argmax(a, axis=0, keepdims=True))
readings = np.array([np.nan, 3.0, -2.0, 4.0])
print("nanargmax =", np.nanargmax(readings))
print("nanargmin =", np.nanargmin(readings))

# The two insertion points enclose all occurrences of 3.
values = np.array([1, 3, 3, 7])
print("left =", np.searchsorted(values, 3))
print("right =", np.searchsorted(values, 3, side="right"))

# A nonzero entry selects the corresponding element.
rows, cols = np.nonzero(a)
print("nonzero rows =", *rows)
print("nonzero cols =", *cols)
print_matrix("argwhere", np.argwhere(a))
print("flatnonzero =", *np.flatnonzero(a))
print_matrix("where", np.where(a, a, -9))
print("extract =", *np.extract(a, a))
print("count_nonzero =", np.count_nonzero(a))
print_matrix("count_nonzero_axis1", np.count_nonzero(a, axis=1, keepdims=True))
