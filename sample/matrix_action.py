"""
This script demonstrates basic matrix manipulations using NumPy. It includes:
- Reshaping a 4x4 matrix into an 8x2 matrix using column-major (Fortran-style) order.
- Substituting a 3x3 matrix into a submatrix of a 4x4 zero matrix.
- Finding insertion positions, selecting elements, and listing coordinates.
- Summing element-wise products and computing vector and matrix products.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np


def print_matrix(label, matrix):
    print(f"{label} =")
    fmt = ".5f" if np.issubdtype(matrix.dtype, np.floating) else "d"
    for row in matrix:
        print(" ".join(format(value, fmt) for value in row))


# reshape
A = np.array([[16, 2, 3, 13],
              [5, 11, 10, 8],
              [9, 7, 6, 12],
              [4, 14, 15, 1]])

B = A.reshape(8, 2, order='F')
print_matrix("B", B)

# Update the reshaped matrix
A = np.zeros_like(A)
B[:] = A.reshape(8, 2, order='F')
print_matrix("B after update", B)

# Substitute into the stored positions of C
A_s = np.array([[10., 20., 30.],
                [50., 40., 60.],
                [90., 80., 70.]])
stored = np.array([[True, False, False],
                   [True, False, True],
                   [False, True, True]])
C = np.where(stored, A_s, 0.0)
print_matrix("C", C)

# Substitute the smaller matrix into A
A[1:4, 1:4] = C
print_matrix("A after substitution", A)

# norm
C_norm = np.linalg.norm(C)
print(f"Frobenius norm of C = {C_norm:.5f}")

# element-wise multiplication
D = np.array([[1, 2, 3],
              [4, 5, 6],
              [7, 8, 9]])
E = C * D
print_matrix("Element-wise product of C and D", E)

# The C++ inner_product sums the products of matching entries in C and D.
print(f"Sum of element-wise products of C and D = {np.sum(C * D):.5f}")

# Insertion positions before and after equal values
sorted_values = np.array([1, 3, 3, 7])
print("Left insertion index =", np.searchsorted(sorted_values, 3))
print("Right insertion index =", np.searchsorted(sorted_values, 3, side="right"))

# Replace zeros in C with -1
filled = np.where(C, C, -1.0)
print_matrix("Filled C", filled)

# Nonzero coordinates of C in row-major order
rows, cols = np.nonzero(C)
print("Nonzero coordinates of C =")
for row, col in zip(rows, cols):
    print(f"({row}, {col})")

# Vector dot product and matrix-vector product
weights = np.array([1.0, 2.0, 3.0])
print(f"Squared length of weights = {np.dot(weights, weights):.5f}")
weighted = np.dot(C, weights)
print_matrix("C dot weights", weighted[:, np.newaxis])
