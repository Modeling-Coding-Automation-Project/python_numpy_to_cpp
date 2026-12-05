"""
This script demonstrates basic matrix manipulations using NumPy. It includes:
- Reshaping a 4x4 matrix into an 8x2 matrix using column-major (Fortran-style) order.
- Substituting a 3x3 matrix into a submatrix of a 4x4 zero matrix.
- Finding insertion positions, selecting elements, and listing coordinates.
- Computing vector and matrix products.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np


# reshape
A = np.array([[16, 2, 3, 13],
              [5, 11, 10, 8],
              [9, 7, 6, 12],
              [4, 14, 15, 1]])

B = A.reshape(8, 2, order='F')
print("B:")
print(B)

# substitute
A = np.zeros((4, 4))
C = np.array([[10, 0, 0],
              [50, 0, 60],
              [0, 80, 70]])

A[1:4, 1:4] = C
print("A after substitution:")
print(A)

# norm
C_norm = np.linalg.norm(C)
print("Frobenius norm of C:")
print(C_norm)

# element-wise multiplication
D = np.array([[1, 2, 3],
              [4, 5, 6],
              [7, 8, 9]])
E = C * D
print("Element-wise multiplication of C and D:")
print(E)

# Insertion positions before and after equal values
sorted_values = np.array([1, 3, 3, 7])
print("Left insertion index =", np.searchsorted(sorted_values, 3))
print("Right insertion index =", np.searchsorted(sorted_values, 3, side="right"))

# Replace zeros in C with -1
filled = np.where(C, C, -1.0)
print("Filled C =")
print(filled)

# Nonzero coordinates of C in row-major order
rows, cols = np.nonzero(C)
print("Nonzero coordinates of C =")
for row, col in zip(rows, cols):
    print(f"({row}, {col})")

# Vector dot product and matrix-vector product
weights = np.array([1.0, 2.0, 3.0])
print("Squared length of weights =", np.dot(weights, weights))
print("C dot weights =")
print(np.dot(C, weights))
