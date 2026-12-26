"""
This script demonstrates the LU decomposition of a matrix using SciPy's `lu` function.
It computes the lower and upper triangular matrices for a given matrix and prints them.
The script also defines additional matrices for potential further experimentation.
These matrices are not used in the current LU decomposition but can be used to test
the decomposition on different types of matrices.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.linalg import lu, lu_factor, lu_solve


A = np.array([[1., 2., 3.], [5., 4., 6.], [9., 8., 7.]])
B = np.diag([1., 2., 3.])
C = np.array([[1., 0., 0.], [3., 0., 8.], [0., 2., 4.]])

_, L_A, U_A = lu(A)

print("LU decomposition of A:")
print("L:\n", L_A)
print("U:\n", U_A)

_, L_B, U_B = lu(B)

print("LU decomposition of B:")
print("L:\n", L_B)
print("U:\n", U_B)

_, L_C, U_C = lu(C)

print("LU decomposition of C:")
print("L:\n", L_C)
print("U:\n", U_C)

D = np.array([[2., 10.], [1., -5.], [0., 7.]])
lu, piv = lu_factor(C)

x = lu_solve((lu, piv), D)

print("Solution x for Cx = D:")
print(x)
