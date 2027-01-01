"""Check the same complex LU, eigenvalue and singular value decompositions."""

import numpy as np
from scipy.linalg import lu


a = np.array([[1 + 1j, 2j], [-2j, 4 + 1j]])
p, lower, upper = lu(a)
values, v = np.linalg.eig(a)
u, sigma, vh = np.linalg.svd(a, full_matrices=False)

# SciPy returns A = P L U. The C++ library returns P A = L U.
print(f"||PA - LU|| = {np.linalg.norm(p.T @ a - lower @ upper):.5f}")
print(f"||AV - VD|| = {np.linalg.norm(a @ v - v @ np.diag(values)):.5f}")
print(f"singular values = {sigma[0]:.5f} {sigma[1]:.5f}")
print(f"||A - U S Vh|| = {np.linalg.norm(a - u @ np.diag(sigma) @ vh):.5f}")
