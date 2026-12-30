"""Compute the reduced SVD, reconstruct A and compute singular values alone."""
import numpy as np


def print_matrix(label, matrix):
    """Print matrix rows in the same format as the C++ example."""
    print(f"{label} =")
    for row in matrix:
        print(" ".join(f"{value + 0.0:.5f}" for value in row))


A = np.array([[3., 1.], [1., 3.], [0., 0.]])

U, s, Vt = np.linalg.svd(A, full_matrices=False)
S = np.diag(s)

# A pair of singular vectors can change sign together. For comparison
# with C++, make the first entry of each column of U nonnegative.
signs = np.where(U[0, :] < 0., -1., 1.)
U *= signs
Vt *= signs[:, None]

restored = U @ S @ Vt
print_matrix("A", A)
print_matrix("U", U)
print_matrix("S", S)
print_matrix("Vt", Vt)
print_matrix("U * S * Vt", restored)
print_matrix("abs(A - U * S * Vt)", np.abs(A - restored))

values_only = np.linalg.svd(A, compute_uv=False)
print_matrix("singular values", values_only.reshape(-1, 1))
