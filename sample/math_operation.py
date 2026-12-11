"""NumPy counterparts to the examples in sample/math_operation.cpp."""
import numpy as np


def print_matrix(label, matrix):
    """Print matrix rows in the same format as the C++ sample."""
    print(f"{label} =")
    spec = ".5f" if np.issubdtype(matrix.dtype, np.floating) else "d"
    for row in np.atleast_2d(matrix):
        print(" ".join(format(value, spec) for value in row))


# Element-wise functions
x = np.array([-0.5, 0.0, 0.5])
positive = np.array([0.25, 0.5, 1.0])
print_matrix("abs", np.abs(x))
print_matrix("fmod", np.fmod(x, 0.375))
print_matrix("sqrt", np.sqrt(positive))
print_matrix("pow", np.power(positive, 2.0))
print_matrix("exp", np.exp(x))
print_matrix("exp2", np.exp2(x))
print_matrix("log", np.log(positive))
print_matrix("log2", np.log2(positive))
print_matrix("log10", np.log10(positive))

# Trigonometric and hyperbolic functions
print_matrix("sin", np.sin(x))
print_matrix("cos", np.cos(x))
print_matrix("tan", np.tan(x))
print_matrix("asin", np.arcsin(x))
print_matrix("acos", np.arccos(x))
print_matrix("atan", np.arctan(x))
print_matrix("atan2", np.arctan2(x, positive))
print_matrix("sinh", np.sinh(x))
print_matrix("cosh", np.cosh(x))
print_matrix("tanh", np.tanh(x))

# Classify finite values, infinities and NaN
readings = np.array([0.5, np.inf, -np.inf, np.nan])
print_matrix("isfinite", np.isfinite(readings))
print_matrix("isinf", np.isinf(readings))
print_matrix("isnan", np.isnan(readings))

# Clip values and compute differences and sums along each axis
data = np.array([[-1, 1, 3], [2, 6, 9]])
print_matrix("data", data)
print_matrix("clip", np.clip(data, 0, 5))
print_matrix("diff", np.diff(data))
print_matrix("diff_axis0", np.diff(data, axis=0))
# The C++ sample displays the flattened result as a column.
print_matrix("cumsum", np.cumsum(data).reshape(-1, 1))
print_matrix("cumsum_axis0", np.cumsum(data, axis=0))
print_matrix("cumsum_axis1", np.cumsum(data, axis=1))

# Find the first maximum and minimum in row-major order and along each axis.
scores = np.array([[4, 9, -2], [9, -2, 9]])
print_matrix("scores", scores)
print("argmax =", np.argmax(scores))
print("argmin =", np.argmin(scores))
print_matrix("argmax_axis0", np.argmax(scores, axis=0, keepdims=True))
print_matrix("argmin_axis0", np.argmin(scores, axis=0, keepdims=True))
print_matrix("argmax_axis1", np.argmax(scores, axis=1, keepdims=True))
print_matrix("argmin_axis1", np.argmin(scores, axis=1, keepdims=True))

# Linear interpolation on unevenly spaced sample points
xp = np.array([0.0, 2.0, 5.0])
fp = np.array([10.0, 14.0, 8.0])
query = np.array([[-1.0, 1.0, 2.0], [3.5, 5.0, 6.0]])
print_matrix("interp", np.interp(query, xp, fp))

# One-dimensional convolution
signal = np.array([1., 2., 3., 4., 5.])
kernel = np.array([1., 1., 1.])
print_matrix("convolve_full", np.convolve(signal, kernel, mode="full"))
print_matrix("convolve_same", np.convolve(signal, kernel, mode="same"))
print_matrix("convolve_valid", np.convolve(signal, kernel, mode="valid"))
