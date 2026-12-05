"""NumPy counterparts to the examples in sample/math_operation.cpp."""
import numpy as np


# Element-wise functions
x = np.array([-0.5, 0.0, 0.5])
positive = np.array([0.25, 0.5, 1.0])
print("abs =", np.abs(x))
print("fmod =", np.fmod(x, 0.375))
print("sqrt =", np.sqrt(positive))
print("pow =", np.power(positive, 2.0))
print("exp =", np.exp(x))
print("exp2 =", np.exp2(x))
print("log =", np.log(positive))
print("log2 =", np.log2(positive))
print("log10 =", np.log10(positive))

# Trigonometric and hyperbolic functions
print("sin =", np.sin(x))
print("cos =", np.cos(x))
print("tan =", np.tan(x))
print("asin =", np.arcsin(x))
print("acos =", np.arccos(x))
print("atan =", np.arctan(x))
print("atan2 =", np.arctan2(x, positive))
print("sinh =", np.sinh(x))
print("cosh =", np.cosh(x))
print("tanh =", np.tanh(x))

# Classify finite values, infinities and NaN
readings = np.array([0.5, np.inf, -np.inf, np.nan])
print("isfinite =", np.isfinite(readings))
print("isinf =", np.isinf(readings))
print("isnan =", np.isnan(readings))

# Clip values and compute differences and sums along each axis
data = np.array([[-1, 1, 3], [2, 6, 9]])
print("data =", data)
print("clip =", np.clip(data, 0, 5))
print("diff =", np.diff(data))
print("diff_axis0 =", np.diff(data, axis=0))
print("cumsum =", np.cumsum(data))
print("cumsum_axis0 =", np.cumsum(data, axis=0))
print("cumsum_axis1 =", np.cumsum(data, axis=1))

# One-dimensional convolution
signal = np.array([1., 2., 3., 4., 5.])
kernel = np.array([1., 1., 1.])
print("convolve_full =", np.convolve(signal, kernel, mode="full"))
print("convolve_same =", np.convolve(signal, kernel, mode="same"))
print("convolve_valid =", np.convolve(signal, kernel, mode="valid"))
