"""Draw sensor noise, roll dice, and select channels as in the C++ sample."""

import numpy as np

rng = np.random.default_rng(42)
noise = rng.normal(0, 0.25, size=(2, 3))
print("normal (2 x 3):")
for row in noise:
    print(" ".join(f"{value:.4f}" for value in row))

dice = rng.integers(1, 7, size=4)
print("dice:", *dice)
assert np.all((1 <= dice) & (dice <= 6))

channels = np.array([10, 20, 30, 40])
pair = rng.choice(channels, size=2, replace=False)
print("channels:", *pair)

replay = np.random.default_rng(42)
assert pair[0] != pair[1] and replay.normal(0, 0.25) == noise[0, 0]
