/**
 * @file random_generator.cpp
 * @brief Draws sensor noise, rolls dice, and selects two distinct channels.
 * The Python sample makes the same requests using NumPy's default generator.
 */
#include "python_numpy.hpp"

#include <array>
#include <iomanip>
#include <iostream>

int main() {
  using namespace PythonNumpy;
  auto rng = default_rng(42);

  // Each row is one observation of three sensors. float suits the Cortex-M4F.
  const auto noise = rng.normal<2, 3, float>(0, 0.25f);
  std::cout << std::fixed << std::setprecision(4) << "normal (2 x 3):\n";
  for (std::size_t row = 0; row < noise.rows(); ++row) {
    std::cout << noise(row, 0) << " " << noise(row, 1) << " " << noise(row, 2)
              << "\n";
  }

  const auto dice = rng.integers<4>(1, 7); // 7 is excluded.
  std::cout << "dice:";
  for (std::size_t i = 0; i < dice.rows(); ++i) {
    std::cout << " " << dice(i, 0);
    if (dice(i, 0) < 1 || dice(i, 0) > 6) {
      return 1;
    }
  }
  std::cout << "\n";

  const std::array<int, 4> channels{{10, 20, 30, 40}};
  const auto pair = rng.choice_without_replacement<2>(channels);
  std::cout << "channels: " << pair[0] << " " << pair[1] << "\n";

  // An identical seed and identical calls reproduce that generator's draws.
  auto replay = default_rng(42);
  const auto first = replay.normal<float>(0, 0.25f);
  return pair[0] != pair[1] && first == noise(0, 0) ? 0 : 1;
}
