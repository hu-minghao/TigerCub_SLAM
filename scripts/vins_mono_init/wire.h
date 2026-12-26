#pragma once
#include <cstdint>
// Two independent processes. Only calibrated camera measurements cross this
// pipe.
struct Rig {
  int32_t width, height, frames, corrected;
  double K[4], D[4], Tbc[12], td, readout;
  double gyro, accel, gyro_walk, accel_walk;
};
struct Frame {
  int64_t stamp, generated_steady_ns;
};
