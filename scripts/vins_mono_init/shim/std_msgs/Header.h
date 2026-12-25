#pragma once
#include <cstdint>
namespace std_msgs {
struct Header {
  struct Stamp {
    int64_t ns = 0;
    double toSec() const {
      return double(ns / 1000000000) + double(ns % 1000000000) * 1e-9;
    }
  } stamp;
};
}  // namespace std_msgs
