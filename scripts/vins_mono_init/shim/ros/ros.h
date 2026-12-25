#pragma once
#include <cstdint>
#include <stdexcept>
namespace ros {
class NodeHandle;
}
#define ROS_WARN_STREAM(...) ((void)0)
#define ROS_DEBUG_STREAM(...) ((void)0)
#define ROS_INFO_STREAM(...) ((void)0)
#define ROS_WARN(...) ((void)0)
#define ROS_INFO(...) ((void)0)
#define ROS_DEBUG(...) ((void)0)
#define ROS_ERROR(...) ((void)0)
#define ROS_ASSERT(expr)                          \
  do {                                            \
    if (!(expr)) throw std::runtime_error(#expr); \
  } while (false)
#define ROS_ASSERT_MSG(expr, ...) ROS_ASSERT(expr)
#define ROS_BREAK() throw std::runtime_error("ROS_BREAK")
