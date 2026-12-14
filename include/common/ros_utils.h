#pragma once

#include <cmath>
#include <cstdint>
#include <string>
#include <stdexcept>
#include <type_traits>
#include <rclcpp/rclcpp.hpp>

namespace simple_lio {
// Parameters are startup configuration. Reuse declarations when the frontend
// and backend share a node, and support ROS 2's int64/double scalar types.
template <typename T>
T Parameter(const rclcpp::Node::SharedPtr& node, const std::string& name,
            const T& default_value) {
  using Value = std::conditional_t<std::is_floating_point_v<T>, double,
      std::conditional_t<std::is_integral_v<T> && !std::is_same_v<T, bool>, int64_t, T>>;
  if (!node->has_parameter(name)) {
    rcl_interfaces::msg::ParameterDescriptor descriptor;
    descriptor.read_only = true;
    node->declare_parameter<Value>(name, static_cast<Value>(default_value), descriptor);
  }
  return static_cast<T>(node->get_parameter(name).get_value<Value>());
}

inline rclcpp::Time TimeFromSeconds(double seconds) {
  return rclcpp::Time(static_cast<int64_t>(std::llround(seconds * 1e9)), RCL_ROS_TIME);
}

inline rclcpp::QoS SensorQoS(const std::string& reliability, size_t depth) {
  auto qos = rclcpp::QoS(rclcpp::KeepLast(depth)).durability_volatile();
  if (reliability == "reliable") return qos.reliable();
  if (reliability == "best_effort") return qos.best_effort();
  throw std::invalid_argument("common.sensor_qos must be 'reliable' or 'best_effort'");
}
}  // namespace simple_lio
