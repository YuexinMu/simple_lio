// Filtering frontend contract consumed by the dynamic pose chain.
#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <utility>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include "common/ros_utils.h"
#include <sophus/se3.hpp>

namespace simple_lio {
struct LIOOutput {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  size_t id = 0;
  double timestamp = 0.0;
  Sophus::SE3d pose;
  pcl::PointCloud<pcl::PointXYZINormal>::Ptr scan_imu;
  pcl::PointCloud<pcl::PointXYZINormal>::Ptr scan_world;
};

class LioBase {
 public:
  using LIOProcessFunc = std::function<void(const LIOOutput&)>;
  using LIOProcessFuncType = LIOProcessFunc;
  virtual ~LioBase() = default;
  virtual bool Init(const rclcpp::Node::SharedPtr& node) = 0;
  virtual void Run() = 0;
  virtual void Finish() = 0;
  void SetLIOProcessFunc(LIOProcessFunc callback) {
    lio_process_func_ = std::move(callback);
  }
 protected:
  LIOProcessFunc lio_process_func_;
};
// Construct the standard frontend without exposing its implementation headers.
std::shared_ptr<LioBase> CreateLio();
}  // namespace simple_lio
