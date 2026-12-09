#include <gtest/gtest.h>
#include "common/pointcloud_preprocess.h"
#include "common/ros_utils.h"

namespace {
class Ros2Interface : public ::testing::Test {
 protected:
  static void SetUpTestCase() { rclcpp::init(0, nullptr); }
  static void TearDownTestCase() { rclcpp::shutdown(); }
};

TEST_F(Ros2Interface, SharedNodeRetainsOverridesAndSupportsFloatConfiguration) {
  rclcpp::NodeOptions options;
  options.parameter_overrides({rclcpp::Parameter("mapping.resolution", 0.25),
                              rclcpp::Parameter("mapping.threads", 3)});
  auto node = std::make_shared<rclcpp::Node>("parameter_test", options);
  EXPECT_FLOAT_EQ(simple_lio::Parameter<float>(node, "mapping.resolution", 0.5f), 0.25f);
  EXPECT_EQ(simple_lio::Parameter<int>(node, "mapping.threads", 4), 3);
  // A second consumer sharing the node must not redeclare or replace the value.
  EXPECT_DOUBLE_EQ(simple_lio::Parameter(node, "mapping.resolution", 1.0), 0.25);
  EXPECT_FALSE(node->set_parameter(rclcpp::Parameter("mapping.resolution", 2.0)).successful);
}

TEST_F(Ros2Interface, ScanTimestampKeepsFractionalSeconds) {
  const auto stamp = simple_lio::TimeFromSeconds(1000.123456789);
  EXPECT_EQ(stamp.nanoseconds(), 1000123456789LL);
  builtin_interfaces::msg::Time message = stamp;
  EXPECT_EQ(message.sec, 1000);
  EXPECT_EQ(message.nanosec, 123456789u);
}

TEST_F(Ros2Interface, OusterRos2MessageKeepsTimingAndRejectsInvalidPoints) {
  pcl::PointCloud<ouster_ros::Point> input;
  for (int i = 0; i < 6; ++i) {
    ouster_ros::Point point{};
    point.x = 2.0f + i;
    point.y = 1.0f;
    point.z = 0.0f;
    point.intensity = 10.0f + i;
    point.t = i * 1000000;
    point.ring = 0;
    input.push_back(point);
  }
  input[2].x = std::numeric_limits<float>::quiet_NaN();
  input[3].x = input[3].y = 0.0f;
  auto message = std::make_shared<sensor_msgs::msg::PointCloud2>();
  pcl::toROSMsg(input, *message);
  simple_lio::PointCloudPreprocess preprocess;
  preprocess.SetLidarType(simple_lio::LidarType::OUST64);
  preprocess.Blind() = 0.5;
  preprocess.NumScans() = 64;
  preprocess.PointFilterNum() = 1;
  PointCloudType::Ptr output(new PointCloudType);
  preprocess.Process(message, output);
  ASSERT_FALSE(output->empty());
  for (const auto& point : *output) {
    EXPECT_TRUE(std::isfinite(point.x));
    EXPECT_GT(point.x * point.x + point.y * point.y + point.z * point.z, 0.25f);
    EXPECT_NEAR(point.curvature, point.x - 2.0f, 1e-6f);
  }
  EXPECT_FLOAT_EQ(output->back().curvature, 5.0f);
}
}  // namespace

#ifdef SIMPLE_LIO_WITH_LIVOX
TEST(LivoxRos2Input, CustomMessageBoundsPointCountAndPreservesOffsets) {
  auto message = std::make_shared<livox_ros_driver2::msg::CustomMsg>();
  message->point_num = 100;  // A malformed count must not index past the array.
  for (int i = 0; i < 6; ++i) {
    livox_ros_driver2::msg::CustomPoint point;
    point.x = 5.0f + i;
    point.tag = 0x10;
    point.offset_time = i * 1000000;
    message->points.push_back(point);
  }
  simple_lio::PointCloudPreprocess preprocess;
  preprocess.Blind() = 0.5;
  preprocess.NumScans() = 6;
  preprocess.PointFilterNum() = 1;
  PointCloudType::Ptr output(new PointCloudType);
  preprocess.Process(message, output);
  ASSERT_EQ(output->size(), 5u);
  EXPECT_FLOAT_EQ(output->front().curvature, 1.0f);
  EXPECT_FLOAT_EQ(output->back().curvature, 5.0f);
}
#endif
