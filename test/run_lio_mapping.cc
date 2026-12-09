#include <chrono>
#include <exception>
#include <glog/logging.h>
#include <rclcpp/rclcpp.hpp>
#include "lio.h"

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  google::InitGoogleLogging(argv[0]);
  FLAGS_logtostderr = true;
  auto node = std::make_shared<rclcpp::Node>("simple_lio");
  int result = 0;
  try {
    const auto log_dir = simple_lio::Parameter<std::string>(node, "common.log_dir", "log");
    const bool save_path = simple_lio::Parameter(node, "path_save_en", true);
    auto mapping = std::make_shared<simple_lio::lio>();
    if (!mapping->Init(node)) {
      throw std::runtime_error("Failed to initialize simple_lio");
    }
    auto processing_group = node->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    auto timer = node->create_wall_timer(std::chrono::microseconds(200),
        [&mapping]() { mapping->Run(); }, processing_group);
    rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(), 4);
    executor.add_node(node);
    executor.spin();
    timer->cancel();
    mapping->Finish(log_dir, save_path);
  } catch (const std::exception& error) {
    RCLCPP_ERROR(node->get_logger(), "%s", error.what());
    result = 1;
  }
  rclcpp::shutdown();
  google::ShutdownGoogleLogging();
  return result;
}
