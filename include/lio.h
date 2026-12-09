//
// Created by myx on 2024/8/17.
//

#pragma once

#ifdef SIMPLE_LIO_WITH_LIVOX
#include <livox_ros_driver2/msg/custom_msg.hpp>
#endif
#include <nav_msgs/msg/path.hpp>
#include <pcl/filters/voxel_grid.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <tf2_ros/transform_listener.h>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/buffer.h>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <condition_variable>
#include <thread>
#include <tbb/global_control.h>
#include "lio_base.h"

#include "common/imu_processing.hpp"
#include "ivox3d/ivox3d.h"
#include "common/pointcloud_preprocess.h"
#include "common/use-ikfom.hpp"
#include "ikd-Tree/ikd_Tree.hpp"

namespace simple_lio {
enum nearest_neighbor_type{
  IKD_TREE,
  IVOX
};

struct SimpleLioConfig {
  // common params
  std::string lid_topic;
  std::string imu_topic;
  bool time_sync_en = false;

  // lidar params
  int lidar_type;
  int scan_line;
  double blind;
  float time_scale;

  // imu params
  double acc_cov;
  double gyr_cov;
  double b_acc_cov;
  double b_gyr_cov;

  // lidar-imu params
  std::vector<double> extrinsic_T{3, 0.0};
  std::vector<double> extrinsic_R{9, 0.0};

  // preprocess params
  int point_filter_num;
  float filter_size_surf;
  bool feature_extract_enable;

  // filter params
  float filter_size_map;
  bool extrinsic_est_en;
  float plane_threshold;
  int max_iteration;

  // frame info params
  std::string body_frame;
  std::string init_frame;
  std::string base_frame;
  std::string odom_topic;
  std::string path_topic;
  std::string cloud_world_topic;
  std::string cloud_imu_topic;
  std::string scan_imu_topic;
  bool pub_use_dataset_time;

  bool pub_dense;
  bool save_pcd;


  int nn_type;

  // ivox params
  float resolution;
  int nearby_type;

  // laser scan params
  double max_height;
  double min_height;
  float range_max;
  float range_min;
  int scan_frequency;
  int scan_width;

  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

class lio : public LioBase {
EIGEN_MAKE_ALIGNED_OPERATOR_NEW;
public:
  using IVoxType = ivox3d::IVox<3, ivox3d::IVoxNodeType::DEFAULT, PointType>;

  lio();
  ~lio();

  // init with ros
  bool Init(const rclcpp::Node::SharedPtr& node) override;

  void Run() override;
  // Stop embedded operation without creating standalone output files.
  void Finish() override;

  // callbacks of lidar and imu
  void StandardPCLCallBack(const sensor_msgs::msg::PointCloud2::ConstSharedPtr &msg);
#ifdef SIMPLE_LIO_WITH_LIVOX
  void LivoxPCLCallBack(const livox_ros_driver2::msg::CustomMsg::ConstSharedPtr &msg);
#endif
  void IMUCallBack(const sensor_msgs::msg::Imu::ConstSharedPtr &msg_in);

  // sync lidar with imu
  bool SyncPackages();

  void ObsModel(state_ikfom &state_ikf, esekfom::dyn_share_datastruct<double> &ekfom_data);
  void Finish(const std::string& log_dir, bool save_path = true);
  void SavePathTum(const std::string file_name, const nav_msgs::msg::Path& path);
  void SavePcd(CloudPtr cloud_ptr);

  // debug save / show
  void PublishFrameEffectWorld(const rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr& pub_laser_cloud_effect_world);

private:
  template <typename T>
  void SetPoseStamp(SopSE3 pose, T &out);
  void PublishPath(const SopSE3& pose);
  void PublishOdom(const SopSE3& pose);
  void PublishPointCloud(const CloudPtr& cloud, std::string frame_id,
                         const rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr& pub);
  void PublishLaserScan(const CloudPtr& cloud, std::string frame_id,
                         const rclcpp::Publisher<sensor_msgs::msg::LaserScan>::SharedPtr& pub);

  SopSE3 State2SE3(state_ikfom state);
  SopSE3 IMU2Base(const SopSE3& state_imu);

  void PointBodyToWorld(PointType const *pi, PointType *const po);
  void PointBodyToWorld(const Vec3f &pi, PointType *const po);
//  void PointBodyLidarToIMU(PointType const *const pi, PointType *const po);
  CloudPtr PointCloudBodyToWorld(CloudPtr &pi);
  CloudPtr PointCloudLidarToIMU(CloudPtr &pi);

  void MapIncremental();

  void SubAndPubToROS(const rclcpp::Node::SharedPtr& node);
  void SavePcd(size_t id, CloudPtr point_cloud);

  bool LoadParams(const rclcpp::Node::SharedPtr& node);

  void PrintState(const state_ikfom &s);

private:
  SimpleLioConfig config_;

  // nearest neighbor type select
  nearest_neighbor_type nn_type_ = nearest_neighbor_type::IVOX;

  IVoxType::Options ivox_options_;
  std::shared_ptr<IVoxType> ivox_ = nullptr;

  KD_TREE<PointType> ikd_tree_;

  std::shared_ptr<PointCloudPreprocess> preprocess_ = nullptr;  // point cloud preprocess
  std::shared_ptr<ImuProcess> p_imu_ = nullptr;                 // imu process

  /// point clouds data
  CloudPtr scan_undistort_{new PointCloudType()};   // scan after undistortion
  CloudPtr scan_down_body_{new PointCloudType()};   // downsampled scan in body
  CloudPtr scan_down_world_{new PointCloudType()};  // downsampled scan in world
  std::vector<PointVector> nearest_points_;         // nearest points of current scan
  VVec4F corr_pts_;                           // inlier pts
  VVec4F corr_norm_;                          // inlier plane norms
  pcl::VoxelGrid<PointType> voxel_scan_;            // voxel filter for current scan
  std::vector<float> residuals_;                    // point-to-plane residuals
  std::vector<uint8_t> point_selected_surf_;        // independent writes by matching workers
  VVec4F plane_coef_;                         // plane coeffs

  rclcpp::Node::SharedPtr node_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pub_odom_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_pcl_;
#ifdef SIMPLE_LIO_WITH_LIVOX
  rclcpp::Subscription<livox_ros_driver2::msg::CustomMsg>::SharedPtr sub_livox_;
#endif
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr sub_imu_;
  std::unique_ptr<tbb::global_control> worker_limit_;
  bool initialized_ = false;
  bool scan_publish_en_ = true;
  bool body_publish_en_ = true;
  bool scan_2d_publish_en_ = true;
  bool path_publish_en_ = true;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr pub_path_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_point_cloud_world_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_point_cloud_imu_;
  rclcpp::Publisher<sensor_msgs::msg::LaserScan>::SharedPtr pub_laser_scan_imu_;

  nav_msgs::msg::Odometry odometry_;
  nav_msgs::msg::Path path_;

  std::mutex mtx_buffer_;
  std::deque<double> time_buffer_;
  std::deque<PointCloudType::Ptr> lidar_buffer_;
  std::deque<sensor_msgs::msg::Imu::ConstSharedPtr> imu_buffer_;

  /// options
  double timediff_lidar_wrt_imu_ = 0.0;
  double last_timestamp_lidar_ = 0;
  double lidar_end_time_ = 0;
  double last_timestamp_imu_ = -1.0;
  double first_lidar_time_ = 0.0;
  bool lidar_pushed_ = false;
  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
  std::string pcd_dir_;
  geometry_msgs::msg::TransformStamped lidar_base_link_trans_;
  SopSE3 base_lidar_trans_;

  /// statistics and flags ///
  int scan_count_ = 0;
  int publish_count_ = 0;
  bool flg_first_scan_ = true;
  bool flg_EKF_inited_ = false;
  double lidar_mean_scantime_ = 0.0;
  int scan_num_ = 0;
  bool timediff_set_flg_ = false;
  bool get_lidar_base_trans_ = false;
  int effect_feat_num_ = 0, frame_num_ = 0;

  ///////////////////////// EKF inputs and output ///////////////////////////////////////////////////////
  MeasureGroup measures_;                    // sync IMU and lidar scan
  esekfom::esekf<state_ikfom, 12, input_ikfom> kf_;  // esekf
  state_ikfom state_point_;                          // ekf current state
  vect3 pos_lidar_;                                  // lidar position after eskf update
  bool extrinsic_est_en_ = true;
};

}  // namespace simple_lio
