#include <glog/logging.h>
#include <execution>

#include "common/pointcloud_preprocess.h"

namespace simple_lio {

void PointCloudPreprocess::Set(LidarType lid_type, double bld, int pfilt_num) {
  lidar_type_ = lid_type;
  blind_ = bld;
  point_filter_num_ = pfilt_num;
}

#ifdef SIMPLE_LIO_WITH_LIVOX
void PointCloudPreprocess::Process(const livox_ros_driver2::msg::CustomMsg::ConstSharedPtr &msg, PointCloudType::Ptr &pcl_out) {
  AviaHandler(msg);
  cloud_out_.width = cloud_out_.size();
  cloud_out_.height = 1;
  cloud_out_.is_dense = true;
  *pcl_out = cloud_out_;
}
#endif

void PointCloudPreprocess::Process(const sensor_msgs::msg::PointCloud2::ConstSharedPtr &msg, PointCloudType::Ptr &pcl_out) {
  switch (lidar_type_) {
  case LidarType::OUST64:
    Oust64Handler(msg);
    break;

  case LidarType::VELO32:
    VelodyneHandler(msg);
    break;

  default:
    cloud_out_.clear();
    LOG(ERROR) << "Error LiDAR Type";
    break;
  }
  cloud_out_.width = cloud_out_.size();
  cloud_out_.height = 1;
  cloud_out_.is_dense = true;
  *pcl_out = cloud_out_;
}

#ifdef SIMPLE_LIO_WITH_LIVOX
void PointCloudPreprocess::AviaHandler(const livox_ros_driver2::msg::CustomMsg::ConstSharedPtr &msg) {
  cloud_out_.clear();
  cloud_full_.clear();
  const size_t point_count = std::min<size_t>(msg->point_num, msg->points.size());
  cloud_out_.reserve(point_count);
  // Check source points directly: parallel reads of a half-filled cloud and
  // writes to a packed vector<bool> were both unsafe in the original handler.
  for (size_t i = 1; i < point_count; ++i) {
    const auto& raw = msg->points[i];
    if (i % point_filter_num_ != 0 || raw.line >= num_scans_ ||
        ((raw.tag & 0x30) != 0x10 && (raw.tag & 0x30) != 0x00)) continue;
    if (!std::isfinite(raw.x) || !std::isfinite(raw.y) || !std::isfinite(raw.z)) continue;
    const double squared_range = raw.x * raw.x + raw.y * raw.y + raw.z * raw.z;
    if (squared_range <= blind_ * blind_) continue;
    const auto& previous = msg->points[i - 1];
    if (std::abs(raw.x - previous.x) <= 1e-7 && std::abs(raw.y - previous.y) <= 1e-7 &&
        std::abs(raw.z - previous.z) <= 1e-7) continue;
    PointType point{};
    point.x = raw.x;
    point.y = raw.y;
    point.z = raw.z;
    point.intensity = raw.reflectivity;
    point.curvature = raw.offset_time / 1e6f;  // nanoseconds -> milliseconds
    cloud_out_.push_back(point);
  }
}
#endif

void PointCloudPreprocess::Oust64Handler(const sensor_msgs::msg::PointCloud2::ConstSharedPtr &msg) {
  cloud_out_.clear();
  cloud_full_.clear();
  pcl::PointCloud<ouster_ros::Point> pl_orig;
  pcl::fromROSMsg(*msg, pl_orig);
  int plsize = pl_orig.size();
  cloud_out_.reserve(plsize);

  for (int i = 0; i < pl_orig.points.size(); i++) {
    if (i % point_filter_num_ != 0) continue;
    if (!std::isfinite (pl_orig.points[i].x) ||
        !std::isfinite (pl_orig.points[i].y) ||
        !std::isfinite (pl_orig.points[i].z))
      continue;
    double range = pl_orig.points[i].x * pl_orig.points[i].x + pl_orig.points[i].y * pl_orig.points[i].y +
                   pl_orig.points[i].z * pl_orig.points[i].z;

    if (range < (blind_ * blind_)) continue;

    Eigen::Vector3d pt_vec;
    PointType added_pt{};
    added_pt.x = pl_orig.points[i].x;
    added_pt.y = pl_orig.points[i].y;
    added_pt.z = pl_orig.points[i].z;
    added_pt.intensity = pl_orig.points[i].intensity;
    added_pt.normal_x = 0;
    added_pt.normal_y = 0;
    added_pt.normal_z = 0;
    added_pt.curvature = pl_orig.points[i].t / 1e6;  // curvature unit: ms

    cloud_out_.points.push_back(added_pt);
  }
}

void PointCloudPreprocess::VelodyneHandler(const sensor_msgs::msg::PointCloud2::ConstSharedPtr &msg) {
  cloud_out_.clear();
  cloud_full_.clear();

  pcl::PointCloud<velodyne_ros::Point> pl_orig;
  pcl::fromROSMsg(*msg, pl_orig);
  int plsize = pl_orig.points.size();
  if (plsize == 0) return;
  cloud_out_.reserve(plsize);

  /*** These variables only works when no point timestamps given ***/
  double omega_l = 3.61;  // scan angular velocity
  std::vector<bool> is_first(num_scans_, true);
  std::vector<double> yaw_fp(num_scans_, 0.0);    // yaw of first scan point
  std::vector<float> yaw_last(num_scans_, 0.0);   // yaw of last scan point
  std::vector<float> time_last(num_scans_, 0.0);  // last offset time
  /*****************************************************************/

  const bool has_point_time = std::any_of(msg->fields.begin(), msg->fields.end(),
      [](const sensor_msgs::msg::PointField& field) { return field.name == "time"; });
  if (has_point_time && pl_orig.points[plsize - 1].time > 0) {
    given_offset_time_ = true;
  } else {
    given_offset_time_ = false;
    double yaw_first = atan2(pl_orig.points[0].y, pl_orig.points[0].x) * 57.29578;
    double yaw_end = yaw_first;
    int layer_first = pl_orig.points[0].ring;
    for (uint i = plsize - 1; i > 0; i--) {
      if (pl_orig.points[i].ring == layer_first) {
        yaw_end = atan2(pl_orig.points[i].y, pl_orig.points[i].x) * 57.29578;
        break;
      }
    }
  }

  for (int i = 0; i < plsize; i++) {
    const auto& raw = pl_orig.points[i];
    if (!std::isfinite(raw.x) || !std::isfinite(raw.y) || !std::isfinite(raw.z) ||
        raw.ring >= num_scans_ || (given_offset_time_ && !std::isfinite(raw.time))) continue;
    PointType added_pt{};

    added_pt.normal_x = 0;
    added_pt.normal_y = 0;
    added_pt.normal_z = 0;
    added_pt.x = pl_orig.points[i].x;
    added_pt.y = pl_orig.points[i].y;
    added_pt.z = pl_orig.points[i].z;
    added_pt.intensity = pl_orig.points[i].intensity;
    added_pt.curvature = given_offset_time_ ? pl_orig.points[i].time * time_scale_ : 0.0f;  // curvature unit: ms

    if (!given_offset_time_) {
      int layer = pl_orig.points[i].ring;
      double yaw_angle = atan2(added_pt.y, added_pt.x) * 57.2957;

      if (is_first[layer]) {
        yaw_fp[layer] = yaw_angle;
        is_first[layer] = false;
        added_pt.curvature = 0.0;
        yaw_last[layer] = yaw_angle;
        time_last[layer] = added_pt.curvature;
        continue;
      }

      // compute offset time
      if (yaw_angle <= yaw_fp[layer]) {
        added_pt.curvature = (yaw_fp[layer] - yaw_angle) / omega_l;
      } else {
        added_pt.curvature = (yaw_fp[layer] - yaw_angle + 360.0) / omega_l;
      }

      if (added_pt.curvature < time_last[layer]) added_pt.curvature += 360.0 / omega_l;

      yaw_last[layer] = yaw_angle;
      time_last[layer] = added_pt.curvature;
    }

    if (i % point_filter_num_ == 0) {
      if (added_pt.x * added_pt.x + added_pt.y * added_pt.y + added_pt.z * added_pt.z > (blind_ * blind_)) {
        cloud_out_.points.push_back(added_pt);
      }
    }
  }
}


}  // namespace simple_lio
