//
// Created by myx on 2024/8/17.
//

#include "lio.h"

#include <filesystem>
#include <ctime>
#include "common/utils.h"
#include "tf2_ros/transform_broadcaster.h"
#include "tf2_ros/transform_listener.h"

namespace simple_lio{

// public
lio::lio() {
  preprocess_.reset(new PointCloudPreprocess());
  p_imu_.reset(new ImuProcess());
}

lio::~lio() {
  scan_down_body_ = nullptr;
  scan_undistort_ = nullptr;
  scan_down_world_ = nullptr;
  LOG(INFO) << "lio deconstruct";
}

// init with ros
bool lio::Init(ros::NodeHandle &nh) {
  if (!LoadParams(nh)) return false;
  int worker_threads = 4;
  nh.param("mapping/worker_threads", worker_threads, worker_threads);
  if (worker_threads < 1) return false;
  worker_limit_.reset(new tbb::global_control(
      tbb::global_control::max_allowed_parallelism, worker_threads));


  preprocess_.reset(new PointCloudPreprocess());
  p_imu_.reset(new ImuProcess());
  
  preprocess_->Blind() = config_.blind;
  preprocess_->TimeScale() = config_.time_scale;
  preprocess_->NumScans() = config_.scan_line;
  preprocess_->PointFilterNum() = config_.point_filter_num;
  preprocess_->FeatureEnabled() = config_.feature_extract_enable;

  LOG(INFO) << "lidar_type " << config_.lidar_type;
  if (config_.lidar_type == 1) {
    preprocess_->SetLidarType(LidarType::AVIA);
    LOG(INFO) << "Using AVIA Lidar";
  } else if (config_.lidar_type == 2) {
    preprocess_->SetLidarType(LidarType::VELO32);
    LOG(INFO) << "Using Velodyne 32 Lidar";
  } else if (config_.lidar_type == 3) {
    preprocess_->SetLidarType(LidarType::OUST64);
    LOG(INFO) << "Using OUST 64 Lidar";
  } else {
    LOG(WARNING) << "unknown lidar_type";
    return false;
  }

  Vec3d lidar_T_wrt_IMU = VecFromArray<double>(config_.extrinsic_T);
  Mat3d lidar_R_wrt_IMU = MatFromArray<double>(config_.extrinsic_R);

  p_imu_->SetExtrinsic(lidar_T_wrt_IMU, lidar_R_wrt_IMU);
  p_imu_->SetGyrCov(Vec3d(config_.gyr_cov, config_.gyr_cov, config_.gyr_cov));
  p_imu_->SetAccCov(Vec3d(config_.acc_cov, config_.acc_cov, config_.acc_cov));
  p_imu_->SetGyrBiasCov(Vec3d(config_.b_gyr_cov, config_.b_gyr_cov, config_.b_gyr_cov));
  p_imu_->SetAccBiasCov(Vec3d(config_.b_acc_cov, config_.b_acc_cov, config_.b_acc_cov));

  extrinsic_est_en_ = config_.extrinsic_est_en;

  if (config_.nearby_type == 0) {
    ivox_options_.nearby_type_ = IVoxType::NearbyType::CENTER;
  } else if (config_.nearby_type == 6) {
    ivox_options_.nearby_type_ = IVoxType::NearbyType::NEARBY6;
  } else if (config_.nearby_type == 18) {
    ivox_options_.nearby_type_ = IVoxType::NearbyType::NEARBY18;
  } else if (config_.nearby_type == 26) {
    ivox_options_.nearby_type_ = IVoxType::NearbyType::NEARBY26;
  } else {
    LOG(WARNING) << "unknown ivox_nearby_type, use NEARBY18";
    ivox_options_.nearby_type_ = IVoxType::NearbyType::NEARBY18;
  }
  ivox_options_.resolution_ = config_.resolution;

  if (config_.nn_type == 1) {
    nn_type_ = nearest_neighbor_type::IKD_TREE;
    LOG(INFO) << "Using IKD_TREE as nearest neighbor type";
  } else if (config_.nn_type == 2) {
    nn_type_ = nearest_neighbor_type::IVOX;
    LOG(INFO) << "Using IVOX as nearest neighbor type";
  } else {
    LOG(WARNING) << "unknown nearest neighbor type";
    return false;
  }

  voxel_scan_.setLeafSize(config_.filter_size_surf, config_.filter_size_surf, config_.filter_size_surf);

  if(nn_type_ == nearest_neighbor_type::IVOX){
    ivox_ = std::make_shared<IVoxType>(ivox_options_);
  }

  // esekf init
  std::vector<double> epsi(23, 0.001);
  kf_.init_dyn_share(
      get_f, df_dx, df_dw,
      [this](state_ikfom &s, esekfom::dyn_share_datastruct<double> &ekfom_data) { ObsModel(s, ekfom_data); },
      config_.max_iteration, epsi.data());

  SubAndPubToROS(nh);
  initialized_ = true;
  return true;
}

void lio::Run(){
  if (!initialized_ || !SyncPackages()) {
    return;
  }
  bool return_flag = false;
  Timer::Evaluate([&](){
    // IMU process, kf prediction, undistortion
    scan_undistort_->clear();
    p_imu_->Process(measures_, kf_, scan_undistort_);
    state_point_ = kf_.get_x();

    if (scan_undistort_->empty() || (scan_undistort_ == nullptr)) {
      LOG(WARNING) << "No point, skip this scan!";
      return_flag = true;
      return;
    }

    flg_EKF_inited_ = (measures_.lidar_beg_time_ - first_lidar_time_) >= INIT_TIME;

    // down_sample
    if(nn_type_ == nearest_neighbor_type::IKD_TREE){
      voxel_scan_.setInputCloud(scan_undistort_);
      voxel_scan_.filter(*scan_down_body_);
    } else if(nn_type_ == nearest_neighbor_type::IVOX){
      voxel_scan_.setInputCloud(scan_undistort_);
      voxel_scan_.filter(*scan_down_body_);
    }

    unsigned long cur_pts = scan_down_body_->size();
    if (cur_pts <= 5) {
      LOG(WARNING) << "Too few points, skip this scan!" << scan_undistort_->size() << ", " << scan_down_body_->size();
      return_flag = true;
      return;
    }
    scan_down_world_->resize(cur_pts);
    nearest_points_.resize(cur_pts);
    residuals_.resize(cur_pts, -1.0);
    point_selected_surf_.resize(cur_pts, true);
    plane_coef_.resize(cur_pts, Vec4f::Zero());

    if (flg_first_scan_) {
      for (size_t i = 0; i < cur_pts; ++i) {
        PointBodyToWorld(&scan_down_body_->points[i], &scan_down_world_->points[i]);
      }
      if (nn_type_ == nearest_neighbor_type::IKD_TREE) {
        ikd_tree_.set_downsample_param(config_.filter_size_map);
        ikd_tree_.Build(scan_down_world_->points);
      } else {
        ivox_->AddPoints(scan_down_world_->points);
      }
      first_lidar_time_ = measures_.lidar_beg_time_;
      flg_first_scan_ = false;
      return_flag = true;
      return;
    }

    double solve_H_time = 0;
    // update the observation model, will call nn and point-to-plane residual computation
    kf_.update_iterated_dyn_share_modified(LASER_POINT_COV, solve_H_time);
    // save the state
    state_point_ = kf_.get_x();
    pos_lidar_ = state_point_.pos + state_point_.rot * state_point_.offset_T_L_I;
  },  "    Process Time Per Scan:");

  if(return_flag){
    return;
  }
  // update local map
  Timer::Evaluate([&, this]() { MapIncremental(); }, "    Incremental Mapping");

  if (path_publish_en_) PublishPath(State2SE3(state_point_));
  PublishOdom(IMU2Base(State2SE3(state_point_)));

  CloudPtr cloud_imu;
  CloudPtr cloud_world;
  if(config_.pub_dense){
    cloud_imu = PointCloudLidarToIMU(scan_undistort_);
    cloud_world = PointCloudBodyToWorld(scan_undistort_);
  } else{
    cloud_imu = PointCloudLidarToIMU(scan_down_body_);
    cloud_world = PointCloudBodyToWorld(scan_down_body_);
  }

  if (scan_publish_en_) {
    if (body_publish_en_) PublishPointCloud(cloud_imu, config_.body_frame, pub_point_cloud_imu_);
    PublishPointCloud(cloud_world, config_.init_frame, pub_point_cloud_world_);
  }
  if (scan_2d_publish_en_) {
    PublishLaserScan(PointCloudLidarToIMU(scan_undistort_), config_.body_frame,
                    pub_laser_scan_imu_);
  }
  if (lio_process_func_) {
    LIOOutput output;
    output.id = frame_num_;
    output.timestamp = lidar_end_time_;
    output.pose = State2SE3(state_point_);  // IMU pose, independent of base_link TF.
    // Each callback owns its clouds; async consumers never share filtering buffers.
    output.scan_imu = PointCloudLidarToIMU(scan_down_body_);
    output.scan_world = PointCloudBodyToWorld(scan_down_body_);
    lio_process_func_(output);
  }

  if(config_.save_pcd){
    SavePcd(frame_num_, cloud_world);
  }
  // Debug variables
  frame_num_++;
}

// callbacks of lidar and imu
void lio::StandardPCLCallBack(const sensor_msgs::PointCloud2::ConstPtr &msg) {
  mtx_buffer_.lock();
  scan_count_++;
  if (msg->header.stamp.toSec() < last_timestamp_lidar_) {
    LOG(ERROR) << "lidar loop back, clear buffer";
    lidar_buffer_.clear();
    time_buffer_.clear();
    lidar_pushed_ = false;
  }

  PointCloudType::Ptr ptr(new PointCloudType());
  preprocess_->Process(msg, ptr);
  lidar_buffer_.push_back(ptr);
  time_buffer_.push_back(msg->header.stamp.toSec());
  last_timestamp_lidar_ = msg->header.stamp.toSec();
  mtx_buffer_.unlock();
}

void lio::LivoxPCLCallBack(const livox_ros_driver::CustomMsg::ConstPtr &msg) {
  mtx_buffer_.lock();
  scan_count_++;
  if (msg->header.stamp.toSec() < last_timestamp_lidar_) {
    LOG(WARNING) << "lidar loop back, clear buffer";
    lidar_buffer_.clear();
    time_buffer_.clear();
    lidar_pushed_ = false;
  }

  last_timestamp_lidar_ = msg->header.stamp.toSec();

  if (!config_.time_sync_en && abs(last_timestamp_imu_ - last_timestamp_lidar_) > 10.0 && !imu_buffer_.empty() &&
      !lidar_buffer_.empty()) {
    LOG(INFO) << "IMU and LiDAR not Synced, IMU time: " << last_timestamp_imu_
              << ", lidar header time: " << last_timestamp_lidar_;
  }

  if (config_.time_sync_en && !timediff_set_flg_ && abs(last_timestamp_lidar_ - last_timestamp_imu_) > 1 &&
      !imu_buffer_.empty()) {
    timediff_set_flg_ = true;
    timediff_lidar_wrt_imu_ = last_timestamp_lidar_ + 0.1 - last_timestamp_imu_;
    LOG(INFO) << "Self sync IMU and LiDAR, time diff is " << timediff_lidar_wrt_imu_;
  }

  PointCloudType::Ptr ptr(new PointCloudType());
  preprocess_->Process(msg, ptr);
  lidar_buffer_.emplace_back(ptr);
  time_buffer_.emplace_back(last_timestamp_lidar_);

  mtx_buffer_.unlock();
}

void lio::IMUCallBack(const sensor_msgs::Imu::ConstPtr &msg_in) {
  std::lock_guard<std::mutex> lock(mtx_buffer_);
  publish_count_++;
  sensor_msgs::Imu::Ptr msg(new sensor_msgs::Imu(*msg_in));

  if (abs(timediff_lidar_wrt_imu_) > 0.1 && config_.time_sync_en) {
    msg->header.stamp = ros::Time().fromSec(timediff_lidar_wrt_imu_ + msg_in->header.stamp.toSec());
  }

  double timestamp = msg->header.stamp.toSec();

  if (timestamp < last_timestamp_imu_) {
    LOG(WARNING) << "imu loop back, clear buffer";
    imu_buffer_.clear();
  }

  last_timestamp_imu_ = timestamp;
  imu_buffer_.emplace_back(msg);
}

// sync lidar with imu
bool lio::SyncPackages() {
  std::lock_guard<std::mutex> lock(mtx_buffer_);
  if (lidar_buffer_.empty() || imu_buffer_.empty()) {
    return false;
  }

  /*** push a lidar scan ***/
  if (!lidar_pushed_) {
    measures_.lidar_ = lidar_buffer_.front();
    measures_.lidar_beg_time_ = time_buffer_.front();

    if (measures_.lidar_->points.size() <= 1) {
      LOG(WARNING) << "Too few input point cloud!";
      lidar_end_time_ = measures_.lidar_beg_time_ + lidar_mean_scantime_;
    } else if (measures_.lidar_->points.back().curvature / double(1000) < 0.5 * lidar_mean_scantime_) {
      lidar_end_time_ = measures_.lidar_beg_time_ + lidar_mean_scantime_;
    } else {
      scan_num_++;
      lidar_end_time_ = measures_.lidar_beg_time_ + measures_.lidar_->points.back().curvature / double(1000);
      lidar_mean_scantime_ +=
          (measures_.lidar_->points.back().curvature / double(1000) - lidar_mean_scantime_) / scan_num_;
    }

    measures_.lidar_end_time_ = lidar_end_time_;
    lidar_pushed_ = true;
  }

  if (last_timestamp_imu_ < lidar_end_time_) {
    return false;
  }

  /*** push imu_ data, and pop from imu_ buffer ***/
  double imu_time = imu_buffer_.front()->header.stamp.toSec();
  measures_.imu_.clear();
  while ((!imu_buffer_.empty()) && (imu_time < lidar_end_time_)) {
    imu_time = imu_buffer_.front()->header.stamp.toSec();
    if (imu_time > lidar_end_time_) break;
    measures_.imu_.push_back(imu_buffer_.front());
    imu_buffer_.pop_front();
  }

  lidar_buffer_.pop_front();
  time_buffer_.pop_front();
  lidar_pushed_ = false;
  return true;
}

// interface of mtk, customized observation model
void lio::ObsModel(state_ikfom &s, esekfom::dyn_share_datastruct<double> &ekfom_data){
  unsigned long cnt_pts = scan_down_body_->size();

  std::vector<size_t> index(cnt_pts);
  for (size_t i = 0; i < index.size(); ++i) {
    index[i] = i;
  }

  auto R_wl = (s.rot * s.offset_R_L_I).cast<float>();
  auto t_wl = (s.rot * s.offset_T_L_I + s.pos).cast<float>();
  /** closest surface search and residual computation **/
  std::for_each(std::execution::par, index.begin(), index.end(), [&](const size_t &i) {
    PointType &point_body = scan_down_body_->points[i];
    PointType &point_world = scan_down_world_->points[i];

    /* transform to world frame */
    Vec3f p_body = point_body.getVector3fMap();
    point_world.getVector3fMap() = R_wl * p_body + t_wl;
    point_world.intensity = point_body.intensity;

    vector<float> pointSearchSqDis(NUM_MATCH_POINTS);
    auto &points_near = nearest_points_[i];
    if (ekfom_data.converge) {
      /** Find the closest surfaces in the map **/
      if(nn_type_ == nearest_neighbor_type::IKD_TREE){
        ikd_tree_.Nearest_Search(point_world, NUM_MATCH_POINTS, points_near, pointSearchSqDis);
        point_selected_surf_[i] = points_near.size() >= NUM_MATCH_POINTS && pointSearchSqDis[NUM_MATCH_POINTS - 1] <= 5.0;
      } else if(nn_type_ == nearest_neighbor_type::IVOX){
        ivox_->GetClosestPoint(point_world, points_near, NUM_MATCH_POINTS);
        point_selected_surf_[i] = points_near.size() >= MIN_NUM_MATCH_POINTS;
      } else{
        ROS_ERROR("nearest neighbor type is error!");
        return ;
      }
      if (point_selected_surf_[i]) {
        point_selected_surf_[i] = esti_plane(plane_coef_[i], points_near, config_.plane_threshold);
      }
    }

    if (point_selected_surf_[i]) {
      auto temp = point_world.getVector4fMap();
      temp[3] = 1.0;
      float pd2 = plane_coef_[i].dot(temp);

      bool valid_corr = p_body.norm() > 81 * pd2 * pd2;
      if (valid_corr) {
        point_selected_surf_[i] = true;
        residuals_[i] = pd2;
      } else{
        point_selected_surf_[i] = false;
      }
    }
  });
  effect_feat_num_ = 0;
  corr_pts_.resize(cnt_pts);
  corr_norm_.resize(cnt_pts);
  for (unsigned long i = 0; i < cnt_pts; i++) {
    if (point_selected_surf_[i]) {
      corr_norm_[effect_feat_num_] = plane_coef_[i];
      corr_pts_[effect_feat_num_] = scan_down_body_->points[i].getVector4fMap();
      corr_pts_[effect_feat_num_][3] = residuals_[i];
      effect_feat_num_++;
    }
  }
  corr_pts_.resize(effect_feat_num_);
  corr_norm_.resize(effect_feat_num_);

  if (effect_feat_num_ == 0) {
    ekfom_data.valid = false;
    return;
  }
  /*** Computation of Measurement Jacobian matrix H and measurements vector ***/
  ekfom_data.h_x = Eigen::MatrixXd::Zero(effect_feat_num_, 12);  // 23
  ekfom_data.h.resize(effect_feat_num_);

  index.resize(effect_feat_num_);
  const Mat3f off_R = s.offset_R_L_I.toRotationMatrix().cast<float>();
  const Vec3f off_t = s.offset_T_L_I.cast<float>();
  const Mat3f Rt = s.rot.toRotationMatrix().transpose().cast<float>();

  std::for_each(std::execution::par, index.begin(), index.end(), [&](const size_t &i) {
    // have be is lidar frame pose
    Vec3f point_this_be = corr_pts_[i].head<3>();
    Mat3f point_be_crossmat = SKEW_SYM_MATRIX(point_this_be);
    // haven't be is imu frame pose
    Vec3f point_this = off_R * point_this_be + off_t;
    Mat3f point_crossmat = SKEW_SYM_MATRIX(point_this);

    /*** get the normal vector of closest surface/corner ***/
    Vec3f norm_vec = corr_norm_[i].head<3>();

    /*** calculate the Measurement Jacobian matrix H ***/
    Vec3f C(Rt * norm_vec);
    Vec3f A(point_crossmat * C);

    if (extrinsic_est_en_) {
      Vec3f B(point_be_crossmat * off_R.transpose() * C);
      ekfom_data.h_x.block<1, 12>(i, 0) << norm_vec[0], norm_vec[1], norm_vec[2], A[0], A[1], A[2], B[0],
          B[1], B[2], C[0], C[1], C[2];
    } else {
      ekfom_data.h_x.block<1, 12>(i, 0) << norm_vec[0], norm_vec[1], norm_vec[2], A[0], A[1], A[2], 0.0,
          0.0, 0.0, 0.0, 0.0, 0.0;
    }

    /*** Measurement: distance to the closest surface/corner ***/
    ekfom_data.h(i) = -corr_pts_[i][3];
  });
}

void lio::Finish() {
  initialized_ = false;
  sub_pcl_.shutdown();
  sub_imu_.shutdown();
}

void lio::Finish(const std::string& log_dir, bool save_path) {
  Finish();
  /**************** save path ****************/
  auto now = std::chrono::system_clock::now();
  std::time_t t = std::chrono::system_clock::to_time_t(now);

  std::ostringstream oss;
  oss << std::put_time(std::localtime(&t), "%Y-%m-%d-%H-%M-%S") ;

  std::string log_name = log_dir + "/log_" + oss.str() + ".csv";
  Timer::PrintAll();
  Timer::DumpIntoFile(log_name);

  if(save_path){
    std::string traj_file = log_dir + "/lio_path_" + oss.str() + ".txt";
    SavePathTum(traj_file, path_);
  }

  LOG(INFO) << "log info save finished.";
}

template <typename T>
void lio::SetPoseStamp(SopSE3 pose, T &out) {
  out.pose.position.x = pose.translation().x();
  out.pose.position.y = pose.translation().y();
  out.pose.position.z = pose.translation().z();
  out.pose.orientation.x = pose.so3().unit_quaternion().x();
  out.pose.orientation.y = pose.so3().unit_quaternion().y();
  out.pose.orientation.z = pose.so3().unit_quaternion().z();
  out.pose.orientation.w = pose.so3().unit_quaternion().w();
}

void lio::PublishPath(const SopSE3& pose) {
  geometry_msgs::PoseStamped msg_body_pose;
  SetPoseStamp(pose, msg_body_pose);
  msg_body_pose.header.stamp = ros::Time().fromSec(lidar_end_time_);
  msg_body_pose.header.frame_id = config_.init_frame;

  /*** if path is too large, the rvis will crash ***/
  path_.header.stamp = ros::Time().fromSec(lidar_end_time_);
  path_.poses.push_back(msg_body_pose);

  pub_path_.publish(path_);
}

void lio::PublishOdom(const SopSE3& pose) {
  odometry_.header.stamp = ros::Time().fromSec(lidar_end_time_);
  SetPoseStamp(pose, odometry_.pose);
  pub_odom_.publish(odometry_);

  static tf2_ros::TransformBroadcaster br;
  geometry_msgs::TransformStamped transform;

  transform.header.stamp = odometry_.header.stamp;
  transform.header.frame_id = config_.init_frame;
  transform.child_frame_id = config_.base_frame;

  transform.transform.translation.x = odometry_.pose.pose.position.x;
  transform.transform.translation.y = odometry_.pose.pose.position.y;
  transform.transform.translation.z = odometry_.pose.pose.position.z;
  transform.transform.rotation = odometry_.pose.pose.orientation;

  br.sendTransform(transform);

}

void lio::PublishPointCloud(const CloudPtr& cloud, std::string frame_id,
                                const ros::Publisher& pub) {
  CloudPtr po{new PointCloudType()};
  size_t size = cloud->points.size();
  po->points.resize(size);
  po->points = cloud->points;

  sensor_msgs::PointCloud2 laserCloudmsg;
  pcl::toROSMsg(*po, laserCloudmsg);
  laserCloudmsg.header.stamp = ros::Time().fromSec(lidar_end_time_);
  laserCloudmsg.header.frame_id = std::move(frame_id);
  pub.publish(laserCloudmsg);
}

void lio::PublishLaserScan(const CloudPtr& cloud, std::string frame_id,
                           const ros::Publisher& pub){
  if(preprocess_->GetLidarType() == LidarType::AVIA){
    ROS_WARN_ONCE("AVIA lidar type don't support publish laser scan!");
    return;
  }
  sensor_msgs::LaserScan scan_msg;
  scan_msg.angle_min = -M_PI;
  scan_msg.angle_max = M_PI;
  scan_msg.angle_increment = float(2.0 * M_PI / (float)config_.scan_width);
  scan_msg.time_increment = 1.0f / float(config_.scan_width * config_.scan_frequency);
  scan_msg.scan_time = 1.0f / (float)config_.scan_frequency;
  scan_msg.range_min = config_.range_min;
  scan_msg.range_max = config_.range_max;

  uint32_t ranges_size = std::ceil((scan_msg.angle_max - scan_msg.angle_min) / scan_msg.angle_increment);
  scan_msg.ranges.assign(ranges_size, std::numeric_limits<float>::infinity());
  size_t size = cloud->points.size();
  for(int i = 0; i < size; i++) {
    float px = cloud->points[i].x;
    float py = cloud->points[i].y;
    float pz = cloud->points[i].z;

    if (std::isnan(px) || std::isnan(py) || std::isnan(pz)) {
      continue;
    }

    if (pz > config_.max_height || pz < config_.min_height) {
      continue;
    }

    double range = hypot(px, py);
    if (range < config_.range_min) {
      continue;
    }
    if (range > config_.range_max) {
      continue;
    }

    double angle = atan2(py, px);
    if (angle < scan_msg.angle_min || angle > scan_msg.angle_max) {
      continue;
    }

    // overwrite range at laserscan ray if new range is smaller
    int index = (int)((angle - scan_msg.angle_min) / scan_msg.angle_increment);
    if (range < scan_msg.ranges[index]) {
      scan_msg.ranges[index] = (float)range;
    }
  }

  scan_msg.header.stamp = ros::Time().fromSec(lidar_end_time_);
  scan_msg.header.frame_id = std::move(frame_id);
  pub.publish(scan_msg);
}

SopSE3 lio::State2SE3(state_ikfom state){
  SopSE3 se_3 = SopSE3(state.rot, state.pos);
  return se_3;
}

SopSE3 lio::IMU2Base(const SopSE3& state_imu){
  if (config_.base_frame == config_.body_frame) return state_imu;
  SopSE3 trans_pose = state_imu;
  if(!get_lidar_base_trans_){
    static tf2_ros::TransformListener tf_listener(tf_buffer_);
    try {
      lidar_base_link_trans_ =
          tf_buffer_.lookupTransform(config_.base_frame, config_.body_frame, ros::Time(0));
      get_lidar_base_trans_ = true;
      Vec3d t(lidar_base_link_trans_.transform.translation.x,
              lidar_base_link_trans_.transform.translation.y,
              lidar_base_link_trans_.transform.translation.z);
      Quatd q(lidar_base_link_trans_.transform.rotation.w,
              lidar_base_link_trans_.transform.rotation.x,
              lidar_base_link_trans_.transform.rotation.y,
              lidar_base_link_trans_.transform.rotation.z);
      base_lidar_trans_ = SopSE3(q, t);
      ROS_INFO_STREAM("Get " << config_.base_frame << " to " << config_.body_frame
                             << " successful." << std::endl);
    }
    catch (tf2::TransformException &ex) {
      get_lidar_base_trans_ = false;
      ROS_WARN_ONCE("%s", ex.what());
    }
  }
  if(get_lidar_base_trans_){
    trans_pose = state_imu * base_lidar_trans_.inverse();
  }
  return trans_pose;
}

void lio::PublishFrameEffectWorld(const ros::Publisher &pub_laser_cloud_effect_world) {
  unsigned long size = corr_pts_.size();
  PointCloudType::Ptr laser_cloud(new PointCloudType(size, 1));

  for (int i = 0; i < size; i++) {
    PointBodyToWorld(corr_pts_[i].head<3>(), &laser_cloud->points[i]);
  }
  sensor_msgs::PointCloud2 laserCloudmsg;
  pcl::toROSMsg(*laser_cloud, laserCloudmsg);
  laserCloudmsg.header.stamp = ros::Time().fromSec(lidar_end_time_);
  laserCloudmsg.header.frame_id = "camera_init";
  pub_laser_cloud_effect_world.publish(laserCloudmsg);
}


void lio::PointBodyToWorld(const PointType *pi, PointType *const po) {
  Vec3d p_body(pi->x, pi->y, pi->z);
  Vec3d p_global(state_point_.rot * (state_point_.offset_R_L_I * p_body + state_point_.offset_T_L_I) +
                       state_point_.pos);

  po->x = p_global(0);
  po->y = p_global(1);
  po->z = p_global(2);
  po->intensity = pi->intensity;
}

void lio::PointBodyToWorld(const Vec3f &pi, PointType *const po) {
  Vec3d p_body(pi.x(), pi.y(), pi.z());
  Vec3d p_global(state_point_.rot * (state_point_.offset_R_L_I * p_body + state_point_.offset_T_L_I) +
                       state_point_.pos);

  po->x = p_global(0);
  po->y = p_global(1);
  po->z = p_global(2);
  po->intensity = std::abs(po->z);
}

CloudPtr lio::PointCloudBodyToWorld(CloudPtr &pi) {
  CloudPtr po{new PointCloudType()};
  size_t size = pi->points.size();
  po->points.resize(size);

  for(int i = 0; i < size; i++) {
    Vec3d p_body(pi->points[i].x, pi->points[i].y, pi->points[i].z);
    Vec3d p_global(state_point_.rot * (state_point_.offset_R_L_I * p_body + state_point_.offset_T_L_I) +
                   state_point_.pos);

    po->points[i].x = (float)p_global[0];
    po->points[i].y = (float)p_global[1];
    po->points[i].z = (float)p_global[2];
    po->points[i].intensity = pi->points[i].intensity;
  }

  return po;
}

CloudPtr lio::PointCloudLidarToIMU(CloudPtr &pi) {
  CloudPtr po{new PointCloudType()};
  size_t size = pi->points.size();
  po->points.resize(size);

  for(int i = 0; i < size; i++) {
    Vec3d p_body_lidar(pi->points[i].x, pi->points[i].y, pi->points[i].z);
    Vec3d p_body_imu(state_point_.offset_R_L_I * p_body_lidar + state_point_.offset_T_L_I);

    po->points[i].x = (float)p_body_imu[0];
    po->points[i].y = (float)p_body_imu[1];
    po->points[i].z = (float)p_body_imu[2];
    po->points[i].intensity = pi->points[i].intensity;
  }

  return po;
}

void lio::MapIncremental(){
  PointVector points_to_add;
  PointVector point_no_need_down_sample;

  unsigned long cur_pts = scan_down_body_->size();
  //  Number::Record((unsigned long)cur_pts, "ori_point_size");
  points_to_add.reserve(cur_pts);
  point_no_need_down_sample.reserve(cur_pts);

  std::vector<size_t> index(cur_pts);
  for (size_t i = 0; i < cur_pts; ++i) {
    index[i] = i;
  }

  std::for_each(std::execution::seq, index.begin(), index.end(), [&](const size_t &i) {
    /* transform to world frame */
    PointBodyToWorld(&(scan_down_body_->points[i]), &(scan_down_world_->points[i]));

    /* decide if need add to map */
    PointType &point_world = scan_down_world_->points[i];
    if (!nearest_points_[i].empty() && flg_EKF_inited_) {
      const PointVector &points_near = nearest_points_[i];

      Eigen::Vector3f center =
          ((point_world.getVector3fMap() / config_.filter_size_map).array().floor() + 0.5) * config_.filter_size_map;

      Eigen::Vector3f dis_2_center = points_near[0].getVector3fMap() - center;

      if (fabs(dis_2_center.x()) > 0.5 * config_.filter_size_map &&
          fabs(dis_2_center.y()) > 0.5 * config_.filter_size_map &&
          fabs(dis_2_center.z()) > 0.5 * config_.filter_size_map) {
        point_no_need_down_sample.emplace_back(point_world);
        return;
      }

      bool need_add = true;
      float dist = calc_dist(point_world.getVector3fMap(), center);
      if (points_near.size() >= NUM_MATCH_POINTS) {
        for (int read_i = 0; read_i < NUM_MATCH_POINTS; read_i++) {
          if (calc_dist(points_near[read_i].getVector3fMap(), center) < dist + 1e-6) {
            need_add = false;
            break;
          }
        }
      }
      if (need_add) {
        points_to_add.emplace_back(point_world);
      }
    } else {
      points_to_add.emplace_back(point_world);
    }
  });

  if(nn_type_ == nearest_neighbor_type::IKD_TREE){
    ikd_tree_.Add_Points(points_to_add, true);
    ikd_tree_.Add_Points(point_no_need_down_sample, false);
  } else if(nn_type_ == nearest_neighbor_type::IVOX){
    ivox_->AddPoints(points_to_add);
    ivox_->AddPoints(point_no_need_down_sample);
  }
}

void lio::SubAndPubToROS(ros::NodeHandle &nh){
  if (preprocess_->GetLidarType() == LidarType::AVIA) {
    sub_pcl_ = nh.subscribe<livox_ros_driver::CustomMsg>(config_.lid_topic,
                                                        200000, [this](const livox_ros_driver::CustomMsg::ConstPtr &msg)
                                                        { LivoxPCLCallBack(msg); });
  } else {
    sub_pcl_ = nh.subscribe<sensor_msgs::PointCloud2>(config_.lid_topic,
                                                     200000, [this](const sensor_msgs::PointCloud2::ConstPtr &msg)
                                                     { StandardPCLCallBack(msg); });
  }
  sub_imu_ = nh.subscribe<sensor_msgs::Imu>(config_.imu_topic,
                                           200000,[this](const sensor_msgs::Imu::ConstPtr &msg)
                                           { IMUCallBack(msg); });

  path_.header.stamp = ros::Time::now();
  path_.header.frame_id = config_.init_frame;
  
  odometry_.header.frame_id = config_.init_frame;
  odometry_.child_frame_id = config_.base_frame;
  
  pub_odom_ = nh.advertise<nav_msgs::Odometry>(config_.odom_topic, 100);
  pub_path_ = nh.advertise<nav_msgs::Path>(config_.path_topic, 100);
  pub_point_cloud_world_ = nh.advertise<sensor_msgs::PointCloud2>(config_.cloud_world_topic, 10);
  pub_point_cloud_imu_ = nh.advertise<sensor_msgs::PointCloud2>(config_.cloud_imu_topic, 10);
  pub_laser_scan_imu_ = nh.advertise<sensor_msgs::LaserScan>(config_.scan_imu_topic, 10);
}

void lio::SavePathTum(const std::string file_name,
                            const nav_msgs::Path& path) {
  std::ofstream ofs;
  ofs.open(file_name, std::ios::out);
  if (!ofs.is_open()) {
    LOG(ERROR) << "Failed to open trajectory file: " << file_name << std::endl;
    return;
  }

  // tum trajectory format
  //  ofs << "#timestamp x y z q_x q_y q_z q_w" << std::endl;
  for (const auto& p : path.poses) {
    ofs << std::fixed << std::setprecision(6) << p.header.stamp.toSec() << " "
        << std::setprecision(15) << p.pose.position.x << " "
        << p.pose.position.y << " " << p.pose.position.z << " "
        << p.pose.orientation.x << " " << p.pose.orientation.y << " "
        << p.pose.orientation.z << " " << p.pose.orientation.w << std::endl;
  }
  LOG(INFO) << "Write path into: " << file_name;
  ofs.close();
}

void lio::SavePcd(size_t id, CloudPtr point_cloud){
  std::string file_name = std::string(ROOT_DIR) + "pcd/pcd_world_" +
                          std::to_string(id) + ".pcd";
  pcl::PCDWriter pcd_writer;
  pcd_writer.writeBinary(file_name, *point_cloud);
}

bool lio::LoadParams(ros::NodeHandle &nh){
  // get params from param server
  // common params
  nh.param<std::string>("lio_base/lidar_topic", config_.lid_topic, "/livox/lidar");
  nh.param<std::string>("lio_base/imu_topic", config_.imu_topic, "/livox/imu");
  nh.param<bool>("lio_base/time_sync_en", config_.time_sync_en, false);
  
  nh.param<int>("lio_base/lidar_type", config_.lidar_type, 1);
  nh.param<int>("lio_base/scan_line", config_.scan_line, 16);
  nh.param<double>("lio_base/blind", config_.blind, 0.01);
  nh.param<float>("lio_base/time_scale", config_.time_scale, 1e-3);

  nh.param<double>("lio_base/gyr_cov", config_.gyr_cov, 0.1);
  nh.param<double>("lio_base/acc_cov", config_.acc_cov, 0.1);
  nh.param<double>("lio_base/b_gyr_cov", config_.b_gyr_cov, 0.0001);
  nh.param<double>("lio_base/b_acc_cov", config_.b_acc_cov, 0.0001);

  nh.param<std::vector<double>>("lio_base/extrinsic_T", config_.extrinsic_T, std::vector<double>());
  nh.param<std::vector<double>>("lio_base/extrinsic_R", config_.extrinsic_R, std::vector<double>());

  nh.param<int>("lio_base/point_filter_num", config_.point_filter_num, 2);
  nh.param<float>("lio_base/filter_size_surf", config_.filter_size_surf, 0.5);
  nh.param<bool>("lio_base/feature_extract_enable", config_.feature_extract_enable, false);

  // filter params
  nh.param<float>("lio_base/filter_size_map", config_.filter_size_map, 0.0);
  nh.param<bool>("lio_base/extrinsic_est_en", config_.extrinsic_est_en, true);
  nh.param<float>("lio_base/plane_threshold", config_.plane_threshold, 0.1);
  nh.param<int>("lio_base/max_iteration", config_.max_iteration, 4);

  nh.param<int>("lio_base/nearest_neighbor_type", config_.nn_type, 1);

  // frame info params
  nh.param<std::string>("lio_base/body_frame", config_.body_frame, "body");
  nh.param<std::string>("lio_base/init_frame", config_.init_frame, "camera_init");
  nh.param<std::string>("lio_base/base_frame", config_.base_frame, "base_link");
  nh.param<std::string>("lio_base/odom_topic", config_.odom_topic, "odometry");
  nh.param<std::string>("lio_base/path_topic", config_.path_topic, "path");
  nh.param<std::string>("lio_base/cloud_world_topic", config_.cloud_world_topic, "cloud_registered_world");
  nh.param<std::string>("lio_base/cloud_imu_topic", config_.cloud_imu_topic, "cloud_registered_imu");
  nh.param<std::string>("lio_base/scan_imu_topic", config_.scan_imu_topic, "scan_imu");
  nh.param<bool>("lio_base/pub_use_dataset_time", config_.pub_use_dataset_time, false);

  nh.param<bool>("lio_base/pub_dense", config_.pub_dense, false);
  nh.param<bool>("lio_base/save_pcd", config_.save_pcd, false);

  // ivox params
  nh.param<float>("faster_lio/ivox_grid_resolution", config_.resolution, 0.2);
  nh.param<int>("faster_lio/ivox_nearby_type", config_.nearby_type, 18);

  nh.param<double>("scan/max_height", config_.max_height, 1.0);
  nh.param<double>("scan/min_height", config_.min_height, -0.2);
  nh.param<float>("scan/range_max", config_.range_max, 200.0);
  nh.param<float>("scan/range_min", config_.range_min, 0.0);
  nh.param<int>("scan/scan_frequency", config_.scan_frequency, 10);
  nh.param<int>("scan/scan_width", config_.scan_width, 2048);

  // Modern configuration overrides the legacy names above.
  nh.getParam("common/lid_topic", config_.lid_topic);
  nh.getParam("common/imu_topic", config_.imu_topic);
  nh.getParam("common/time_sync_en", config_.time_sync_en);
  nh.getParam("preprocess/lidar_type", config_.lidar_type);
  nh.getParam("preprocess/scan_line", config_.scan_line);
  nh.getParam("preprocess/blind", config_.blind);
  nh.getParam("preprocess/time_scale", config_.time_scale);
  nh.getParam("mapping/acc_cov", config_.acc_cov);
  nh.getParam("mapping/gyr_cov", config_.gyr_cov);
  nh.getParam("mapping/b_acc_cov", config_.b_acc_cov);
  nh.getParam("mapping/b_gyr_cov", config_.b_gyr_cov);
  nh.getParam("mapping/extrinsic_T", config_.extrinsic_T);
  nh.getParam("mapping/extrinsic_R", config_.extrinsic_R);
  nh.getParam("mapping/extrinsic_est_en", config_.extrinsic_est_en);
  nh.getParam("point_filter_num", config_.point_filter_num);
  nh.getParam("filter_size_surf", config_.filter_size_surf);
  nh.getParam("filter_size_map", config_.filter_size_map);
  nh.getParam("feature_extract_enable", config_.feature_extract_enable);
  nh.getParam("esti_plane_threshold", config_.plane_threshold);
  nh.getParam("max_iteration", config_.max_iteration);
  nh.getParam("nearest_neighbor_type", config_.nn_type);
  nh.getParam("ivox_grid_resolution", config_.resolution);
  nh.getParam("ivox_nearby_type", config_.nearby_type);
  nh.getParam("common/world_frame", config_.init_frame);
  nh.getParam("common/imu_frame", config_.body_frame);
  nh.getParam("publish/tf_world_frame", config_.init_frame);
  nh.getParam("publish/tf_imu_frame", config_.body_frame);
  nh.getParam("publish/odom_topic", config_.odom_topic);
  nh.getParam("publish/path_topic", config_.path_topic);
  nh.getParam("publish/cloud_world_topic", config_.cloud_world_topic);
  nh.getParam("publish/cloud_body_topic", config_.cloud_imu_topic);
  nh.getParam("publish/dense_publish_en", config_.pub_dense);
  nh.getParam("pcd_save/pcd_save_en", config_.save_pcd);
  nh.param("publish/scan_publish_en", scan_publish_en_, true);
  nh.param("publish/scan_bodyframe_pub_en", body_publish_en_, true);
  nh.param("publish/scan_2d_publish_en", scan_2d_publish_en_, true);
  nh.param("publish/path_en", path_publish_en_, true);
  if (config_.extrinsic_T.size() != 3 || config_.extrinsic_R.size() != 9 ||
      config_.point_filter_num < 1 || config_.scan_line < 1 ||
      !std::isfinite(config_.filter_size_surf) || config_.filter_size_surf <= 0 ||
      !std::isfinite(config_.filter_size_map) || config_.filter_size_map <= 0 ||
      !std::isfinite(config_.resolution) || config_.resolution <= 0 ||
      config_.max_iteration < 1) {
    ROS_ERROR("Invalid frontend extrinsics, scan parameters or map resolution");
    return false;
  }
  return true;
}

bool lio::LoadParamsFromYAML(const std::string &yaml){
  return true;
}

void lio::PrintState(const state_ikfom &s){
  LOG(INFO) << "state r: " << s.rot.coeffs().transpose() << ", t: " << s.pos.transpose()
            << ", off r: " << s.offset_R_L_I.coeffs().transpose() << ", t: " << s.offset_T_L_I.transpose();
}

std::shared_ptr<LioBase> CreateLio() {
  return std::make_shared<lio>();
}

} // namespace simple_lio