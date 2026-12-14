<h1 align="center">Simple-LIO</h1>

<p align="center"><strong>LiDAR-Inertial Odometry with ikd-Tree and iVox</strong></p>

**Simple-LIO** combines IMU propagation, point-cloud deskewing, iterative filtering, and incremental mapping. It supports standalone odometry, separate robot instances, and a C++ frontend library.

The `ros2` branch targets **ROS 2 Foxy on Ubuntu 20.04**. Use `main` for ROS 1 Noetic. The nearest-neighbor choices remain `1` for ikd-Tree and `2` for iVox.

## Installation

Install ROS 2 Foxy, then build in a terminal that has not sourced a ROS 1 workspace:

```bash
source /opt/ros/foxy/setup.bash
sudo apt-get install -y build-essential cmake git python3-colcon-common-extensions python3-rosdep
mkdir -p ~/lio_dpc_ros2_ws/src
cd ~/lio_dpc_ros2_ws/src
git clone -b ros2 https://github.com/YuexinMu/simple_lio.git
cd ~/lio_dpc_ros2_ws
# Run sudo rosdep init once if rosdep has not been initialized.
rosdep update --rosdistro foxy --include-eol-distros
rosdep install --from-paths src --ignore-src --rosdistro foxy -r -y
colcon build --executor sequential --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
```

Dependencies include Eigen, PCL, Sophus, glog, gflags, and TBB. Custom installations can be selected through `CMAKE_PREFIX_PATH` or `<Package>_DIR`; no machine-specific paths are stored in the source. Set `CMAKE_BUILD_PARALLEL_LEVEL` to limit compiler parallelism if needed.

### Livox CustomMsg

The default build accepts Ouster and Velodyne `sensor_msgs/msg/PointCloud2` inputs and does not require a Livox driver. For Livox CustomMsg, build and source the ROS 2 version of [livox_ros_driver2](https://github.com/Livox-SDK/livox_ros_driver2) first, then rebuild:

```bash
source /path/to/livox_ws/install/setup.bash
cd ~/lio_dpc_ros2_ws
colcon build --executor sequential --cmake-args -DWITH_LIVOX=ON
```

Set `lio_base.lidar_type: 1` for `livox_ros_driver2/msg/CustomMsg`. Choosing this type in a build without Livox support reports an initialization error. The ROS 1 message-only driver copy is no longer bundled.

## Single Robot

[config/ouster64.yaml](config/ouster64.yaml) is the default Ouster example. Set the topic names, LiDAR type, scan timing, and LiDAR–IMU extrinsics for your recording. Parameters belong to the ROS 2 node:

```yaml
/**:
  ros__parameters:
    lio_base:
      lidar_topic: /your_lidar_topic
      imu_topic: /your_imu_topic
      init_frame: camera_init
      body_frame: body
      base_frame: body
```

Merge these entries into the full sensor configuration; the snippet is not a complete configuration. Keep floating-point values and extrinsic arrays as decimals, for example `1.0`. Use `lidar_type: 2` for Velodyne and `3` for Ouster.

```bash
source ~/lio_dpc_ros2_ws/install/setup.bash
ros2 launch simple_lio lio_mapping.launch.py \
  config:=/path/to/your_config.yaml \
  nearest_neighbor_type:=1 use_sim_time:=false rviz:=true
```

Play a ROS 2 bag in another sourced terminal:

```bash
ros2 bag info /path/to/utbm_bag
ros2 bag play /path/to/utbm_bag
```

The same workflow applies to NCLT and other recordings. Only the ROS topics and sensor configuration matter. The Foxy rosbag2 player does not provide the newer `--clock` option. Keep `use_sim_time:=false` for ordinary bags; enable it when `/clock` is recorded in the bag or supplied separately. Output trajectory timestamps always come from the LiDAR messages.

ROS 1 `.bag` files must first be converted to rosbag2 format or replayed through a separately configured ROS 1–ROS 2 bridge.

| Launch argument | Default | Meaning |
| --- | --- | --- |
| `config` | `<simple_lio>/config/ouster64.yaml` | ROS 2 sensor parameter file |
| `nearest_neighbor_type` | `1` | `1`: ikd-Tree; `2`: iVox |
| `use_sim_time` | `false` | Use `/clock` when the bag or another node publishes it |
| `rviz` | `false` | Open RViz 2 |
| `save_path` | `true` | Save trajectory and timing on shutdown |
| `log_dir` | `log` | Output root relative to the launch working directory, or an absolute path |
| `namespace` | empty | Node namespace; relative topics follow it |

### Frames, Topics, and QoS

The default configuration publishes IMU/body odometry in `camera_init`, with `body` as the child frame. If you configure a different `lio_base.base_frame`, provide a valid TF between it and the configured body frame. Each estimator owns its own TF listener and broadcaster.

| Default topic | Type | Content |
| --- | --- | --- |
| `/ouster/points` | `sensor_msgs/msg/PointCloud2` | LiDAR input |
| `/ouster/imu` | `sensor_msgs/msg/Imu` | IMU input |
| `/lio_odometry` | `nav_msgs/msg/Odometry` | Odometry |
| `/lio_path` | `nav_msgs/msg/Path` | IMU trajectory |
| `/cloud_registered_world` | `sensor_msgs/msg/PointCloud2` | World-frame points |
| `/cloud_registered_imu` | `sensor_msgs/msg/PointCloud2` | Body-frame points |
| `/scan_imu` | `sensor_msgs/msg/LaserScan` | 2D projection |

LiDAR and IMU subscriptions default to reliable, volatile QoS for complete bag playback. Set `common.sensor_qos: best_effort` in the YAML when using sensor drivers that publish best-effort data; reliable subscribers cannot connect to best-effort publishers. A best-effort subscriber can connect to a reliable bag publisher, but may still lose scans or IMU samples and degrade odometry. On shutdown, the node reports received LiDAR/IMU counts and output pose counts for checking playback completeness.

Output publishers are reliable. Paths additionally use transient-local durability; a subscriber requesting it receives the latest path even when it connects after processing. Pose, point-cloud, and TF timestamps come from the scan end time.

### Parameters

ROS 2 uses dot-separated names such as `lio_base.lidar_topic`. Nested YAML remains supported under `ros__parameters`. Parameters are read at startup and declared read-only; restart with a different YAML or launch argument to change them.

The original `lio_base.*`, `faster_lio.*`, and `scan.*` groups are retained. The frontend also accepts the following names:

| Original parameter | Alternative |
| --- | --- |
| `lio_base.lidar_topic`, `lio_base.imu_topic` | `common.lid_topic`, `common.imu_topic` |
| `lio_base.lidar_type`, `scan_line`, `blind`, `time_scale` | Matching keys under `preprocess` |
| `lio_base.acc_cov`, `gyr_cov`, `b_acc_cov`, `b_gyr_cov` | Matching keys under `mapping` |
| `lio_base.extrinsic_T`, `extrinsic_R`, `extrinsic_est_en` | Matching keys under `mapping` |
| `lio_base.nearest_neighbor_type` | `nearest_neighbor_type` |
| `lio_base.filter_size_surf`, `filter_size_map`, `max_iteration` | Matching top-level keys |
| `lio_base.plane_threshold` | `esti_plane_threshold` |
| `faster_lio.ivox_grid_resolution`, `ivox_nearby_type` | Matching top-level keys |
| `lio_base.init_frame`, `body_frame` | `common.world_frame`, `common.imu_frame` |
| `lio_base.pub_dense` | `publish.dense_publish_en` |
| `lio_base.save_pcd` | `pcd_save.pcd_save_en` |

Alternative names take precedence when both are supplied. `publish.tf_world_frame` and `publish.tf_imu_frame` further override frame names. The launch argument overrides the top-level `nearest_neighbor_type`. Publication switches include `publish.scan_publish_en`, `publish.scan_bodyframe_pub_en`, `publish.scan_2d_publish_en`, and `publish.path_en`. `mapping.worker_threads` bounds parallel matching and defaults to `4`.

## Multi-Robot

Start one estimator per namespace:

```bash
ros2 launch simple_lio multi_robot_lio_mapping.launch.py robot_name:=sct1
ros2 launch simple_lio multi_robot_lio_mapping.launch.py robot_name:=sct2
```

Or start both from one launch:

```bash
ros2 launch simple_lio multi_robots_lio_mapping.launch.py \
  robot1_name:=sct1 robot2_name:=sct2
```

Inputs use relative topic names from [lio_ouster64.yaml](config/lio_ouster64.yaml), resulting in `/sct1/ouster/points`, `/sct1/ouster/imu`, and corresponding topics for the other robot. Frames are prefixed, for example `sct1/odom` and `sct1/ouster_lidar_link`. The default body and base frame are equal; provide the body-to-base TF if you change `base_frame`.

Each instance has independent state, TF objects, and output directories (`<log_dir>/<robot_name>`). These launches provide independent odometry. A common world frame or inter-robot alignment must be supplied by another system; the ROS 1 `align_coordinate` launch is not invoked.

## Output Files

After processing data and shutting down normally with `Ctrl+C`, `save_path:=true` writes:

```text
<log_dir>/
├── log_YYYY-MM-DD-HH-MM-SS.csv
└── lio_path_YYYY-MM-DD-HH-MM-SS.txt
```

The trajectory uses TUM format (`timestamp tx ty tz qx qy qz qw`). Set `save_path:=false` to disable both files. An empty run creates no trajectory or timing files. Optional PCD output is controlled by `pcd_save.pcd_save_en` (or `lio_base.save_pcd`) and `pcd_save.directory` (default `pcd`, relative to the working directory).

Embedded consumers call `Finish()` without arguments, which stops subscriptions without saving standalone output. LIO-DPC owns its trajectory and timing output.

## Library API

Version `0.2.0` exports `simple_lio::simple_lio` and [lio_base.h](include/lio_base.h). Pass a shared ROS 2 node to `Init`:

```cpp
#include <chrono>
#include "lio_base.h"

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("frontend_consumer");
  auto frontend = simple_lio::CreateLio();
  frontend->SetLIOProcessFunc([](const simple_lio::LIOOutput& output) {
    // Consume output.pose; retain cloud shared pointers for asynchronous work.
  });
  if (!frontend->Init(node)) return 1;
  auto group = node->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  auto timer = node->create_wall_timer(std::chrono::microseconds(200),
      [&frontend]() { frontend->Run(); }, group);
  rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(), 4);
  executor.add_node(node);
  executor.spin();
  timer->cancel();
  frontend->SetLIOProcessFunc({});
  frontend->Finish();
  rclcpp::shutdown();
}
```

Supply the sensor YAML through `--ros-args --params-file /path/to/config.yaml`. Call `Run` from one processing thread. Its callback is synchronous; queue expensive work separately. Set or clear callbacks only while processing is stopped.

| `LIOOutput` member | Meaning |
| --- | --- |
| `id` | Processed output frame index |
| `timestamp` | LiDAR scan-end time in seconds |
| `pose` | `Sophus::SE3d`, IMU/body to world transform |
| `scan_imu` | Independent downsampled, deskewed body-frame cloud |
| `scan_world` | Corresponding world-frame cloud |

The callback pose remains the IMU pose regardless of the ROS odometry base frame. Clouds own their storage; retain their shared pointers when work outlives the callback. Do not retain the temporary callback reference itself.

Declare `<depend version_gte="0.2.0">simple_lio</depend>` and link the exported target:

```cmake
cmake_minimum_required(VERSION 3.16)
project(frontend_consumer)
set(CMAKE_CXX_STANDARD 17)
find_package(ament_cmake REQUIRED)
find_package(simple_lio 0.2.0 REQUIRED)
add_executable(frontend_consumer src/frontend_consumer.cpp)
target_link_libraries(frontend_consumer simple_lio::simple_lio)
install(TARGETS frontend_consumer DESTINATION lib/${PROJECT_NAME})
ament_package()
```

## Using with LIO-DPC

Clone the `ros2` branch of [LIO-DPC](https://github.com/YuexinMu/lio_dpc/tree/ros2) beside this package in the same workspace, install dependencies with rosdep, and build both with colcon. Source `install/setup.bash` and run:

```bash
ros2 launch lio_dpc lio_mapping.launch.py \
  config:=/path/to/lio.yaml use_sim_time:=false dataset:=utbm
```

LIO-DPC embeds the frontend in its process. Its build fetches the pinned g2o optimizer automatically. See its README for configuration and trajectory evaluation.

## Acknowledgements

This project builds on [FAST-LIO](https://github.com/hku-mars/FAST_LIO), [Faster-LIO](https://github.com/gaoxiang12/faster-lio), [IKFoM](https://github.com/hku-mars/IKFoM), and [ikd-Tree](https://github.com/hku-mars/ikd-Tree), and uses [Sophus](https://github.com/strasdat/Sophus) and [PCL](https://github.com/PointCloudLibrary/pcl).
