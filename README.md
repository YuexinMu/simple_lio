<h1 align="center">Simple-LIO</h1>

<p align="center"><strong>LiDAR-Inertial Odometry with ikd-Tree and iVox</strong></p>

<p align="center"><strong>
  <a href="#installation">Installation</a> |
  <a href="#single-robot">Quick Start</a> |
  <a href="#multi-robot">Multi-Robot</a> |
  <a href="#library-api">Library API</a> |
  <a href="https://github.com/YuexinMu/lio_dpc">LIO-DPC</a>
</strong></p>

## Overview

**Simple-LIO** is a LiDAR-inertial odometry implementation based on FAST-LIO2 and Faster-LIO. It combines IMU propagation, point-cloud deskewing, iterative filtering, and incremental mapping in one frontend, with a choice of **ikd-Tree** or **iVox** for nearest-neighbor search.

The package supports standalone odometry, multiple robot instances with separate ROS namespaces, and use as a C++ frontend library. Version **0.1.0** introduces the callback interface used by [LIO-DPC](https://github.com/YuexinMu/lio_dpc).

| Component | Provided by |
| --- | --- |
| IMU propagation, deskewing, filtering, and local map updates | `simple_lio` |
| Odometry, trajectory, point clouds, and 2D LaserScan publication | `simple_lio` |
| Dynamic pose chain, loop detection, and graph optimization | Separate `lio_dpc` package |
| Coordinate alignment used by the combined multi-robot launch | External `align_coordinate` package |

`simple_lio` builds independently of `lio_dpc` and g2o. Multiple robot instances each maintain their own estimator and map; the multi-robot launch files do not add inter-robot loop detection or joint graph optimization.

## Repository Structure

```text
simple_lio/
├── cmake/                      # Dependency discovery
├── config/
│   ├── lio_ouster64.yaml       # Default standalone sensor configuration
│   └── rviz/                  # Single-robot and multi-robot displays
├── include/
│   ├── lio_base.h             # Public callback interface and factory
│   ├── lio.h                  # Concrete frontend class
│   ├── common/
│   ├── IKFoM_toolkit/
│   ├── ikd-Tree/
│   └── ivox3d/
├── launch/
├── src/                       # Filtering implementation
├── test/run_lio_mapping.cc    # Standalone executable entry point
└── thirdparty/livox_ros_driver/ # Livox message definitions
```

## Installation

The current package has been built with Ubuntu 20.04, ROS 1 Noetic, GCC 9, and C++17. CMake 3.10 or newer and `catkin_tools` are required. Install ROS Noetic and configure its package repositories first.

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential cmake git python3-catkin-tools python3-rosdep

mkdir -p ~/simple_lio_ws/src
cd ~/simple_lio_ws/src
git clone https://github.com/YuexinMu/simple_lio.git
cd ~/simple_lio_ws
source /opt/ros/noetic/setup.bash
```

Initialize rosdep once if it has not already been initialized:

```bash
sudo rosdep init
```

Install dependencies and build:

```bash
rosdep update --rosdistro noetic --include-eol-distros
rosdep install --from-paths src --ignore-src --rosdistro noetic -r -y
catkin config --extend /opt/ros/noetic
catkin build -j8 -p1 --cmake-args \
  -DCMAKE_BUILD_TYPE=Release \
  -DPYTHON_EXECUTABLE=/usr/bin/python3
source devel/setup.bash
```

The main dependencies are Eigen, PCL, Sophus, glog, gflags, and TBB. They are located through `find_package`; custom installations can be selected with `CMAKE_PREFIX_PATH`. The bundled Livox files provide message definitions, not a sensor driver.

Use fewer build jobs if memory is limited. Source `~/simple_lio_ws/devel/setup.bash` in each new terminal before running the nodes.

## Single Robot

The default configuration is [config/lio_ouster64.yaml](config/lio_ouster64.yaml). Configure sensor topics, LiDAR type, scan timing, IMU noise, and LiDAR–IMU extrinsics for your hardware before running it.

For live Ouster topics:

```bash
source ~/simple_lio_ws/devel/setup.bash
roslaunch simple_lio lio_mapping.launch
```

Select the map structure with `nearest_neighbor_type`:

```bash
# ikd-Tree
roslaunch simple_lio lio_mapping.launch nearest_neighbor_type:=1

# iVox
roslaunch simple_lio lio_mapping.launch nearest_neighbor_type:=2
```

Run one instance at a time unless each instance has its own namespace. Both options use the same frontend implementation and executable.

For a ROS bag from an open dataset such as **UTBM** or **NCLT**, set the LiDAR and IMU topics in your sensor YAML to match the bag. No dataset-specific directory layout or loader is required. Load that configuration and enable simulated time:

```bash
roslaunch simple_lio lio_mapping.launch \
  config:=/path/to/your_config.yaml \
  nearest_neighbor_type:=1 use_sim_time:=true
```

Play the bag in another sourced terminal:

```bash
rosbag play --clock /path/to/utbm.bag
```

| Launch argument | Default | Meaning |
| --- | --- | --- |
| `config` | `<simple_lio>/config/lio_ouster64.yaml` | Sensor and frontend parameters |
| `nearest_neighbor_type` | `1` | `1`: ikd-Tree; `2`: iVox |
| `use_sim_time` | `false` | Use `/clock` for recorded data |
| `rviz` | `false` | Open the bundled RViz configuration |

### Frames and Topics

The default configuration uses `odom` as its world frame, `ouster_lidar_link` as its configured body frame, and `base_link` as the odometry child frame. Provide the correct TF between `base_link` and the configured body frame when using this conversion.

For a dataset without a robot-base TF, set `lio_base/base_frame` equal to `lio_base/body_frame` in your YAML. For example, the following frame settings publish IMU/body odometry directly:

```yaml
lio_base:
  init_frame: camera_init
  body_frame: body
  base_frame: body
```

Merge these entries into the existing `lio_base` section of your sensor configuration. The LiDAR–IMU extrinsics still need to match the recording.

Default topics at the root namespace are:

| Topic | Type | Content |
| --- | --- | --- |
| `/ouster/points` | `sensor_msgs/PointCloud2` | LiDAR input |
| `/ouster/imu` | `sensor_msgs/Imu` | IMU input |
| `/odom` | `nav_msgs/Odometry` | Robot-base odometry after the configured TF conversion |
| `/lio_path` | `nav_msgs/Path` | IMU trajectory in the world frame |
| `/cloud_registered_world` | `sensor_msgs/PointCloud2` | Registered points in the world frame |
| `/cloud_registered_imu` | `sensor_msgs/PointCloud2` | Points in the configured body frame |
| `/scan` | `sensor_msgs/LaserScan` | 2D projection filtered by height and range |

### Configuration Compatibility

The original `lio_base/*`, `faster_lio/*`, and `scan/*` parameters remain supported. The frontend also accepts the parameter layout used by LIO-DPC:

| Original parameter | DPC-compatible parameter |
| --- | --- |
| `lio_base/lidar_topic` | `common/lid_topic` |
| `lio_base/imu_topic` | `common/imu_topic` |
| `lio_base/lidar_type`, `scan_line`, `blind`, `time_scale` | Corresponding keys under `preprocess/` |
| `lio_base/acc_cov`, `gyr_cov`, `b_acc_cov`, `b_gyr_cov` | Corresponding keys under `mapping/` |
| `lio_base/extrinsic_T`, `extrinsic_R`, `extrinsic_est_en` | Corresponding keys under `mapping/` |
| `lio_base/nearest_neighbor_type` | `nearest_neighbor_type` |
| `lio_base/filter_size_surf`, `filter_size_map`, `max_iteration` | Corresponding top-level keys |
| `lio_base/plane_threshold` | `esti_plane_threshold` |
| `faster_lio/ivox_grid_resolution`, `ivox_nearby_type` | Corresponding top-level keys |
| `lio_base/init_frame`, `body_frame` | `common/world_frame`, `common/imu_frame` |
| `lio_base/pub_dense` | `publish/dense_publish_en` |
| `lio_base/save_pcd` | `pcd_save/pcd_save_en` |

When both forms are present, the DPC-compatible parameter takes precedence. `publish/tf_world_frame` and `publish/tf_imu_frame` further override the world and body frame names. The single-robot launch sets the top-level `nearest_neighbor_type` from its launch argument, overriding the YAML selection.

Publication switches include `publish/scan_publish_en`, `publish/scan_bodyframe_pub_en`, `publish/scan_2d_publish_en`, and `publish/path_en`. Parallel matching is bounded by `mapping/worker_threads`, which defaults to `4`.

## Multi-Robot

[multi_robot_lio_mapping.launch](launch/multi_robot_lio_mapping.launch) starts **one** robot's LIO inside its namespace:

```bash
ROBOT_NAME=sct1 roslaunch simple_lio multi_robot_lio_mapping.launch robot_name:=sct1
```

For a second robot, run this in another sourced terminal:

```bash
ROBOT_NAME=sct2 roslaunch simple_lio multi_robot_lio_mapping.launch robot_name:=sct2
```

Set `ROBOT_NAME` even when passing `robot_name`: the launch file evaluates the environment variable in its default argument. Inputs use relative topic names, so these instances subscribe to `/sct1/ouster/points` and `/sct2/ouster/points`, with matching namespaced IMU inputs. Their output frames are prefixed as well, for example `sct1/odom` and `sct1/base_link`. Each robot needs its own body-to-base TF.

The per-robot launch accepts `robot_name`, `body_frame`, `init_frame`, `base_frame`, and `load_rviz`. It loads `config/lio_ouster64.yaml` directly. The bundled per-robot RViz files are named for `sct1`, `sct2`, and `sct3`.

[multi_robots_lio_mapping.launch](launch/multi_robots_lio_mapping.launch) combines the per-robot launches and calls an **external `align_coordinate` package**, which must be installed and sourced separately:

```bash
ROBOT_NAME=sct1 roslaunch simple_lio multi_robots_lio_mapping.launch
```

The current combined launch enables `sct1` and `sct2`; the `sct3` section is commented out. It uses the first robot as the alignment anchor and passes initial positions `(0, 0, 0)` and `(2, 0, 0)` to the alignment package. Adjust these settings for your deployment. Individual namespaced LIO instances can run without `align_coordinate`.

## Output Files

After a normal `Ctrl+C` shutdown, the standalone executable saves files under the package's **source directory recorded at build time**:

```text
simple_lio/log/
├── log_YYYY-MM-DD-HH-MM-SS.csv
└── lio_path_YYYY-MM-DD-HH-MM-SS.txt
```

The trajectory uses TUM format:

```text
timestamp tx ty tz qx qy qz qw
```

The standalone launch has no `save_path` argument; its executable calls `Finish(log_dir)` to save the trajectory and timing records. Filenames contain a timestamp but no robot name, so instances sharing the same source directory can overwrite each other's files if they finish in the same second.

Optional PCD output is controlled by `lio_base/save_pcd` or `pcd_save/pcd_save_en`. Create the source package's `pcd/` directory before enabling it. Files are named `pcd_world_<frame_id>.pcd` and contain that frame's registered point cloud.

When embedded in LIO-DPC, the frontend uses the no-argument `Finish()` method, which does not save trajectory or timing files. LIO-DPC controls those outputs through its own `save_path`, `log_dir`, and `dataset` arguments; its default configuration also disables frontend PCD output.

## Library API

The package exports the `simple_lio` library and the lightweight [lio_base.h](include/lio_base.h) interface. A consumer can construct the frontend without including its implementation headers:

```cpp
#include <ros/ros.h>
#include "lio_base.h"

int main(int argc, char** argv) {
  ros::init(argc, argv, "frontend_consumer");
  ros::NodeHandle nh;
  auto frontend = simple_lio::CreateLio();
  frontend->SetLIOProcessFunc([](const simple_lio::LIOOutput& output) {
    // Consume output.pose and retain cloud shared pointers if needed.
    ROS_DEBUG_STREAM("Frontend frame " << output.id << " at " << output.timestamp);
  });
  if (!frontend->Init(nh)) return 1;

  ros::AsyncSpinner spinner(4);
  spinner.start();
  ros::WallRate rate(5000);
  while (ros::ok()) {
    frontend->Run();
    rate.sleep();
  }
  spinner.stop();
  frontend->SetLIOProcessFunc({});
  frontend->Finish();
  return 0;
}
```

Load a sensor YAML into the node's namespace before calling `Init`. Call `Run` from one processing thread; it returns when no synchronized scan is available. The callback runs synchronously inside `Run`, so enqueue expensive backend work on a separate worker if needed. Set or clear the callback while processing is stopped.

| `LIOOutput` member | Meaning |
| --- | --- |
| `id` | Processed output frame index |
| `timestamp` | LiDAR scan-end timestamp, in seconds |
| `pose` | `Sophus::SE3d` transforming IMU/body coordinates into the frontend world frame |
| `scan_imu` | Downsampled, deskewed points transformed into IMU/body coordinates |
| `scan_world` | The same points transformed into the frontend world frame |

The callback pose is the **IMU pose**, regardless of any `base_link` conversion used for ROS odometry. Point clouds have their own storage and do not alias mutable frontend processing buffers. Retain the shared pointers or copy the output if work continues after the callback returns; the callback reference itself is temporary.

Declare the dependency in the consuming package:

```xml
<depend version_gte="0.1.0">simple_lio</depend>
```

For an executable containing the example above, a minimal CMake setup is:

```cmake
cmake_minimum_required(VERSION 3.10)
project(frontend_consumer)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(simple_lio 0.1.0 REQUIRED)
find_package(catkin REQUIRED COMPONENTS roscpp simple_lio)
catkin_package(CATKIN_DEPENDS roscpp simple_lio)
include_directories(${catkin_INCLUDE_DIRS})
add_executable(frontend_consumer src/frontend_consumer.cpp)
target_link_libraries(frontend_consumer ${catkin_LIBRARIES})
```

## Using with LIO-DPC

Build this workspace first, then extend it from the DPC workspace:

```bash
source ~/simple_lio_ws/devel/setup.bash
mkdir -p ~/lio_dpc_ws/src
cd ~/lio_dpc_ws/src
git clone https://github.com/YuexinMu/lio_dpc.git
cd ~/lio_dpc_ws
rosdep install --from-paths src --ignore-src --rosdistro noetic -r -y
catkin config --extend ~/simple_lio_ws/devel
catkin build -j8 -p1 --cmake-args \
  -DCMAKE_BUILD_TYPE=Release \
  -DPYTHON_EXECUTABLE=/usr/bin/python3
source devel/setup.bash
```

LIO-DPC requires CMake 3.14 or newer and additional backend dependencies. See its [installation instructions](https://github.com/YuexinMu/lio_dpc#environment) for the full setup, including g2o's automatic download.

Start LIO-DPC with a configuration matching the recording and its input topics:

```bash
roslaunch lio_dpc lio_mapping.launch \
  config:=/path/to/lio.yaml use_sim_time:=true dataset:=utbm
```

Then play the bag in another sourced terminal:

```bash
rosbag play --clock /path/to/utbm.bag
```

`dataset:=utbm` only names the output directory. Use the same workflow for NCLT or another ROS bag. See the [LIO-DPC quick start](https://github.com/YuexinMu/lio_dpc#quick-start) for topic configuration.

This starts the complete pipeline with the frontend embedded in the DPC process. Source only `~/lio_dpc_ws/devel/setup.bash` in subsequent terminals; its environment includes this workspace. Rebuild DPC after updating the frontend library or its public interface.

Alternatively, clone `simple_lio` and `lio_dpc` as sibling repositories under one workspace's `src/` and build them together. Keep a single source copy of the `simple_lio` package in that workspace.

## Acknowledgements

This project builds on [FAST-LIO](https://github.com/hku-mars/FAST_LIO), [Faster-LIO](https://github.com/gaoxiang12/faster-lio), [IKFoM](https://github.com/hku-mars/IKFoM), and [ikd-Tree](https://github.com/hku-mars/ikd-Tree), and uses [Sophus](https://github.com/strasdat/Sophus) and [PCL](https://github.com/PointCloudLibrary/pcl).
