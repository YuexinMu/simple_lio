list(APPEND CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake)
find_package(Glog REQUIRED)
find_package(gflags REQUIRED COMPONENTS shared)
find_package(Eigen3 REQUIRED)
find_package(PCL 1.8 REQUIRED)
find_package(Sophus REQUIRED)
find_package(TBB REQUIRED COMPONENTS tbb)
get_target_property(Sophus_INCLUDE_DIRS Sophus::Sophus INTERFACE_INCLUDE_DIRECTORIES)
find_package(catkin REQUIRED COMPONENTS roscpp rospy geometry_msgs nav_msgs
  sensor_msgs std_msgs pcl_ros tf2_ros eigen_conversions message_generation)
catkin_package(INCLUDE_DIRS include
  LIBRARIES simple_lio
  CATKIN_DEPENDS roscpp rospy geometry_msgs nav_msgs sensor_msgs std_msgs
    pcl_ros tf2_ros eigen_conversions message_runtime
  DEPENDS EIGEN3 PCL Sophus GLOG)
include_directories(include ${Sophus_INCLUDE_DIRS} ${GLOG_INCLUDE_DIRS}
  ${catkin_INCLUDE_DIRS} ${CATKIN_DEVEL_PREFIX}/include ${EIGEN3_INCLUDE_DIRS} ${PCL_INCLUDE_DIRS})
