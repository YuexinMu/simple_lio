add_library(simple_lio SHARED
  lio.cpp common/pointcloud_preprocess.cpp common/utils.cpp)
add_dependencies(simple_lio livox_ros_driver_gencpp ${catkin_EXPORTED_TARGETS})
target_link_libraries(simple_lio PUBLIC ${catkin_LIBRARIES} ${PCL_LIBRARIES}
  ${GLOG_LIBRARIES} gflags Sophus::Sophus TBB::tbb)
