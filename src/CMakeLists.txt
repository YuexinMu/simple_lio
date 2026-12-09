add_library(simple_lio SHARED
  lio.cpp common/pointcloud_preprocess.cpp common/utils.cpp)
target_include_directories(simple_lio PUBLIC
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
ament_target_dependencies(simple_lio PUBLIC ${ROS_DEPENDENCIES})
target_link_libraries(simple_lio PUBLIC Eigen3::Eigen ${PCL_LIBRARIES}
  Glog::glog gflags Sophus::Sophus TBB::tbb)
if(WITH_LIVOX)
  target_compile_definitions(simple_lio PUBLIC SIMPLE_LIO_WITH_LIVOX)
endif()
