cmake_minimum_required(VERSION 3.16)
project(tiger_vslam VERSION 0.0.2 LANGUAGES CXX)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
  message(FATAL_ERROR "Use an out-of-source build: cmake -S . -B build")
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CTest)
option(VSLAM_ENABLE_ROS "Build ROS1 adapters" OFF)
option(VSLAM_ENABLE_QT_GUI "Build the Qt desktop viewer" ON)
option(VSLAM_ENABLE_LEGACY "Build the legacy Pangolin and simulation entry" ${VSLAM_ENABLE_QT_GUI})
option(VSLAM_ENABLE_RVIZ "Install the RViz configuration and visual launch file" ON)
option(VSLAM_ENABLE_FBOW "Build live mapping with FBoW 0.0.1" ON)
set(VSLAM_ONNXRUNTIME_ROOT "" CACHE PATH "Optional ONNX Runtime SDK for learned VI map features")
option(VSLAM_WARNINGS_AS_ERRORS "Treat project compiler warnings as errors" OFF)
set(VSLAM_EUROC_MAV0_DIR "" CACHE PATH "EuRoC MH_01 mav0 path for dataset tests")
set(VSLAM_TUMVI_MAV0_DIR "" CACHE PATH "TUM VI corridor4 mav0 path for dataset tests")
set(VSLAM_TUMVI_ROOM1_MAV0_DIR "" CACHE PATH "TUM VI room1 mav0 path for slow-start tests")
set(VSLAM_VINS_MONO_ROOT "" CACHE PATH "Optional VINS-Mono source tree for the startup benchmark")
set(VSLAM_LOOP_TEST_VOCABULARY "" CACHE FILEPATH
  "Optional fixed vocabulary for synthetic loop adapter tests")

find_package(Eigen3 3.3 REQUIRED NO_MODULE)
set(TIGER_VSLAM_OPENCV_CORE core imgproc imgcodecs features2d flann calib3d video)
set(opencv_components ${TIGER_VSLAM_OPENCV_CORE})
if(VSLAM_ENABLE_LEGACY)
  list(APPEND opencv_components highgui)
  find_package(Pangolin REQUIRED)
  find_package(OpenGL REQUIRED)
endif()
if(VSLAM_ENABLE_QT_GUI)
  list(APPEND opencv_components freetype)
  find_package(Qt5 5.12 REQUIRED COMPONENTS Widgets Concurrent Network)
endif()
find_package(OpenCV 4 REQUIRED COMPONENTS ${opencv_components})
find_package(yaml-cpp REQUIRED)
find_package(Ceres REQUIRED)
find_package(Threads REQUIRED)
if(VSLAM_ENABLE_FBOW)
  find_package(fbow REQUIRED CONFIG)
  if(NOT fbow_VERSION VERSION_EQUAL "0.0.1" OR NOT TARGET fbow::fbow)
    message(FATAL_ERROR "FBoW 0.0.1 must export the fbow::fbow target")
  endif()
else()
  set(fbow_FOUND FALSE)
endif()

add_library(tiger_vslam_options INTERFACE)
target_compile_features(tiger_vslam_options INTERFACE cxx_std_17)
target_include_directories(tiger_vslam_options INTERFACE
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
if(MSVC)
  target_compile_options(tiger_vslam_options INTERFACE /W4)
else()
  target_compile_options(tiger_vslam_options INTERFACE -Wall -Wextra -Wpedantic)
  if(VSLAM_WARNINGS_AS_ERRORS)
    target_compile_options(tiger_vslam_options INTERFACE -Werror)
  endif()
endif()
if(VSLAM_ENABLE_LEGACY)
add_library(tiger_vslam_geometry_viewer INTERFACE)
target_include_directories(tiger_vslam_geometry_viewer SYSTEM INTERFACE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(tiger_vslam_geometry_viewer INTERFACE
  Eigen3::Eigen pango_display pango_opengl pango_windowing OpenGL::GL ${OpenCV_LIBS})
endif()
add_library(tiger_vslam_ceres INTERFACE)
target_include_directories(tiger_vslam_ceres SYSTEM INTERFACE ${CERES_INCLUDE_DIRS})
target_link_libraries(tiger_vslam_ceres INTERFACE Eigen3::Eigen ${CERES_LIBRARIES})

include(cmake/KeyframeTargets.cmake)
if(VSLAM_VINS_MONO_ROOT)
  add_subdirectory(scripts/vins_mono_init EXCLUDE_FROM_ALL)
endif()
configure_file(data/vocabulary/orb_vocab.fbow data/vocabulary/orb_vocab.fbow COPYONLY)

if(VSLAM_ENABLE_ROS)
  find_package(catkin REQUIRED COMPONENTS
    roscpp roslib rosbag rosgraph_msgs sensor_msgs nav_msgs geometry_msgs
    cv_bridge image_transport tf2_ros visualization_msgs)
  catkin_package(CATKIN_DEPENDS
    roscpp roslib rosbag rosgraph_msgs sensor_msgs nav_msgs geometry_msgs
    cv_bridge image_transport tf2_ros visualization_msgs)
  if(VSLAM_ENABLE_LEGACY)
    target_compile_definitions(tiger_vslam PRIVATE VSLAM_WITH_ROS=1)
  endif()
  target_include_directories(tiger_vslam SYSTEM PRIVATE ${catkin_INCLUDE_DIRS})
  target_link_libraries(tiger_vslam PRIVATE ${catkin_LIBRARIES})
  add_custom_command(TARGET tiger_vslam POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory
      "${CATKIN_DEVEL_PREFIX}/${CATKIN_PACKAGE_BIN_DESTINATION}"
    COMMAND ${CMAKE_COMMAND} -E copy "$<TARGET_FILE:tiger_vslam>"
      "${CATKIN_DEVEL_PREFIX}/${CATKIN_PACKAGE_BIN_DESTINATION}/tiger_vslam")
  add_executable(tiger_vslam_ros
    src/ros/stereo_ros_node.cpp src/ros/rosbag_stereo_input.cpp src/ros/ros_image_visuals.cpp)
  add_executable(tiger_gnss_ros src/ros/gnss_ros_node.cpp $<TARGET_OBJECTS:tiger_gnss_objects>)
  target_include_directories(tiger_gnss_ros SYSTEM PRIVATE ${catkin_INCLUDE_DIRS})
  target_link_libraries(tiger_gnss_ros PRIVATE tiger_vslam_options Eigen3::Eigen
    opencv_core opencv_features2d ${catkin_LIBRARIES})
  target_include_directories(tiger_vslam_ros SYSTEM PRIVATE ${catkin_INCLUDE_DIRS})
  target_link_libraries(tiger_vslam_ros PRIVATE tiger_vslam_run_logging tiger_vslam_feature_history ${catkin_LIBRARIES})
  set_target_properties(tiger_vslam_ros tiger_gnss_ros PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CATKIN_DEVEL_PREFIX}/${CATKIN_PACKAGE_BIN_DESTINATION}")
  install(TARGETS tiger_vslam tiger_vslam_ros tiger_gnss_ros tiger_gnss_replay
    RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
  if(VSLAM_ENABLE_RVIZ)
    install(DIRECTORY rviz/ DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/rviz)
  endif()
  install(DIRECTORY launch/ DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/launch)
else()
  install(TARGETS tiger_vslam tiger_gnss_replay RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
set(tiger_vslam_cmake_dir "${CMAKE_INSTALL_LIBDIR}/cmake/TigerVSLAM")
set_target_properties(tiger_vslam_stereo PROPERTIES EXPORT_NAME core)
add_library(TigerVSLAM::core ALIAS tiger_vslam_stereo)
install(TARGETS tiger_vslam_stereo tiger_vslam_options tiger_vslam_ceres
  EXPORT TigerVSLAMTargets ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/tiger_vslam DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT TigerVSLAMTargets NAMESPACE TigerVSLAM:: DESTINATION ${tiger_vslam_cmake_dir})
configure_package_config_file(cmake/TigerVSLAMConfig.cmake.in
  "${PROJECT_BINARY_DIR}/TigerVSLAMConfig.cmake"
  INSTALL_DESTINATION ${tiger_vslam_cmake_dir})
write_basic_package_version_file("${PROJECT_BINARY_DIR}/TigerVSLAMConfigVersion.cmake"
  VERSION "${PROJECT_VERSION}" COMPATIBILITY SameMajorVersion)
install(FILES "${PROJECT_BINARY_DIR}/TigerVSLAMConfig.cmake"
              "${PROJECT_BINARY_DIR}/TigerVSLAMConfigVersion.cmake"
  DESTINATION ${tiger_vslam_cmake_dir})
install(DIRECTORY config/ DESTINATION "${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/config")
install(FILES data/vocabulary/orb_vocab.fbow
  DESTINATION "${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/vocabulary")

if(BUILD_TESTING)
  add_subdirectory(tests)
endif()

find_program(VSLAM_CLANG_FORMAT NAMES clang-format HINTS "$ENV{HOME}/.local/bin")
if(VSLAM_CLANG_FORMAT)
  file(GLOB_RECURSE PROJECT_FORMAT_FILES CONFIGURE_DEPENDS
    "${PROJECT_SOURCE_DIR}/src/*.cpp" "${PROJECT_SOURCE_DIR}/include/*.h"
    "${PROJECT_SOURCE_DIR}/tests/*.cpp" "${PROJECT_SOURCE_DIR}/tests/*.h")
  add_custom_target(format
    COMMAND ${VSLAM_CLANG_FORMAT} -style=file -i ${PROJECT_FORMAT_FILES}
    VERBATIM)
  add_custom_target(format-check
    COMMAND ${VSLAM_CLANG_FORMAT} -style=file --dry-run --Werror ${PROJECT_FORMAT_FILES}
    VERBATIM)
endif()
