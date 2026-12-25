# Keep the upstream estimator in a separate process. No VINS parameters,
# include paths or ROS compatibility definitions enter the Tiger library.
set(est "${VSLAM_VINS_MONO_ROOT}/vins_estimator/src")
set(cam "${VSLAM_VINS_MONO_ROOT}/camera_model")
set(trk "${VSLAM_VINS_MONO_ROOT}/feature_tracker/src")
if(NOT EXISTS "${est}/estimator.cpp" OR NOT EXISTS "${trk}/feature_tracker.cpp")
  message(FATAL_ERROR "VSLAM_VINS_MONO_ROOT must contain vins_estimator, camera_model and feature_tracker")
endif()

add_executable(vins_init_reader reader.cpp)
target_link_libraries(vins_init_reader PRIVATE tiger_vslam_stereo)

find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc calib3d video highgui imgcodecs)
add_executable(vins_init_estimator
  ${est}/estimator.cpp ${est}/feature_manager.cpp
  ${est}/factor/pose_local_parameterization.cpp
  ${est}/factor/projection_factor.cpp
  ${est}/factor/projection_td_factor.cpp
  ${est}/factor/marginalization_factor.cpp
  ${est}/utility/utility.cpp
  ${est}/initial/solve_5pts.cpp
  ${est}/initial/initial_aligment.cpp
  ${est}/initial/initial_sfm.cpp
  ${est}/initial/initial_ex_rotation.cpp
  ${cam}/src/gpl/gpl.cc ${cam}/src/camera_models/Camera.cc
  ${cam}/src/camera_models/EquidistantCamera.cc
  track.cpp measure.cpp)
target_include_directories(vins_init_estimator BEFORE PRIVATE
  shim ${est} ${cam}/include ${trk} ${OpenCV_INCLUDE_DIRS})
# Unused ROS node helpers in the original translation units reference
# CameraFactory and unrelated camera models. Only link the KB4 path.
target_compile_options(vins_init_estimator PRIVATE
  -ffunction-sections -fdata-sections -Wno-deprecated-declarations)
target_link_options(vins_init_estimator PRIVATE -Wl,--gc-sections)
target_link_libraries(vins_init_estimator PRIVATE tiger_vslam_ceres ${OpenCV_LIBS})
add_custom_target(vins_mono_init DEPENDS vins_init_reader vins_init_estimator)
