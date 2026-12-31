option(VSLAM_EXPERIMENTAL_MONO_INVERSE_DEPTH
  "Use an anchored log inverse-depth chart on variable monocular VI tracks" OFF)
if(VSLAM_EXPERIMENTAL_MONO_INVERSE_DEPTH)
  set_property(SOURCE src/optimization/vislam_window.cpp APPEND PROPERTY
    COMPILE_DEFINITIONS VSLAM_EXPERIMENTAL_MONO_INVERSE_DEPTH=1)
endif()

add_executable(tiger_vslam src/app/tiger_vslam.cpp)
if(VSLAM_ENABLE_QT_GUI)
  set_target_properties(tiger_vslam PROPERTIES AUTORCC ON)
  target_sources(tiger_vslam PRIVATE resources/tiger_vslam.qrc)
endif()
if(VSLAM_ENABLE_LEGACY)
  target_link_libraries(tiger_vslam PRIVATE tiger_vslam_geometry_viewer)
  target_compile_definitions(tiger_vslam PRIVATE VSLAM_WITH_LEGACY=1)
endif()
set_target_properties(tiger_vslam PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/extras")

# Both the standalone GNSS node and the SLAM core compose poses. Keep the
# transform implementation independent of the EuRoC reader and image I/O.
add_library(tiger_gnss_objects OBJECT
  src/camera/camera_pose.cpp
  src/optimization/gnss_graph.cpp
  src/optimization/gnss_navigation.cpp
  src/optimization/gnss_observations.cpp)
target_link_libraries(tiger_gnss_objects PRIVATE tiger_vslam_options
  Eigen3::Eigen opencv_core opencv_features2d)
add_library(tiger_vslam_stereo STATIC
  $<TARGET_OBJECTS:tiger_gnss_objects>
  src/io/gnss_replay.cpp
  src/local_mapping/local_ba_scheduler.cpp
  include/tiger_vslam/local_ba_scheduler.h
  src/local_mapping/local_ba_controller.cpp
  src/local_mapping/historical_bundle.cpp
  include/tiger_vslam/local_ba_controller.h
  src/local_mapping/keyframe_lifecycle.cpp
  include/tiger_vslam/keyframe_lifecycle.h
  src/map/long_term_map.cpp
  src/map/long_term_map_runtime.cpp
  src/map/vi_map_features.cpp
  src/map/vi_map_lighterglue.cpp
  src/map/vi_map_archive.cpp
  src/map/vi_map_triangulation.cpp
  src/map/vi_map_geometry.cpp
  src/map/vi_map_sequence.cpp
  src/map/vi_map_submap.cpp
  src/map/vi_map_submap_ba.cpp
  src/map/vi_map_submap_consensus.cpp
  src/map/vi_map_search.cpp
  src/map/vi_map_ambiguity.cpp
  src/map/vi_map_fusion.cpp
  src/map/vi_map_update.cpp
  src/map/vi_map_session.cpp
  include/tiger_vslam/long_term_map.h
  src/local_mapping/keyframe_neighborhood.cpp
  src/local_mapping/local_ba_neighborhood.cpp
  src/local_mapping/local_bundle_budget.cpp
  include/tiger_vslam/local_ba_neighborhood.h
  include/tiger_vslam/local_bundle_budget.h
  src/local_mapping/local_mapping_feedback.cpp
  src/local_mapping/local_projection.cpp
  src/local_mapping/mature_projection.cpp
  src/frontend/photometric_patch.h
  src/frontend/snapshot_relocalization.cpp
  src/local_mapping/local_map_snapshot.cpp
  src/local_mapping/local_map_selector.cpp
  src/local_mapping/snapshot_keyframes.cpp
  src/local_mapping/snapshot_keyframes.h
  include/tiger_vslam/local_map_snapshot.h
  include/tiger_vslam/tracking_budget.h
  src/local_mapping/keyframe_event_stream.cpp
  include/tiger_vslam/keyframe_event_stream.h
  src/pipeline/euroc_keyframe_mapping.cpp
  include/tiger_vslam/euroc_keyframe_mapping.h
  src/pipeline/euroc_pipeline_updates.cpp
  include/tiger_vslam/euroc_pipeline_updates.h
  src/local_mapping/keyframe_observation_archive.cpp
  src/local_mapping/local_mapping_backend.cpp
  include/tiger_vslam/local_mapping_backend.h
  src/local_mapping/local_mapping_lifecycle.cpp
  src/local_mapping/local_mapping_observations.cpp
  src/frontend/keyframe_policy.cpp
  include/tiger_vslam/keyframe_policy.h
  include/tiger_vslam/local_mapping_types.h
  src/frontend/frame_tracker.cpp
  src/frontend/temporal_recovery.cpp
  src/frontend/track_ray_outlier.cpp
  src/frontend/temporal_orb_appearance.cpp
  src/frontend/mono_initializer.cpp
  include/tiger_vslam/mono_initializer.h
  src/frontend/tracking_result.cpp
  src/camera/observation_noise.cpp
  src/camera/image_geometry.cpp
  src/camera/observation_contract.cpp
  src/camera/camera_projection_cost.cpp
  src/camera/stereo_factor_factory.cpp
  src/local_mapping/landmark_manager.cpp
  src/local_mapping/landmark_quality_report.cpp
  src/local_mapping/landmark_quality_output.cpp
  src/local_mapping/landmark_quality.cpp
  src/frontend/stereo_model_tracking.cpp
  src/io/sha256.cpp
  src/camera/stereo_model_context.cpp
  src/camera/stereo_camera_rig.cpp
  src/camera/camera_model.cpp
  src/camera/pinhole_camera.cpp
  src/camera/fisheye/camera_model.cpp
  src/io/euroc_reader.cpp
  src/io/gyro_rotation.cpp
  src/io/rolling_shutter.cpp
  src/io/stereo_input.cpp
  src/io/stereo_image_prefetch.cpp
  src/io/image_input_log.cpp
  src/frontend/stereo_temporal_cycle.cpp
  src/io/raw_stereo_input.cpp
  src/frontend/raw_stereo_frontend.cpp
  src/frontend/auxiliary_tracker.cpp
  src/frontend/exposure_temporal_flow.cpp
  src/frontend/stereo_frontend.cpp
  src/io/map_export.cpp
  src/frontend/feature_parallel.cpp
  src/local_mapping/bundle_solver.cpp
  src/local_mapping/bundle_worker.cpp
  src/frontend/stereo_optimizer.cpp
  src/optimization/stereo_joint.cpp
  src/loop/stereo_loop.cpp
  src/loop/sim3.cpp
  src/loop/sim3_pose_graph.cpp
  src/loop/sim3_segment_correction.cpp
  include/tiger_vslam/sim3_segment_correction.h
  include/tiger_vslam/sim3_pose_graph.h
  src/loop/mono_loop_geometry.cpp
  include/tiger_vslam/mono_loop_geometry.h
  src/local_mapping/stereo_local_map.cpp
  src/loop/stereo_map_fusion.cpp
  src/loop/aliases.cpp
  src/loop/alias_sparse.cpp
  src/loop/indexed_fusion.cpp
  src/loop/indexed_fusion_observers.cpp
  src/loop/stereo_pose_graph.cpp
  src/loop/stereo_graph_correction.cpp
  src/map/map_coordinates.cpp
  src/map/geometry_correction.cpp
  src/map/geometry_cache.cpp
  src/map/geometry_records.cpp
  src/map/geometry_store.cpp
  src/map/geometry_overlay.cpp
  src/map/prepared_map_write.cpp
  src/map/prepared_map_write_geometry.cpp
  src/map/prepared_map_write_observations.cpp
  src/map/geometry_base_view.cpp
  src/map/geometry_source.cpp
  src/map/geometry_pending_view.cpp
  src/map/geometry_materialization.cpp
  src/frontend/stereo_tracking_adapter.cpp
  src/map/tail_anchor_index.cpp
  src/map/observation_store.cpp
  src/map/observation_overlay.cpp
  src/map/observation_write_state.cpp
  src/map/prepared_observation_write.cpp
  src/map/observation_read_view.cpp
  src/map/canonical_observations.cpp
  src/loop/loop_fusion_matches.cpp
  src/loop/metric_loop.cpp
  src/loop/vi_map.cpp
  src/loop/metric_loop_geometry.cpp
  src/loop/async_loop_worker.cpp
  src/loop/async_loop_correction.cpp
  src/loop/async_loop_graph.cpp
  src/loop/async_loop_backend.cpp
  src/loop/async_loop_session.cpp
  src/loop/async_loop_metrics.cpp
  src/io/stereo_archive.cpp
  src/local_mapping/stereo_anchor.cpp
  src/local_mapping/cross_keyframe_landmarks.cpp
  src/local_mapping/local_mapping_cross_keyframe.cpp
  src/local_mapping/local_landmark_fusion.cpp
  src/local_mapping/local_multiview_refinement.cpp
  src/local_mapping/local_mapping_worker.cpp
  src/local_mapping/local_mapping_messages.cpp
  src/local_mapping/stereo_triangulation.cpp
  src/local_mapping/stereo_keyframe.cpp
  src/local_mapping/stereo_support.cpp
  src/optimization/stereo_photometric.cpp
  src/optimization/stereo_direct.cpp
  src/io/imu_reader.cpp
  src/optimization/imu_preintegration.cpp
  src/optimization/imu_odometry.cpp
  src/optimization/imu_playback.cpp
  src/optimization/online_vislam.cpp
  src/optimization/vislam_window.cpp
  src/optimization/vislam_gnss.cpp
  src/optimization/vislam_rig.cpp
  src/optimization/vislam_factors.cpp
  src/optimization/vislam_tracking.cpp
  src/optimization/vislam_selection.cpp
  src/optimization/vislam_marginalization.cpp
  src/optimization/vislam_calibration.cpp
  src/optimization/vislam_rest_start.cpp
  src/optimization/vislam_ground_flow.cpp
  src/optimization/vislam_ground_calibration.cpp
  src/optimization/imu_stationary.cpp
  src/optimization/inertial_initializer.cpp
  src/optimization/stereo_inertial.cpp
  src/optimization/vislam_multiview.cpp
  src/optimization/auxiliary_landmarks.cpp
  src/optimization/vislam_camera_rotation.cpp
  src/optimization/vislam_startup_scale.cpp
  src/optimization/vislam_startup_recovery.cpp
  src/optimization/vislam_projection.cpp
  src/optimization/vislam_landmark_precision.cpp
  src/optimization/vislam_motion_scale.cpp
  src/optimization/vislam_wide_revisit.cpp
  src/optimization/vislam_revisit_registration.cpp
  src/optimization/vislam_gyro_response.cpp
  src/optimization/vislam_right_yaw.cpp
  src/optimization/vislam_history.cpp
  src/optimization/vislam_history_tracking.cpp
  src/optimization/vislam_reobservation.cpp
  src/optimization/inertial_propagation.cpp
  src/frontend/stereo_relocalization.cpp
  src/loop/loop_bow.cpp
  src/loop/loop_place_index.cpp
  src/loop/loop_features.cpp
  src/loop/global_loop_detector.cpp
  src/loop/stereo_loop_geometry.cpp
  src/loop/stereo_loop_geometry_refinement.cpp
  src/pipeline/frontend_telemetry.cpp
  src/io/online_odometry.cpp
  src/pipeline/stereo_run_summary.cpp
  src/pipeline/stereo_pipeline_config.cpp
  src/pipeline/pipeline_diagnostics.cpp
  src/io/trajectory_output.cpp
  src/pipeline/euroc_long_term_pipeline.cpp
  src/loop/final_loop_detection.cpp
  src/loop/final_loop_optimization.cpp
  src/loop/final_loop_refinement.cpp
  src/pipeline/euroc_pipeline_finish.cpp
  src/pipeline/mono_vi_seed.cpp
  src/pipeline/stereo_vi_seed.cpp
  src/pipeline/euroc_pipeline.cpp)
target_link_libraries(tiger_vslam_stereo
  PUBLIC tiger_vslam_options tiger_vslam_ceres Threads::Threads
         opencv_core opencv_imgproc opencv_imgcodecs opencv_features2d opencv_calib3d opencv_video
  PRIVATE yaml-cpp opencv_flann)
target_include_directories(tiger_vslam_stereo SYSTEM PUBLIC ${OpenCV_INCLUDE_DIRS})
set(TIGER_MAP_ONNX_ENABLED OFF)
if(VSLAM_ONNXRUNTIME_ROOT)
  unset(TIGER_MAP_ONNX_LIBRARY CACHE)
  find_library(TIGER_MAP_ONNX_LIBRARY onnxruntime PATHS "${VSLAM_ONNXRUNTIME_ROOT}/lib" NO_DEFAULT_PATH)
  if(NOT TIGER_MAP_ONNX_LIBRARY OR NOT EXISTS "${VSLAM_ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h")
    message(FATAL_ERROR "VSLAM_ONNXRUNTIME_ROOT must contain include/ and lib/ from ONNX Runtime")
  endif()
  set_source_files_properties(src/map/vi_map_features.cpp src/map/vi_map_lighterglue.cpp PROPERTIES
    COMPILE_DEFINITIONS TIGER_MAP_ONNX=1
    COMPILE_OPTIONS "-isystem;${VSLAM_ONNXRUNTIME_ROOT}/include")
  set(TIGER_MAP_ONNX_ENABLED ON)
  target_link_libraries(tiger_vslam_stereo PRIVATE
    "$<BUILD_INTERFACE:${TIGER_MAP_ONNX_LIBRARY}>" "$<INSTALL_INTERFACE:TigerVSLAM::onnxruntime>")
endif()
if(fbow_FOUND AND TARGET fbow::fbow)
  target_link_libraries(tiger_vslam_stereo PRIVATE fbow::fbow)
  target_compile_definitions(tiger_vslam_stereo PRIVATE KEYFRAME_WITH_FBOW=1)
  message(STATUS "FBoW ${fbow_VERSION} enabled for global loop vocabulary support")
else()
  message(STATUS "FBoW not found; global loop vocabulary support is unavailable")
endif()
add_library(tiger_vslam_run_logging STATIC src/app/run_logging.cpp)
add_executable(tiger_gnss_replay src/app/gnss_replay_main.cpp)
target_link_libraries(tiger_gnss_replay PRIVATE tiger_vslam_stereo yaml-cpp)
set_target_properties(tiger_gnss_replay PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/extras")
target_link_libraries(tiger_vslam_run_logging PUBLIC tiger_vslam_stereo)
add_library(tiger_vslam_runtime INTERFACE)
target_link_libraries(tiger_vslam_runtime INTERFACE tiger_vslam_run_logging)
if(VSLAM_ENABLE_QT_GUI OR VSLAM_ENABLE_ROS)
  add_library(tiger_vslam_feature_history STATIC src/visualization/feature_history.cpp)
  target_link_libraries(tiger_vslam_feature_history PUBLIC tiger_vslam_stereo)
endif()
if(VSLAM_ENABLE_QT_GUI)
add_library(tiger_vslam_qt STATIC
  src/visualization/runtime_resources.cpp
  src/visualization/runtime_data.cpp
  src/visualization/runtime_associations.cpp
  src/visualization/runtime_metrics.cpp
  src/visualization/runtime_controller.cpp
  src/visualization/runtime_feature_view.cpp
  src/visualization/runtime_trajectory_view.cpp
  src/visualization/runtime_camera_rig.cpp
  src/visualization/runtime_ground_map.cpp
  src/visualization/runtime_map_tiles.cpp
  src/visualization/runtime_metric_plot.cpp
  src/visualization/runtime_metric_bar.cpp
  src/visualization/runtime_loop_view.cpp
  src/visualization/runtime_loop_match_view.cpp
  src/visualization/runtime_window_refresh.cpp
  src/visualization/runtime_window_export.cpp
  src/visualization/runtime_window.cpp)
target_link_libraries(tiger_vslam_qt PUBLIC tiger_vslam_run_logging tiger_vslam_feature_history Qt5::Widgets opencv_freetype)
target_link_libraries(tiger_vslam_qt PRIVATE Qt5::Network Qt5::Concurrent)
target_compile_definitions(tiger_vslam_qt PUBLIC VSLAM_WITH_QT_GUI=1)
target_link_libraries(tiger_vslam_runtime INTERFACE tiger_vslam_qt)
endif()
target_link_libraries(tiger_vslam PRIVATE tiger_vslam_runtime)
target_sources(tiger_vslam PRIVATE
  src/app/euroc_cli.cpp)
if(VSLAM_ENABLE_LEGACY)
target_sources(tiger_vslam PRIVATE
  src/legacy/legacy_initialization.cpp
  src/legacy/legacy_tracking.cpp
  src/legacy/legacy_mapping.cpp
  src/legacy/legacy_bundle.cpp
  src/legacy/legacy_output.cpp
  src/legacy/legacy_geometry.cpp
  src/legacy/legacy_input.cpp
  src/legacy/legacy_viewer.cpp
  src/legacy/legacy_ros.cpp)
endif()
