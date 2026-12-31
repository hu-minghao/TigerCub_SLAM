function(vslam_test target source)
  add_executable(${target} ${source})
  target_link_libraries(${target} PRIVATE tiger_vslam_options ${ARGN})
  set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test_bins")
endfunction()
set(test_output "${CMAKE_BINARY_DIR}/test_output")
file(MAKE_DIRECTORY "${test_output}")
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/qt_runtime")
if(UNIX)
  execute_process(COMMAND chmod 700 "${CMAKE_BINARY_DIR}/qt_runtime")
endif()
set(qt_environment "QT_QPA_PLATFORM=offscreen;XDG_RUNTIME_DIR=${CMAKE_BINARY_DIR}/qt_runtime")

vslam_test(extra_image_prefetch_test keyframe_image_prefetch_test.cpp tiger_vslam_stereo Threads::Threads)
add_test(NAME extra_image_prefetch COMMAND extra_image_prefetch_test)
set_tests_properties(extra_image_prefetch PROPERTIES TIMEOUT 30)
vslam_test(extra_image_input_pipeline_test keyframe_image_input_pipeline_test.cpp tiger_vslam_stereo)
add_test(NAME extra_image_input_pipeline COMMAND extra_image_input_pipeline_test "${test_output}/image_input_pipeline")
set_tests_properties(extra_image_input_pipeline PROPERTIES TIMEOUT 60)
vslam_test(extra_landmark_origins_test keyframe_landmark_origins_test.cpp tiger_vslam_stereo Threads::Threads)
add_test(NAME extra_landmark_origins COMMAND extra_landmark_origins_test)
vslam_test(extra_local_mapping_observations_test keyframe_local_mapping_observations_test.cpp tiger_vslam_stereo Threads::Threads)
add_test(NAME extra_local_mapping_observations COMMAND extra_local_mapping_observations_test)
vslam_test(extra_pipeline_diagnostics_test keyframe_pipeline_diagnostics_test.cpp tiger_vslam_stereo)
target_sources(extra_pipeline_diagnostics_test PRIVATE ../src/app/euroc_cli.cpp)
target_link_libraries(extra_pipeline_diagnostics_test PRIVATE tiger_vslam_runtime)
add_test(NAME extra_pipeline_diagnostics COMMAND extra_pipeline_diagnostics_test "${test_output}/pipeline_diagnostics")
vslam_test(extra_feedback_validation_test keyframe_feedback_validation_test.cpp tiger_vslam_stereo)
add_test(NAME extra_feedback_validation COMMAND extra_feedback_validation_test)
vslam_test(extra_backend_load_test keyframe_backend_load_test.cpp tiger_vslam_stereo)
add_test(NAME extra_backend_load COMMAND extra_backend_load_test "${test_output}/backend_load")
vslam_test(extra_backend_load_pipeline_test keyframe_backend_load_pipeline_test.cpp tiger_vslam_stereo)
add_test(NAME extra_backend_load_pipeline COMMAND extra_backend_load_pipeline_test "${test_output}/backend_load_pipeline")
set_tests_properties(extra_backend_load extra_backend_load_pipeline PROPERTIES TIMEOUT 120)
vslam_test(extra_bundle_load_test keyframe_bundle_load_test.cpp tiger_vslam_stereo)
vslam_test(extra_local_ba_schedule_pipeline_test keyframe_local_ba_schedule_pipeline_test.cpp tiger_vslam_stereo)
add_test(NAME extra_local_ba_schedule_pipeline COMMAND extra_local_ba_schedule_pipeline_test "${test_output}/local_ba_schedule_pipeline")
set_tests_properties(extra_local_ba_schedule_pipeline PROPERTIES TIMEOUT 90)
vslam_test(extra_local_ba_scheduler_test keyframe_local_ba_scheduler_test.cpp tiger_vslam_stereo)
target_sources(extra_local_ba_scheduler_test PRIVATE keyframe_local_ba_cancel_test.cpp)
add_test(NAME extra_local_ba_scheduler COMMAND extra_local_ba_scheduler_test "${test_output}/local_ba_scheduler")
set_tests_properties(extra_local_ba_scheduler PROPERTIES TIMEOUT 45)
add_test(NAME extra_bundle_load COMMAND extra_bundle_load_test)
set_tests_properties(extra_bundle_load PROPERTIES TIMEOUT 30)
vslam_test(extra_versioned_bundle_test keyframe_versioned_bundle_test.cpp tiger_vslam_stereo)
add_test(NAME extra_versioned_bundle COMMAND extra_versioned_bundle_test)
vslam_test(extra_local_ba_neighborhood_test keyframe_local_ba_neighborhood_test.cpp tiger_vslam_stereo)
target_sources(extra_local_ba_neighborhood_test PRIVATE keyframe_local_ba_neighborhood_solver_test.cpp)
add_test(NAME extra_local_ba_neighborhood COMMAND extra_local_ba_neighborhood_test)
vslam_test(extra_cross_keyframe_test keyframe_cross_keyframe_test.cpp tiger_vslam_stereo)
add_test(NAME extra_cross_keyframe COMMAND extra_cross_keyframe_test)
vslam_test(extra_cross_keyframe_owner_test keyframe_cross_keyframe_owner_test.cpp tiger_vslam_stereo)
add_test(NAME extra_cross_keyframe_owner COMMAND extra_cross_keyframe_owner_test)
vslam_test(extra_local_landmark_fusion_test keyframe_local_landmark_fusion_test.cpp tiger_vslam_stereo)
add_test(NAME extra_local_landmark_fusion COMMAND extra_local_landmark_fusion_test)
vslam_test(extra_local_multiview_refinement_test keyframe_local_multiview_refinement_test.cpp tiger_vslam_stereo)
add_test(NAME extra_local_multiview_refinement COMMAND extra_local_multiview_refinement_test)
vslam_test(extra_local_mapping_worker_test keyframe_local_mapping_worker_test.cpp tiger_vslam_stereo)
add_test(NAME extra_local_mapping_worker COMMAND extra_local_mapping_worker_test "${test_output}/local_mapping_worker")
vslam_test(extra_keyframe_lifecycle_test keyframe_lifecycle_test.cpp tiger_vslam_stereo)
add_test(NAME extra_keyframe_lifecycle COMMAND extra_keyframe_lifecycle_test "${test_output}/keyframe_lifecycle")
vslam_test(extra_long_term_map_test keyframe_long_term_map_test.cpp tiger_vslam_stereo)
add_test(NAME extra_long_term_map COMMAND extra_long_term_map_test "${test_output}/long_term_map")
vslam_test(extra_vi_submap_test vi_submap_test.cpp tiger_vslam_stereo)
add_test(NAME extra_vi_submap COMMAND extra_vi_submap_test)
vslam_test(extra_vi_place_map_test vi_place_map_test.cpp tiger_vslam_stereo)
add_test(NAME extra_vi_place_map COMMAND extra_vi_place_map_test "${test_output}/vi_place_map")
foreach(vi_benchmark vi_map_recall vi_map_profile)
  add_executable(${vi_benchmark} EXCLUDE_FROM_ALL ${vi_benchmark}.cpp)
  target_link_libraries(${vi_benchmark} PRIVATE tiger_vslam_stereo)
  set_target_properties(${vi_benchmark} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test_bins")
endforeach()
vslam_test(extra_local_mapping_messages_test keyframe_local_mapping_messages_test.cpp tiger_vslam_stereo)
add_test(NAME extra_local_mapping_messages COMMAND extra_local_mapping_messages_test)
vslam_test(extra_tracking_budget_test keyframe_tracking_budget_test.cpp tiger_vslam_stereo)
add_test(NAME extra_tracking_budget COMMAND extra_tracking_budget_test)
vslam_test(extra_owner_snapshot_test keyframe_owner_snapshot_test.cpp tiger_vslam_stereo)
add_test(NAME extra_owner_snapshot COMMAND extra_owner_snapshot_test)
vslam_test(extra_local_snapshot_test keyframe_local_snapshot_test.cpp tiger_vslam_stereo)
add_test(NAME extra_local_snapshot COMMAND extra_local_snapshot_test)
vslam_test(extra_mapping_updates_test keyframe_mapping_updates_test.cpp tiger_vslam_stereo)
add_test(NAME extra_mapping_background COMMAND extra_mapping_updates_test "${test_output}/mapping_background" background)
add_test(NAME extra_mapping_updates COMMAND extra_mapping_updates_test "${test_output}/mapping_updates" sync)
add_test(NAME extra_mapping_finalize COMMAND extra_mapping_updates_test "${test_output}/mapping_finalize" final)
add_test(NAME extra_mapping_inertial COMMAND extra_mapping_updates_test "${test_output}/mapping_inertial" inertial)
vslam_test(extra_promotion_recovery_test keyframe_promotion_recovery_test.cpp tiger_vslam_stereo)
add_test(NAME extra_promotion_recovery COMMAND extra_promotion_recovery_test "${test_output}/promotion_recovery")
vslam_test(extra_pnp_consistency_test keyframe_pnp_consistency_test.cpp tiger_vslam_stereo)
foreach(pnp_case failure order prior boundaries normal)
  add_test(NAME extra_pnp_consistency_${pnp_case} COMMAND extra_pnp_consistency_test
    "${CMAKE_CURRENT_SOURCE_DIR}/data/keyframe_pnp_failed_frame.bin" ${pnp_case})
  set_tests_properties(extra_pnp_consistency_${pnp_case} PROPERTIES TIMEOUT 30)
endforeach()
vslam_test(extra_raw_pnp_consistency_test keyframe_raw_pnp_consistency_test.cpp tiger_vslam_stereo)
foreach(raw_pnp_case failure order prior boundaries normal)
  add_test(NAME extra_raw_pnp_consistency_${raw_pnp_case} COMMAND extra_raw_pnp_consistency_test
    "${CMAKE_CURRENT_SOURCE_DIR}/data/keyframe_raw_pnp_failed_frame.bin"
    "${CMAKE_CURRENT_SOURCE_DIR}/data/keyframe_raw_pnp_context.txt" ${raw_pnp_case})
  set_tests_properties(extra_raw_pnp_consistency_${raw_pnp_case} PROPERTIES TIMEOUT 30)
endforeach()
vslam_test(extra_local_mapping_test keyframe_local_mapping_test.cpp tiger_vslam_stereo)
add_test(NAME extra_local_mapping COMMAND extra_local_mapping_test)
add_test(NAME extra_failed_owner_stream_flush COMMAND extra_local_mapping_test "${test_output}/failed_owner_stream_flush" flush)
add_test(NAME extra_failed_owner_stream_destruction COMMAND extra_local_mapping_test "${test_output}/failed_owner_stream_destruction" destruction)
vslam_test(extra_local_map_model_test keyframe_local_map_model_test.cpp tiger_vslam_stereo)
add_test(NAME extra_local_map_model COMMAND extra_local_map_model_test "${test_output}/local_map_model")
vslam_test(extra_snapshot_tracking_test keyframe_snapshot_tracking_test.cpp tiger_vslam_stereo)
add_test(NAME extra_snapshot_tracking COMMAND extra_snapshot_tracking_test "${test_output}/snapshot_tracking")
vslam_test(extra_rolling_shutter_test keyframe_rolling_shutter_test.cpp tiger_vslam_stereo)
add_test(NAME extra_rolling_shutter COMMAND extra_rolling_shutter_test "${test_output}/rolling_shutter")
vslam_test(extra_track_ray_outlier_test keyframe_track_ray_outlier_test.cpp tiger_vslam_stereo)
add_test(NAME extra_track_ray_outlier COMMAND extra_track_ray_outlier_test)
vslam_test(extra_frame_tracker_test keyframe_frame_tracker_test.cpp tiger_vslam_stereo)
add_test(NAME extra_frame_tracker COMMAND extra_frame_tracker_test "${test_output}/frame_tracker")
vslam_test(extra_mono_initializer_test keyframe_mono_initializer_test.cpp tiger_vslam_stereo)
vslam_test(extra_sim3_test keyframe_sim3_test.cpp tiger_vslam_stereo)
add_test(NAME extra_sim3 COMMAND extra_sim3_test)
vslam_test(extra_mono_loop_geometry_test keyframe_mono_loop_geometry_test.cpp tiger_vslam_stereo)
add_test(NAME extra_mono_loop_geometry COMMAND extra_mono_loop_geometry_test)
vslam_test(extra_sim3_pose_graph_test keyframe_sim3_pose_graph_test.cpp tiger_vslam_stereo)
add_test(NAME extra_sim3_pose_graph COMMAND extra_sim3_pose_graph_test)
vslam_test(extra_sim3_segment_test keyframe_sim3_segment_correction_test.cpp tiger_vslam_stereo)
add_test(NAME extra_sim3_segment COMMAND extra_sim3_segment_test)
add_test(NAME extra_mono_initializer COMMAND extra_mono_initializer_test)
set_tests_properties(extra_mono_initializer PROPERTIES TIMEOUT 30)
vslam_test(extra_tracking_hook_test keyframe_tracking_hook_test.cpp tiger_vslam_stereo)
add_test(NAME extra_tracking_hook COMMAND extra_tracking_hook_test "${test_output}/tracking_hook")
vslam_test(extra_tracking_result_test keyframe_tracking_result_test.cpp tiger_vslam_stereo)
add_test(NAME extra_tracking_result COMMAND extra_tracking_result_test)
vslam_test(extra_observation_noise_optimizer_test keyframe_observation_noise_optimizer_test.cpp tiger_vslam_stereo)
add_test(NAME extra_observation_noise_optimizer COMMAND extra_observation_noise_optimizer_test)
vslam_test(extra_observation_noise_factors_test keyframe_observation_noise_factors_test.cpp tiger_vslam_stereo)
vslam_test(extra_landmark_quality_test keyframe_landmark_quality_test.cpp tiger_vslam_stereo)
add_test(NAME extra_landmark_quality COMMAND extra_landmark_quality_test)
vslam_test(extra_landmark_pipeline_test keyframe_landmark_pipeline_test.cpp tiger_vslam_stereo)
add_test(NAME extra_landmark_pipeline COMMAND extra_landmark_pipeline_test "${test_output}/landmark_pipeline")
vslam_test(extra_landmark_report_test keyframe_landmark_report_test.cpp tiger_vslam_stereo)
add_test(NAME extra_landmark_report COMMAND extra_landmark_report_test "${test_output}/landmark_report")
add_test(NAME extra_observation_noise_factors COMMAND extra_observation_noise_factors_test)
vslam_test(extra_observation_noise_test keyframe_observation_noise_test.cpp tiger_vslam_stereo)
add_test(NAME extra_observation_noise COMMAND extra_observation_noise_test)
vslam_test(extra_pipeline_config_test keyframe_pipeline_config_test.cpp tiger_vslam_stereo)
target_sources(extra_pipeline_config_test PRIVATE ../src/app/euroc_cli.cpp)
target_link_libraries(extra_pipeline_config_test PRIVATE tiger_vslam_runtime)
add_test(NAME extra_pipeline_config COMMAND extra_pipeline_config_test "${test_output}/raw_rejected_output")
vslam_test(extra_neighborhood_pipeline_test keyframe_neighborhood_pipeline_test.cpp tiger_vslam_runtime)
target_sources(extra_neighborhood_pipeline_test PRIVATE ../src/app/euroc_cli.cpp)
add_test(NAME extra_neighborhood_pipeline COMMAND extra_neighborhood_pipeline_test "${test_output}/neighborhood_pipeline")
set_tests_properties(extra_neighborhood_pipeline PROPERTIES TIMEOUT 180)
vslam_test(extra_raw_pipeline_test keyframe_raw_pipeline_test.cpp tiger_vslam_stereo)
add_test(NAME extra_raw_pipeline COMMAND extra_raw_pipeline_test "${test_output}/raw_pipeline")
vslam_test(extra_raw_input_test keyframe_raw_input_test.cpp tiger_vslam_stereo)
add_test(NAME extra_raw_input COMMAND extra_raw_input_test "${test_output}/raw_input")
vslam_test(extra_raw_frontend_test keyframe_raw_frontend_test.cpp tiger_vslam_stereo)
add_test(NAME extra_raw_frontend COMMAND extra_raw_frontend_test)
vslam_test(extra_exposure_temporal_test keyframe_exposure_temporal_test.cpp tiger_vslam_stereo)
add_test(NAME extra_exposure_temporal COMMAND extra_exposure_temporal_test)
vslam_test(extra_observation_contract_test keyframe_observation_contract_test.cpp tiger_vslam_stereo)
add_test(NAME extra_observation_contract COMMAND extra_observation_contract_test)
vslam_test(extra_model_factors_test keyframe_model_factors_test.cpp tiger_vslam_stereo)
add_test(NAME extra_model_factors COMMAND extra_model_factors_test)
vslam_test(extra_model_optimizer_test keyframe_model_optimizer_test.cpp tiger_vslam_stereo)
add_test(NAME extra_model_optimizer COMMAND extra_model_optimizer_test)
vslam_test(extra_image_geometry_test keyframe_image_geometry_test.cpp tiger_vslam_stereo)
add_test(NAME extra_image_geometry COMMAND extra_image_geometry_test)
vslam_test(extra_stereo_model_context_test keyframe_stereo_model_context_test.cpp tiger_vslam_stereo)
add_test(NAME extra_stereo_model_context COMMAND extra_stereo_model_context_test)
vslam_test(extra_fisheye_rig_test keyframe_fisheye_rig_test.cpp tiger_vslam_stereo)
add_test(NAME extra_fisheye_rig COMMAND extra_fisheye_rig_test)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(NAME extra_euroc_evaluation COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/euroc_evaluation_test.py")
add_test(NAME extra_vi_map_evaluation COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/vi_map_evaluation_test.py")
add_test(NAME extra_worldcode_evaluation COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/worldcode_evaluation_test.py")
add_test(NAME extra_worldcode_mocap COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/worldcode_mocap_test.py")
add_test(NAME extra_vins_mono_init COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/vins_mono_init_test.py")
add_test(NAME extra_vislam_completion COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/vislam_completion_test.py")
add_test(NAME extra_euroc_distance_evaluation COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/euroc_distance_evaluation_test.py")
add_test(NAME extra_map_quality_evaluation COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/map_quality_evaluation_test.py")
if(VSLAM_ENABLE_QT_GUI)
vslam_test(extra_raw_runtime_test keyframe_raw_runtime_test.cpp tiger_vslam_runtime)
add_test(NAME extra_raw_runtime COMMAND extra_raw_runtime_test "${test_output}/raw_runtime")
set_tests_properties(extra_raw_runtime PROPERTIES ENVIRONMENT "${qt_environment}" TIMEOUT 120)
vslam_test(extra_runtime_model_test keyframe_runtime_model_test.cpp tiger_vslam_runtime)
vslam_test(extra_gnss_ground_map_test gnss_ground_map_test.cpp tiger_vslam_runtime)
target_include_directories(extra_gnss_ground_map_test PRIVATE "${PROJECT_SOURCE_DIR}/src/visualization")
target_link_libraries(extra_gnss_ground_map_test PRIVATE Qt5::Network)
add_test(NAME extra_gnss_ground_map COMMAND extra_gnss_ground_map_test)
set_tests_properties(extra_gnss_ground_map PROPERTIES ENVIRONMENT "${qt_environment}" TIMEOUT 30)
add_test(NAME extra_runtime_model COMMAND extra_runtime_model_test "${test_output}/runtime_fixture")
set_tests_properties(extra_runtime_model PROPERTIES ENVIRONMENT "${qt_environment}" TIMEOUT 30)
vslam_test(extra_runtime_integration_test keyframe_runtime_integration_test.cpp tiger_vslam_runtime)
endif()
vslam_test(extra_frontend_telemetry_test keyframe_frontend_telemetry_test.cpp tiger_vslam_stereo)
add_test(NAME extra_frontend_telemetry COMMAND extra_frontend_telemetry_test)
vslam_test(extra_online_odometry_test keyframe_online_odometry_test.cpp tiger_vslam_stereo)
add_test(NAME extra_online_odometry COMMAND extra_online_odometry_test)
vslam_test(extra_temporal_cycle_test keyframe_temporal_cycle_test.cpp tiger_vslam_runtime)
target_sources(extra_temporal_cycle_test PRIVATE ../src/app/euroc_cli.cpp)
# Test-only deterministic anchor failure; normal estimator uses the real optimizer.
target_link_options(extra_temporal_cycle_test PRIVATE
  "-Wl,--wrap=_ZNK8keyframe15StereoOptimizer5TrackERNS_11StereoFrameERKSt6vectorINS_8LandmarkESaIS4_EEPNS_15PoseDiagnosticsE")
add_test(NAME extra_temporal_cycle COMMAND extra_temporal_cycle_test "${test_output}/cycle_invalid_replay")
add_test(NAME extra_frame_tracker_recovery COMMAND extra_temporal_cycle_test --tracking-contracts "${test_output}/tracker_recovery")
vslam_test(extra_stereo_test keyframe_stereo_test.cpp tiger_vslam_stereo)
vslam_test(extra_aliases_test keyframe_aliases_test.cpp tiger_vslam_stereo)
add_test(NAME extra_aliases COMMAND extra_aliases_test)
vslam_test(extra_indexed_fusion_test keyframe_indexed_fusion_test.cpp tiger_vslam_stereo)
add_test(NAME extra_indexed_fusion COMMAND extra_indexed_fusion_test)
vslam_test(extra_indexed_fusion_validation_test
  keyframe_indexed_fusion_validation_test.cpp tiger_vslam_stereo)
add_test(NAME extra_indexed_fusion_validation
  COMMAND extra_indexed_fusion_validation_test)
vslam_test(extra_stereo_support_test keyframe_support_test.cpp tiger_vslam_stereo)
vslam_test(extra_stereo_keyframe_test keyframe_keyframe_test.cpp tiger_vslam_stereo)
add_test(NAME extra_stereo_keyframe COMMAND extra_stereo_keyframe_test)
vslam_test(extra_stereo_seed_test keyframe_stereo_seed_test.cpp tiger_vslam_stereo)
add_test(NAME extra_stereo_seed COMMAND extra_stereo_seed_test)
vslam_test(extra_keyframe_policy_test keyframe_policy_test.cpp tiger_vslam_stereo)
add_test(NAME extra_keyframe_policy COMMAND extra_keyframe_policy_test)
add_test(NAME extra_stereo_support COMMAND extra_stereo_support_test
  "${test_output}/stereo_support.csv")
vslam_test(extra_loop_test keyframe_loop_test.cpp tiger_vslam_stereo)
add_test(NAME extra_historical_stereo_matching COMMAND extra_loop_test)
vslam_test(extra_pose_graph_test keyframe_pose_graph_test.cpp tiger_vslam_stereo)
add_test(NAME extra_pose_graph_core COMMAND extra_pose_graph_test)
vslam_test(extra_observation_store_test keyframe_observation_store_test.cpp tiger_vslam_stereo)
add_test(NAME extra_observation_store COMMAND extra_observation_store_test)
vslam_test(extra_observation_batch_test keyframe_observation_batch_test.cpp tiger_vslam_stereo Threads::Threads)
add_test(NAME extra_observation_batch COMMAND extra_observation_batch_test)
vslam_test(extra_canonical_observations_test
  keyframe_canonical_observations_test.cpp tiger_vslam_stereo)
target_sources(extra_canonical_observations_test PRIVATE
  keyframe_canonical_fusion_test.cpp)
add_test(NAME extra_canonical_observations
  COMMAND extra_canonical_observations_test)
vslam_test(extra_map_coordinates_test keyframe_map_coordinates_test.cpp tiger_vslam_stereo)
add_test(NAME extra_map_coordinates COMMAND extra_map_coordinates_test)
vslam_test(extra_geometry_cache_test keyframe_geometry_cache_test.cpp tiger_vslam_stereo)
add_test(NAME extra_geometry_cache COMMAND extra_geometry_cache_test)
vslam_test(extra_geometry_cache_validation_test keyframe_geometry_cache_validation_test.cpp tiger_vslam_stereo)
add_test(NAME extra_geometry_cache_validation COMMAND extra_geometry_cache_validation_test)
vslam_test(extra_geometry_tracking_test keyframe_geometry_tracking_test.cpp tiger_vslam_stereo)
add_test(NAME extra_geometry_tracking COMMAND extra_geometry_tracking_test)
vslam_test(extra_geometry_store_test keyframe_geometry_store_test.cpp tiger_vslam_stereo)
add_test(NAME extra_geometry_store COMMAND extra_geometry_store_test)
vslam_test(extra_geometry_source_test keyframe_geometry_source_test.cpp tiger_vslam_stereo)
add_test(NAME extra_geometry_source COMMAND extra_geometry_source_test)
vslam_test(extra_prepared_map_write_test keyframe_prepared_map_write_test.cpp tiger_vslam_stereo Threads::Threads)
add_test(NAME extra_prepared_map_write COMMAND extra_prepared_map_write_test)
vslam_test(extra_prepared_map_write_failure_test keyframe_prepared_map_write_failure_test.cpp tiger_vslam_stereo Threads::Threads)
add_test(NAME extra_prepared_map_write_failure COMMAND extra_prepared_map_write_failure_test)
vslam_test(extra_prepared_map_write_lifetime_test keyframe_prepared_map_write_lifetime_test.cpp tiger_vslam_stereo Threads::Threads)
add_test(NAME extra_prepared_map_write_lifetime COMMAND extra_prepared_map_write_lifetime_test)
vslam_test(extra_geometry_pending_test keyframe_geometry_pending_test.cpp tiger_vslam_stereo)
add_test(NAME extra_geometry_pending COMMAND extra_geometry_pending_test)
vslam_test(extra_geometry_pending_tracking_test keyframe_geometry_pending_tracking_test.cpp tiger_vslam_stereo)
add_test(NAME extra_geometry_pending_tracking COMMAND extra_geometry_pending_tracking_test)
vslam_test(extra_tail_anchor_index_test keyframe_tail_anchor_index_test.cpp tiger_vslam_stereo)
add_test(NAME extra_tail_anchor_index COMMAND extra_tail_anchor_index_test)
vslam_test(extra_place_index_test keyframe_place_index_test.cpp tiger_vslam_stereo)
add_test(NAME extra_place_index COMMAND extra_place_index_test)
vslam_test(extra_global_loop_features_test
  keyframe_global_loop_features_test.cpp tiger_vslam_stereo)
add_test(NAME extra_global_loop_features COMMAND extra_global_loop_features_test)
vslam_test(extra_global_geometry_test
  keyframe_global_geometry_test.cpp tiger_vslam_stereo)
add_test(NAME extra_global_geometry COMMAND extra_global_geometry_test)
vslam_test(extra_final_loop_detection_test
  keyframe_final_loop_detection_test.cpp tiger_vslam_stereo)
add_test(NAME extra_final_loop_detection COMMAND extra_final_loop_detection_test)
vslam_test(extra_final_loop_optimization_test
  keyframe_final_loop_optimization_test.cpp tiger_vslam_stereo)
add_test(NAME extra_final_loop_optimization COMMAND extra_final_loop_optimization_test)
vslam_test(extra_async_pipeline_startup_test
  keyframe_async_pipeline_startup_test.cpp tiger_vslam_stereo)
add_test(NAME extra_async_pipeline_startup COMMAND extra_async_pipeline_startup_test
  "${test_output}/async_pipeline_startup" "${VSLAM_EUROC_MAV0_DIR}"
  "${VSLAM_LOOP_TEST_VOCABULARY}")
set_tests_properties(extra_async_pipeline_startup PROPERTIES TIMEOUT 300)
if(fbow_FOUND)
  set(loop_test_environment "KEYFRAME_EXPECT_FBOW=1")
else()
  set(loop_test_environment "KEYFRAME_EXPECT_FBOW=0")
endif()
if(VSLAM_LOOP_TEST_VOCABULARY)
  list(APPEND loop_test_environment
    "KEYFRAME_LOOP_TEST_VOCABULARY=${VSLAM_LOOP_TEST_VOCABULARY}")
endif()
set_tests_properties(extra_place_index PROPERTIES
  ENVIRONMENT "${loop_test_environment}")
vslam_test(extra_async_loop_worker_test keyframe_async_loop_worker_test.cpp tiger_vslam_stereo)
add_test(NAME extra_async_loop_worker COMMAND extra_async_loop_worker_test)
vslam_test(extra_async_loop_correction_test keyframe_async_loop_correction_test.cpp tiger_vslam_stereo)
add_test(NAME extra_async_loop_correction COMMAND extra_async_loop_correction_test)
vslam_test(extra_async_loop_correction_gauge_test keyframe_async_loop_correction_gauge_test.cpp tiger_vslam_stereo)
add_test(NAME extra_async_loop_correction_gauge COMMAND extra_async_loop_correction_gauge_test)
vslam_test(extra_online_worker_test keyframe_online_worker_test.cpp Threads::Threads)
add_test(NAME extra_online_worker COMMAND extra_online_worker_test)
set_tests_properties(extra_online_worker PROPERTIES TIMEOUT 10)
vslam_test(extra_metric_loop_geometry_test keyframe_metric_loop_geometry_test.cpp tiger_vslam_stereo)
add_test(NAME extra_metric_loop_geometry COMMAND extra_metric_loop_geometry_test)
vslam_test(extra_vi_map_test vi_map_test.cpp tiger_vslam_stereo)
add_test(NAME extra_vi_map COMMAND extra_vi_map_test)
vslam_test(extra_metric_loop_test keyframe_metric_loop_test.cpp tiger_vslam_stereo)
add_test(NAME extra_metric_loop COMMAND extra_metric_loop_test)
vslam_test(extra_async_loop_graph_test keyframe_async_loop_graph_test.cpp tiger_vslam_stereo)
add_test(NAME extra_async_loop_graph COMMAND extra_async_loop_graph_test)
vslam_test(extra_async_loop_integration_test
  keyframe_async_loop_integration_test.cpp tiger_vslam_stereo)
target_sources(extra_async_loop_integration_test PRIVATE
  ../src/app/euroc_cli.cpp)
target_link_libraries(extra_async_loop_integration_test PRIVATE tiger_vslam_runtime)
add_test(NAME extra_async_loop_integration COMMAND extra_async_loop_integration_test
  "${test_output}/async_loop_integration")
vslam_test(extra_map_export_test keyframe_map_export_test.cpp tiger_vslam_stereo)
add_test(NAME extra_map_export COMMAND extra_map_export_test)
vslam_test(extra_imu_test keyframe_imu_test.cpp tiger_vslam_stereo)
add_test(NAME extra_imu_preintegration COMMAND extra_imu_test)
vslam_test(extra_gyro_response_test keyframe_gyro_response_test.cpp tiger_vslam_stereo)
add_test(NAME extra_gyro_response COMMAND extra_gyro_response_test)
add_test(NAME extra_vislam_repeats COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/compare_vislam_repeats_test.py")
add_test(NAME extra_vislam_runtime_report COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/vislam_runtime_report_test.py")
add_test(NAME extra_vislam_rtk COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/evaluate_rtk_vislam_test.py")
add_test(NAME extra_tumvi_adapter COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/prepare_tumvi_mav0_test.py")
add_test(NAME extra_kitti_vio_adapter COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/prepare_kitti_vio_test.py")
add_test(NAME extra_vins_mono_adapter COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/prepare_vins_mono_test.py")
if(VSLAM_ENABLE_FBOW)
  set_tests_properties(extra_vins_mono_adapter PROPERTIES
    ENVIRONMENT "TIGER_VSLAM_BIN=$<TARGET_FILE:tiger_vslam>")
endif()
add_test(NAME extra_gnss_map_adapter COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/gnss_map_test.py")
add_test(NAME extra_worldcode_adapter COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/prepare_worldcode_test.py")
add_test(NAME extra_worldcode_stereo COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/worldcode_stereo_test.py")
add_test(NAME extra_imu_axes COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/imu_axes_test.py")
vslam_test(extra_vislam_projection_test keyframe_vislam_projection_test.cpp tiger_vslam_stereo)
add_test(NAME extra_vislam_projection COMMAND extra_vislam_projection_test)
vslam_test(extra_gnss_test gnss_navigation_test.cpp tiger_vslam_stereo)
target_include_directories(extra_gnss_test PRIVATE "${PROJECT_SOURCE_DIR}/src/optimization")
add_test(NAME extra_gnss COMMAND extra_gnss_test)
add_test(NAME extra_gnss_replay COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/gnss_replay_test.py" $<TARGET_FILE:tiger_gnss_replay>)
if(VSLAM_ENABLE_ROS)
  add_test(NAME extra_gnss_ros COMMAND ${PYTHON_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/gnss_ros_test.py" $<TARGET_FILE:tiger_gnss_ros>)
  set_tests_properties(extra_gnss_ros PROPERTIES TIMEOUT 30)
endif()
vslam_test(extra_vislam_test keyframe_vislam_test.cpp tiger_vslam_stereo)
vslam_test(extra_mono_rest_start_test mono_rest_start_test.cpp tiger_vslam_stereo)
add_test(NAME extra_mono_rest_start COMMAND extra_mono_rest_start_test "${test_output}/mono_rest")
vslam_test(extra_ground_flow_test ground_flow_test.cpp tiger_vslam_stereo)
add_test(NAME extra_ground_flow COMMAND extra_ground_flow_test "${test_output}/ground_flow")
vslam_test(extra_vehicle_vislam_test vehicle_vislam_test.cpp tiger_vslam_stereo)
if(VSLAM_ENABLE_FBOW)
  add_test(NAME extra_vehicle_vislam COMMAND extra_vehicle_vislam_test "${test_output}/vehicle_vi"
    "${PROJECT_SOURCE_DIR}/data/vocabulary/orb_vocab.fbow")
else()
  add_test(NAME extra_vehicle_vislam COMMAND extra_vehicle_vislam_test "${test_output}/vehicle_vi")
endif()
target_sources(extra_vislam_test PRIVATE vislam_window_test.cpp)
add_test(NAME extra_vislam COMMAND extra_vislam_test "${test_output}/vislam")
if(VSLAM_ENABLE_FBOW)
  add_test(NAME extra_gnss_cli COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/gnss_cli_test.py" $<TARGET_FILE:tiger_vslam> "${VSLAM_ENABLE_QT_GUI}")
  add_test(NAME extra_gnss_joint_pipeline COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/gnss_joint_pipeline_test.py"
    $<TARGET_FILE:tiger_vslam> "${PROJECT_SOURCE_DIR}/data/demo/euroc_mh01/mav0")
  set_tests_properties(extra_gnss_joint_pipeline PROPERTIES TIMEOUT 180)
  set(accuracy_check_options --monocular --check-config)
  if(VSLAM_ENABLE_QT_GUI)
    list(APPEND accuracy_check_options --gui)
  endif()
  add_test(NAME extra_vislam_accuracy_config COMMAND ${CMAKE_COMMAND} -E env
    "TIGER_VSLAM_BIN=$<TARGET_FILE:tiger_vslam>"
    "${PROJECT_SOURCE_DIR}/scripts/run_vislam_accuracy.sh" ${accuracy_check_options}
    "${PROJECT_SOURCE_DIR}/data/demo/euroc_mh01/mav0" "${test_output}/config_only")
  set_tests_properties(extra_vislam_accuracy_config PROPERTIES
    PASS_REGULAR_EXPRESSION "multiview_odometry=true imu_solver=multiview")
  add_test(NAME extra_kitti00_vio_config COMMAND ${CMAKE_COMMAND} -E env
    "TIGER_VSLAM_BIN=$<TARGET_FILE:tiger_vslam>"
    "${PROJECT_SOURCE_DIR}/scripts/run_vislam_accuracy.sh" --kitti00-vio --check-config
    "${PROJECT_SOURCE_DIR}/data/adapters/kitti00/mav0" "${test_output}/config_only")
  set_tests_properties(extra_kitti00_vio_config PROPERTIES
    PASS_REGULAR_EXPRESSION "camera=mono image_mode=rectified multiview_odometry=false imu_solver=off loop_model=off async_history=false")
  add_test(NAME extra_vehicle_config COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/vehicle_cli_test.py" $<TARGET_FILE:tiger_vslam>)
  add_test(NAME extra_worldcode_vio_config COMMAND ${CMAKE_COMMAND} -E env
    "TIGER_VSLAM_BIN=$<TARGET_FILE:tiger_vslam>"
    "${PROJECT_SOURCE_DIR}/scripts/run_vislam_accuracy.sh" --monocular --check-config
    --worldcode --track-outliers "${PROJECT_SOURCE_DIR}/data/adapters/tumvi_corridor4/mav0"
    "${test_output}/config_only")
  set_tests_properties(extra_worldcode_vio_config PROPERTIES
    PASS_REGULAR_EXPRESSION "rolling_shutter=true track_ray_check=true image_rate_hz=20 track_outliers=true")
  foreach(model 4dof se3)
    add_test(NAME extra_vi_compare_${model} COMMAND tiger_vslam
      --euroc-dir "${PROJECT_SOURCE_DIR}/data/demo/euroc_mh01/mav0"
      --monocular --config "${PROJECT_SOURCE_DIR}/config/vislam-accuracy-mono.yaml"
      --history-mode async --loop-model ${model} --compare-loop-models --check-config)
    set_tests_properties(extra_vi_compare_${model} PROPERTIES
      PASS_REGULAR_EXPRESSION "loop_model=${model} async_history=true compare_loop_models=true")
  endforeach()
  add_test(NAME extra_online_vislam COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/online_vislam_test.py"
    $<TARGET_FILE:tiger_vslam> "${PROJECT_SOURCE_DIR}/data/demo/euroc_mh01/mav0")
  add_test(NAME extra_fisheye_vislam COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/fisheye_vislam_test.py" $<TARGET_FILE:tiger_vslam>)
endif()
vslam_test(extra_direct_test keyframe_direct_test.cpp tiger_vslam_stereo)
add_test(NAME extra_photometric_bundle COMMAND extra_direct_test)
vslam_test(extra_camera_abstraction_test keyframe_camera_abstraction_test.cpp tiger_vslam_stereo)
add_test(NAME extra_camera_abstraction COMMAND extra_camera_abstraction_test)
vslam_test(extra_fisheye_model_test keyframe_fisheye_model_test.cpp tiger_vslam_stereo)
add_test(NAME extra_fisheye_model COMMAND extra_fisheye_model_test)
vslam_test(extra_calibration_test keyframe_calibration_test.cpp tiger_vslam_stereo)
add_test(NAME extra_camera_models COMMAND extra_calibration_test "${test_output}/camera_models")
add_test(NAME extra_gyro_calibration COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/gyro_calibration_test.py")
set_tests_properties(extra_gyro_calibration PROPERTIES TIMEOUT 120)
add_test(NAME extra_stereo_geometry COMMAND extra_stereo_test "${PROJECT_SOURCE_DIR}/tests/data/keyframe_refinement.txt")
if(VSLAM_TUMVI_ROOM1_MAV0_DIR)
  add_test(NAME extra_fisheye_monocular_slow_start COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/fisheye_vislam_dataset_test.py"
    $<TARGET_FILE:tiger_vslam> "${VSLAM_TUMVI_ROOM1_MAV0_DIR}" --slow-start)
  set_tests_properties(extra_fisheye_monocular_slow_start PROPERTIES TIMEOUT 240 LABELS dataset)
endif()
if(VSLAM_TUMVI_MAV0_DIR)
  add_test(NAME extra_fisheye_stereo_vislam COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/fisheye_vislam_dataset_test.py"
    $<TARGET_FILE:tiger_vslam> "${VSLAM_TUMVI_MAV0_DIR}" --stereo)
  set_tests_properties(extra_fisheye_stereo_vislam PROPERTIES TIMEOUT 240 LABELS dataset)
  add_test(NAME extra_fisheye_monocular_vislam COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/fisheye_vislam_dataset_test.py"
    $<TARGET_FILE:tiger_vslam> "${VSLAM_TUMVI_MAV0_DIR}")
  set_tests_properties(extra_fisheye_monocular_vislam PROPERTIES TIMEOUT 240 LABELS dataset)
  add_test(NAME extra_fisheye_monocular_online_loop COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/monocular_online_loop_test.py"
    $<TARGET_FILE:tiger_vslam> "${VSLAM_TUMVI_MAV0_DIR}" raw)
  set_tests_properties(extra_fisheye_monocular_online_loop PROPERTIES
    TIMEOUT 900 LABELS dataset)
endif()
if(VSLAM_EUROC_MAV0_DIR)
  add_test(NAME extra_vi_map_session COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/vi_map_session_test.py"
    $<TARGET_FILE:tiger_vslam> "${VSLAM_EUROC_MAV0_DIR}")
  set_tests_properties(extra_vi_map_session PROPERTIES TIMEOUT 240 LABELS dataset)
  if(VSLAM_ENABLE_FBOW)
    add_test(NAME extra_async_vislam COMMAND ${Python3_EXECUTABLE}
      "${PROJECT_SOURCE_DIR}/tests/async_vislam_test.py"
      $<TARGET_FILE:tiger_vslam> "${VSLAM_EUROC_MAV0_DIR}")
    set_tests_properties(extra_async_vislam PROPERTIES TIMEOUT 90 LABELS dataset)
  endif()
  add_test(NAME extra_monocular_pipeline COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/monocular_pipeline_test.py"
    $<TARGET_FILE:tiger_vslam> "${VSLAM_EUROC_MAV0_DIR}")
  set_tests_properties(extra_monocular_pipeline PROPERTIES TIMEOUT 180 LABELS dataset)
  add_test(NAME extra_monocular_vislam COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/monocular_vislam_test.py"
    $<TARGET_FILE:tiger_vslam> "${VSLAM_EUROC_MAV0_DIR}")
  set_tests_properties(extra_monocular_vislam PROPERTIES TIMEOUT 180 LABELS dataset)
  add_test(NAME extra_monocular_online_loop COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/monocular_online_loop_test.py"
    $<TARGET_FILE:tiger_vslam> "${VSLAM_EUROC_MAV0_DIR}")
  set_tests_properties(extra_monocular_online_loop PROPERTIES TIMEOUT 900 LABELS dataset)
  add_test(NAME extra_temporal_cycle_pipeline COMMAND extra_temporal_cycle_test
    "${test_output}/cycle_pipeline_invalid_replay" "${VSLAM_EUROC_MAV0_DIR}" "${test_output}/cycle_pipeline")
  set_tests_properties(extra_temporal_cycle_pipeline PROPERTIES TIMEOUT 120 LABELS dataset)
  add_test(NAME extra_inertial_reference_isolation COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/keyframe_inertial_isolation_test.py"
    $<TARGET_FILE:tiger_vslam> "${VSLAM_EUROC_MAV0_DIR}"
    "${test_output}/inertial_isolation")
  set_tests_properties(extra_inertial_reference_isolation PROPERTIES TIMEOUT 180 LABELS dataset)
  add_test(NAME extra_inertial_coarse_reference_isolation COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/keyframe_inertial_isolation_test.py"
    $<TARGET_FILE:tiger_vslam> "${VSLAM_EUROC_MAV0_DIR}"
    "${test_output}/inertial_coarse_isolation" "10")
  set_tests_properties(extra_inertial_coarse_reference_isolation PROPERTIES TIMEOUT 180 LABELS dataset)
  add_test(NAME extra_inertial_initialized_reference_isolation COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/keyframe_inertial_isolation_test.py"
    $<TARGET_FILE:tiger_vslam> "${VSLAM_EUROC_MAV0_DIR}"
    "${test_output}/inertial_initialized_isolation" "10" "--imu-init" "--imu-stationary")
  set_tests_properties(extra_inertial_initialized_reference_isolation PROPERTIES TIMEOUT 180 LABELS dataset)
  if(VSLAM_ENABLE_QT_GUI)
  add_test(NAME extra_runtime_controls COMMAND extra_runtime_integration_test
    "${VSLAM_EUROC_MAV0_DIR}" "${test_output}/runtime_controls" 80)
  set_tests_properties(extra_runtime_controls PROPERTIES ENVIRONMENT "${qt_environment}" TIMEOUT 180 LABELS dataset
    FIXTURES_SETUP runtime_controls)
  add_test(NAME extra_runtime_evaluation COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/keyframe_runtime_evaluation_test.py"
    "${VSLAM_EUROC_MAV0_DIR}" "${test_output}/runtime_controls/gui")
  set_tests_properties(extra_runtime_evaluation PROPERTIES FIXTURES_REQUIRED runtime_controls LABELS dataset)
  endif()
  add_test(NAME extra_euroc_full_sequence COMMAND tiger_vslam
    --euroc-dir "${VSLAM_EUROC_MAV0_DIR}" --output "${test_output}/mh01_full" --no-gui)
  set_tests_properties(extra_euroc_full_sequence PROPERTIES
    FIXTURES_SETUP euroc_full_sequence TIMEOUT 1800 LABELS dataset)
  add_test(NAME extra_euroc_acceptance COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/scripts/evaluate_euroc.py" "${VSLAM_EUROC_MAV0_DIR}"
    "${test_output}/mh01_full/trajectory.csv" --output "${test_output}/mh01_full/evaluation.json")
  set_tests_properties(extra_euroc_acceptance PROPERTIES
    FIXTURES_REQUIRED euroc_full_sequence LABELS dataset)
endif()

if(VSLAM_ENABLE_LEGACY)
add_executable(keyframe_simulation_fixture
  support/01_parallax_observation_characteristics/01_geometry.cpp
  support/01_parallax_observation_characteristics/01_scene.cpp
  support/01_parallax_observation_characteristics/01_parallax_observation_characteristics.cpp
  support/01_parallax_observation_characteristics/01_viewer.cpp)
target_include_directories(keyframe_simulation_fixture PRIVATE support)
target_link_libraries(keyframe_simulation_fixture PRIVATE tiger_vslam_geometry_viewer)
add_test(NAME extra_generate_simulation COMMAND keyframe_simulation_fixture
  "${test_output}/01_simulation" --no-gui --with-pair)
set_tests_properties(extra_generate_simulation PROPERTIES FIXTURES_SETUP simulation_data TIMEOUT 30)
add_test(NAME extra_keyframe_headless COMMAND tiger_vslam
  "${test_output}/01_simulation" "${test_output}/extra_keyframe" --no-gui)
set_tests_properties(extra_keyframe_headless PROPERTIES FIXTURES_REQUIRED simulation_data TIMEOUT 120)

endif()

vslam_test(tiger_stereo_file_input_test stereo_file_input_test.cpp tiger_vslam_stereo)
add_test(NAME tiger_stereo_file_input COMMAND tiger_stereo_file_input_test
  "${test_output}/stereo_file_input")

vslam_test(auxiliary_tracks_test auxiliary_tracks_test.cpp tiger_vslam_stereo)
add_test(NAME auxiliary_tracks COMMAND auxiliary_tracks_test "${test_output}/auxiliary_tracks")
add_test(NAME auxiliary_evaluation COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/auxiliary_evaluation_test.py")
add_test(NAME sentinel_consensus COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/sentinel_consensus_test.py")
add_test(NAME stereo_recovery COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/stereo_recovery_test.py")
add_test(NAME rolling_rig COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/rolling_rig_test.py")
add_test(NAME online_rig COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/online_rig_test.py")
add_test(NAME rig_calibration COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/rig_calibration_test.py")

# The bundled vocabulary resolves relative to the top-level build directory.
get_property(all_tests DIRECTORY PROPERTY TESTS)
set_tests_properties(${all_tests} PROPERTIES WORKING_DIRECTORY "${PROJECT_BINARY_DIR}")
