"""Wall-clock timing, sensor time and repeated graph solves stay separate."""
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from vislam_runtime_report import display_report, report


def save(root, name, rows):
    with (root / (name + ".csv")).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)


display = [dict(frame=i, posted_ns=t, painted_ns=t + 15000000, queue_ms=1,
                prepare_ms=2, gui_ms=12, paint_ms=3)
           for i, t in [(4, 0), (6, 100000000)]]
timeline = [dict(frame=i) for i in (4, 5, 6)]
paints = display_report(display, timeline)
assert paints["painted"] == 2 and paints["skipped"] == 1
assert paints["painted_hz"] == 10 and paints["delivery_to_paint_ms"]["p95"] == 15
try:
    display_report([display[0], display[0]], timeline)
except ValueError:
    pass
else:
    raise AssertionError("Repainting one image must not inflate the refresh rate")


with TemporaryDirectory() as tmp:
    root = Path(tmp)
    save(root, "frontend_timeline", [
        ["frame", "before_frame_ms", "frame_start_ms", "image_ready_ms",
         "published_ms", "next_ready_ms"],
        [4, 0, 0, 1, 30, 30], [5, 30, 50, 51, 75, 75],
        [6, 75, 90, 91, 1390, 1390]])
    save(root, "frontend_stages", [
        ["frame", "frontend_total_ms", "relocalization_ms", "pose_ms"],
        [4, 30, 0, 2], [5, 25, 9, 1], [6, 1300, 1280, 3]])
    save(root, "display_timing", [list(display[0]), *[list(r.values()) for r in display]])
    result = report(root)
    # Match by frame ID, even if the GUI skipped the first recovery frame.
    peak = result["slowest_frontend_frame"]
    assert peak["frame"] == 6 and peak["frontend_total_ms"] == 1300
    assert peak["relocalization_ms"] == 1280 and peak["delivery_to_paint_ms"] == 15
    assert peak["paint_interval_ms"] == 100
    first = result["first_relocalization"]
    assert first["frame"] == 5 and first["relocalization_ms"] == 9
    assert "delivery_to_paint_ms" not in first


with TemporaryDirectory() as tmp:
    root = Path(tmp)
    save(root, "frontend_timeline", [
        ["frame", "before_frame_ms", "frame_start_ms", "image_ready_ms",
         "published_ms", "next_ready_ms"],
        [4, 0, 0, 1, 30, 30], [5, 30, 50, 51, 550, 550],
        [6, 550, 550, 552, 1051, 1051]])
    save(root, "frontend_stages", [
        ["frame", "frontend_total_ms"], [4, 30], [5, 500], [6, 501]])
    result = report(root)
    assert result["frames"] == 3 and result["over_500_ms"] == 1
    assert result["slowest_frontend_frame"] == {"frame": 6, "frontend_total_ms": 501}
    assert "first_relocalization" not in result
    assert result["frontend_90pct_within_50_ms"] is False
    assert "gnss" not in result and "runtime_global_evaluation" not in result
    assert "tracking_snapshot" not in result
    save(root, "frontend_waits", [["frame", "snapshot_ms"], [4, 1], [5, 2], [6, 3]])
    save(root, "tracking_snapshots", [
        ["frame", "retry", "keyframes", "points", "copied_observations",
         "retained_observations", "frame_ids"],
        [4, 0, 1, 45, 63, 74, "2 3 1"], [4, 1, 1, 45, 74, 74, "2 3 1"],
        [5, 0, 2, 55, 61, 96, "3 4 2 1"], [6, 0, 2, 57, 62, 99, "4 5 3 2"]])
    snapshot = report(root)["tracking_snapshot"]
    assert snapshot["initial_wait_ms"]["p50"] == 2.
    assert snapshot["requests"] == 3 and snapshot["retries"] == 1
    assert snapshot["frames"]["max"] == 4 and snapshot["points"]["max"] == 57
    assert snapshot["copied_observations"]["max"] == 63
    assert snapshot["retained_observations"]["max"] == 99
    assert "selection" not in snapshot
    save(root, "tracking_snapshots", [
        ["frame", "retry", "keyframes", "points", "copied_observations",
         "retained_observations", "frame_ids", "fixed_frames", "baseline_frames",
         "covisible_frames", "spatial_frames", "temporal_frames", "candidate_frames",
         "candidate_observations", "outside_recent", "oldest_outside_s"],
        [9, 0, 3, 50, 30, 80, "7 8 6 3 2", 2, 0, 1, 2, 0, 6, 180, 2, 4.5],
        [9, 1, 3, 50, 80, 80, "7 8 6 3 2", 2, 0, 1, 2, 0, 6, 180, 2, 4.5],
        [10, 0, 3, 45, 31, 73, "8 9 5 7 6", 2, 1, 0, 0, 2, 7, 210, 0, 0]])
    selected = report(root)["tracking_snapshot"]["selection"]
    assert selected["changed_sets"] == 1 and selected["ranked_snapshots"] == 2
    assert selected["outside_recent"] == 2 and selected["oldest_outside_s"] == 4.5
    assert selected["baseline_frames"] == 1 and selected["spatial_frames"] == 2
    assert selected["candidate_observations"]["max"] == 210
    assert "mono_map_matching" not in report(root)
    save(root, "tracking_budget", [
        ["frame", "flow_tracked", "map_patch_attempts", "map_patch_matches",
         "map_patch_inliers", "mature_candidates", "mature_attempts", "mature_matches",
         "mature_inliers", "anchor_attempts", "anchor_aligned", "anchor_inliers"],
        [4, 75, 11, 4, 2, 55, 30, 3, 2, 48, 17, 16],
        [5, 24, 5, 3, 0, 2, 2, 1, 1, 0, 0, 0],
        [6, 65, 3, 2, 1, 0, 0, 0, 0, 45, 20, 20]])
    matches = report(root)["mono_map_matching"]
    assert matches["mature_inliers"] == 3 and matches["mature_inlier_frames"] == 2
    assert matches["mature_inliers_flow_ge_60"] == 2 and matches["map_patch_inliers"] == 3
    assert matches["anchor_inliers"] == 36 and matches["anchor_aligned"] == 37
    assert "anchor_current_pixels" not in matches
    save(root, "vislam", [
        ["status", "anchor_current_pixels", "mature_current_pixels"],
        ["fused", 7, 1], ["solver_rejected", 2, 1], ["fused", 6, 0]])
    used = report(root)["mono_map_matching"]
    assert used["anchor_current_pixels"] == 13 and used["mature_current_pixels"] == 1
    assert used["fused_frames"] == 2
    (root / "gnss_summary.json").write_text(json.dumps(
        dict(mode="fix", aligned=True, poses=2, coasting=1, origin_lla=[1., 2., 3.])))
    (root / "runtime_evaluation.json").write_text(json.dumps(
        dict(online_body={"ate_cm": 300.}, global_body={"ate_cm": 40.})))
    status = report(root)
    assert status["runtime_evaluation"]["ate_cm"] == 300.
    assert status["runtime_global_evaluation"]["ate_cm"] == 40.
    assert status["gnss"] == dict(mode="fix", aligned=True, poses=2, coasting=1)
    (root / "runtime_evaluation.json").write_text(json.dumps(
        dict(online_body={"ate_cm": 81.}, vi_global_body={"ate_cm": 65.},
             rtk_position_reference=True, live_vi_map=False, ate_cm=39.)))
    (root / "run.json").write_text(json.dumps(
        dict(vi_final_policy="auto", vi_final_executed=True,
             vi_final_ground_height_m=.98, vi_revisits=False)))
    vi = report(root)
    assert vi["runtime_vi_global_evaluation"]["ate_cm"] == 65.
    assert vi["runtime_evaluation"]["ate_cm"] == 81.
    assert "runtime_global_evaluation" not in vi
    assert vi["rtk_position_reference"] and vi["runtime_map_ate_cm"] == 39.
    assert vi["vi_final_policy"] == "auto" and vi["vi_final_executed"]
    assert vi["vi_final_ground_height_m"] == .98 and not vi["vi_revisits"]
    assert result["publish_interval_ms"]["max"] == 520
    assert result["frontend_ms"]["max"] == 501
    assert "imu" not in result and "wide_revisit" not in result
    # A slow fish-eye patch search neither extends the exposure time nor
    # counts as a slow solver iteration on an otherwise idle system.
    save(root, "metric_revisits", [
        ["frame", "segment", "status", "queue_ms", "search_ms", "dropped"],
        [3, 0, "searched", 4.5, 610, 0], [4, 0, "confirmed", 6.2, 200, 1]])
    pending = report(root)
    wide = pending["wide_revisit"]
    assert wide["confirmed"] == 1 and wide["dropped"] == 1
    assert wide["search_ms"]["max"] == 610 and wide["queue_ms"]["max"] == 6.2
    assert pending["over_500_ms"] == 1 and "solver" not in pending
    save(root, "imu_odometry", [
        ["timestamp_ns", "last_update_ns", "segment", "published_steady_ns"],
        [5000000, 0, 1, 1000000], [10000000, 0, 1, 6000000],
        [25000000, 25000000, 2, 36000000]])
    save(root, "metric_loops", [
        ["segment", "status", "nodes", "edges", "graph_ms", "work_ms", "queue_ms"],
        [1, "no_candidate", 1, 0, 0, 5, 1], [1, "accepted", 2, 3, 9, 12, 0],
        [1, "refit", 3, 4, 8, 11, 1], [2, "no_candidate", 1, 0, 0, 6, 0]])
    stats = report(root)
    assert stats["imu"]["mean_hz"] == 200.
    assert stats["loops"]["accepted"] == 1 and stats["loops"]["refit"] == 1
    save(root, "metric_loop_updates", [
        ["frame", "source", "kind", "latency_ms", "shift_m"],
        [11, 10, "loop", 80, 5.4], [15, 12, "refit", 240, 5.1]])
    body = ["timestamp_ns", "odom_from_body_tx", "odom_from_body_ty", "odom_from_body_tz"]
    save(root, "metric_loop_raw", [body, [100, 1, 0, 0], [110, 2, 0, 0], [150, 3, 0, 0]])
    save(root, "online_poses", [
        ["frame", *body], [9, 90, 9, 9, 9], [10, 100, 1, 0, 0],
        [11, 110, 2, 0, .02], [15, 150, 3, .3, .4]])
    loop = report(root)["loops"]
    assert loop["applied"] == 2 and loop["applied_by_kind"] == {"loop": 1, "refit": 1}
    assert loop["loop_latency_ms"]["p50"] == 80
    shift = loop["online_correction"]
    assert shift["matched"] == 3 and shift["first_changed_frame"] == 11
    assert shift["first_shift_m"] == .02 and shift["last_shift_m"] == .5
    assert "first_loop" not in shift
    # Rotate the 2 m IMU centre around z by 180 degrees and translate it
    # by 1 m. Neither the transform translation nor shift_m is the target.
    save(root, "metric_loop_updates", [
        ["frame", "timestamp_ns", "source", "reference", "kind", "latency_ms", "shift_m",
         "tx", "ty", "tz", "qx", "qy", "qz", "qw"],
        [11, 110, 10, 2, "loop", 80, 5.4, 1, 0, 0, 0, 0, 1, 0],
        [15, 150, 12, 2, "refit", 240, 5.1, 0, 0, 0, 0, 0, 0, 1]])
    (root / "run.json").write_text('{"mode":"monocular"}')
    first = report(root)["loops"]["online_correction"]["first_loop"]
    assert first["source"] == 10 and first["reference"] == 2 and first["frame"] == 11
    assert first["constraint_shift_m"] == 5.4 and first["target_shift_m"] == 3.
    assert first["published_shift_m"] == .02
    (root / "run.json").write_text('{"mode":"stereo","multiview_odometry":false}')
    assert "first_loop" not in report(root)["loops"]["online_correction"]
    # Signed clock delta matters. Include releases between IMU packets,
    # use the time offset, never interpolate across segment boundaries.
    save(root, "frontend_timeline", [
        ["frame", "before_frame_ms", "frame_start_ms", "image_ready_ms",
         "published_ms", "next_ready_ms", "timestamp_ns", "published_steady_ns"],
        [4, 0, 0, 1, 30, 30, 4000000, 1030000000],
        [5, 30, 50, 51, 550, 550, 6500000, 1550000000],
        [6, 550, 550, 552, 1051, 1051, 14000000, 2051000000]])
    save(root, "vislam", [
        ["timestamp_ns", "offset_ns"], [4000000, 1000000],
        [6500000, 1000000], [14000000, 1000000]])
    save(root, "imu_odometry", [
        ["timestamp_ns", "last_update_ns", "segment", "scheduled_steady_ns",
         "received_steady_ns", "published_steady_ns", "record_steady_ns"],
        [5000000, 0, 1, 1000000000, 1000000010, 1000000020, 1000000030],
        [10000000, 0, 1, 1005000000, 1005000010, 1005000020, 1005000030],
        [25000000, 25000000, 2, 1020000000, 1020000010, 1020000020, 1020000030]])
    measured = report(root)
    assert measured["measured_periods"] == 2 and measured["within_camera_period"] == 0
    assert measured["camera_period_ms"]["p50"] == 5.
    latency = measured["exposure_timing"]
    assert latency["matched"] == 2 and latency["frames"] == 3
    assert latency["scheduled_to_publish_ms"]["max"] == 547.5
    assert latency["over_500_ms"] == 1
    assert latency["elapsed_minus_sensor_ms"] == 517.5
    save(root, "metric_history", [
        ["frame", "status", "revisits", "revisit_support", "tracking_mode",
         "gyro_locked", "gyro_applied", "scale_source"],
        [4, "conditional", 0, 0, "transport", 0, 0, ""],
        [5, "optimized", 1, 17, "pixels", 1, 0, "motion"],
        [6, "conditional", 1, 17, "pixels", 1, 1, ""],
        [7, "optimized", 0, 0, "pixels", 0, 0, "depth"],
        [8, "optimized", 2, 23, "pixels", 1, 1, ""]])
    h = report(root)["history"]
    assert h["revisits"] == 3 and h["revisit_updates"] == [
        dict(frame=5, count=1, support=17), dict(frame=8, count=2, support=23)]
    assert h["tracking_mode"] == {"transport": 1, "pixels": 4}
    assert h["gyro_locked_frame"] == 5 and h["gyro_applied_frame"] == 6
    assert h["scale_proposals"] == {"motion": 1, "depth": 1}
    with (root / "metric_loops.csv").open("a") as f:
        f.write("2,refit,2,3,8,10,1\n")
    try:
        report(root)
    except ValueError as error:
        assert "loop edges" in str(error)
    else:
        raise AssertionError("A refit inserted a duplicate pair of edges")

    # A missing IMU interval can start a new segment in the same visual map.
    # Only an actual map restart discards the accumulated closure edges.
    (root / "run.json").write_text(json.dumps(dict(vehicle_motion=True)))
    save(root, "metric_loops", [
        ["segment", "status", "nodes", "edges", "graph_ms", "work_ms", "queue_ms"],
        [1, "no_candidate", 1, 0, 0, 5, 1], [1, "accepted", 2, 3, 9, 12, 0],
        [2, "no_candidate", 3, 4, 0, 5, 1], [2, "accepted", 4, 7, 9, 12, 0],
        [2, "refit", 5, 8, 8, 11, 1], [3, "no_candidate", 1, 0, 0, 6, 0]])
    assert report(root)["loops"]["accepted"] == 2
    with (root / "metric_loops.csv").open("a") as f:
        f.write("3,refit,2,3,8,10,1\n")
    try:
        report(root)
    except ValueError as error:
        assert "loop edges" in str(error)
    else:
        raise AssertionError("A new map inherited closure edges")

# Test the exact count as well as the interpolated percentile. Nine frames
# meet the inclusive bound even if interpolation yields a P90 above 50.
with TemporaryDirectory() as tmp:
    root = Path(tmp)
    times = [30.] * 8 + [50., 70.]
    save(root, "frontend_timeline", [
        ["frame", "before_frame_ms", "frame_start_ms", "image_ready_ms",
         "published_ms", "next_ready_ms"]] +
         [[i, 100*i, 100*i, 100*i, 100*i+d, 100*i+d] for i, d in enumerate(times)])
    save(root, "frontend_stages", [["frame", "frontend_total_ms"]] +
         [[i, d] for i, d in enumerate(times)])
    result = report(root)
    assert result["within_50_ms"] == 9 and result["within_50_pct"] == 90.
    assert result["frontend_90pct_within_50_ms"] is True
    assert abs(result["frontend_ms"]["p90"] - 52.) < 1.e-9

    # Mono bootstrap can consume images before the profiled tracking loop.
    # Count all unprofiled input as slow for a conservative sequence bound.
    (root / "run.json").write_text('{"completed":true,"frames":12}')
    result = report(root)
    assert result["unprofiled_frames"] == 2
    assert result["input_frames"] == 12
    assert result["within_50_pct_lower_bound"] == 75.
    assert result["frontend_90pct_within_50_ms"] is True
    assert result["all_input_90pct_guaranteed"] is False
    (root / "run.json").write_text('{"completed":true,"frames":10}')
    assert report(root)["all_input_90pct_guaranteed"] is True
    (root / "run.json").write_text('{"completed":false,"frames":10}')
    assert "all_input_90pct_guaranteed" not in report(root)
