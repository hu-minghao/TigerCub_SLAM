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
        [4, 0, 0, 1, 30, 30], [5, 30, 50, 51, 550, 550],
        [6, 550, 550, 552, 1051, 1051]])
    save(root, "frontend_stages", [
        ["frame", "frontend_total_ms"], [4, 30], [5, 500], [6, 501]])
    result = report(root)
    assert result["frames"] == 3 and result["over_500_ms"] == 1
    assert result["frontend_90pct_within_50_ms"] is False
    assert "gnss" not in result and "runtime_global_evaluation" not in result
    (root / "gnss_summary.json").write_text(json.dumps(
        dict(mode="fix", aligned=True, poses=2, coasting=1, origin_lla=[1., 2., 3.])))
    (root / "runtime_evaluation.json").write_text(json.dumps(
        dict(online_body={"ate_cm": 300.}, global_body={"ate_cm": 40.})))
    status = report(root)
    assert status["runtime_evaluation"]["ate_cm"] == 300.
    assert status["runtime_global_evaluation"]["ate_cm"] == 40.
    assert status["gnss"] == dict(mode="fix", aligned=True, poses=2, coasting=1)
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
    latency = report(root)["exposure_timing"]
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
