"""A query translation error must survive evaluation against the fixed prior."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_vi_map import evaluate


def main():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        data = root / "state_groundtruth_estimate0"
        data.mkdir()
        poses = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [1.5, 1.5, 0], [2, 2, 0]]
        truth, base, query = [], [], []
        for i, (x, y, z) in enumerate(poses):
            stamp = int(1e9) + i * 10000000
            if i != 3:
                truth.append(f"{stamp},{x},{y},{z},1,0,0,0")
            base.append(f"{stamp},{x-2},{y},{z},0,0,0,1,1")
            query.append(f"{stamp},{x-1},{y},{z},0,0,0,1,1")
        # Do not interpolate through a large interval with no truth.
        truth.append("2000000000,3,2,0,1,0,0,0")
        query.append("1200000000,999,0,0,0,0,0,1,1")
        query.append("2000000000,,,,,,,,0")
        header = "timestamp_ns,tx,ty,tz,qx,qy,qz,qw,valid\n"
        (data / "data.csv").write_text("\n".join(truth))
        (root / "trajectory_imu.csv").write_text(header + "\n".join(base))
        (root / "vi_map_poses.csv").write_text(header + "\n".join(query))
        (root / "vi_map_final.csv").write_text(
            header + "\n".join(base) + "\n2000000000,999,0,0,0,0,0,1,1")
        (root / "vi_map_queries.csv").write_text(
            "timestamp_ns,extract_ms,search_ms,age_ms,projected,learned_pairs,sequence,joint_recovery,weak_deferred,"
            "l3,l3_status,l3_ms,l3_capture_ms,accepted\n"
            "1000000000,15,25,100,0,2,0,1,1,0,idle,0,0.2,0\n"
            "1100000000,6,4,50,1,0,0,0,0,1,verified,2.5,0.3,1\n")
        (root / "frontend_stages.csv").write_text(
            "frame,frontend_total_ms\n1,12\n2,50\n3,55\n")
        from evaluate_vi_map import align_survey
        from evaluate_vi_retrieval import recall
        # A collapsed survey trajectory or degenerate truth cannot determine
        # a metric transform, even with many timestamp pairs.
        for a, b in ((np.zeros((5, 3)), np.array(poses)),
                     (np.array(poses), np.zeros((5, 3)))):
            try:
                align_survey(a, b)
            except ValueError:
                pass
            else:
                raise AssertionError("Unobservable survey registration")
        labels = np.array([[False, True], [False, False], [True, False]])
        ranks, _ = recall(np.array([[1., 0.], [.9, .1], [1., 0.]]), np.eye(2), labels)
        assert ranks["possible"] == 2 and ranks["queries"] == 3
        assert ranks["correct_at_1"] == 1 and ranks["correct_at_5"] == 2
        result = evaluate(root, root, root, root)
        # A route may start outside all ground-truth intervals, or inside
        # an uncovered corridor. Report availability, never a fake RMSE.
        blind = evaluate(root, root, root, root, query_offset=3000000000)["online"]
        assert blind["truth"] == 0 and blind["localized"] == 0
        assert blind["valid"] == 6 and "rmse_m" not in blind
        assert result["queries"]["processing_ms"]["mean"] == 25.
        assert result["queries"]["l3"] == result["queries"]["l3_accepted"] == 1
        assert result["queries"]["l3_attempts"] == 1
        assert result["queries"]["l3_ms"]["mean"] == 2.5
        assert result["queries"]["l3_capture_ms"]["mean"] == .25
        assert result["queries"]["projected"] == 1 and result["queries"]["learned_pairs"] == 2
        assert result["queries"]["joint_recovery"] == result["queries"]["weak_deferred"] == 1
        assert result["frontend"]["within_50_ms"] == 2
        assert result["final"]["published"] == 5 and np.isclose(result["final"]["rmse_m"], 0.)
        assert np.isclose(result["reference_rmse_m"], 0.)
        metrics = result["online"]
        assert metrics["truth"] == 6 and metrics["localized"] == 5, metrics
        assert np.isclose(metrics["rmse_m"], 1.), metrics
        assert metrics["correct_25cm_5deg"] == 0
        # L3 reports the working camera, while the reference is the IMU.
        # A 90 degree relative heading rotates this 1 m lever arm onto -X.
        from evaluate_vi_map import l3_errors
        def transform(prefix, x, y, z, yaw):
            values = (x, y, z, 0, 0, np.sin(yaw / 2), np.cos(yaw / 2))
            return {prefix + k: v for k, v in zip("tx ty tz qx qy qz qw".split(), values)}
        shot = {"frame": "1", "timestamp_ns": "1010000000", "accepted": "1",
                **transform("map_from_camera_", 0, 0, 0, np.pi/2),
                **transform("odom_from_camera_", 4, -4, 1, 0)}
        measurements = [shot, dict(shot, frame="2", timestamp_ns="1020000000", accepted="0"),
                        dict(shot, frame="3", timestamp_ns="1200000000")]
        odometry = {q["timestamp_ns"]: transform("odom_from_body_", 4, -3, 1, -np.pi/2)
                    for q in measurements}
        errors = l3_errors(measurements, odometry, root, (np.eye(3), np.array([2, 0, 0])),
                           30000000, 0)
        assert errors[0]["position_m"] < 1.e-9 and errors[0]["rotation_deg"] < 1.e-9
        assert np.isclose(errors[1]["position_m"], 1.) and not errors[1]["accepted"]
        assert errors[2]["position_m"] is None and errors[2]["rotation_deg"] is None
        # A method that drops the first exposure and recovers the last
        # must not get credit for higher coverage on their intersection.
        from compare_vi_map_replays import compare
        other = root / "other"
        other.mkdir()
        trial = ["1000000000,,,,,,,,0", *base[1:], query[-2],
                 "2000000000,1,2,0,0,0,0,1,1"]
        (other / "vi_map_poses.csv").write_text(header + "\n".join(trial))
        cases = [("first", root), ("second", other)]
        report = {(r["experiment"], r["subset"]): r for r in
                  compare(root, root, root, cases, archive=root)}
        first = report["first", "common"]
        changed = report["second", "common"]
        assert first["frames"] == changed["frames"] == 5
        assert first["gt_frames"] == changed["gt_frames"] == 4
        assert np.isclose(first["gt_rmse_m"], 1.) and np.isclose(changed["gt_rmse_m"], 0.)
        assert changed["gt_correct_10cm_2deg"] == 4
        assert changed["archive_frames"] == 4 and np.isclose(changed["archive_rmse_m"], 0.)
        assert report["second", "all"]["lost"] == 1
        assert report["second", "additional"]["gt_frames"] == 1
        assert report["second", "additional"]["archive_frames"] == 0
        assert report["first", "additional"]["frames"] == 0
        assert "gt_rmse_m" not in report["first", "additional"]
        (other / "vi_map_poses.csv").write_text(header + "1000000000,,,,,,,,0\n")
        blind = list(compare(root, root, root, cases))
        assert all(r["frames"] == 0 for r in blind if r["subset"] == "common")
        assert blind[-1]["lost"] == 6
        empty = list(compare(root, root, root, [("none", other), ("also-none", other)]))
        assert len(empty) == 6 and all(r["gt_frames"] == 0 for r in empty)
        assert all("gt_rmse_m" not in r for r in empty)
        (other / "vi_map_poses.csv").write_text(header + "\n".join([base[0], base[0]]))
        try:
            list(compare(root, root, root, cases))
        except ValueError as e:
            assert "timestamp" in str(e)
        else:
            raise AssertionError("duplicate timestamps must not silently collapse")
        (root / "cam0").mkdir()
        (root / "cam0/sensor.yaml").write_text(
            "T_BS: [1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]")
        (root / "reference_views.csv").write_text(header + base[0])
        (root / "cold_queries.csv").write_text(header + "\n".join(query))
        cold = evaluate(root, root, root, root)["cold"]
        assert cold["all"]["truth"] == 6 and cold["all"]["localized"] == 5
        assert cold["distance_ge_0.75m"]["truth"] == 5, cold
        assert cold["axis_ge_60deg"]["truth"] == 0
        # A nearby image looking backwards AND a distant forward-facing
        # image do not constitute a single geometrically plausible neighbour.
        (root / "reference_views.csv").write_text(header + base[0] +
            "\n3000000000,1,2,0,1,0,0,0,1")
        (root / "cold_queries.csv").write_text(
            header.rstrip() + ",global_reference_ns\n" +
            "\n".join(row + ",1000000000" for row in query))
        cold = evaluate(root, root, root, root)["cold"]
        assert cold["within_1m_30deg"]["truth"] == 2, cold
        assert cold["within_1m_30deg"]["global_top1_near"] == 2
        assert cold["within_3m_60deg"]["truth"] == 5
        assert cold["outside_3m_60deg"]["truth"] == 1
        assert cold["outside_3m_60deg"]["localized"] == 0

        from evaluate_vi_map_rtk import compare_rtk
        survey, repeat = root / "survey.txt", root / "repeat.txt"
        survey.write_text("\n".join(f"{1+i*.01:.2f} {x} {y} {z}"
                                    for i,(x,y,z) in enumerate(poses)))
        repeat.write_text(survey.read_text())
        (root / "vislam.csv").write_text("timestamp_ns,offset_ns\n" +
            "\n".join(f"{int(1e9)+i*10000000},0" for i in range(5)))
        s = compare_rtk(root,survey,root,repeat)
        assert s["online"]["matched"] == 5 and np.isclose(s["online"]["xy_rmse_m"], 1.)
        assert np.isclose(s["survey"]["rmse_m"], 0.)


if __name__ == "__main__":
    main()
