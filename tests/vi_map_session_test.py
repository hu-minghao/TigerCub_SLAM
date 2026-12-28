"""Exercise map persistence across processes on the optional EuRoC fixture."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def test(binary, dataset, model=None, retrieval=None, matcher=None):
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        archive = directory / "maps" / "test.vimap"
        backup = archive.with_suffix(".vimap.prev")

        def run(tag, *options, fail=False, live=False):
            out = directory / tag
            args = [binary, "--euroc-dir", dataset, "--monocular", "--image-mode", "auto",
                    "--no-gui", "--config", ROOT / "config/vislam-accuracy-mono.yaml",
                    "--offline-imu", "--loop-model", "off", "--record-online-odometry",
                    "--features", "320", "--max-frames", "410", "--pose-every", "0",
                    "--vi-map", archive, "--output", out, *options]
            if live:
                args.remove("--offline-imu")
            if model:
                args += ["--vi-map-xfeat", model]
            if retrieval:
                args += ["--vi-map-retrieval", retrieval]
            if matcher:
                args += ["--vi-map-lighterglue", matcher]
                if live:
                    args.append("--vi-map-fast-match")
            result = subprocess.run(args, capture_output=True, text=True)
            if fail:
                assert result.returncode != 0 and "VI map" in result.stderr, result.stderr
                return
            assert result.returncode == 0, (result.stdout[-500:], result.stderr[-1000:])
            if "--check-config" in options:
                assert "Configuration OK" in result.stdout and not out.exists()
                return
            return json.loads((out / "vi_map_status.json").read_text())

        run("preflight", "--check-config")
        run("readonly-missing", "--check-config", "--vi-map-readonly", fail=True)
        run("missing", "--vi-map-readonly", fail=True)
        assert not archive.exists()
        # A reused results directory must never expose an earlier run's
        # holdout decisions. A detached map belongs to the user and stays.
        (directory / "create").mkdir()
        previous = directory / "previous_checks.csv"
        previous.write_text("previous generation")
        checks = directory / "create/vi_map_checks.csv"
        checks.symlink_to(previous)
        detached = directory / "create/vi_map_unaligned.vimap"
        detached.write_bytes(b"preserve existing archive")
        created = run("create")
        assert not checks.is_symlink() and previous.read_text() == "previous generation"
        assert detached.read_bytes() == b"preserve existing archive"
        assert created["action"] == "created" and created["revision"] == 1
        assert not created["l3_enabled"] and created["l3_snapshots"] == 0
        assert created["query_hz"] == (1 if retrieval or matcher else 4)
        assert created["retrieval"] == ("onnx" if retrieval else "local")
        assert created["online_state"] == "mapping" and created["metric_motion_ok"]
        assert 0 <= created["max_baseline_ratio"] <= 1
        assert created["max_baseline_error_m"] >= 0
        assert created["initialization_ms"] >= 0 and created["index_ms"] == 0
        original = archive.read_bytes()
        run("verified", "--vi-map-readonly", "--check-config")
        loaded = run("localize", "--vi-map-readonly", "--vi-map-l3", "auto")
        assert loaded["l3_enabled"] and loaded["l3_snapshots"] > 0, loaded
        assert loaded["l3_fixes"] <= loaded["l3_attempts"] <= loaded["processed"]
        assert loaded["action"] == "readonly" and loaded["confirmed"] >= 4, loaded
        assert loaded["first_lock_frame"] > 0 and loaded["lock_count"] >= 1
        assert loaded["segments"] == 1
        assert loaded["confirmed"] == loaded["active_confirmed"]
        assert loaded["initialization_ms"] >= loaded["index_ms"] > 0
        assert not loaded["index_async"]
        assert loaded["first_lock_after_vi_s"] > 0. and loaded["metric_motion_ok"]
        assert archive.read_bytes() == original and not backup.exists()
        with (directory / "localize/vi_map_poses.csv").open() as stream:
            poses = list(csv.DictReader(stream))
        assert poses[0]["valid"] == "0" and poses[0]["tx"] == ""
        assert any(p["state"] == "tracking" and p["tx"] for p in poses)
        if retrieval:
            with (directory / "localize/vi_map_queries.csv").open() as stream:
                results = list(csv.DictReader(stream))
            assert any(int(p["global_reference"]) >= 0 for p in results)
            assert all(int(b["timestamp_ns"]) - int(a["timestamp_ns"]) >= 1_000_000_000
                       for a, b in zip(results, results[1:]))
        def times(name):
            with (directory / "localize" / name).open() as stream:
                return [int(p["timestamp_ns"]) for p in csv.DictReader(stream)]
        assert times("vi_map_final.csv") == times("trajectory_imu.csv"), "invalid startup poses"
        assert times("vi_map_imu.csv") == times("imu_odometry.csv"), "packet coverage"
        updated = run("extend")
        assert updated["action"] == "updated" and updated["revision"] == 2, updated
        assert 4 <= updated.get("prior_holdout_consistent", 0) <= 12, updated
        assert updated["prior_holdout_conflicts"] == 0, updated
        with (directory / "extend/vi_map_queries.csv").open() as stream:
            queries = list(csv.DictReader(stream))
            submitted = {int(p["timestamp_ns"]) for p in queries}
        assert len(queries) == updated["processed"] and all(None not in p for p in queries)
        assert updated["l3_enabled"] and updated["l3_snapshots"] > 0
        assert sum(int(p["l3"]) for p in queries) == updated["l3_fixes"]
        assert sum(int(p["l3"]) * int(p["accepted"]) for p in queries) == updated["l3_accepted"]
        assert sum(float(p["l3_ms"]) > 0 for p in queries) == updated["l3_attempts"]
        assert all(float(p["l3_capture_ms"]) >= 0 and
                   0 <= float(p["l3_ms"]) <= float(p["search_ms"]) for p in queries)
        for p in queries:
            if int(p["l3"]):
                assert p["verified"] == "1" and p["l3_status"] == "verified"
                assert p["projected"] == p["sequence"] == p["ambiguous"] == "0"
                assert int(p["l3_holdout"]) >= 8 and int(p["l3_ba_points"]) >= 12
        assert sum(int(p["weak_deferred"]) for p in queries) == updated["weak_deferred"]
        assert sum(int(p["joint_recovery"]) for p in queries) == updated["joint_fixes"]
        for column, counter in (("ambiguous", "ambiguous"), ("alternative_tested", "alternative_tests"),
                                ("alternative_found", "alternative_hits"), ("awaiting_unique", "awaiting_unique"),
                                ("alternative_inconclusive", "alternative_inconclusive"),
                                ("covisibility_resolved", "covisibility_resolved"),
                                ("linked_correction", "linked_corrections")):
            assert sum(int(p[column]) for p in queries) == updated[counter]
        for p in queries:
            raw = [p["map_from_camera_" + name] for name in ("tx", "ty", "tz", "qx", "qy", "qz", "qw")]
            if p["ambiguous"] == "1" or p["awaiting_unique"] == "1":
                assert p["verified"] == p["accepted"] == "0"
            if p["linked_correction"] == "1":
                assert p["verified"] == p["accepted"] == "1"
                assert p["sequence"] == "0" and int(p["inliers"]) >= 80
            if p["covisibility_resolved"] == "1":
                assert p["verified"] == p["alternative_tested"] == "1"
                assert p["projected"] == p["sequence"] == p["ambiguous"] == "0"
            if p["verified"] == "1":
                assert abs(sum(float(x)**2 for x in raw[3:]) - 1.) < 1e-6
            else:
                assert not any(raw)
            assert p["weak_deferred"] == "0" or (p["verified"] == "1" and p["accepted"] == "0")
        with (directory / "extend/vi_map_checks.csv").open() as stream:
            checks = list(csv.DictReader(stream))
        assert checks and all(None not in p and None not in p.values() for p in checks)
        validation = [p for p in checks if p["map"] == "prior"]
        candidates = [p for p in checks if p["map"] == "candidate"]
        assert len(candidates) == updated["holdout_tested"]
        assert sum(int(p["ambiguous"]) for p in candidates) == updated["holdout_ambiguous"]
        assert sum(int(p["isolated"]) for p in candidates) == updated["holdout_isolated"] <= 1
        reserved = submitted.union(int(p["timestamp_ns"]) for p in checks)
        for p in checks:
            if p["isolated"] == "1":
                assert p["map"] == "candidate" and p["ambiguous"] == "1"
                assert p["verified"] == p["consistent"] == p["conflict"] == "0"
                a, t, b = (int(p[k]) for k in ("before_ns", "timestamp_ns", "after_ns"))
                assert a < t < b and a not in reserved and b not in reserved
        assert len(validation) == updated["prior_holdout_tested"]
        assert not submitted.intersection(int(p["timestamp_ns"]) for p in validation)
        assert len(set(p["timestamp_ns"] for p in validation)) == len(validation)
        assert archive.read_bytes() != original and backup.read_bytes() == original
        second = run("reopen", "--vi-map-readonly", "--vi-map-full-search",
                     "--vi-map-l3", "off", live=True)
        assert not second["l3_enabled"] and second["l3_snapshots"] == 0
        assert second["l3_attempts"] == second["l3_fixes"] == 0
        assert second["index_async"] and second["index_ms"] > 0
        assert second["fast_match"] == bool(matcher) and not loaded["fast_match"]
        assert second["index_ready_ms"] >= second["initialization_ms"] > 0
        assert second["projected"] == 0
        # Connecting the high-rate output must not depend on the worker
        # finishing construction before the subscriber is registered.
        def packets(name):
            with (directory / "reopen" / name).open() as stream:
                return [(r["timestamp_ns"], r["segment"]) for r in csv.DictReader(stream)]
        local = packets("imu_odometry.csv")
        assert local and local == packets("vi_map_imu.csv")
        assert second["revision"] == 2 and second["confirmed"] >= 4
        archive.write_bytes(original[:20])
        run("corrupt-preflight", "--check-config", fail=True)
        run("corrupt", fail=True)
        assert archive.read_bytes() == original[:20] and backup.read_bytes() == original


if __name__ == "__main__":
    test(*sys.argv[1:])
