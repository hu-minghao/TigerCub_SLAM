"""Offline VINS timing uses exposure time, counts restarts and retains failed hands."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_vins_mono_init as bench


class TimingTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.stamps = [1_793_000_000_000_000_000 + i * 500_000_000 for i in range(11)]
        (self.out / "selected.txt").write_text("".join(f"{s}\n" for s in self.stamps))

    def event(self, i, active=0, starts=0, restarts=0):
        return dict(frame=i, stamp_ns=self.stamps[i], elapsed_s=i / 2,
                    io_and_process_ms=i * 80, process_ms=12., features=21, attempts=i,
                    active=active, starts=starts, restarts=restarts)

    def run_events(self, events):
        bench.wc.write_csv(self.out / "events.csv", events)
        return bench.summarize(self.out, "009_lh")

    def test_reboot_does_not_turn_first_pose_into_a_stable_start(self):
        rows = [self.event(1), self.event(3, 1, 1), self.event(4, 0, 1, 1)]
        rows += [self.event(i, 1, 2, 1) for i in range(5, 10)]
        r = self.run_events(rows)
        self.assertEqual(r["first_s"], 1.5)
        self.assertEqual(r["first_wall_s"], .24)
        self.assertEqual(r["attempts"], 3)
        self.assertEqual(r["stable_s"], 2.5)
        self.assertEqual(r["restarts"], 1)

    def test_early_end_and_failure_count(self):
        never = self.run_events([self.event(3)])
        self.assertFalse(never["success"])
        self.assertNotIn("first_s", never)
        first = self.run_events([self.event(7, 1, 1), self.event(10, 1, 1)])
        self.assertIsNone(first["stable_s"])
        self.assertEqual(bench.aggregate([never, first]),
                         dict(total=2, started=1, held_2s=0, within_3s=0, p50_s=3.5, p90_s=3.5))
        self.assertIsNone(bench.aggregate([never])["p90_s"])
        self.assertFalse(self.run_events([])["success"])

    def test_timestamp_and_counter_mismatches(self):
        bad = self.event(3)
        for key, value in (("stamp_ns", 1), ("elapsed_s", .05), ("active", 1), ("starts", 1)):
            with self.subTest(field=key), self.assertRaises(ValueError):
                self.run_events([dict(bad, **{key: value})])
        with self.assertRaises(ValueError):
            self.run_events([bad, bad])

    def test_changed_input_rejected(self):
        ref = self.out / "meta/009_lh"
        data = self.out / "mav0"
        for p in (ref, data):
            for name in bench.SENSORS:
                (p / name).parent.mkdir(parents=True, exist_ok=True)
                (p / name).write_text(name)
        (ref / "ready.json").write_text("{}")
        bench.verify_sensors(self.out, "009_lh", data)
        (data / "imu0/data.csv").write_text("modified")
        with self.assertRaisesRegex(ValueError, "imu0"):
            bench.verify_sensors(self.out, "009_lh", data)

    def test_per_day_report_keeps_failed_hands(self):
        catalog = {}
        for case, day, start in (("001_lh", "2026-10-28", 1), ("002_rh", "2026-10-30", 0)):
            catalog[case] = {"name": f"worldcode_rig_{day}-01-02-03"}
            (self.out / case).mkdir()
            r = self.run_events([self.event(5, start, start)])
            r["case"] = case
            (self.out / case / "metrics.json").write_text(json.dumps(r))
        bench.report(self.out, catalog)
        rows = bench.wc.rows(self.out / "summary.csv")
        self.assertEqual(rows[0]["total"], "2")
        self.assertEqual(rows[0]["started"], "1")
        self.assertTrue(any(r["day"] == "2026-10-30" and r["hand"] == "rh" and
                            r["started"] == "0" and not r["p50_s"] for r in rows))


if __name__ == "__main__":
    unittest.main()
