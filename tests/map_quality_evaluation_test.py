"""Map quality evaluation metric and point-cloud IO regression tests."""

from contextlib import redirect_stdout
from types import SimpleNamespace
from pathlib import Path
import io
import json
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from map_quality import evaluation

try:
    import matplotlib  # noqa: F401
    HAVE_MATPLOTLIB = True
except ImportError:
    HAVE_MATPLOTLIB = False

try:
    import plotly  # noqa: F401
    HAVE_PLOTLY = HAVE_MATPLOTLIB
except ImportError:
    HAVE_PLOTLY = False

try:
    import vtk  # noqa: F401
    HAVE_VTK = True
except ImportError:
    HAVE_VTK = False


class PointCloudIOTest(unittest.TestCase):
    def test_ply_roundtrip(self):
        rng = np.random.default_rng(7)
        points = rng.normal(size=(64, 3)).astype(np.float32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cloud.ply"
            evaluation.write_point_cloud_ply(path, points)
            restored = evaluation.read_point_cloud(path)
        np.testing.assert_allclose(restored, points, atol=1e-6)

    def test_pcd_ascii_and_binary(self):
        points = np.array([[0., 0., 0.], [1., 2., 3.], [-.5, .25, 4.]], dtype=np.float32)
        header = (
            "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\n"
            "TYPE F F F\nCOUNT 1 1 1\nWIDTH 3\nHEIGHT 1\n"
            "VIEWPOINT 0 0 0 1 0 0 0\nPOINTS 3\nDATA {}\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            ascii_path = Path(directory) / "ascii.pcd"
            ascii_path.write_text(
                header.format("ascii") + "0 0 0\n1 2 3\n-0.5 0.25 4\n")
            np.testing.assert_allclose(
                evaluation.read_point_cloud(ascii_path), points, atol=1e-6)
            binary_path = Path(directory) / "binary.pcd"
            with binary_path.open("wb") as stream:
                stream.write(header.format("binary").encode())
                stream.write(points.astype("<f4").tobytes())
            np.testing.assert_allclose(
                evaluation.read_point_cloud(binary_path), points, atol=1e-6)


class MetricTest(unittest.TestCase):
    def test_compact_cloud_has_lower_mme(self):
        rng = np.random.default_rng(11)
        base = rng.normal(size=(300, 3))
        compact = base * 0.05
        spread = base * 0.5
        compact_metrics = evaluation.compute_local_metrics(compact, k_values=(10,), mme_radii=())
        spread_metrics = evaluation.compute_local_metrics(spread, k_values=(10,), mme_radii=())
        self.assertLess(compact_metrics["mme_knn"]["10"]["mean"],
                        spread_metrics["mme_knn"]["10"]["mean"])
        self.assertLess(compact_metrics["self_nearest_neighbor"]["mean"],
                        spread_metrics["self_nearest_neighbor"]["mean"])

    def test_pairwise_identical_and_shifted(self):
        axis = np.array([-3.0, -1.0, 1.0, 3.0])
        points = np.array([[x, y, z] for x in axis for y in axis for z in axis])
        identical = evaluation.compute_pair_metrics(points, points)
        self.assertEqual(identical["directional"]["reference_to_candidate"]["mean"], 0.0)
        self.assertEqual(identical["chamfer_symmetric"], 0.0)
        self.assertAlmostEqual(
            identical["voxel_overlap"]["0.5"]["precision_percent"], 100.0)
        self.assertAlmostEqual(
            identical["voxel_overlap"]["0.5"]["recall_percent"], 100.0)
        shifted = evaluation.compute_pair_metrics(points, points + [1.0, 0.0, 0.0])
        self.assertAlmostEqual(
            shifted["directional"]["reference_to_candidate"]["mean"], 1.0)
        self.assertAlmostEqual(
            shifted["directional"]["candidate_to_reference"]["mean"], 1.0)
        self.assertLess(
            shifted["voxel_overlap"]["0.5"]["f1_percent"],
            identical["voxel_overlap"]["0.5"]["f1_percent"])

    def test_density_normalized_duplicates_tie(self):
        rng = np.random.default_rng(31)
        base = rng.uniform(-5, 5, size=(320, 3))
        duplicated = np.repeat(base, 4, axis=0)
        result = evaluation.compute_density_normalized_comparison(
            base, duplicated, "base", "dense", voxel_size=0.5)
        self.assertEqual(result["ranking"]["winner"], "tie")
        self.assertAlmostEqual(result["ranking"]["score_reference"], 0.5)

    def test_density_normalized_voxel_details(self):
        rng = np.random.default_rng(41)
        base = rng.uniform(-5, 5, size=(260, 3))
        result = evaluation.compute_density_normalized_comparison(
            base, np.repeat(base, 3, axis=0), "A", "B",
            voxel_size=0.5, return_details=True)
        self.assertIn("voxel_details", result)
        for key in ("reference", "candidate"):
            item = result["voxel_details"][key]
            self.assertEqual(len(item["centers"]), len(item["classes"]))
            self.assertTrue(set(np.unique(item["classes"])).issubset({0, 1, 2}))

    def test_density_normalized_prefers_clean_complete_map(self):
        rng = np.random.default_rng(37)
        base = rng.uniform(-5, 5, size=(400, 3))
        noisy = np.vstack((base, rng.uniform(-20, 20, size=(400, 3))))
        result = evaluation.compute_density_normalized_comparison(
            base, noisy, "clean", "noisy", voxel_size=0.5)
        self.assertEqual(result["ranking"]["winner"], "clean")
        self.assertGreater(result["ranking"]["score_reference"],
                           result["ranking"]["score_candidate"])
        subset = base[:200]
        partial = evaluation.compute_density_normalized_comparison(
            base, subset, "full", "partial", voxel_size=0.5)
        self.assertEqual(partial["ranking"]["winner"], "full")

    def test_sor_flags_far_outlier(self):
        rng = np.random.default_rng(5)
        points = rng.normal(scale=0.05, size=(500, 3))
        points = np.vstack((points, [[10.0, 10.0, 10.0]]))
        metrics = evaluation.compute_local_metrics(points, k_values=(10,), mme_radii=())
        self.assertGreater(metrics["sor_outlier"]["outlier_ratio_percent"], 0.0)

    def test_point_mme_knn_and_radius(self):
        rng = np.random.default_rng(17)
        points = rng.normal(size=(120, 3))
        values, valid = evaluation.compute_point_mme(points, mode="knn", k=10)
        self.assertEqual(values.shape, (len(points),))
        self.assertGreater(valid.mean(), 0.9)
        radius_values, radius_valid = evaluation.compute_point_mme(
            points, mode="radius", radius=2.0, min_neighbors=5)
        self.assertEqual(radius_values.shape, (len(points),))
        self.assertGreater(radius_valid.mean(), 0.5)

    @unittest.skipUnless(HAVE_MATPLOTLIB, "matplotlib required for MME visualization")
    def test_mme_visualization_outputs(self):
        from map_quality import visualize_mme
        rng = np.random.default_rng(19)
        points = rng.normal(size=(120, 3))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "map.ply"
            evaluation.write_point_cloud_ply(source, points)
            png = root / "mme.png"
            ply = root / "mme.ply"
            with redirect_stdout(io.StringIO()):
                code = visualize_mme.main([
                    "--input", str(source), "--mode", "knn", "--k", "10",
                    "--output-png", str(png), "--output-ply", str(ply),
                    "--title", "test MME",
                ])
            self.assertEqual(code, 0)
            self.assertGreater(png.stat().st_size, 0)
            restored = evaluation.read_point_cloud(ply)
            np.testing.assert_allclose(restored, points.astype(np.float32), atol=1e-5)

    @unittest.skipUnless(HAVE_MATPLOTLIB, "matplotlib required for MME comparison")
    def test_compare_mme_outputs(self):
        from map_quality import compare_mme
        rng = np.random.default_rng(23)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "a.ply"
            second = root / "b.ply"
            evaluation.write_point_cloud_ply(first, rng.normal(size=(160, 3)))
            evaluation.write_point_cloud_ply(second, rng.normal(scale=.5, size=(200, 3)))
            metrics = root / "compare.json"
            image = root / "compare.png"
            with redirect_stdout(io.StringIO()):
                code = compare_mme.main([
                    "--input", str(first), "--label", "A",
                    "--input", str(second), "--label", "B",
                    "--mode", "knn", "--k", "10", "--voxel-size", "0.5", "--view", "points",
                    "--mme-threshold", "-0.5",
                    "--output-json", str(metrics), "--output-png", str(image),
                ])
            self.assertEqual(code, 0)
            data = json.loads(metrics.read_text())
            self.assertEqual([m["label"] for m in data["maps"]], ["A", "B"])
            self.assertIn("A vs B", data["pairwise"])
            self.assertIn("mme_threshold", data["maps"][0])
            self.assertAlmostEqual(
                data["maps"][0]["mme_threshold"]["better_percent"] +
                data["maps"][0]["mme_threshold"]["worse_percent"], 100.0, places=4)
            self.assertGreater(image.stat().st_size, 0)
            if HAVE_PLOTLY:
                page = root / "compare.html"
                with redirect_stdout(io.StringIO()):
                    code = compare_mme.main([
                        "--input", str(first), "--label", "A",
                        "--input", str(second), "--label", "B", "--view", "xy",
                        "--output-html", str(page), "--plotly-js", "cdn",
                    ])
                self.assertEqual(code, 0)
                text = page.read_text()
                self.assertIn("Metric definitions", text)

    @unittest.skipUnless(HAVE_VTK, "vtk required for surface reconstruction")
    def test_surface_reconstruction(self):
        from map_quality import surface
        theta = np.linspace(0, np.pi, 12)
        phi = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        tt, pp = np.meshgrid(theta, phi)
        points = np.column_stack((np.sin(tt) * np.cos(pp), np.sin(tt) * np.sin(pp),
                                  np.cos(tt))).reshape(-1, 3) * 2.0
        values = np.linalg.norm(points, axis=1) - 2.0
        valid = np.ones(len(points), dtype=bool)
        mesh = surface.reconstruct_surface(points, values, valid,
                                           spacing=0.5, target_faces=400)
        self.assertGreater(len(mesh["vertices"]), 0)
        self.assertGreater(len(mesh["faces"]), 0)
        self.assertTrue(np.isfinite(mesh["vertex_mme"]).all())

    @unittest.skipUnless(HAVE_MATPLOTLIB, "matplotlib required for interactive MME view")
    def test_interactive_mme_builds_and_updates(self):
        from map_quality import compare_mme, visualize_mme
        rng = np.random.default_rng(29)
        points = rng.normal(size=(120, 3))
        args = SimpleNamespace(
            mode="knn", k=10, radius=0.5, min_neighbors=5, voxel_size=0.5,
            view="points", point_size=2.0, mme_threshold=None,
            colormap="viridis", percentile_clip=(2.0, 98.0),
            surface_spacing=0.3, surface_faces=1000, elev=24.0, azim=-60.0)
        previous = visualize_mme._INTERACTIVE
        visualize_mme._INTERACTIVE = False
        try:
            entry = compare_mme.evaluate_input(points, "A", "a.ply", args)
            fig, slider, update = compare_mme.build_interactive_mme(entry, args)
            self.assertAlmostEqual(slider.val, -4.0)
            slider.set_val(-0.5)
            update(-0.5)
            self.assertAlmostEqual(slider.val, -0.5)
            self.assertGreaterEqual(len(fig.axes), 5)
            fig.canvas.draw()
        finally:
            visualize_mme._INTERACTIVE = previous
            if 'fig' in locals():
                compare_mme.viz._matplotlib()[1].close(fig)

    def test_cli_writes_json_and_markdown(self):
        rng = np.random.default_rng(13)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference.ply"
            candidate = root / "candidate.ply"
            evaluation.write_point_cloud_ply(reference, rng.normal(size=(128, 3)))
            evaluation.write_point_cloud_ply(candidate, rng.normal(size=(128, 3)))
            metrics = root / "metrics.json"
            summary = root / "summary.md"
            with redirect_stdout(io.StringIO()):
                code = evaluation.main([
                    "--reference", str(reference), "--candidate", str(candidate),
                    "--reference-name", "A", "--candidate-name", "B",
                    "--output-json", str(metrics), "--output-markdown", str(summary),
                ])
            self.assertEqual(code, 0)
            data = json.loads(metrics.read_text())
            self.assertEqual(data["reference"]["name"], "A")
            self.assertEqual(data["candidate"]["name"], "B")
            self.assertIn("density_normalized", data)
            self.assertIn("Density-normalized MapEval comparison", summary.read_text())
            self.assertIn("Map quality evaluation", summary.read_text())
            self.assertEqual(data["inputs"], {"reference": "reference.ply",
                                              "candidate": "candidate.ply"})


if __name__ == "__main__":
    unittest.main()
