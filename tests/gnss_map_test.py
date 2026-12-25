"""An OSM export is display data only. Keep geographic coordinates in lon, lat order."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_gnss_map import convert


class MapTest(unittest.TestCase):
    def test_map_and_missing_nodes(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "map.json", Path(tmp) / "map.geojson"
            src.write_text(json.dumps(dict(elements=[
                dict(type="node", id=i, lat=y, lon=x) for i, x, y in
                [(1, 8, 49), (2, 8.01, 49), (3, 8.01, 49.01)]
            ] + [
                dict(type="way", id=101, nodes=[1, 2], tags={"highway": "residential",
                        "name": "Hauptstraße", "addr:housenumber": "2"}),
                dict(type="way", id=102, nodes=[1, 4, 3], tags={"railway": "rail"}),
                dict(type="way", id=103, nodes=[1, 2, 3, 1], tags={"building": "yes"}),
                dict(type="way", id=104, tags={"waterway": "river"}, geometry=[
                     dict(lat=49, lon=8), dict(lat=49.2, lon=8.2)])
            ])))
            self.assertEqual(convert(src, dst), 3)
            data = json.loads(dst.read_text())
            self.assertIn("OpenStreetMap", data["attribution"])
            road, building, river = data["features"]
            self.assertEqual(road["geometry"]["coordinates"][0], [8, 49])
            self.assertNotIn("addr:housenumber", road["properties"])
            self.assertEqual(road["properties"]["name"], "Hauptstraße")
            self.assertEqual(building["geometry"]["type"], "Polygon")
            self.assertEqual(river["geometry"]["type"], "LineString")
            with self.assertRaises(FileExistsError):
                convert(src, dst)


if __name__ == "__main__":
    unittest.main()
