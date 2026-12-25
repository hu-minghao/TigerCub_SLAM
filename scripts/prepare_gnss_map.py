#!/usr/bin/env python3
"""Convert a local OSM API map.json or Overpass 'out geom' export to GeoJSON.

Supply only a small region covering your route. Coordinates stay in WGS84.
The file is a derivative database attributed to OpenStreetMap contributors.
"""
import argparse
import json
import math
from pathlib import Path

TAGS = ("highway", "building", "railway", "waterway", "natural", "landuse", "leisure")


def point(node):
    lon, lat = float(node["lon"]), float(node["lat"])
    if not (abs(lat) <= 90 and abs(lon) <= 180 and math.isfinite(lon + lat)):
        raise ValueError("Invalid WGS84 geometry")
    return [lon, lat]


def convert(source, target):
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    elements = json.loads(source.read_text(encoding="utf-8"))["elements"]
    nodes = {e["id"]: point(e) for e in elements if e["type"] == "node"}
    features = []
    for e in elements:
        tags = e.get("tags", {})
        if e["type"] != "way" or not any(k in tags for k in TAGS):
            continue
        if "geometry" in e:
            coords = [point(p) if p else None for p in e["geometry"]]
        else:
            coords = [nodes.get(i) for i in e.get("nodes", [])]
        # Missing boundary nodes must not create a fictitious link.
        if len(coords) < 2 or None in coords:
            continue
        area = (len(coords) >= 4 and coords[0] == coords[-1] and
                tags.get("area") != "no" and
                ("highway" not in tags and "railway" not in tags or tags.get("area") == "yes"))
        properties = {k: tags[k] for k in TAGS if k in tags}
        if ("highway" in tags or "waterway" in tags) and tags.get("name"):
            properties["name"] = tags["name"]
        features.append(dict(type="Feature", id=e["id"], properties=properties,
                             geometry=dict(type="Polygon" if area else "LineString",
                                           coordinates=[coords] if area else coords)))
    if not features:
        raise ValueError("No drawable OSM ways")
    geo = dict(type="FeatureCollection", attribution="© OpenStreetMap contributors",
               license="https://opendatacommons.org/licenses/odbl/1-0/",
               source="https://www.openstreetmap.org/copyright", features=features)
    encoded = json.dumps(geo, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if len(encoded.encode("utf-8")) > 32 * 1024 * 1024:
        raise ValueError("Select a smaller region for the 3D viewer (maximum 32 MiB)")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as out:
        out.write(encoded)
    return len(features)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local OSM JSON file")
    parser.add_argument("target", type=Path, help="New file, usually MAV0/gnss0/map.geojson")
    args = parser.parse_args()
    print(f"Wrote {convert(args.source, args.target)} ways to {args.target}")
