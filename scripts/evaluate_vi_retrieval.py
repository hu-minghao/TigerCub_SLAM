#!/usr/bin/env python3
"""Measure single-image candidate retrieval with fixed references and no pose prediction.

Gardens Point uses the three real traversals, each indexed from 0 through 199.
For calibrated sessions, supply the output of vi_map_recall and the two MAV0
paths. The survey run alone determines the transform to the motion capture frame.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

import evaluate_euroc
import evaluate_vi_map as vi


class Descriptor:
    def __init__(self, path):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.input, = self.session.get_inputs()
        self.output, = self.session.get_outputs()
        s = self.input.shape
        if len(s) != 4 or s[0] != 1 or (s[1] != 1 and s[3] != 1):
            raise ValueError("Expected a one-channel float32 ONNX export")
        self.h, self.w = s[2:] if s[1] == 1 else s[1:3]

    def __call__(self, image):
        data = cv2.resize(image, (self.w, self.h)).astype(np.float32).reshape(self.input.shape)
        return self.session.run(None, {self.input.name: data})[0].reshape(-1)


def torch_descriptor(args):
    """Optional, unexported comparison models, as used for the large CPU runs."""
    import torch
    from vi_map_vpr_models import GrayPlaces, model
    torch.set_num_threads(1)
    side = args.side or (384 if args.torch_backbone == "boq50" else 322)
    if side < 64 or (args.torch_backbone != "boq50" and side % 14):
        raise ValueError("Use a valid side length (a multiple of 14 for DINOv2)")
    network = GrayPlaces(model(args.torch_backbone, args.checkout,
                               args.model, args.dinov2)).eval()

    @torch.inference_mode()
    def descriptor(image):
        gray = torch.from_numpy(cv2.resize(image, (side, side))).float()
        return network(gray.view(1, 1, side, side)).cpu().numpy().reshape(-1)
    return descriptor


def extract(paths, model):
    vectors, durations = [], []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(path)
        start = perf_counter()
        d = np.asarray(model(image), dtype=np.float32).reshape(-1)
        durations.append((perf_counter() - start) * 1e3)
        n = np.linalg.norm(d)
        if not (np.isfinite(n) and n > 1e-8):
            raise ValueError(f"Invalid descriptor on {path}")
        vectors.append(d / n)
    return np.stack(vectors), np.array(durations)


def recall(query, database, correct):
    if not len(query) or correct.shape != (len(query), len(database)):
        raise ValueError("Empty queries or inconsistent correspondence table")
    start = perf_counter()
    rank = np.argsort(-(query @ database.T), axis=1, kind="stable")
    ms = 1000. * (perf_counter() - start) / len(query)
    hits = np.take_along_axis(correct, rank, axis=1)
    summary = {"queries": len(query), "references": len(database),
               "possible": int(hits.any(axis=1).sum()), "matrix_ranking_ms_per_query": ms}
    for k in (1, 5, 10):
        summary[f"correct_at_{k}"] = int(hits[:, :k].any(axis=1).sum())
    return summary, rank


def gardens(paths):
    groups = {}
    for name in ("day_right", "day_left", "night_right"):
        groups[name] = [paths / name / f"Image{i:03d}.jpg" for i in range(200)]
    return groups


def score_gardens(data):
    index = np.arange(200)
    gap = np.abs(index[None, :] - index[:, None])
    results = {}
    for query, base in (("day_left", "day_right"), ("night_right", "day_right"),
                        ("night_right", "day_left")):
        results[f"{query}_vs_{base}"] = {
            f"tolerance_{n}": recall(data[query], data[base], gap <= n)[0] for n in (0, 2)}
    return results


def image_paths(dataset, records):
    images = dataset / "cam0"
    lookup = {}
    for line in (images / "data.csv").read_text().splitlines():
        if line.startswith("#") or not line:
            continue
        stamp, filename = line.split(",")[:2]
        lookup[int(stamp)] = images / "data" / filename.strip()
    return [lookup[int(r["timestamp_ns"])] for r in records]


def survey(geometry):
    base, run, other, probe = geometry
    refs, queries = vi.read(probe / "reference_views.csv"), vi.read(probe / "cold_queries.csv")
    stamps = np.array([int(row["timestamp_ns"]) for row in queries], dtype=np.int64)
    mask, xyz, rot = vi.covered(other, stamps, 30_000_000)
    mount = evaluate_euroc.read_calibration(other / "cam0/sensor.yaml")
    centers = xyz + rot @ mount[:3, 3]
    axes = rot @ mount[:3, 2]
    world, t, _, _ = vi.registered(base, run, 30_000_000, 0)
    p, r = vi.poses(refs)
    ref = p @ world.T + t
    axes_ref = r[:, :, 2] @ world.T
    correct = ((np.linalg.norm(centers[:, None] - ref[None], axis=2) <= .50)
               & ((axes @ axes_ref.T) >= np.cos(np.deg2rad(30.))))
    return {"reference": image_paths(base, refs), "query": image_paths(other, queries)}, mask, correct


def run(model, out, gp=None, geometry=None):
    if gp is None and geometry is None:
        raise ValueError("Specify --gardens or --survey")
    out.mkdir(parents=True, exist_ok=True)
    groups = gardens(gp) if gp else {}
    if geometry:
        indoor, mask, correct = survey(geometry)
        groups.update(indoor)
    data, timings = {}, []
    for name, paths in groups.items():
        descriptors, durations = extract(paths, model)
        data[name] = descriptors
        timings.extend(durations.tolist())
        print(out.name, name, descriptors.shape, round(np.median(durations), 3), "ms", flush=True)
    result = {"descriptor_dim": data[name].shape[1],
              "median_ms": float(np.median(timings)), "p95_ms": float(np.percentile(timings, 95))}
    if gp:
        result["gardens"] = score_gardens(data)
    if geometry:
        result["survey"], _ = recall(data["query"][mask], data["reference"], correct)
        data["reference_stamps"] = np.array([int(row["timestamp_ns"]) for row in
                                             vi.read(geometry[3] / "reference_views.csv")])
        data["query_stamps"] = np.array([int(row["timestamp_ns"]) for row in
                                         vi.read(geometry[3] / "cold_queries.csv")])
    np.savez(out / "descriptors.npz", **data)
    (out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gardens", type=Path)
    parser.add_argument("--torch-backbone", choices=("megaloc", "dino-s", "boq50",
                                                   "boqdino", "salad"),
                        help="Use an upstream checkpoint in place of the exported ONNX file")
    parser.add_argument("--checkout", type=Path, help="Trusted model source for --torch-backbone")
    parser.add_argument("--dinov2", type=Path)
    parser.add_argument("--side", type=int, help="Image resolution for --torch-backbone")
    parser.add_argument("--survey", type=Path, nargs=4,
                        metavar=("MAP_MAV0", "MAP_OUTPUT", "QUERY_MAV0", "COLD_PROBE_OUTPUT"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.torch_backbone is None and (args.checkout or args.dinov2 or args.side):
        parser.error("Source and resolution options require --torch-backbone")
    descriptor = torch_descriptor(args) if args.torch_backbone else Descriptor(args.model)
    run(descriptor, args.output, args.gardens, args.survey)
