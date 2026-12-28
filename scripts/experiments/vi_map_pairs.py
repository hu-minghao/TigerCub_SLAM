#!/usr/bin/env python3
"""Offline CPU matcher comparison for the optional vi_map_recall executable.

Use the same retrieval vectors, reference camera poses and selected exposures for
every matcher. The input NPZ is from evaluate_vi_retrieval.py. A and B are
chosen without query pose or ground truth. For the native Tiger map instead of
this two-pair diagnostic, use vi_map_recall directly.

Set PYTHONPATH to trusted upstream checkouts of the chosen matcher. Supply
local checkpoints with repeated --weights DIR. No automatic model downloads.
"""
import argparse
import csv
import math
import os
from pathlib import Path
import sys
import time
from urllib.parse import urlparse

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def jobs(descriptors, gallery):
    with gallery.open() as stream:
        references = list(csv.DictReader(stream))
    stamps = [int(row["timestamp_ns"]) for row in references]
    with np.load(descriptors, allow_pickle=False) as data:
        lookup = {t: i for i, t in enumerate(data["reference_stamps"])}
        database = data["reference"][[lookup[t] for t in stamps]]
        queries, features = data["query_stamps"], data["query"]

    def values(columns):
        return np.array([[float(row[k]) for k in columns] for row in references])

    centres = values(("tx", "ty", "tz"))
    axes = Rotation.from_quat(values(("qx", "qy", "qz", "qw"))).as_matrix()[:, :, 2]
    for t, vector in zip(queries, features):
        scores = database @ vector
        first = int(np.argmax(scores))
        separation = np.linalg.norm(centres - centres[first], axis=1)
        cosine = axes @ axes[first]
        active = (separation >= .15) & (separation <= .85) & (cosine > .865)
        if not active.any():
            active = (separation >= .10) & (cosine > .74)
        if active.any():
            second = int(np.argmax(np.where(active, scores, -np.inf)))
            yield int(t), (stamps[first], stamps[second])


def image(path):
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(path)
    return im


def mutual(a, b, norm, ratio, limit):
    pa, da = a
    pb, db = b
    if min(len(pa), len(pb)) < 2:
        return np.empty((0, 2)), np.empty((0, 2))
    matcher = cv2.BFMatcher(norm)
    back = matcher.match(db, da)
    good = [x for x, y in matcher.knnMatch(da, db, k=2)
            if x.distance < min(limit, ratio*y.distance)
            and back[x.trainIdx].trainIdx == x.queryIdx]
    return pa[[m.queryIdx for m in good]], pb[[m.trainIdx for m in good]]


def dense(torch, flow, prob, shape):
    # Fixed sampling grid in the query image for both pairs.
    h, w = shape
    th, tw = prob.shape
    yy, xx = torch.meshgrid(torch.arange(5, th-1, 10), torch.arange(5, tw-1, 10),
                            indexing="ij")
    y, x = yy.reshape(-1), xx.reshape(-1)
    r = flow[y, x]
    keep = (prob[y, x] > .2) & (r.abs().amax(1) < .995)
    points = torch.stack(((x+.5)*w/tw-.5, (y+.5)*h/th-.5), dim=1)
    other = (r[keep]+1)*torch.tensor([w/2, h/2])-.5
    return points[keep].numpy(), other.numpy()


def local_weights(torch, directories, dino):
    # Only inside this single-purpose process. Several upstream classes call
    # torch.hub on construction, even when an offline cache was requested.
    def load(url, *args, **kwargs):
        filename = Path(urlparse(str(url)).path).name
        if filename == "depth-save.pth":
            filename = "disk-depth.pth"
        for directory in directories:
            path = directory / filename
            if path.is_file():
                return torch.load(path, map_location="cpu", weights_only=True,
                                  mmap=path.stat().st_size > 600_000_000)
        raise FileNotFoundError(f"Supply {filename} with --weights DIR")

    original = torch.hub.load

    def backbone(repo_or_dir, model, *args, **kwargs):
        if model != "dinov3_vitl16" or kwargs.get("pretrained", True) or not dino:
            raise ValueError("RoMa v2 requires --dinov3 and a local checkpoint")
        return original(str(dino), model, source="local", pretrained=False, weights=None)

    torch.hub.load_state_dict_from_url = load
    torch.hub.load = backbone
    return load


def learned(args, torch, n):
    name = args.model
    load = local_weights(torch, args.weights, args.dinov3)

    def gray(a):
        return torch.from_numpy(a.copy()).float()[None, None]/255.

    def rgb(a):
        return gray(a).repeat(1, 3, 1, 1)

    if name in ("xfeat", "xfeat-lg", "xfeat-flexglue", "tinyroma"):
        from modules.xfeat import XFeat
        detector = XFeat(weights=load("xfeat.pt"), top_k=n)
        if name == "tinyroma":
            from romatch import tiny_roma_v1_outdoor
            net = tiny_roma_v1_outdoor(device="cpu", weights=load("tiny_roma_v1_outdoor.pth"),
                                       xfeat=detector.net).eval()

            def tiny(a, b):
                w, p = net.match(rgb(a), rgb(b))
                return dense(torch, w[0, :, :, 2:], p[0], a.shape)
            return tiny

        def fetch(im):
            result = detector.detectAndCompute(gray(im))[0]
            result["image_size"] = im.shape[::-1]
            return result

        if name == "xfeat-flexglue":
            from flexglue import FlexGlue
            matcher = FlexGlue(mp=None).eval()

            def flex(a, b):
                x, y = fetch(a)["keypoints"], fetch(b)["keypoints"]
                if not len(x) or not len(y):
                    return x[:0].numpy(), y[:0].numpy()
                # FlexGlue uses corner coordinates. Give its dense encoder
                # images and keypoints only, keeping Tiger's measured pixels
                # and integer-centred coordinates in the exported matches.
                pair = matcher.match({"image": rgb(a), "keypoints": x[None] + .5},
                                     {"image": rgb(b), "keypoints": y[None] + .5},
                                     sparse=True)
                indices = pair["matches0"][0]
                keep = indices >= 0
                return x[keep].numpy(), y[indices[keep]].numpy()
            return flex

        def xfeat(a, b):
            x, y = fetch(a), fetch(b)
            if name == "xfeat-lg":
                return detector.match_lighterglue(x, y)[:2]
            return mutual((x["keypoints"].numpy(), x["descriptors"].numpy()),
                          (y["keypoints"].numpy(), y["descriptors"].numpy()),
                          cv2.NORM_L2, .93, math.sqrt(.78))
        return xfeat

    if name in ("aliked", "superpoint", "disk"):
        import lightglue as lg
        cls = dict(aliked=lg.ALIKED, superpoint=lg.SuperPoint, disk=lg.DISK)[name]
        detector = cls(max_num_keypoints=n).eval()
        model = lg.LightGlue(features=name, flash=False).eval()

        def light(a, b):
            x = detector.extract(rgb(a), resize=None)
            y = detector.extract(rgb(b), resize=None)
            matches = model(dict(image0=x, image1=y))["matches"][0]
            return (x["keypoints"][0, matches[:, 0]].numpy(),
                    y["keypoints"][0, matches[:, 1]].numpy())
        return light

    if name in ("loma64", "loma128"):
        import loma
        cfg = loma.LoMaB64 if name == "loma64" else loma.LoMaB128
        net = loma.LoMa(cfg(mp=False, compile=False, num_keypoints=n)).eval()
        for layer in net.modules():
            if hasattr(layer, "amp"):
                layer.amp = False
        return lambda a, b: net.match(rgb(a), rgb(b))

    if name == "roma2":
        from dataclasses import replace
        import romav2
        cfg = romav2.RoMaV2.Cfg(setting="turbo", compile=False)
        cfg = replace(cfg, descriptor=replace(cfg.descriptor, enable_amp=False),
                      matcher=replace(cfg.matcher, enable_amp=False))
        net = romav2.RoMaV2(cfg).eval()
        for layer in net.modules():
            if hasattr(layer, "enable_amp"):
                layer.enable_amp = False

        def roma(a, b):
            prediction = net.match(rgb(a), rgb(b))
            return dense(torch, prediction["warp_AB"][0],
                         prediction["overlap_AB"][0, :, :, 0], a.shape)
        return roma

    if name == "eloftr":
        # Avoid requiring a training-only Lightning installation for inference.
        import types
        misc = types.ModuleType("src.utils.misc")

        def check(*_):
            raise ValueError("Nonfinite features in EfficientLoFTR")
        misc.detect_NaN = check
        sys.modules[misc.__name__] = misc
        from src.loftr import LoFTR, full_default_cfg, reparameter
        net = LoFTR(config=full_default_cfg)

        class ModelCheckpoint:
            pass
        alias = "pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint"
        with torch.serialization.safe_globals([(ModelCheckpoint, alias)]):
            net.load_state_dict(load("eloftr_outdoor.ckpt")["state_dict"])
        net = reparameter(net).eval()

        def efficient(a, b):
            data = dict(image0=gray(a), image1=gray(b))
            net(data)
            return data["mkpts0_f"].numpy(), data["mkpts1_f"].numpy()
        return efficient
    raise ValueError(name)


def build(args, n=768):
    if args.model in ("orb", "sift"):
        orb = args.model == "orb"
        detector = cv2.ORB_create(nfeatures=n) if orb else cv2.SIFT_create(nfeatures=n)

        def extract(a):
            k, d = detector.detectAndCompute(a, None)
            return np.asarray([m.pt for m in k], np.float32).reshape(-1, 2), d
        return lambda a, b: mutual(extract(a), extract(b), cv2.NORM_HAMMING if orb
                                   else cv2.NORM_L2, .82, 82 if orb else 999)
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(7)
    with torch.inference_mode():
        net = learned(args, torch, n)
    return torch.inference_mode()(net)


def gardens(root, match, output):
    def load(group, i):
        return cv2.resize(image(root / group / f"Image{i:03d}.jpg"), (512, 288))
    with output.open("x") as stream:
        writer = csv.writer(stream)
        writer.writerow(["index", "matches", "inliers", "cells", "elapsed_ms"])
        for i in range(0, 200, 5):
            a, b = load("night_right", i), load("day_left", i)
            start = time.perf_counter()
            x, y = match(a, b)
            elapsed = (time.perf_counter() - start)*1e3
            mask = None
            if len(x) >= 14:
                _, mask = cv2.findFundamentalMat(x, y, cv2.USAC_MAGSAC, 1.5, .999, 5000)
            good = x[mask.ravel() == 1] if mask is not None else np.empty((0, 2))
            cells = np.unique((good*4/np.array(a.shape[::-1])).astype(int), axis=0)
            writer.writerow([i, len(x), len(good), len(cells), elapsed])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("orb", "sift", "xfeat", "xfeat-lg", "xfeat-flexglue",
                                         "aliked",
                                         "superpoint", "disk", "loma64", "loma128",
                                         "eloftr", "tinyroma", "roma2"))
    for name in ("survey_mav0", "query_mav0", "reference_views", "descriptors", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--gardens", type=Path)
    parser.add_argument("--weights", type=Path, action="append", default=[])
    parser.add_argument("--dinov3", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(7)
    requests = list(jobs(args.descriptors, args.reference_views))
    if not requests:
        raise ValueError("No pairs with a usable baseline")

    def fetch(root, stamp):
        return image(root / "cam0/data" / f"{stamp}.png")

    match = build(args)
    stamp, references = requests[min(13, len(requests)-1)]
    match(fetch(args.query_mav0, stamp), fetch(args.survey_mav0, references[0]))
    if args.gardens:
        gardens(args.gardens, match, args.output.with_suffix(".gardens.csv"))
    with args.output.open("x") as stream:
        for i, (stamp, references) in enumerate(requests):
            q = fetch(args.query_mav0, stamp)
            for t in references:
                r = fetch(args.survey_mav0, t)
                start = time.perf_counter()
                a, b = match(q, r)
                elapsed = (time.perf_counter() - start)*1e3
                pairs = np.column_stack([a, b])
                pairs = pairs[np.all(np.isfinite(pairs), axis=1)]
                stream.write(f"{stamp} {t} {len(pairs)} {elapsed:.3f}\n")
                np.savetxt(stream, pairs, fmt="%.4f")
            if i % 35 == 0:
                print(args.model, i+1, "/", len(requests), flush=True)


if __name__ == "__main__":
    main()
