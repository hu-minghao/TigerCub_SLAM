#!/usr/bin/env python3
"""Export an installed, trusted XFeat checkout for Tiger's CPU map worker.

Usage: python3 scripts/export_vi_map_xfeat.py /path/to/accelerated_features model.onnx
Requires PyTorch, ONNX and ONNX Runtime for the export and parity check only.
No downloads. The checkout supplies both the network definition and the weights.
"""
import argparse
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F


class SparseFeatures(torch.nn.Module):
    def __init__(self, source):
        super().__init__()
        sys.path.insert(0, str(source.resolve()))
        from modules.model import XFeatModel
        self.net = XFeatModel()
        weights = torch.load(source / "weights/xfeat.pt", map_location="cpu", weights_only=True)
        self.net.load_state_dict(weights)
        # The original Tensor.unfold needs a static input height for ONNX.
        # PixelUnshuffle has the same channel order for the grayscale branch.
        self.net._unfold2d = lambda x, ws: F.pixel_unshuffle(x, ws)

    def forward(self, image):
        # BCHW grayscale in [0,255], height and width are multiples of 32.
        _, _, h, w = image.shape
        dense, logits, reliability = self.net(image)
        heat = F.pixel_shuffle(logits.softmax(1)[:, :64], 8)
        peaks = (heat == F.max_pool2d(heat, 5, 1, 2)) & (heat > .05)
        # Rank by detector confidence and descriptor reliability.
        confidence = heat * F.interpolate(reliability, scale_factor=8., mode="bilinear",
                                          align_corners=False)
        scores, ids = torch.topk((peaks * confidence).flatten(), 768)
        x = (ids % w).float()
        y = torch.div(ids, w, rounding_mode="floor").float()
        grid = torch.stack([2. * x / (w-1) - 1., 2. * y / (h-1) - 1.], -1)
        local = F.grid_sample(F.normalize(dense, dim=1), grid.view(1, 768, 1, 2),
                              mode="bicubic", align_corners=False)[0, :, :, 0]
        return torch.stack([x, y, scores], -1), F.normalize(local.T, dim=1)


def check(model, path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    for size in [(320, 448), (512, 512)]:
        image = torch.rand(1, 1, *size) * 255.
        expected, descriptors = [x.numpy() for x in model(image)]
        actual, test = session.run(None, {"gray": image.numpy()})
        # Reordering by a near-tie in the ranking is immaterial.
        reference = {tuple(p[:2]): d for p, d in zip(expected, descriptors) if p[2] > 0.}
        errors = [np.linalg.norm(d - reference[tuple(p[:2])]) for p, d in zip(actual, test)
                  if p[2] > 0. and tuple(p[:2]) in reference]
        if len(errors) < max(10, .98 * len(reference)) or max(errors) > .002:
            raise RuntimeError(f"ONNX feature mismatch {size}, {len(errors)}/{len(reference)}")
        print(f"{size}: {len(errors)}/{len(reference)} agreeing locations, "
              f"max descriptor error {max(errors):.6g}")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.resolve() == (args.checkout / "weights/xfeat.pt").resolve():
        parser.error("Output must be different from original checkpoint")
    torch.manual_seed(3)
    torch.set_num_threads(1)
    model = SparseFeatures(args.checkout).eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        path = Path(tmp) / "xfeat.onnx"
        torch.onnx.export(model, torch.zeros(1, 1, 320, 448), str(path), opset_version=17,
                          input_names=["gray"], output_names=["keypoints", "descriptors"],
                          dynamic_axes={"gray": {2: "height", 3: "width"}})
        check(model, path)
        os.replace(path, args.output)


if __name__ == "__main__":
    main()
