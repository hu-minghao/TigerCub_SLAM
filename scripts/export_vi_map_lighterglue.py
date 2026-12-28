#!/usr/bin/env python3
"""Export XFeat's LighterGlue weights with dynamic point counts for CPU map recovery.

Uses Kornia's LightGlue implementation. Supply an existing xfeat-lighterglue.pt
checkpoint. No model or image is downloaded by this exporter.
"""
import argparse
import os
from pathlib import Path
import tempfile

from kornia.feature.lightglue import LightGlue
import numpy as np
import onnxruntime as ort
import torch


class PairMatcher(torch.nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.net = LightGlue(features=None, input_dim=64, descriptor_dim=96,
                             num_heads=1, n_layers=6, flash=False, mp=False,
                             depth_confidence=-1, width_confidence=-1,
                             filter_threshold=.1, weights=None)
        raw = torch.load(weights, map_location="cpu", weights_only=True)
        state = {}
        for name, value in raw.items():
            if not name.startswith("matcher."):
                continue
            name = name[len("matcher."):]
            for i in range(6):
                for block in ("self_attn", "cross_attn"):
                    name = name.replace(f"{block}.{i}.", f"transformers.{i}.{block}.")
            state[name] = value
        # Some Kornia versions persist this deterministic early-stop buffer.
        # Early stopping is disabled. Require every learned tensor to be present.
        if "confidence_thresholds" in self.net.state_dict():
            state.setdefault("confidence_thresholds", self.net.confidence_thresholds)
        self.net.load_state_dict(state, strict=True)

    def reference(self, query, reference):
        def unpack(feature):
            # Coordinates are already centred and divided by half the longest side.
            return {"keypoints": feature[None, :, :2] + 1.,
                    "image_size": feature.new_full((1, 2), 2.),
                    "descriptors": feature[None, :, 2:]}
        result = self.net({"image0": unpack(query), "image1": unpack(reference)})
        return torch.stack([result["matches0"][0].float(), result["matching_scores0"][0]], dim=1)


    def encode(self, packed):
        phase = self.net.posenc.Wr(packed[:, :2])
        return self.net.input_proj(packed[:, 2:]), phase.cos(), phase.sin()

    @staticmethod
    def attend(layer, features, cos, sin):
        def rotate(x):
            even, odd = x[:, 0::2], x[:, 1::2]
            real = even*cos - odd*sin
            imag = even*sin + odd*cos
            return torch.stack((real, imag), dim=2).reshape(-1, 96)
        combined = layer.Wqkv(features).reshape(-1, 96, 3)
        attn = rotate(combined[:, :, 0]) @ rotate(combined[:, :, 1]).t()
        update = layer.out_proj(torch.softmax(attn * (96**-.5), 1) @ combined[:, :, 2])
        return features + layer.ffn(torch.cat((features, update), dim=1))

    def forward(self, query, reference):
        # Specialize the six single-head layers to one unpadded pair. Keeping
        # all attention products rank two avoids dynamic ONNX rank inference.
        x, cx, sx = self.encode(query)
        y, cy, sy = self.encode(reference)
        for block in self.net.transformers:
            x = self.attend(block.self_attn, x, cx, sx)
            y = self.attend(block.self_attn, y, cy, sy)
            cross = block.cross_attn
            weights = (cross.to_qk(x) @ cross.to_qk(y).t()) * cross.scale
            to_x = cross.to_out(torch.softmax(weights, 1) @ cross.to_v(y))
            to_y = cross.to_out(torch.softmax(weights.t(), 1) @ cross.to_v(x))
            x = x + cross.ffn(torch.cat((x, to_x), dim=1))
            y = y + cross.ffn(torch.cat((y, to_y), dim=1))

        head = self.net.log_assignment[-1]
        similarity = (head.final_proj(x) @ head.final_proj(y).t()) * (96**-.5)
        score = torch.log_softmax(similarity, 0) + torch.log_softmax(similarity, 1)
        score = score + torch.nn.functional.logsigmoid(head.matchability(x))
        score = score + torch.nn.functional.logsigmoid(head.matchability(y)).t()
        max_log, indices = score.max(1)
        unique = score.argmax(0)[indices] == torch.arange(query.size(0))
        confidence = torch.where(unique, max_log.exp(), 0.)
        index = torch.where(confidence > .1, indices.float(), -1.)
        return torch.stack((index, confidence), dim=1)


def example(n, m):
    keys = torch.rand(max(n, m), 2) * 2 - 1
    features = torch.nn.functional.normalize(torch.randn(max(n, m), 64), dim=1)
    x = torch.cat((keys, features), dim=1)
    return x[:n], x[:m].roll(7, 0).clone()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.weights.resolve() == args.output.resolve():
        parser.error("Output must be different from original checkpoint")
    torch.manual_seed(47)
    torch.set_num_threads(1)
    model = PairMatcher(args.weights).eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        path = Path(tmp) / "glue.onnx"
        torch.onnx.export(model, example(72, 95), str(path), opset_version=17,
                          input_names=["query", "reference"], output_names=["matches"],
                          dynamic_axes={"query": {0: "n"}, "reference": {0: "m"},
                                        "matches": {0: "n"}})
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        ort_model = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        for n, m in [(20, 37), (227, 100), (768, 392)]:
            a, b = example(n, m)
            expected = model.reference(a, b).numpy()
            actual = ort_model.run(None, {"query": a.numpy(), "reference": b.numpy()})[0]
            np.testing.assert_array_equal(actual[:, 0], expected[:, 0])
            np.testing.assert_allclose(actual[:, 1], expected[:, 1], atol=.001, rtol=.001)
            if not np.any(expected[:, 0] >= 0):
                raise RuntimeError("Parity check contains no accepted correspondence")
            print(n, m, "accepted", int((actual[:, 0] >= 0).sum()))
        os.replace(path, args.output)


if __name__ == "__main__":
    main()
