#!/usr/bin/env python3
"""Prepare a trusted local global descriptor for CPU VI map retrieval.

Examples:
    export_vi_map_retrieval.py hfnet hfnet_480x640.onnx hfnet-global.onnx
    export_vi_map_retrieval.py resnet18 ResNet18_512_eigenplaces.pth eigen.onnx

No network access. ResNets accept the official CosPlace or EigenPlaces state
dictionary and embed their RGB normalization into the exported model.
"""
import argparse
import os
from pathlib import Path
import tempfile

import numpy as np
import onnx
import onnxruntime as ort


def ort_descriptor(path, data, output=None):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    feature = session.run([output] if output else None, {session.get_inputs()[0].name: data})[0]
    return feature.reshape(-1)


def export_hfnet(source, model):
    # Existing TF exports use NHWC, raw float grayscale in [0,255]. Remove
    # the SuperPoint heads; keypoint extraction remains independently selectable.
    original = onnx.load(str(source))
    entry = next(i for i in original.graph.input if i.name == "image:0")
    shape = tuple(d.dim_value for d in entry.type.tensor_type.shape.dim)
    if len(shape) != 4 or shape[0] != 1 or shape[3] != 1 or 0 in shape:
        raise ValueError("Expected fixed NHWC grayscale HF-Net")
    data = np.random.default_rng(7).uniform(0, 255, shape).astype(np.float32)
    reference = ort_descriptor(source, data, "global_descriptor:0")
    # Old tf2onnx exports may declare IR 3 despite non-input initializers.
    original.ir_version = max(original.ir_version, 4)
    trimmed = onnx.utils.Extractor(original).extract_model(["image:0"], ["global_descriptor:0"])
    onnx.checker.check_model(trimmed)
    onnx.save(trimmed, str(model))
    return reference, data


def export_places(source, model, backbone, height, width):
    import torch
    from torch import nn
    import torch.nn.functional as F
    import torchvision.models as models

    torch.set_num_threads(1)
    weights = torch.load(source, map_location="cpu", weights_only=True)

    class Places(nn.Module):
        def __init__(self):
            super().__init__()
            network = getattr(models, backbone)(weights=None)
            self.encoder = nn.Sequential(*list(network.children())[:-2])
            self.encoder.load_state_dict({k[len("backbone."):]: v for k, v in weights.items()
                                          if k.startswith("backbone.")})
            self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
            self.register_buffer("power", weights["aggregation.1.p"])
            self.register_buffer("matrix", weights["aggregation.3.weight"])
            self.register_buffer("bias", weights["aggregation.3.bias"])

        def forward(self, image):
            rgb = (image / 255. - self.mean) / self.std
            features = F.normalize(self.encoder(rgb), dim=1)
            pooled = features.clamp_min(1e-6).pow(self.power).mean((-2, -1)).pow(1. / self.power)
            return F.normalize(F.linear(pooled, self.matrix, self.bias), dim=1)

    with torch.inference_mode():
        net = Places().eval()
        data = torch.rand((1, 1, height, width), generator=torch.Generator().manual_seed(7)) * 255.
        reference = net(data).numpy().reshape(-1)
        torch.onnx.export(net, data, str(model), opset_version=17, input_names=["gray"],
                          output_names=["descriptor"])
    return reference, data.numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backbone", choices=["hfnet", "resnet18", "resnet50", "boq50",
                                             "boqdino", "salad", "megaloc", "dino-s"])
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--height", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--checkout", type=Path, help="Trusted local source of the VPR model")
    parser.add_argument("--dinov2", type=Path, help="Local DINOv2 source for SALAD or BoQ")
    args = parser.parse_args()
    if args.output.resolve() == args.source.resolve():
        parser.error("Output must be different from original model")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        model = Path(directory) / "global.onnx"
        if args.backbone == "hfnet":
            expected, data = export_hfnet(args.source, model)
        elif args.backbone.startswith("resnet"):
            expected, data = export_places(args.source, model, args.backbone,
                                           args.height or 288, args.width or 288)
        else:
            from vi_map_vpr_models import export
            default = 384 if args.backbone == "boq50" else 322
            expected, data = export(args.backbone, args.checkout, args.source, args.dinov2,
                                    model, args.height or default, args.width or default)
        actual = ort_descriptor(model, data)
        delta = np.linalg.norm(expected - actual)
        if not np.isfinite(delta) or delta > .002 or abs(np.linalg.norm(actual) - 1) > .01:
            raise RuntimeError(f"Descriptor mismatch or invalid norm, L2 difference {delta}")
        print(args.output, data.shape, actual.size, "L2 difference", delta)
        os.replace(model, args.output)


if __name__ == "__main__":
    main()
