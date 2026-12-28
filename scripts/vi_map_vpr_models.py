"""Offline adapters for the authors' local VPR checkouts and checkpoints.

Only run this on trusted source directories. Nothing is fetched by this module.
BoQ and SALAD constructors normally use torch.hub. Supply a local, untrained
DINOv2-B/14 instead and strictly load the complete published state dictionary.
"""
import importlib.util
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch import nn


def module(source, filename):
    path = Path(source) / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def model(method, checkout, weights, dinov2=None):
    if checkout is None:
        raise ValueError("Specify the author's local repository with --checkout")
    if method == "megaloc":
        from safetensors.torch import load_file

        encoder = module(checkout, "megaloc_model.py").MegaLoc()
        encoder.load_state_dict(load_file(str(weights)))
        return encoder

    state = torch.load(weights, map_location="cpu", weights_only=True)
    if method != "boq50":
        if not dinov2:
            raise ValueError("Specify a local DINOv2 repository with --dinov2")
        sys.path.insert(0, str(dinov2))
        from dinov2.hub.backbones import dinov2_vitb14, dinov2_vits14
        if method == "dino-s":
            encoder = dinov2_vits14(pretrained=False)
            encoder.load_state_dict(state)
            return encoder
        dino = dinov2_vitb14(pretrained=False)

    if method == "salad":
        with patch.object(torch.hub, "load", return_value=dino):
            encoder = module(checkout, "models/backbones/dinov2.py").DINOv2(
                num_trainable_blocks=4, norm_layer=True, return_token=True)
        pool = module(checkout, "models/aggregators/salad.py").SALAD(
            num_channels=768, num_clusters=64, cluster_dim=128, token_dim=256)
    elif method in ("boq50", "boqdino"):
        backbone = module(checkout, "src/backbones.py")
        if method == "boq50":
            encoder = backbone.ResNet(backbone_name="resnet50", pretrained=False,
                                      crop_last_block=True, unfreeze_n_blocks=0)
        else:
            with patch.object(torch.hub, "load", return_value=dino):
                encoder = backbone.DinoV2()
        pool = module(checkout, "src/boq.py").BoQ(
            in_channels=encoder.out_channels if method == "boq50" else 768,
            proj_channels=512 if method == "boq50" else 384,
            num_queries=64, num_layers=2, row_dim=32)
    else:
        raise ValueError(method)

    class Place(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = encoder
            self.aggregator = pool

        def forward(self, x):
            output = self.aggregator(self.backbone(x))
            return output if method == "salad" else output[0]

    network = Place()
    network.load_state_dict(state)
    return network


class GrayPlaces(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network
        for key, channels in (("mean", [.485, .456, .406]), ("std", [.229, .224, .225])):
            self.register_buffer(key, torch.tensor(channels).reshape(1, 3, 1, 1))

    def forward(self, image):
        return self.network((image / 255. - self.mean) / self.std)


def export(method, checkout, weights, dinov2, path, height, width):
    if method != "boq50" and (height % 14 or width % 14):
        raise ValueError("Use multiples of 14 for the DINOv2 patch size")
    torch.set_num_threads(1)
    if hasattr(torch.backends, "mha"):
        torch.backends.mha.set_fastpath_enabled(False)
    net = GrayPlaces(model(method, checkout, weights, dinov2)).eval()
    with torch.no_grad():
        image = torch.rand((1, 1, height, width), generator=torch.Generator().manual_seed(7)) * 255.
        reference = net(image).numpy().reshape(-1)
        if method == "dino-s":
            # Match the normalization used by both the runtime and evaluator.
            net = nn.Sequential(net, L2Normalize())
            reference = net(image).numpy().reshape(-1)
        torch.onnx.export(net, image, str(path), opset_version=17, input_names=["gray"],
                          output_names=["descriptor"])
    return reference, image.numpy()


class L2Normalize(nn.Module):
    def forward(self, x):
        return torch.nn.functional.normalize(x, dim=-1)
