"""Extract per-layer activations from trained ResNet-18 and VGGFace models.

For one HDF5 stimulus slide (``Slide{N}.h5``, 18 stimuli x 224x224x3) and one
checkpoint, registers forward hooks on every leaf module of interest
(Conv2d, BatchNorm2d, ReLU, pooling, Linear, plus VGGFace-specific blocks)
and dumps the resulting ``{layer_name: (n_stimuli, flattened_units)}``
dict to a single ``.pkl`` file.

Output
------
``output_dir/<model>/activations_<slide>_<activ_type>_<seed>.pkl``  →
``dict[layer_name → ndarray]`` (matching the shared format used by all
other extractors in this release).

Usage
-----
::

    python extract_resnet18_vggface.py \\
        --model vggface_affectnet \\
        --in_weights models/checkpoints/vggface_affectnet_42.pth \\
        --hdf5_dir data/hdf5 \\
        --output_dir results/activations \\
        --slide Slide1 \\
        --activ_type trained \\
        --seed 42
"""

import os
import pickle
import logging
import argparse
from pathlib import Path
from typing import Dict, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.modules as mod
from torchvision import models, transforms
from torch.utils.data import DataLoader

from facenet_pytorch import InceptionResnetV1

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

activations: Dict[str, np.ndarray] = {}


def get_activation_hook(name: str):
    """Build a forward hook that writes ``(N, flattened_units)`` to ``activations[name]``."""
    def hook(module, input, output):
        activation = output.detach().cpu().numpy().reshape(output.size(0), -1)
        activations[name] = activation
    return hook


def model_activations(
    model: nn.Module,
    data: torch.Tensor,
    file_name: Union[str, None] = None,
    layer_types=None,
    device: str = "cpu",
) -> dict:
    """Forward *data* through *model*, capturing every leaf layer of the requested types.

    If ``file_name`` is provided, the resulting ``{layer_name: ndarray}`` dict
    is also pickled to that path.  Returns the dict either way.
    """
    model = model.to(device)
    model.eval()
    activations.clear()
    data = data.to(device)

    for name, layer in model.named_modules():
        if layer_types and type(layer) in layer_types:
            layer.register_forward_hook(get_activation_hook(name))

    with torch.no_grad():
        output = model(data)
        print("output", output)

    if file_name is not None:
        os.makedirs(os.path.dirname(os.path.abspath(file_name)), exist_ok=True)
        with open(file_name, "wb") as f:
            pickle.dump(activations, f)

    return activations


class InceptionResnetV1_Custom(InceptionResnetV1):
    """VGGFace2 InceptionResnetV1 with a custom 1792 → ``num_classes`` head.

    The original 1792 → 512 bottleneck (``last_linear`` / ``last_bn``) is
    replaced with identities so that the final classifier sees the full
    1792-dim block features directly — matching the architecture used in
    :mod:`src.training.train_vggface_affectnet`.
    """

    def __init__(self, num_classes: int = 3):
        super().__init__(pretrained=None, classify=True, num_classes=num_classes)
        self.last_linear = nn.Identity()
        self.last_bn = nn.Identity()
        self.logits = nn.Linear(1792, num_classes)


def build_model(model_name: str, in_weights: str, num_classes: int, device: str) -> nn.Module:
    """Instantiate the requested architecture and load weights from *in_weights*.

    ``model_name`` is one of ``resnet18``, ``resnet18_affectnet``,
    ``vggface``, ``vggface_affectnet``.  ``DataParallel``-style ``module.``
    prefixes are stripped from the state dict before loading.
    """
    if model_name in ("resnet18", "resnet18_affectnet"):
        model = models.resnet18(weights=None)
        in_feats = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(in_feats, num_classes))
    elif model_name in ("vggface", "vggface_affectnet"):
        model = InceptionResnetV1_Custom(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    state = torch.load(in_weights, map_location=device)
    if any(k.startswith("module.") for k in state.keys()):
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        logger.warning(f"Missing keys: {missing}")
    if unexpected:
        logger.warning(f"Unexpected keys: {unexpected}")
    model.to(device)
    model.eval()
    return model


def load_stimuli(hdf5_path: str, batch_size: int = 18) -> torch.Tensor:
    """Load up to *batch_size* images from an HDF5 ``Slide{N}.h5`` file.

    Returns a ``(N, 3, 224, 224)`` tensor with ImageNet normalisation applied.
    """
    import h5py
    from PIL import Image

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    with h5py.File(hdf5_path, "r") as fh:
        imgs = fh["images"][:batch_size]  # (N, H, W, C) or (N, C, H, W)

    tensors = []
    for img in imgs:
        if img.dtype != np.uint8:
            img = (img * 255).astype(np.uint8)
        pil = Image.fromarray(img)
        tensors.append(transform(pil))

    return torch.stack(tensors, dim=0)


def extract_activations(
    model: nn.Module,
    hdf5_path: str,
    output_file: str,
    model_name: str,
    device: str,
) -> Dict[str, np.ndarray]:
    """Hook every relevant leaf module and extract activations for one slide.

    Saves the ``{layer_name: ndarray}`` dict to ``output_file`` (a ``.pkl``)
    in the same format used by all other extractors in this release.
    """
    images = load_stimuli(hdf5_path)

    # Select layer types to hook
    layer_types = [
        mod.activation.ReLU,
        mod.batchnorm.BatchNorm2d,
        mod.conv.Conv2d,
        mod.linear.Linear,
        mod.pooling.AdaptiveAvgPool2d,
        mod.pooling.MaxPool2d,
    ]

    # Add VGGFace-specific block types if available
    try:
        from facenet_pytorch.models.inception_resnet_v1 import (
            Block35, Mixed_6a, Mixed_7a, Block8, Block17,
        )
        layer_types.extend([Block35, Mixed_6a, Mixed_7a, Block8, Block17])
    except ImportError:
        pass

    acts = model_activations(
        model, images, file_name=output_file, layer_types=layer_types, device=device
    )
    return acts


def main() -> None:
    """CLI entry point: build the model, run extraction, save the per-slide ``.pkl``."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True,
                        choices=["resnet18", "resnet18_affectnet", "vggface", "vggface_affectnet"])
    parser.add_argument("--in_weights", type=str, required=True,
                        help="Path to trained model checkpoint (.pth)")
    parser.add_argument("--hdf5_dir", type=str, default="data/hdf5",
                        help="Directory containing SlideN.h5 files")
    parser.add_argument("--output_dir", type=str, default="results/activations",
                        help="Directory to save activation .pkl files")
    parser.add_argument("--slide", type=str, default="Slide1",
                        help="Slide identifier, e.g. Slide1 ... Slide15")
    parser.add_argument("--activ_type", type=str, default="trained",
                        choices=["trained", "untrained"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_classes", type=int, default=3)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")

    model = build_model(args.model, args.in_weights, args.num_classes, device)

    hdf5_path = os.path.join(args.hdf5_dir, f"{args.slide}.h5")
    if not os.path.exists(hdf5_path):
        raise FileNotFoundError(f"HDF5 file not found: {hdf5_path}")

    subdir = os.path.join(args.output_dir, args.model)
    os.makedirs(subdir, exist_ok=True)
    output_file = os.path.join(subdir, f"activations_{args.slide}_{args.activ_type}_{args.seed}.pkl")

    logger.info(f"Extracting activations for {args.slide} -> {output_file}")
    acts = extract_activations(model, hdf5_path, output_file, args.model, device)
    logger.info(f"Done. {len(acts)} layers captured.")


if __name__ == "__main__":
    main()
