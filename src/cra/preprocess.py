"""One image preprocessing path, shared by clean evaluation and attacks.

The threat model is defined on the model's input: a 224x224 RGB tensor in [0, 1],
produced by the same resize and center crop that CLIP uses at inference. Attacks perturb
this tensor, and normalization happens inside the model wrapper, so the perturbation
budget is measured in pixel units and the attacked tensor is exactly what the model sees.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.transforms import InterpolationMode

OPENAI_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
OPENAI_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def to_model_input(image: Image.Image, size: int = 224) -> torch.Tensor:
    """Resize the shorter side to `size`, center crop, return [3, size, size] in [0, 1]."""
    image = image.convert("RGB")
    image = TF.resize(image, size, interpolation=InterpolationMode.BICUBIC)
    image = TF.center_crop(image, [size, size])
    return TF.to_tensor(image)


def load_image(path: str | Path, size: int = 224) -> torch.Tensor:
    with Image.open(path) as image:
        return to_model_input(image, size)


def load_batch(paths: list[str | Path], size: int = 224) -> torch.Tensor:
    return torch.stack([load_image(p, size) for p in paths])
