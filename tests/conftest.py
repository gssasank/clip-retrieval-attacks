import zlib

import pytest
import torch
from PIL import Image
from torch import nn

from cra.data import ImageToTextQuery
from cra.models import EmbeddingModel

DIM = 16


def _text_encoder(texts):
    rows = []
    for text in texts:
        generator = torch.Generator().manual_seed(zlib.crc32(text.encode()))
        rows.append(torch.randn(DIM, generator=generator))
    return torch.stack(rows)


@pytest.fixture
def toy_model() -> EmbeddingModel:
    """A small, fixed, differentiable stand-in for CLIP that needs no downloads."""
    torch.manual_seed(0)
    image_encoder = nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=8, stride=8),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(4),
        nn.Flatten(),
        nn.Linear(8 * 16, DIM),
    )
    return EmbeddingModel(image_encoder.eval().requires_grad_(False), _text_encoder)


@pytest.fixture
def other_toy_model() -> EmbeddingModel:
    """A second stand-in with different weights, for transfer between models."""
    torch.manual_seed(5)
    image_encoder = nn.Sequential(
        nn.Conv2d(3, 4, kernel_size=16, stride=16),
        nn.AdaptiveAvgPool2d(2),
        nn.Flatten(),
        nn.Linear(4 * 4, DIM),
    )
    return EmbeddingModel(image_encoder.eval().requires_grad_(False), _text_encoder)


@pytest.fixture
def images() -> torch.Tensor:
    torch.manual_seed(1)
    return torch.rand(4, 3, 64, 64)


@pytest.fixture
def toy_queries(tmp_path):
    """Six image-to-text queries with images on disk and 8 candidate captions each."""
    torch.manual_seed(2)
    queries = []
    for i in range(6):
        relative = f"MSCOCO_i2t/COCO_val2014_{i:012d}.jpg"
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        pixels = (torch.rand(48, 64, 3) * 255).to(torch.uint8).numpy()
        Image.fromarray(pixels).save(path)
        candidates = tuple(f"caption {i} {j}" for j in range(8))
        queries.append(ImageToTextQuery(i, relative, candidates, positive=0))
    return tmp_path, queries
