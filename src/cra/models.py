"""CLIP models behind one interface: images in [0, 1] and strings in, unit-norm embeddings out."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from cra.preprocess import OPENAI_CLIP_MEAN, OPENAI_CLIP_STD


@dataclass(frozen=True)
class ModelSpec:
    arch: str
    pretrained: str | None
    note: str
    visual_checkpoint: str | None = None  # image-encoder weights from `cra finetune`


# Robust checkpoints are the adversarially fine-tuned ViT-L/14 models released with
# Schlarmann et al. (ICML 2024): TeCoA (supervised) and FARE (unsupervised), eps = 4/255.
# All five start from OpenAI weights, which were trained with QuickGELU, so every model is
# built with QuickGELU; open_clip's plain configs would silently use GELU instead.
MODELS: dict[str, ModelSpec] = {
    "clip-b32": ModelSpec("ViT-B-32", "openai", "OpenAI CLIP ViT-B/32"),
    "clip-b16": ModelSpec("ViT-B-16", "openai", "OpenAI CLIP ViT-B/16"),
    "clip-l14": ModelSpec("ViT-L-14", "openai", "OpenAI CLIP ViT-L/14"),
    "tecoa4-l14": ModelSpec("hf-hub:chs20/tecoa4-clip", None, "TeCoA ViT-L/14, eps 4/255"),
    "fare4-l14": ModelSpec("hf-hub:chs20/fare4-clip", None, "FARE ViT-L/14, eps 4/255"),
    "ours-fare4-l14": ModelSpec(
        "ViT-L-14",
        "openai",
        "ViT-L/14 fine-tuned here with FARE on COCO train2014, eps 4/255",
        visual_checkpoint="checkpoints/fare4-l14/visual.pt",
    ),
}


class EmbeddingModel(nn.Module):
    """Wraps an image encoder and a text encoder so callers never handle normalization.

    `image_encoder` maps normalized pixels to embeddings. `text_encoder` maps a list of
    strings to embeddings. Both outputs are L2-normalized here, in float32. Setting
    `autocast_dtype` (for example torch.bfloat16) runs the encoders in mixed precision;
    inputs, gradients and embeddings stay float32.
    """

    autocast_dtype: torch.dtype | None = None

    def __init__(
        self,
        image_encoder: nn.Module,
        text_encoder: Callable[[Sequence[str]], torch.Tensor],
        mean: Sequence[float] = OPENAI_CLIP_MEAN,
        std: Sequence[float] = OPENAI_CLIP_STD,
    ) -> None:
        super().__init__()
        self.image_encoder = image_encoder
        self.text_encoder = text_encoder
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

    @property
    def device(self) -> torch.device:
        return self.mean.device

    def encode_image(self, pixels: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        """`pixels` is a [B, 3, H, W] tensor in [0, 1]. Gradients flow back to it."""
        with self._autocast():
            features = self.image_encoder((pixels - self.mean) / self.std).float()
        return nn.functional.normalize(features, dim=-1) if normalize else features

    @torch.no_grad()
    def encode_text(self, texts: Sequence[str], batch_size: int = 256) -> torch.Tensor:
        with self._autocast():
            chunks = [
                self.text_encoder(list(texts[i : i + batch_size])).float()
                for i in range(0, len(texts), batch_size)
            ]
        return nn.functional.normalize(torch.cat(chunks), dim=-1)

    def _autocast(self) -> torch.autocast:
        dtype = self.autocast_dtype
        return torch.autocast(self.device.type, dtype=dtype, enabled=dtype is not None)


class _OpenClipImageEncoder(nn.Module):
    """The vision tower alone, so its parameters are exactly what fine-tuning updates."""

    def __init__(self, visual: nn.Module) -> None:
        super().__init__()
        self.visual = visual

    def forward(self, normalized: torch.Tensor) -> torch.Tensor:
        return self.visual(normalized)


def load_model(name: str, device: str | torch.device = "cpu") -> EmbeddingModel:
    """Load a model from `MODELS` with frozen weights, in eval mode."""
    import open_clip

    if name not in MODELS:
        raise KeyError(f"Unknown model {name!r}; choose from {sorted(MODELS)}")
    spec = MODELS[name]
    clip_model, _, _ = open_clip.create_model_and_transforms(
        spec.arch, pretrained=spec.pretrained, force_quick_gelu=True
    )
    if spec.visual_checkpoint is not None:
        path = Path(spec.visual_checkpoint)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; train it with `cra finetune` first")
        clip_model.visual.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    tokenizer = open_clip.get_tokenizer(spec.arch)
    clip_model = clip_model.to(device).eval().requires_grad_(False)

    def encode_text(texts: Sequence[str]) -> torch.Tensor:
        return clip_model.encode_text(tokenizer(list(texts)).to(device))

    mean = getattr(clip_model.visual, "image_mean", None) or OPENAI_CLIP_MEAN
    std = getattr(clip_model.visual, "image_std", None) or OPENAI_CLIP_STD
    image_encoder = _OpenClipImageEncoder(clip_model.visual)
    return EmbeddingModel(image_encoder, encode_text, mean, std).to(device)
