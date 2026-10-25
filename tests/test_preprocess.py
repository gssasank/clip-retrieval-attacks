import torch
from PIL import Image

from cra.preprocess import OPENAI_CLIP_MEAN, OPENAI_CLIP_STD, load_image, to_model_input


def test_shape_and_range(tmp_path):
    path = tmp_path / "wide.png"
    Image.new("RGB", (455, 256), (200, 30, 90)).save(path)
    x = load_image(path)
    assert x.shape == (3, 224, 224)
    assert 0 <= x.min() and x.max() <= 1


def test_matches_open_clip_inference_transform():
    """Clean evaluation and attacks must see exactly what CLIP sees at inference."""
    import open_clip

    torch.manual_seed(0)
    pixels = (torch.rand(256, 455, 3) * 255).to(torch.uint8).numpy()
    image = Image.fromarray(pixels)
    reference = open_clip.image_transform(
        224, is_train=False, mean=OPENAI_CLIP_MEAN, std=OPENAI_CLIP_STD
    )(image)
    mean = torch.tensor(OPENAI_CLIP_MEAN).view(3, 1, 1)
    std = torch.tensor(OPENAI_CLIP_STD).view(3, 1, 1)
    ours = (to_model_input(image) - mean) / std
    assert torch.allclose(ours, reference, atol=1e-5)
