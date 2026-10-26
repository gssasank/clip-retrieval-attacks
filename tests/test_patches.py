import torch

from cra.attacks import apgd_linf, toward_margin
from cra.patches import apply_patch, patch_mask, patch_positions, render_text, typographic


def test_positions_are_fixed_per_query_and_inside_the_image():
    first = patch_positions([3, 4, 5], size=32, image_size=64)
    assert first == patch_positions([3, 4, 5], size=32, image_size=64)
    assert all(0 <= t <= 32 and 0 <= left <= 32 for t, left in first)


def test_mask_covers_exactly_the_patch():
    mask = patch_mask([(0, 0), (10, 20)], size=8, image_size=64)
    assert mask.shape == (2, 1, 64, 64)
    assert (mask.flatten(1).sum(1) == 64).all()
    assert mask[1, 0, 10, 20] == 1 and mask[1, 0, 9, 20] == 0


def test_rendered_text_is_dark_on_white():
    patch = render_text("a cat sitting on a red car", size=48)
    assert patch.shape == (3, 48, 48)
    assert patch.min() < 0.3 and (patch > 0.9).float().mean() > 0.5


def test_typographic_patch_changes_only_its_square(images):
    positions = patch_positions(range(len(images)), size=16, image_size=64)
    out = typographic(images, ["hello world"] * len(images), positions, size=16)
    outside = 1 - patch_mask(positions, 16, image_size=64)
    assert torch.equal(out * outside, images * outside)
    assert not torch.equal(out, images)


def test_adversarial_patch_raises_the_target_and_stays_in_its_square(toy_model, images):
    texts = toy_model.encode_text([f"caption {i}" for i in range(8)])
    candidates = texts.expand(len(images), 8, -1)
    target = torch.full((len(images),), 3)
    objective = toward_margin(candidates, target)
    mask = patch_mask(patch_positions(range(len(images)), 24, image_size=64), 24, image_size=64)

    def embed(x):
        return toy_model.encode_image(apply_patch(images, x, mask))

    patch = apgd_linf(embed, images, objective, eps=1.0, steps=30, random_start=False)
    adv = apply_patch(images, patch, mask)
    assert torch.equal(adv * (1 - mask), images * (1 - mask))
    assert adv.min() >= 0 and adv.max() <= 1
    with torch.no_grad():
        before = objective(toy_model.encode_image(images))
        after = objective(toy_model.encode_image(adv))
    assert (after > before).all()
