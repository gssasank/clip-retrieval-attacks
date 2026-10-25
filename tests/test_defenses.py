import torch

from cra.defenses import jpeg, jpeg_straight_through


def test_jpeg_round_trip_shape_and_range(images):
    out = jpeg(images, quality=50)
    assert out.shape == images.shape
    assert 0 <= out.min() and out.max() <= 1
    assert not torch.equal(out, images)


def test_lower_quality_changes_more(images):
    err_75 = (jpeg(images, 75) - images).abs().mean()
    err_30 = (jpeg(images, 30) - images).abs().mean()
    assert err_30 > err_75


def test_straight_through_gradient_is_identity(images):
    x = images.clone().requires_grad_(True)
    out = jpeg_straight_through(x, 50)
    assert torch.allclose(out, jpeg(images, 50))
    out.sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))
