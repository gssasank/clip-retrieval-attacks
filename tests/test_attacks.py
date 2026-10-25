import torch

from cra.attacks import away_from, pgd_linf, toward


def _texts(model, n):
    return model.encode_text([f"caption {i}" for i in range(n)])


def _cos(model, images, texts):
    with torch.no_grad():
        return (model.encode_image(images) * texts).sum(-1)


def test_stays_in_budget_and_valid_range(toy_model, images):
    eps = 8 / 255
    adv = pgd_linf(
        toy_model.encode_image,
        images,
        away_from(_texts(toy_model, 4)),
        eps=eps,
        step_size=2 / 255,
        steps=10,
    )
    assert (adv - images).abs().max() <= eps + 1e-6
    assert adv.min() >= 0 and adv.max() <= 1


def test_zero_budget_returns_input(toy_model, images):
    adv = pgd_linf(
        toy_model.encode_image,
        images,
        away_from(_texts(toy_model, 4)),
        eps=0,
        step_size=0,
        steps=10,
    )
    assert torch.equal(adv, images)


def test_untargeted_lowers_true_caption_similarity(toy_model, images):
    texts = _texts(toy_model, 4)
    adv = pgd_linf(
        toy_model.encode_image,
        images,
        away_from(texts),
        eps=16 / 255,
        step_size=2 / 255,
        steps=20,
        random_start=False,
    )
    assert (_cos(toy_model, adv, texts) < _cos(toy_model, images, texts)).all()


def test_targeted_raises_target_similarity(toy_model, images):
    targets = _texts(toy_model, 4).roll(1, dims=0)
    adv = pgd_linf(
        toy_model.encode_image,
        images,
        toward(targets),
        eps=16 / 255,
        step_size=2 / 255,
        steps=20,
        random_start=False,
    )
    assert (_cos(toy_model, adv, targets) > _cos(toy_model, images, targets)).all()


def test_more_steps_never_weaker(toy_model, images):
    """Keeping the best iterate makes the attack monotone in steps for a fixed start."""
    texts = _texts(toy_model, 4)
    short = pgd_linf(
        toy_model.encode_image,
        images,
        away_from(texts),
        eps=4 / 255,
        step_size=1 / 255,
        steps=3,
        random_start=False,
    )
    long = pgd_linf(
        toy_model.encode_image,
        images,
        away_from(texts),
        eps=4 / 255,
        step_size=1 / 255,
        steps=30,
        random_start=False,
    )
    assert (_cos(toy_model, long, texts) <= _cos(toy_model, short, texts) + 1e-6).all()


def test_seeded_random_start_is_reproducible(toy_model, images):
    texts = _texts(toy_model, 4)

    def attack():
        generator = torch.Generator().manual_seed(7)
        return pgd_linf(
            toy_model.encode_image,
            images,
            away_from(texts),
            eps=8 / 255,
            step_size=2 / 255,
            steps=5,
            generator=generator,
        )

    assert torch.equal(attack(), attack())
