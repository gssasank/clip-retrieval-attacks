import torch

from cra.attacks import (
    apgd_checkpoints,
    apgd_linf,
    away_from,
    away_margin,
    away_via,
    pgd_linf,
    toward,
    toward_dlr,
    toward_margin,
)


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


def test_margin_objectives_are_positive_exactly_when_the_ranking_flips():
    candidates = torch.eye(3).expand(2, 3, 3)  # captions along the axes
    images = torch.tensor([[0.9, 0.1, 0.0], [0.1, 0.0, 0.9]])
    first = torch.tensor([0, 0])
    assert (away_margin(candidates, first)(images) > 0).tolist() == [False, True]
    assert (toward_margin(candidates, first)(images) > 0).tolist() == [True, False]


def test_dlr_objectives_flip_sign_with_the_ranking():
    candidates = torch.eye(5).expand(2, 5, 5)  # captions along the axes
    images = torch.tensor([[0.9, 0.5, 0.1, 0.0, 0.0], [0.1, 0.0, 0.9, 0.3, 0.2]])
    first = torch.tensor([0, 0])
    assert (toward_dlr(candidates, first)(images) > 0).tolist() == [True, False]
    second, third = torch.tensor([1, 1]), torch.tensor([2, 2])
    assert (away_via(candidates, first, second)(images) > 0).tolist() == [False, False]
    assert (away_via(candidates, first, third)(images) > 0).tolist() == [False, True]


def test_apgd_checkpoints_follow_the_published_schedule():
    assert sorted(apgd_checkpoints(100))[:4] == [22, 41, 57, 70]
    assert all(0 < c < 100 for c in apgd_checkpoints(100))


def test_apgd_stays_in_budget_and_never_ends_below_its_start(toy_model, images):
    texts = _texts(toy_model, 8).expand(len(images), 8, -1)
    positive = torch.zeros(len(images), dtype=torch.long)
    objective = away_margin(texts, positive)
    eps = 4 / 255
    embed = toy_model.encode_image
    adv = apgd_linf(embed, images, objective, eps=eps, steps=25, random_start=False)
    assert (adv - images).abs().max() <= eps + 1e-6
    assert adv.min() >= 0 and adv.max() <= 1
    with torch.no_grad():
        before = objective(toy_model.encode_image(images))
        after = objective(toy_model.encode_image(adv))
    assert (after >= before - 1e-6).all() and (after > before).any()


def test_apgd_zero_budget_returns_input(toy_model, images):
    adv = apgd_linf(
        toy_model.encode_image, images, away_from(_texts(toy_model, 4)), eps=0, steps=10
    )
    assert torch.equal(adv, images)


def test_apgd_seeded_random_start_is_reproducible(toy_model, images):
    texts = _texts(toy_model, 4)

    def attack():
        generator = torch.Generator().manual_seed(7)
        return apgd_linf(
            toy_model.encode_image,
            images,
            away_from(texts),
            eps=8 / 255,
            steps=5,
            generator=generator,
        )

    assert torch.equal(attack(), attack())
