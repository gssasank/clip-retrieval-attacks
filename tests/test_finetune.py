from pathlib import Path

import pytest
import torch
from PIL import Image

from cra.finetune import FinetuneConfig, finetune, learning_rate
from cra.models import EmbeddingModel

CONFIG_DIR = Path(__file__).parents[1] / "configs" / "finetune"


@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("*.yaml")), ids=lambda p: p.stem)
def test_shipped_finetune_configs_load(path):
    FinetuneConfig.from_yaml(path)


def test_learning_rate_warms_up_then_decays_to_zero():
    rates = [learning_rate(s, 100, 1e-5, 0.1) for s in range(100)]
    assert rates[0] < rates[9] == pytest.approx(1e-5)
    assert all(a >= b for a, b in zip(rates[9:], rates[10:], strict=False))
    assert rates[-1] < 1e-7


def _train_images(root: Path, n: int) -> list[str]:
    torch.manual_seed(3)
    paths = []
    for i in range(n):
        relative = f"train2014/COCO_train2014_{i:012d}.jpg"
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        pixels = (torch.rand(40, 56, 3) * 255).to(torch.uint8).numpy()
        Image.fromarray(pixels).save(root / relative)
        paths.append(relative)
    return paths


def _clone(model: EmbeddingModel) -> EmbeddingModel:
    import copy

    return copy.deepcopy(model)


def test_finetune_trains_student_saves_and_resumes(toy_model, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = _train_images(tmp_path / "images", 8)
    cfg = FinetuneConfig(
        name="toy",
        output="ours-fare4-l14",
        attack_steps=2,
        n_train_images=8,
        epochs=2,
        batch_size=4,
        lr=1e-3,
        checkpoint_every=1,
        image_root=str(tmp_path / "images"),
    )
    teacher = _clone(toy_model)
    loaded = []

    def loader(name, device):
        loaded.append(name)
        return _clone(toy_model)

    checkpoint = finetune(
        cfg,
        model_loader=loader,
        image_paths=paths,
        eval_paths=["x/COCO_val2014_1.jpg"],
        download=False,
    )
    assert checkpoint.exists()
    trained = torch.load(checkpoint, weights_only=True)
    original = teacher.image_encoder.state_dict()
    assert any(not torch.equal(trained[k], original[k]) for k in original)
    log = (cfg.checkpoint_path.parent / "train_log.csv").read_text().splitlines()
    assert len(log) == 1 + 4  # header + 2 epochs x 2 steps

    # rerunning a finished run resumes from its state instead of training again
    finetune(
        cfg,
        model_loader=loader,
        image_paths=paths,
        eval_paths=["x/COCO_val2014_1.jpg"],
        download=False,
    )
    assert len((cfg.checkpoint_path.parent / "train_log.csv").read_text().splitlines()) == 5


def test_finetune_refuses_overlap_with_evaluation(toy_model, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = FinetuneConfig(name="toy", output="ours-fare4-l14")
    with pytest.raises(ValueError):
        finetune(
            cfg,
            model_loader=lambda n, d: toy_model,
            image_paths=["a/COCO_train2014_1.jpg"],
            eval_paths=["b/COCO_train2014_1.jpg"],
            download=False,
        )


def test_finetune_rejects_outputs_without_a_checkpoint_path():
    with pytest.raises(ValueError):
        FinetuneConfig(name="x", output="clip-l14")
