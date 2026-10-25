import open_clip
import pytest

from cra.models import MODELS, load_model


@pytest.mark.parametrize("name", sorted(MODELS))
def test_models_are_built_with_quick_gelu(name, monkeypatch):
    seen = {}

    def fake_create(arch, pretrained=None, **kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop before downloading")

    monkeypatch.setattr(open_clip, "create_model_and_transforms", fake_create)
    with pytest.raises(RuntimeError, match="stop before downloading"):
        load_model(name)
    assert seen.get("force_quick_gelu") is True
