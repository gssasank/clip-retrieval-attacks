import pytest

from cra import data
from cra.data import (
    COCO_ANNOTATIONS_URL,
    coco_split,
    coco_url,
    download_coco_images,
    parse_mmeb_i2t_row,
    require_coco_split,
    require_disjoint,
)


def test_parse_row_puts_true_caption_first():
    row = {"qry_img_path": "MSCOCO_i2t/COCO_val2014_000000391895.jpg", "tgt_text": ["a", "b"]}
    query = parse_mmeb_i2t_row(3, row)
    assert query.query_id == 3 and query.candidates == ("a", "b") and query.positive == 0


def test_coco_url_and_split():
    path = "MSCOCO_i2t/COCO_val2014_000000391895.jpg"
    assert coco_split(path) == "val2014"
    assert coco_url(path) == (
        "https://s3.amazonaws.com/images.cocodataset.org/val2014/COCO_val2014_000000391895.jpg"
    )
    assert COCO_ANNOTATIONS_URL.startswith("https://")


def test_eval_rejects_train_images():
    with pytest.raises(ValueError):
        require_coco_split(["x/COCO_train2014_000000000009.jpg"], "val2014")


def test_train_eval_overlap_is_an_error():
    with pytest.raises(ValueError):
        require_disjoint(["a/COCO_val2014_1.jpg"], ["b/COCO_val2014_1.jpg"])
    require_disjoint(["a/COCO_train2014_1.jpg"], ["b/COCO_val2014_1.jpg"])


@pytest.mark.parametrize(
    "relative", ["../COCO_val2014_000000000001.jpg", "a/../../COCO_val2014_000000000001.jpg"]
)
def test_download_rejects_paths_outside_the_root(tmp_path, monkeypatch, relative):
    monkeypatch.setattr(data.requests, "get", lambda *a, **k: pytest.fail("no request expected"))
    root = tmp_path / "images"
    with pytest.raises(ValueError, match="escapes"):
        download_coco_images(["ok/COCO_val2014_000000000002.jpg", relative], root)
    assert not root.exists() and list(tmp_path.iterdir()) == []


def test_download_rejects_absolute_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(data.requests, "get", lambda *a, **k: pytest.fail("no request expected"))
    outside = tmp_path / "elsewhere" / "COCO_val2014_000000000001.jpg"
    with pytest.raises(ValueError, match="escapes"):
        download_coco_images([str(outside)], tmp_path / "images")
    assert list(tmp_path.iterdir()) == []
