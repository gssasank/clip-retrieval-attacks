import pytest

from cra.data import coco_split, coco_url, parse_mmeb_i2t_row, require_coco_split, require_disjoint


def test_parse_row_puts_true_caption_first():
    row = {"qry_img_path": "MSCOCO_i2t/COCO_val2014_000000391895.jpg", "tgt_text": ["a", "b"]}
    query = parse_mmeb_i2t_row(3, row)
    assert query.query_id == 3 and query.candidates == ("a", "b") and query.positive == 0


def test_coco_url_and_split():
    path = "MSCOCO_i2t/COCO_val2014_000000391895.jpg"
    assert coco_split(path) == "val2014"
    assert coco_url(path) == "https://images.cocodataset.org/val2014/COCO_val2014_000000391895.jpg"


def test_eval_rejects_train_images():
    with pytest.raises(ValueError):
        require_coco_split(["x/COCO_train2014_000000000009.jpg"], "val2014")


def test_train_eval_overlap_is_an_error():
    with pytest.raises(ValueError):
        require_disjoint(["a/COCO_val2014_1.jpg"], ["b/COCO_val2014_1.jpg"])
    require_disjoint(["a/COCO_train2014_1.jpg"], ["b/COCO_val2014_1.jpg"])
