"""MMEB retrieval tasks and COCO image download.

MMEB-eval (TIGER-Lab/MMEB-eval) gives each image-to-text query 1,000 candidate captions,
with the true caption first. Images are COCO files, fetched by file name from the COCO
servers. Evaluation must use val2014 images and training must use train2014 images; the
guards below raise instead of silently mixing the two.
"""

from __future__ import annotations

import io
import json
import tempfile
import zipfile
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import requests
from PIL import Image

# images.cocodataset.org is an S3 bucket whose own HTTPS certificate does not match its name,
# so images and annotations come from the bucket's path-style S3 address, which serves valid
# HTTPS. Every image is still checked to decode before it is kept.
COCO_BASE_URL = "https://s3.amazonaws.com/images.cocodataset.org"
COCO_ANNOTATIONS_URL = f"{COCO_BASE_URL}/annotations/annotations_trainval2014.zip"


@dataclass(frozen=True)
class ImageToTextQuery:
    query_id: int
    image_path: str  # relative to the image root
    candidates: tuple[str, ...]
    positive: int = 0


def parse_mmeb_i2t_row(query_id: int, row: dict) -> ImageToTextQuery:
    candidates = row["tgt_text"]
    if isinstance(candidates, str):
        candidates = [candidates]
    return ImageToTextQuery(query_id, row["qry_img_path"], tuple(candidates), positive=0)


def load_mmeb_i2t(task: str = "MSCOCO_i2t", limit: int | None = None) -> list[ImageToTextQuery]:
    from datasets import load_dataset

    rows = load_dataset("TIGER-Lab/MMEB-eval", task, split="test")
    if limit is not None:
        rows = rows.select(range(min(limit, len(rows))))
    queries = [parse_mmeb_i2t_row(i, row) for i, row in enumerate(rows)]
    require_coco_split([q.image_path for q in queries], "val2014")
    return queries


def coco_split(image_path: str) -> str | None:
    name = Path(image_path).name
    for split in ("train2014", "val2014"):
        if f"_{split}_" in name:
            return split
    return None


def require_coco_split(image_paths: Iterable[str], split: str) -> None:
    wrong = [p for p in image_paths if coco_split(p) != split]
    if wrong:
        raise ValueError(f"{len(wrong)} images are not from COCO {split}, e.g. {wrong[0]}")


def require_disjoint(train_paths: Iterable[str], eval_paths: Iterable[str]) -> None:
    """Fail if any image file appears in both the training and the evaluation set."""
    overlap = {Path(p).name for p in train_paths} & {Path(p).name for p in eval_paths}
    if overlap:
        raise ValueError(f"{len(overlap)} images are in both train and eval, e.g. {min(overlap)}")


def coco_url(image_path: str) -> str:
    split = coco_split(image_path)
    if split is None:
        raise ValueError(f"Not a COCO 2014 file name: {image_path}")
    return f"{COCO_BASE_URL}/{split}/{Path(image_path).name}"


def download_coco_images(
    image_paths: Sequence[str], image_root: str | Path, workers: int = 16
) -> list[str]:
    """Download missing images to `image_root/<relative path>`. Returns paths that failed."""
    image_root = Path(image_root)
    root = image_root.resolve()
    for relative in image_paths:  # check every path before writing anything
        if not (root / relative).resolve().is_relative_to(root):
            raise ValueError(f"Image path escapes the image root: {relative}")

    def fetch(relative: str) -> str | None:
        target = image_root / relative
        if target.exists():
            return None
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            response = requests.get(coco_url(relative), timeout=30)
            response.raise_for_status()
            with Image.open(io.BytesIO(response.content)) as image:
                image.load()
        except (requests.RequestException, OSError, SyntaxError):
            return relative
        partial: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=target.parent, prefix=target.name + ".", suffix=".part", delete=False
            ) as tmp:
                tmp.write(response.content)
                partial = Path(tmp.name)
            partial.replace(target)  # never leave a truncated file under the final name
        except OSError:
            if partial is not None:
                partial.unlink(missing_ok=True)
            return relative
        return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return [p for p in pool.map(fetch, sorted(set(image_paths))) if p is not None]


def coco_train_images(n: int, seed: int, annotations_dir: str | Path) -> list[str]:
    """A seeded sample of `n` COCO train2014 image paths, relative to the image root.

    File names come from the official caption annotations, downloaded once (241 MB).
    """
    import numpy as np

    archive = Path(annotations_dir) / "annotations_trainval2014.zip"
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        partial = archive.with_name(archive.name + ".part")
        with requests.get(COCO_ANNOTATIONS_URL, stream=True, timeout=60) as response:
            response.raise_for_status()
            with open(partial, "wb") as f:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
        partial.replace(archive)
    with zipfile.ZipFile(archive) as z:
        captions = json.loads(z.read("annotations/captions_train2014.json"))
    names = sorted(image["file_name"] for image in captions["images"])
    if n > len(names):
        raise ValueError(f"Asked for {n} images but train2014 has {len(names)}")
    chosen = np.random.default_rng(seed).choice(len(names), size=n, replace=False)
    paths = [f"train2014/{names[i]}" for i in sorted(chosen)]
    require_coco_split(paths, "train2014")
    return paths
