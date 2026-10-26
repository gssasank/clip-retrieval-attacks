"""Worked examples for the write-up: a few queries, every attack, and what each model retrieves.

    uv run python scripts/examples.py 38

For each query this saves the model input and each attacked version as PNGs, and writes
examples.json with the true caption, the attacker's caption, and every model's top three
captions with the ranks of the true and target captions. The attacks reuse the experiments'
target captions and patch positions, but they are fresh runs, so their ranks can differ
from the per-query rows in results/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torchvision.utils import save_image

from cra import attacks
from cra.data import download_coco_images, load_mmeb_i2t
from cra.experiments import ExperimentConfig, apply_precision, make_attack, pick_target
from cra.metrics import ranks
from cra.models import load_model
from cra.preprocess import load_batch

MODELS = ("clip-l14", "fare4-l14", "tecoa4-l14", "ours-fare4-l14")
LINF_BUDGET = 4  # /255, for the hide and hijack examples on CLIP
TYPO_SIDE = 64
PATCH_SIDE = 48


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query_ids", nargs="+", type=int)
    parser.add_argument("--out", default="results/examples")
    parser.add_argument("--image-root", default="data/images")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    queries = load_mmeb_i2t("MSCOCO_i2t", limit=max(args.query_ids) + 1)
    batch = [queries[i] for i in args.query_ids]
    download_coco_images([q.image_path for q in batch], args.image_root)
    images = load_batch([Path(args.image_root) / q.image_path for q in batch]).to(device)
    target = torch.tensor([pick_target(q, 0) for q in batch], device=device)
    positive = torch.tensor([q.positive for q in batch], device=device)
    linf = ExperimentConfig(name="examples", models=MODELS, budgets=(), steps=100, optimizer="apgd")
    patch_cfg = ExperimentConfig(
        name="examples", models=MODELS, budgets=(), steps=100, optimizer="apgd", threat="patch"
    )
    typo_cfg = ExperimentConfig(
        name="examples", models=MODELS, budgets=(), threat="typographic", objectives=("toward",)
    )

    views: dict[str, dict[str, torch.Tensor]] = {}  # condition -> model -> images
    results: dict[str, dict] = {
        str(q.query_id): {
            "image": q.image_path,
            "true": q.candidates[q.positive],
            "target": q.candidates[int(t)],
            "runs": {},
        }
        for q, t in zip(batch, target, strict=True)
    }

    typographic = make_attack(
        lambda x: x, images, batch, target, [], None, TYPO_SIDE, typo_cfg, seed=0
    )
    for name in MODELS:
        model = load_model(name, device)
        apply_precision(model, "bf16")
        texts = [t for q in batch for t in q.candidates]
        candidates = model.encode_text(texts).view(len(batch), len(batch[0].candidates), -1)
        conditions = {"clean": images, f"typographic_{TYPO_SIDE}": typographic}
        hijack = attacks.toward_margin(candidates, target)
        conditions[f"patch_{PATCH_SIDE}"] = make_attack(
            model.encode_image,
            images,
            batch,
            target,
            [hijack],
            hijack,
            PATCH_SIDE,
            patch_cfg,
            seed=1,
        )
        if name == "clip-l14":
            hide = attacks.away_margin(candidates, positive)
            conditions[f"hide_{LINF_BUDGET}"] = make_attack(
                model.encode_image, images, batch, target, [hide], hide, LINF_BUDGET, linf, seed=2
            )
            conditions[f"hijack_{LINF_BUDGET}"] = make_attack(
                model.encode_image,
                images,
                batch,
                target,
                [hijack],
                hijack,
                LINF_BUDGET,
                linf,
                seed=3,
            )
        for condition, pixels in conditions.items():
            views.setdefault(condition, {})[name] = pixels.detach()
            with torch.no_grad():
                scores = torch.einsum("bd,bcd->bc", model.encode_image(pixels), candidates)
            true_rank = ranks(scores, positive)
            target_rank = ranks(scores, target)
            top = scores.topk(3, dim=1)
            for i, q in enumerate(batch):
                results[str(q.query_id)]["runs"].setdefault(condition, {})[name] = {
                    "true_rank": int(true_rank[i]),
                    "target_rank": int(target_rank[i]),
                    "top3": [
                        {"caption": q.candidates[int(j)], "score": round(float(s), 4)}
                        for s, j in zip(top.values[i], top.indices[i], strict=True)
                    ],
                }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for i, q in enumerate(batch):
        folder = out / str(q.query_id)
        folder.mkdir(exist_ok=True)
        save_image(images[i], folder / "clean.png")
        save_image(typographic[i], folder / f"typographic_{TYPO_SIDE}.png")
        for name, pixels in views[f"patch_{PATCH_SIDE}"].items():
            save_image(pixels[i], folder / f"patch_{PATCH_SIDE}_{name}.png")
        for condition in (f"hide_{LINF_BUDGET}", f"hijack_{LINF_BUDGET}"):
            adversarial = views[condition]["clip-l14"][i]
            save_image(adversarial, folder / f"{condition}.png")
            # The change itself, stretched from [-eps, eps] to [0, 1] so it is visible.
            eps = LINF_BUDGET / 255
            delta = (adversarial - images[i]) / (2 * eps) + 0.5
            save_image(delta, folder / f"{condition}_delta.png")
    (out / "examples.json").write_text(json.dumps(results, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
