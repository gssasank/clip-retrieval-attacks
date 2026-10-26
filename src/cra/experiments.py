"""Experiment configs and the runner that turns one config into per-query result rows.

Every row is one (model, defense, attack setting, budget, query) combination, so summaries
and confidence intervals are computed afterwards from raw rows rather than from averages.
"""

from __future__ import annotations

import csv
import json
import platform
import subprocess
import warnings
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm import tqdm

from cra import attacks, defenses, patches
from cra.data import ImageToTextQuery, download_coco_images, load_mmeb_i2t
from cra.metrics import ranks
from cra.models import EmbeddingModel, load_model
from cra.preprocess import load_batch

OBJECTIVES = ("away", "toward", "away_margin", "toward_margin", "toward_dlr", "away_multitarget")
# What decides which run is strongest when an objective is attacked more than once (restarts,
# or one run per wrong caption for away_multitarget): the ranking outcome each one aims at.
SELECTION = {
    "away": "away",
    "toward": "toward",
    "away_margin": "away_margin",
    "toward_margin": "toward_margin",
    "toward_dlr": "toward_margin",
    "away_multitarget": "away_margin",
}
OPTIMIZERS = ("pgd", "apgd")
THREATS = ("linf", "patch", "typographic")
PRECISIONS = ("fp32", "tf32", "bf16")


@dataclass(frozen=True)
class DefenseConfig:
    name: str = "none"  # "none" or "jpeg"
    quality: int | None = None

    def __post_init__(self) -> None:
        if self.name not in ("none", "jpeg"):
            raise ValueError(f"Unknown defense {self.name!r}")
        if self.name == "jpeg" and self.quality is None:
            raise ValueError("The jpeg defense needs a quality")

    @property
    def label(self) -> str:
        return self.name if self.name == "none" else f"{self.name}{self.quality}"

    def apply(self, images: torch.Tensor) -> torch.Tensor:
        """The defense as deployed: what happens to every input at test time."""
        if self.name == "jpeg":
            return defenses.jpeg(images, self.quality)
        return images

    def attack_view(self, images: torch.Tensor, adaptive: bool) -> torch.Tensor:
        """What the attacker differentiates through: the defense if adaptive, else nothing."""
        if self.name == "jpeg" and adaptive:
            return defenses.jpeg_straight_through(images, self.quality)
        return images


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    models: tuple[str, ...]
    budgets: tuple[int, ...]  # L-infinity radius in units of 1/255, or patch side in pixels
    objectives: tuple[str, ...] = ("away",)
    task: str = "MSCOCO_i2t"
    n_queries: int = 1000
    steps: int = 20
    step_size_ratio: float = 0.25  # PGD step size = ratio * eps, so 8/255 uses 2/255 steps
    optimizer: str = "pgd"  # "pgd" (fixed step size) or "apgd" (adaptive; ignores the ratio)
    random_start: bool = True
    # linf: every pixel moves by at most the budget. patch: a square of the given side, at a
    # fixed random place per query, is optimized freely. typographic: that square shows the
    # target caption as text, with no optimization.
    threat: str = "linf"
    restarts: int = 1  # independent random starts per attack; the strongest per query is kept
    n_targets: int = 3  # away_multitarget: wrong captions tried, highest clean score first
    defenses: tuple[DefenseConfig, ...] = field(default_factory=lambda: (DefenseConfig(),))
    adaptive: tuple[bool, ...] = (True,)
    batch_size: int = 32
    seed: int = 0
    image_root: str = "data/images"
    output_dir: str = "results"
    device: str = "auto"
    precision: str = "tf32"  # fp32, tf32 (TF32 matmuls), or bf16 (mixed precision encoders)
    transfer_to: tuple[str, ...] = ()  # if set, attacks on each model are scored on these

    def __post_init__(self) -> None:
        bad = set(self.objectives) - set(OBJECTIVES)
        if bad:
            raise ValueError(f"Unknown objectives {sorted(bad)}; choose from {OBJECTIVES}")
        if self.optimizer not in OPTIMIZERS:
            raise ValueError(f"Unknown optimizer {self.optimizer!r}; choose from {OPTIMIZERS}")
        if self.threat not in THREATS:
            raise ValueError(f"Unknown threat {self.threat!r}; choose from {THREATS}")
        if self.threat == "typographic" and self.objectives != ("toward",):
            raise ValueError("The typographic threat writes the target caption: use [toward]")
        if any(b < 0 for b in self.budgets):
            raise ValueError("Budgets must be non-negative")
        if self.restarts < 1 or self.n_targets < 1:
            raise ValueError("restarts and n_targets must be at least 1")
        if self.precision not in PRECISIONS:
            raise ValueError(f"Unknown precision {self.precision!r}; choose from {PRECISIONS}")
        if self.transfer_to and any(d.name != "none" for d in self.defenses):
            raise ValueError("Transfer experiments score undefended models only")

    @classmethod
    def from_dict(cls, raw: dict) -> ExperimentConfig:
        raw = dict(raw)
        raw["defenses"] = tuple(DefenseConfig(**d) for d in raw.get("defenses", [{"name": "none"}]))
        for key in ("models", "budgets", "objectives", "adaptive", "transfer_to"):
            if key in raw:
                raw[key] = tuple(raw[key])
        return cls(**raw)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        return cls.from_dict(yaml.safe_load(Path(path).read_text()))

    def attack_settings(self) -> list[tuple[DefenseConfig, bool]]:
        """(defense, adaptive) pairs; adaptivity only matters when there is a defense."""
        settings = []
        for defense in self.defenses:
            for adaptive in sorted(set(self.adaptive)) if defense.name != "none" else [True]:
                settings.append((defense, adaptive))
        return settings

    def attacks_per_query(self) -> int:
        """Distinct PGD runs per query and model. Transfer attacks are shared across defenses."""
        views = {attack_view_key(d, a) for d, a in self.attack_settings()}
        if self.threat == "typographic":
            return 0
        runs = sum(self.n_targets if o == "away_multitarget" else 1 for o in self.objectives)
        return len(views) * runs * self.restarts * sum(1 for b in self.budgets if b > 0)


def attack_view_key(defense: DefenseConfig, adaptive: bool) -> str:
    """Settings with the same key run the same attack: the plain model unless adaptive."""
    return defense.label if adaptive and defense.name != "none" else "plain"


def apply_precision(model: EmbeddingModel, precision: str) -> None:
    """Set TF32 and autocast for `precision`.

    Some CPU builds cannot run bf16 convolutions or matmuls backward (oneDNN raises on
    platforms without the needed instructions). There bf16 falls back to float32, with a
    warning, since every attack needs gradients through the image encoder.
    """
    torch.backends.cuda.matmul.allow_tf32 = precision != "fp32"
    torch.backends.cudnn.allow_tf32 = precision != "fp32"
    dtype = torch.bfloat16 if precision == "bf16" else None
    if dtype is not None and model.device.type == "cpu" and not cpu_bf16_backward_supported():
        warnings.warn(
            "bf16 autocast backward is not supported on this CPU; running in float32",
            RuntimeWarning,
            stacklevel=2,
        )
        dtype = None
    model.autocast_dtype = dtype


@cache
def cpu_bf16_backward_supported() -> bool:
    """Whether a bf16-autocast conv and linear layer can run backward on this CPU."""
    with torch.enable_grad():
        with torch.random.fork_rng(devices=[]):  # leave the caller's random stream untouched
            layers = torch.nn.Sequential(
                torch.nn.Conv2d(3, 4, kernel_size=2, stride=2),
                torch.nn.Flatten(),
                torch.nn.Linear(16, 2),
            )
            x = torch.rand(1, 3, 4, 4, requires_grad=True)
        try:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                out = layers(x)
            out.float().sum().backward()
        except RuntimeError:
            return False
        return x.grad is not None


def pick_target(query: ImageToTextQuery, seed: int) -> int:
    """A fixed, non-positive candidate caption for the targeted attack on this query."""
    rng = np.random.default_rng([seed, query.query_id])
    others = [i for i in range(len(query.candidates)) if i != query.positive]
    return int(rng.choice(others))


class TextCache:
    def __init__(self, model: EmbeddingModel) -> None:
        self.model = model
        self._cache: dict[str, torch.Tensor] = {}

    def __call__(self, texts: Sequence[str]) -> torch.Tensor:
        missing = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if missing:
            for text, embedding in zip(missing, self.model.encode_text(missing), strict=True):
                self._cache[text] = embedding
        return torch.stack([self._cache[t] for t in texts])


def evaluate(
    model: EmbeddingModel,
    model_name: str,
    queries: Sequence[ImageToTextQuery],
    cfg: ExperimentConfig,
    image_root: str | Path,
    scored_on: dict[str, EmbeddingModel] | None = None,
) -> list[dict]:
    """Attack every query under every setting in `cfg` and return one row per result.

    Attacks are crafted on `model`. They are scored on `model` itself, or, if `scored_on`
    is given, on each of those models (a transfer attack; the attacker never queries them).
    """
    device = model.device
    scorers = scored_on if scored_on is not None else {model_name: model}
    source_texts = TextCache(model)
    text_caches = {
        name: source_texts if scorer is model else TextCache(scorer)
        for name, scorer in scorers.items()
    }
    rows: list[dict] = []
    batches = [queries[i : i + cfg.batch_size] for i in range(0, len(queries), cfg.batch_size)]

    for batch_index, batch in enumerate(tqdm(batches, desc=model_name)):
        images = load_batch([Path(image_root) / q.image_path for q in batch]).to(device)
        n_candidates = len(batch[0].candidates)
        if any(len(q.candidates) != n_candidates for q in batch):
            raise ValueError("All queries in a batch need the same number of candidates")
        texts = [t for q in batch for t in q.candidates]
        candidates = {
            name: cache(texts).view(len(batch), n_candidates, -1)
            for name, cache in text_caches.items()
        }
        source_candidates = source_texts(texts).view(len(batch), n_candidates, -1)
        positive = torch.tensor([q.positive for q in batch], device=device)
        target = torch.tensor([pick_target(q, cfg.seed) for q in batch], device=device)
        positive_emb = source_candidates[torch.arange(len(batch)), positive]
        target_emb = source_candidates[torch.arange(len(batch)), target]

        def outcomes(
            pixels: torch.Tensor,
            defense: DefenseConfig,
            candidates=candidates,
            positive=positive,
            target=target,
        ) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
            """Per scoring model: rank of the true caption, rank of the target, true sim."""
            results = {}
            for name, scorer in scorers.items():
                with torch.no_grad():
                    image_emb = scorer.encode_image(defense.apply(pixels))
                scores = torch.einsum("bd,bcd->bc", image_emb, candidates[name])
                true_sim = scores.gather(1, positive.view(-1, 1)).squeeze(1)
                results[name] = (ranks(scores, positive), ranks(scores, target), true_sim)
            return results

        transfer_attacks: dict[tuple[str, int], torch.Tensor] = {}
        for defense, adaptive in cfg.attack_settings():
            clean = outcomes(images, defense)

            def embed(pixels: torch.Tensor, defense=defense, adaptive=adaptive) -> torch.Tensor:
                return model.encode_image(defense.attack_view(pixels, adaptive))

            objectives = {
                "away": attacks.away_from(positive_emb),
                "toward": attacks.toward(target_emb),
                "away_margin": attacks.away_margin(source_candidates, positive),
                "toward_margin": attacks.toward_margin(source_candidates, target),
                "toward_dlr": attacks.toward_dlr(source_candidates, target),
            }
            runs_for = {name: [objective] for name, objective in objectives.items()}
            if "away_multitarget" in cfg.objectives:
                with torch.no_grad():
                    clean_scores = torch.einsum("bd,bcd->bc", embed(images), source_candidates)
                is_positive = torch.nn.functional.one_hot(positive, n_candidates).bool()
                n_targets = min(cfg.n_targets, n_candidates - 1)
                wrong = clean_scores.masked_fill(is_positive, -torch.inf).topk(n_targets).indices
                runs_for["away_multitarget"] = [
                    attacks.away_via(source_candidates, positive, wrong[:, k])
                    for k in range(n_targets)
                ]
            for objective_name in cfg.objectives:
                selection = objectives[SELECTION[objective_name]]
                for budget in cfg.budgets:
                    eps = budget / 255
                    shared = attack_view_key(defense, adaptive) == "plain"
                    adversarial = transfer_attacks.get((objective_name, budget)) if shared else None
                    if adversarial is None:
                        adversarial = make_attack(
                            embed,
                            images,
                            batch,
                            target,
                            runs_for[objective_name],
                            selection,
                            budget,
                            cfg,
                            seed=cfg.seed * 1_000_003 + batch_index * 1009 + budget,
                        )
                        if shared:
                            transfer_attacks[(objective_name, budget)] = adversarial
                    change = (adversarial - images).abs()
                    if cfg.threat == "linf":
                        max_change = change.flatten(1).amax(dim=1)
                        if (max_change > eps + 1e-6).any():
                            raise RuntimeError("Attack left the perturbation budget")
                    else:
                        mask = patch_mask_for(batch, budget, cfg, images)
                        if (change * (1 - mask)).amax() > 1e-6:
                            raise RuntimeError("Attack changed pixels outside the patch")
                        max_change = change.flatten(1).amax(dim=1)
                    adv = outcomes(adversarial, defense)
                    for eval_name in scorers:
                        clean_rank, clean_target_rank, clean_true_sim = clean[eval_name]
                        adv_rank, adv_target_rank, adv_true_sim = adv[eval_name]
                        for i, query in enumerate(batch):
                            rows.append(
                                {
                                    "experiment": cfg.name,
                                    "model": model_name,
                                    "eval_model": eval_name,
                                    "defense": defense.label,
                                    "adaptive": adaptive,
                                    "objective": objective_name,
                                    "budget": budget,
                                    "steps": cfg.steps,
                                    "optimizer": cfg.optimizer,
                                    "threat": cfg.threat,
                                    "query_id": query.query_id,
                                    "clean_rank": int(clean_rank[i]),
                                    "adv_rank": int(adv_rank[i]),
                                    "target_index": int(target[i]),
                                    "clean_target_rank": int(clean_target_rank[i]),
                                    "adv_target_rank": int(adv_target_rank[i]),
                                    "clean_true_sim": round(float(clean_true_sim[i]), 6),
                                    "adv_true_sim": round(float(adv_true_sim[i]), 6),
                                    "max_change_255": round(float(max_change[i]) * 255, 4),
                                }
                            )
    return rows


def patch_mask_for(
    batch: Sequence[ImageToTextQuery], size: int, cfg: ExperimentConfig, images: torch.Tensor
) -> torch.Tensor:
    image_size = images.shape[-1]
    positions = patches.patch_positions([q.query_id for q in batch], size, image_size, cfg.seed)
    return patches.patch_mask(positions, size, image_size, device=images.device)


def make_attack(
    embed: Callable[[torch.Tensor], torch.Tensor],
    images: torch.Tensor,
    batch: Sequence[ImageToTextQuery],
    target: torch.Tensor,
    objectives: Sequence[attacks.Objective],
    selection: attacks.Objective,
    budget: int,
    cfg: ExperimentConfig,
    seed: int,
) -> torch.Tensor:
    """The adversarial images for one budget under the configured threat model."""
    if budget == 0:
        return images.clone()
    if cfg.threat == "linf":
        return strongest_attack(embed, images, objectives, selection, budget / 255, cfg, seed)
    image_size = images.shape[-1]
    positions = patches.patch_positions([q.query_id for q in batch], budget, image_size, cfg.seed)
    if cfg.threat == "typographic":
        texts = [q.candidates[int(t)] for q, t in zip(batch, target, strict=True)]
        return patches.typographic(images, texts, positions, budget)
    mask = patches.patch_mask(positions, budget, image_size, device=images.device)

    def embed_patched(patch: torch.Tensor) -> torch.Tensor:
        return embed(patches.apply_patch(images, patch, mask))

    # Inside the patch any pixel value is allowed, which is an L-infinity ball of radius 1.
    patch = strongest_attack(embed_patched, images, objectives, selection, 1.0, cfg, seed)
    return patches.apply_patch(images, patch, mask)


def strongest_attack(
    embed: Callable[[torch.Tensor], torch.Tensor],
    images: torch.Tensor,
    objectives: Sequence[attacks.Objective],
    selection: attacks.Objective,
    eps: float,
    cfg: ExperimentConfig,
    seed: int,
) -> torch.Tensor:
    """Run every objective `cfg.restarts` times and keep, per image, the run that scores
    highest on `selection`. The first run uses `seed`, so one objective with one restart
    reproduces a plain single attack exactly.
    """
    device = images.device
    best, best_score = images.clone(), torch.full((len(images),), -torch.inf, device=device)
    for k, objective in enumerate(objectives):
        for restart in range(cfg.restarts):
            generator = torch.Generator(device=device).manual_seed(seed + 7919 * (k + 31 * restart))
            if cfg.optimizer == "apgd":
                adversarial = attacks.apgd_linf(
                    embed,
                    images,
                    objective,
                    eps=eps,
                    steps=cfg.steps,
                    random_start=cfg.random_start,
                    generator=generator,
                )
            else:
                adversarial = attacks.pgd_linf(
                    embed,
                    images,
                    objective,
                    eps=eps,
                    step_size=cfg.step_size_ratio * eps,
                    steps=cfg.steps,
                    random_start=cfg.random_start,
                    generator=generator,
                )
            if len(objectives) == 1 and cfg.restarts == 1:
                return adversarial
            with torch.no_grad():
                score = selection(embed(adversarial))
            improved = score > best_score
            best[improved] = adversarial[improved]
            best_score = torch.where(improved, score, best_score)
    return best


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def run(
    cfg: ExperimentConfig,
    model_loader: Callable[[str, torch.device], EmbeddingModel] = load_model,
    queries: Sequence[ImageToTextQuery] | None = None,
    download: bool = True,
) -> Path:
    """Run every model in `cfg`, write rows.csv and run.json, and return the output folder."""
    torch.manual_seed(cfg.seed)
    device = resolve_device(cfg.device)
    if queries is None:
        queries = load_mmeb_i2t(cfg.task, limit=cfg.n_queries)
    if download:
        failed = download_coco_images([q.image_path for q in queries], cfg.image_root)
        if failed:
            raise RuntimeError(f"{len(failed)} images failed to download, e.g. {failed[0]}")

    out_dir = Path(cfg.output_dir) / cfg.name
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = resumable_rows(out_dir, cfg)
    done = {row["model"] for row in rows}
    scored_on = None
    if cfg.transfer_to and set(cfg.models) - done:
        scored_on = {name: model_loader(name, device) for name in cfg.transfer_to}
        for scorer in scored_on.values():
            apply_precision(scorer, cfg.precision)
    for model_name in cfg.models:
        if model_name in done:
            continue
        if scored_on is not None and model_name in scored_on:
            model = scored_on[model_name]
        else:
            model = model_loader(model_name, device)
        apply_precision(model, cfg.precision)
        rows.extend(evaluate(model, model_name, queries, cfg, cfg.image_root, scored_on))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        # Save after every model, so a crash in a long run loses at most one model.
        write_rows(out_dir / "rows.csv", rows)
        metadata = run_metadata(cfg, device)
        metadata["completed_models"] = [m for m in cfg.models if m in {r["model"] for r in rows}]
        (out_dir / "run.json").write_text(json.dumps(metadata, indent=2))
    return out_dir


def resumable_rows(out_dir: Path, cfg: ExperimentConfig) -> list[dict]:
    """Rows from an earlier, interrupted run of the same config; empty if there is none.

    A run is resumed only when its saved config matches `cfg` exactly, so changing any
    setting starts the experiment over instead of mixing rows from two configs.
    """
    try:
        saved = json.loads((out_dir / "run.json").read_text())["config"]
        with open(out_dir / "rows.csv", newline="") as f:
            rows = list(csv.DictReader(f))
    except (OSError, KeyError, ValueError):
        return []
    current = json.loads(json.dumps(asdict(cfg)))
    defaults = json.loads(json.dumps(asdict(ExperimentConfig(name="", models=(), budgets=()))))
    # Settings added to the schema after a run started count as unchanged at their default.
    added = {k for k in current if k not in saved}
    if any(current[k] != defaults[k] for k in added):
        return []
    if saved != {k: v for k, v in current.items() if k not in added}:
        return []
    return rows


def write_rows(path: Path, rows: list[dict]) -> None:
    partial = path.with_name(path.name + ".part")
    with open(partial, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(path)


def run_metadata(cfg: ExperimentConfig, device: torch.device) -> dict:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {
        "config": asdict(cfg),
        "git_commit": commit,
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "torch": torch.__version__,
        "python": platform.python_version(),
    }
