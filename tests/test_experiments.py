import warnings
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from cra import attacks, experiments
from cra.benchmark import benchmark
from cra.experiments import (
    DefenseConfig,
    ExperimentConfig,
    apply_precision,
    cpu_bf16_backward_supported,
    pick_target,
    run,
    strongest_attack,
)
from cra.report import read_rows, summarize, to_markdown

CONFIG_DIR = Path(__file__).parents[1] / "configs"


@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("*.yaml")), ids=lambda p: p.stem)
def test_shipped_configs_load(path):
    ExperimentConfig.from_yaml(path)


def test_adaptivity_only_varies_for_real_defenses():
    cfg = ExperimentConfig(
        name="x",
        models=("m",),
        budgets=(0,),
        adaptive=(False, True),
        defenses=(DefenseConfig(), DefenseConfig("jpeg", 50)),
    )
    labels = [(d.label, a) for d, a in cfg.attack_settings()]
    assert labels == [("none", True), ("jpeg50", False), ("jpeg50", True)]


def test_target_is_never_the_true_caption(toy_queries):
    _, queries = toy_queries
    assert all(pick_target(q, seed=0) != q.positive for q in queries)


def test_transfer_attacks_are_counted_once():
    cfg = ExperimentConfig(
        name="x",
        models=("m",),
        budgets=(0, 8),
        adaptive=(False, True),
        defenses=(DefenseConfig(), DefenseConfig("jpeg", 50), DefenseConfig("jpeg", 30)),
    )
    # one plain attack shared by none, jpeg50 and jpeg30 transfer, plus two adaptive ones
    assert cfg.attacks_per_query() == 3


def test_bf16_keeps_float32_embeddings_and_gradients(toy_model, images):
    supported = cpu_bf16_backward_supported()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        apply_precision(toy_model, "bf16")
    assert toy_model.autocast_dtype == (torch.bfloat16 if supported else None)
    assert any("bf16" in str(w.message) for w in caught) != supported

    inner = []
    hook = toy_model.image_encoder[0].register_forward_hook(lambda m, i, o: inner.append(o.dtype))
    x = images.clone().requires_grad_(True)
    embedding = toy_model.encode_image(x)
    embedding.sum().backward()
    hook.remove()
    apply_precision(toy_model, "fp32")

    # The encoder really runs in bf16 where it can; what callers see is float32 either way.
    assert inner == [torch.bfloat16 if supported else torch.float32]
    assert embedding.dtype == torch.float32 and x.grad.dtype == torch.float32
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


@pytest.mark.parametrize("supported", [True, False])
def test_bf16_falls_back_only_where_backward_fails(toy_model, images, monkeypatch, supported):
    monkeypatch.setattr(experiments, "cpu_bf16_backward_supported", lambda: supported)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore" if not supported else "error")
        apply_precision(toy_model, "bf16")
    inner = []
    hook = toy_model.image_encoder[0].register_forward_hook(lambda m, i, o: inner.append(o.dtype))
    with torch.no_grad():
        embedding = toy_model.encode_image(images)  # bf16 forward works on any CPU
    hook.remove()
    apply_precision(toy_model, "fp32")
    assert inner == [torch.bfloat16 if supported else torch.float32]
    assert embedding.dtype == torch.float32 and toy_model.autocast_dtype is None


def test_benchmark_reports_every_config(toy_model):
    cfg = ExperimentConfig(name="toy", models=("toy",), budgets=(0, 8), n_queries=10, batch_size=2)
    lines = benchmark([cfg], model_loader=lambda name, device: toy_model, steps=1)
    assert lines[-1].startswith("total:") and any(line.startswith("toy:") for line in lines)


def test_end_to_end_rows_and_summary(toy_model, toy_queries, tmp_path, monkeypatch):
    calls = []
    original = attacks.pgd_linf
    monkeypatch.setattr(attacks, "pgd_linf", lambda *a, **k: calls.append(1) or original(*a, **k))

    image_root, queries = toy_queries
    cfg = ExperimentConfig(
        name="toy",
        models=("toy",),
        budgets=(0, 8),
        objectives=("away", "toward"),
        steps=5,
        batch_size=4,
        image_root=str(image_root),
        output_dir=str(tmp_path / "out"),
        defenses=(DefenseConfig(), DefenseConfig("jpeg", 50)),
        adaptive=(False, True),
    )
    out_dir = run(cfg, model_loader=lambda name, device: toy_model, queries=queries, download=False)
    rows = read_rows(out_dir / "rows.csv")
    # 6 queries x 3 (defense, adaptive) settings x 2 objectives x 2 budgets
    assert len(rows) == 6 * 3 * 2 * 2
    for row in rows:
        assert float(row["max_change_255"]) <= int(row["budget"]) + 1e-3
        if row["budget"] == "0":
            assert row["adv_rank"] == row["clean_rank"]
    summary = summarize(rows)
    assert len(summary) == 3 * 2 * 2
    assert "| attacked | scored on |" in to_markdown(summary)
    assert (out_dir / "run.json").exists()
    # 2 batches x 2 attack views (plain, adaptive jpeg50) x 2 objectives x 1 nonzero budget
    assert len(calls) == 2 * 2 * 2 * 1


def test_apgd_with_margin_objectives(toy_model, toy_queries, tmp_path, monkeypatch):
    monkeypatch.setattr(attacks, "pgd_linf", lambda *a, **k: pytest.fail("PGD was used"))
    image_root, queries = toy_queries
    cfg = ExperimentConfig(
        name="toy",
        models=("toy",),
        budgets=(0, 32),
        objectives=("away_margin", "toward_margin"),
        optimizer="apgd",
        steps=10,
        batch_size=3,
        image_root=str(image_root),
        output_dir=str(tmp_path / "out"),
    )
    out_dir = run(cfg, model_loader=lambda name, device: toy_model, queries=queries, download=False)
    rows = read_rows(out_dir / "rows.csv")
    assert len(rows) == 6 * 2 * 2 and {r["optimizer"] for r in rows} == {"apgd"}
    by_setting = {(s["objective"], s["budget"]): s for s in summarize(rows)}
    away, toward = "away_margin", "toward_margin"
    assert by_setting[(away, "32")]["recall@1"] < by_setting[(away, "0")]["recall@1"]
    assert by_setting[(toward, "32")]["hijack@1"] > by_setting[(toward, "0")]["hijack@1"]


def test_restarts_keep_the_strongest_run(toy_model, images):
    texts = toy_model.encode_text([f"caption {i}" for i in range(8)]).expand(len(images), 8, -1)
    positive = torch.zeros(len(images), dtype=torch.long)
    objective = attacks.away_margin(texts, positive)
    cfg = ExperimentConfig(name="x", models=("m",), budgets=(4,), optimizer="apgd", steps=5)
    once = strongest_attack(toy_model.encode_image, images, [objective], objective, 4 / 255, cfg, 3)
    thrice = strongest_attack(
        toy_model.encode_image, images, [objective], objective, 4 / 255, replace(cfg, restarts=3), 3
    )
    assert (thrice - images).abs().max() <= 4 / 255 + 1e-6
    with torch.no_grad():
        # The first restart reuses the single run's seed, so three can never do worse.
        assert (
            objective(toy_model.encode_image(thrice))
            >= objective(toy_model.encode_image(once)) - 1e-6
        ).all()


def test_multitarget_and_dlr_objectives_run_end_to_end(toy_model, toy_queries, tmp_path):
    image_root, queries = toy_queries
    cfg = ExperimentConfig(
        name="strong",
        models=("toy",),
        budgets=(0, 32),
        objectives=("away_multitarget", "toward_dlr"),
        optimizer="apgd",
        steps=10,
        restarts=2,
        n_targets=3,
        batch_size=3,
        image_root=str(image_root),
        output_dir=str(tmp_path / "out"),
    )
    assert cfg.attacks_per_query() == (3 + 1) * 2
    out_dir = run(cfg, model_loader=lambda name, device: toy_model, queries=queries, download=False)
    rows = read_rows(out_dir / "rows.csv")
    assert len(rows) == 6 * 2 * 2
    by_setting = {(s["objective"], s["budget"]): s for s in summarize(rows)}
    away, toward = "away_multitarget", "toward_dlr"
    assert by_setting[(away, "32")]["recall@1"] < by_setting[(away, "0")]["recall@1"]
    assert by_setting[(toward, "32")]["hijack@1"] > by_setting[(toward, "0")]["hijack@1"]


def test_restarts_must_be_positive():
    with pytest.raises(ValueError, match="restarts"):
        ExperimentConfig(name="x", models=("m",), budgets=(0,), restarts=0)


def test_patch_attack_hijacks_and_stays_in_its_patch(toy_model, toy_queries, tmp_path):
    image_root, queries = toy_queries
    cfg = ExperimentConfig(
        name="toy",
        models=("toy",),
        budgets=(0, 32),
        objectives=("toward_margin",),
        optimizer="apgd",
        steps=20,
        threat="patch",
        batch_size=3,
        image_root=str(image_root),
        output_dir=str(tmp_path / "out"),
    )
    out_dir = run(cfg, model_loader=lambda name, device: toy_model, queries=queries, download=False)
    rows = read_rows(out_dir / "rows.csv")
    assert {r["threat"] for r in rows} == {"patch"}
    by_budget = {s["budget"]: s for s in summarize(rows)}
    assert by_budget["32"]["hijack@1"] > by_budget["0"]["hijack@1"]
    assert "patch side (px)" in to_markdown(summarize(rows))


def test_typographic_attack_writes_the_target_caption(toy_model, toy_queries, tmp_path):
    image_root, queries = toy_queries
    cfg = ExperimentConfig(
        name="toy",
        models=("toy",),
        budgets=(0, 32),
        objectives=("toward",),
        threat="typographic",
        batch_size=3,
        image_root=str(image_root),
        output_dir=str(tmp_path / "out"),
    )
    assert cfg.attacks_per_query() == 0
    out_dir = run(cfg, model_loader=lambda name, device: toy_model, queries=queries, download=False)
    rows = read_rows(out_dir / "rows.csv")
    assert len(rows) == 6 * 2
    changed = [float(r["max_change_255"]) for r in rows if r["budget"] == "32"]
    assert all(c > 0 for c in changed)


def test_typographic_threat_only_hijacks():
    with pytest.raises(ValueError, match="typographic"):
        ExperimentConfig(name="x", models=("m",), budgets=(0,), threat="typographic")


def test_unknown_optimizer_is_rejected():
    with pytest.raises(ValueError, match="optimizer"):
        ExperimentConfig(name="x", models=("m",), budgets=(0,), optimizer="adam")


def test_interrupted_run_resumes_finished_models(toy_model, toy_queries, tmp_path):
    image_root, queries = toy_queries
    cfg = ExperimentConfig(
        name="toy",
        models=("a", "b"),
        budgets=(0, 4),
        steps=2,
        batch_size=3,
        image_root=str(image_root),
        output_dir=str(tmp_path / "out"),
    )
    loaded = []

    def crash_on_b(name, device):
        loaded.append(name)
        if name == "b":
            raise RuntimeError("crash")
        return toy_model

    with pytest.raises(RuntimeError):
        run(cfg, model_loader=crash_on_b, queries=queries, download=False)
    assert {r["model"] for r in read_rows(tmp_path / "out" / "toy" / "rows.csv")} == {"a"}

    loaded.clear()
    out_dir = run(
        cfg,
        model_loader=lambda n, d: loaded.append(n) or toy_model,
        queries=queries,
        download=False,
    )
    assert loaded == ["b"]
    rows = read_rows(out_dir / "rows.csv")
    assert len(rows) == 2 * 6 * 2

    # a different config starts over instead of mixing rows
    loaded.clear()
    run(
        replace(cfg, steps=3),
        model_loader=lambda n, d: loaded.append(n) or toy_model,
        queries=queries,
        download=False,
    )
    assert loaded == ["a", "b"]


def test_transfer_scores_every_target_and_matches_white_box(
    toy_model, other_toy_model, toy_queries, tmp_path
):
    models = {"a": toy_model, "b": other_toy_model}
    image_root, queries = toy_queries
    base = dict(
        budgets=(0, 8),
        objectives=("away", "toward"),
        steps=3,
        batch_size=4,
        image_root=str(image_root),
    )
    transfer = ExperimentConfig(
        name="transfer",
        models=("a", "b"),
        transfer_to=("a", "b"),
        output_dir=str(tmp_path / "t"),
        **base,
    )
    out = run(transfer, model_loader=lambda n, d: models[n], queries=queries, download=False)
    rows = read_rows(out / "rows.csv")
    assert len(rows) == 2 * 2 * 6 * 2 * 2  # sources x targets x queries x objectives x budgets

    white_box = ExperimentConfig(
        name="white", models=("a", "b"), output_dir=str(tmp_path / "w"), **base
    )
    out = run(white_box, model_loader=lambda n, d: models[n], queries=queries, download=False)
    expected = {
        (r["model"], r["objective"], r["budget"], r["query_id"]): r["adv_rank"]
        for r in read_rows(out / "rows.csv")
    }
    diagonal = {
        (r["model"], r["objective"], r["budget"], r["query_id"]): r["adv_rank"]
        for r in rows
        if r["model"] == r["eval_model"]
    }
    assert diagonal == expected


def test_transfer_rejects_defenses():
    with pytest.raises(ValueError):
        ExperimentConfig(
            name="x",
            models=("a",),
            budgets=(0,),
            transfer_to=("a",),
            defenses=(DefenseConfig("jpeg", 50),),
        )


def test_resume_accepts_settings_added_later_at_their_default(tmp_path):
    import json
    from dataclasses import asdict

    from cra.experiments import resumable_rows

    cfg = ExperimentConfig(name="x", models=("a",), budgets=(0,))
    saved = json.loads(json.dumps(asdict(cfg)))
    del saved["transfer_to"]
    (tmp_path / "run.json").write_text(json.dumps({"config": saved}))
    (tmp_path / "rows.csv").write_text("model,adv_rank\na,0\n")
    assert len(resumable_rows(tmp_path, cfg)) == 1
    assert resumable_rows(tmp_path, replace(cfg, transfer_to=("a",))) == []
