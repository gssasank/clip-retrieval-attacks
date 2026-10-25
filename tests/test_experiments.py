from pathlib import Path

import pytest

from cra.experiments import DefenseConfig, ExperimentConfig, pick_target, run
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


def test_end_to_end_rows_and_summary(toy_model, toy_queries, tmp_path):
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
    assert "| model |" in to_markdown(summary)
    assert (out_dir / "run.json").exists()
