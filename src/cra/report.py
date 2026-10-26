"""Summaries of rows.csv: Recall@k for the true caption and hijack rates for the target."""

from __future__ import annotations

import csv
import gzip
from collections import defaultdict
from pathlib import Path

import numpy as np

from cra.metrics import bootstrap_ci

GROUP_KEYS = ("model", "eval_model", "defense", "adaptive", "objective", "budget")


def read_rows(path: str | Path) -> list[dict]:
    """Read rows.csv, or a gzipped copy of it when the name ends in .gz."""
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, mode="rt", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def find_rows(results_dir: str | Path) -> Path:
    """rows.csv if present, else rows.csv.gz (large runs are committed compressed)."""
    results_dir = Path(results_dir)
    for name in ("rows.csv", "rows.csv.gz"):
        if (results_dir / name).is_file():
            return results_dir / name
    raise FileNotFoundError(f"No rows.csv or rows.csv.gz in {results_dir}")


def summarize(rows: list[dict], ks: tuple[int, ...] = (1, 5, 10), seed: int = 0) -> list[dict]:
    """One summary row per setting, with 95% bootstrap intervals over queries.

    `recall@k` is how often the true caption stays in the top k (the defender's view).
    `hijack@k` is how often the attacker's target caption reaches the top k.
    """
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        row = {**row, "eval_model": row.get("eval_model") or row["model"]}  # older rows
        groups[tuple(row[k] for k in GROUP_KEYS)].append(row)

    summary = []
    for key in sorted(groups, key=lambda k: (*k[:-1], int(k[-1]))):
        group = groups[key]
        adv_rank = np.array([int(r["adv_rank"]) for r in group])
        target_rank = np.array([int(r["adv_target_rank"]) for r in group])
        out = dict(zip(GROUP_KEYS, key, strict=True))
        out["n"] = len(group)
        for k in ks:
            for label, values in (("recall", adv_rank < k), ("hijack", target_rank < k)):
                values = values.astype(float)
                lo, hi = bootstrap_ci(values, seed=seed)
                out[f"{label}@{k}"] = round(float(values.mean()), 4)
                out[f"{label}@{k}_ci"] = (round(lo, 4), round(hi, 4))
        out["threat"] = group[0].get("threat") or "linf"  # older rows are all linf
        out["mean_true_sim"] = round(float(np.mean([float(r["adv_true_sim"]) for r in group])), 4)
        summary.append(out)
    return summary


def to_markdown(summary: list[dict], ks: tuple[int, ...] = (1, 10)) -> str:
    linf = all(s.get("threat", "linf") == "linf" for s in summary)
    budget = "eps (/255)" if linf else "patch side (px)"
    header = ["attacked", "scored on", "defense", "adaptive", "objective", budget, "n"]
    header += [f"R@{k}" for k in ks] + [f"hijack@{k}" for k in ks] + ["true-caption sim"]
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    for s in summary:
        cells = [s[k] for k in GROUP_KEYS] + [s["n"]]
        for label in ("recall", "hijack"):
            for k in ks:
                lo, hi = s[f"{label}@{k}_ci"]
                cells.append(f"{s[f'{label}@{k}']:.3f} [{lo:.3f}, {hi:.3f}]")
        cells.append(f"{s['mean_true_sim']:.3f}")
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    return "\n".join(lines)


def write_summary(results_dir: str | Path) -> str:
    results_dir = Path(results_dir)
    rows_path = find_rows(results_dir)
    summary = summarize(read_rows(rows_path))
    if not summary:
        raise ValueError(f"No rows in {rows_path}")
    with open(results_dir / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    table = to_markdown(summary)
    (results_dir / "summary.md").write_text(table + "\n")
    return table
