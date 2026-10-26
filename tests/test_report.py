import csv
import gzip

import pytest

from cra.report import read_rows, write_summary

FIELDS = ["model", "defense", "adaptive", "objective", "budget", "adv_rank", "adv_target_rank"]
FIELDS += ["adv_true_sim"]


def write_csv(f, ranks: list[int]) -> None:
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    writer.writeheader()
    for i, rank in enumerate(ranks):
        values = ["toy", "none", "False", "toward", "4", i, rank, 0.5]
        writer.writerow(dict(zip(FIELDS, values, strict=True)))


def test_summary_reads_gzipped_rows(tmp_path):
    with gzip.open(tmp_path / "rows.csv.gz", "wt", encoding="utf-8", newline="") as f:
        write_csv(f, [0, 0, 3])
    assert len(read_rows(tmp_path / "rows.csv.gz")) == 3
    table = write_summary(tmp_path)
    assert "toy" in table
    with open(tmp_path / "summary.csv", newline="") as f:
        (row,) = csv.DictReader(f)
    assert row["n"] == "3" and float(row["hijack@1"]) == pytest.approx(2 / 3, abs=1e-4)


def test_summary_prefers_plain_rows(tmp_path):
    with gzip.open(tmp_path / "rows.csv.gz", "wt", encoding="utf-8", newline="") as f:
        write_csv(f, [0, 0, 3])
    with open(tmp_path / "rows.csv", "w", newline="") as f:
        write_csv(f, [5])
    write_summary(tmp_path)
    with open(tmp_path / "summary.csv", newline="") as f:
        (row,) = csv.DictReader(f)
    assert row["n"] == "1" and float(row["hijack@1"]) == 0.0


def test_summary_without_rows_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="rows.csv"):
        write_summary(tmp_path)
