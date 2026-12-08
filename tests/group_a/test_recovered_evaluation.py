"""Verify the recovered evaluator on synthetic Parquet data and its archived results.

The published script has portable input/output arguments. Only batch size and
expected population counts are substituted in its in-memory AST for fixtures.
No full-population predictions are needed or claimed to be rerun by these tests.
"""

import ast
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/group_a/full/evaluate_full.py"
REPORT = ROOT / "reports/group_a/full"


def run_fixture(tmp_path, monkeypatch, y, predictions, batch_size, expected_total=None):
    inputs = tmp_path / "predictions"
    inputs.mkdir()
    (tmp_path / "results").mkdir()
    months = [f"{year}-{month:02d}" for year in range(2022, 2026) for month in range(1, 13)]
    # Unequal month sizes distinguish pooled AUC from an average of monthly AUCs.
    sizes = np.arange(1, 49)
    assert len(y) == int(sizes.sum())
    offset = 0
    for month, size in zip(months, sizes):
        end = offset + int(size)
        table = pa.table({
            "tip_positive": pa.array(y[offset:end]),
            "baseline_probability": predictions[0][offset:end],
            "full_probability": predictions[1][offset:end],
        })
        pq.write_table(table, inputs / f"{month}.parquet")
        offset = end

    expected_positive = sum(value == 1 for value in y if value is not None)
    replacements = {
        185_402_600: len(y) if expected_total is None else expected_total,
        36_106_542: int(expected_positive),
        100_000: batch_size,
    }

    class FixtureInputs(ast.NodeTransformer):
        def visit_Constant(self, node):
            if isinstance(node.value, int) and node.value in replacements:
                return ast.copy_location(ast.Constant(replacements[node.value]), node)
            return node

    parsed = ast.parse(SCRIPT.read_text())
    tree = ast.fix_missing_locations(FixtureInputs().visit(parsed))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--predictions-dir", str(inputs),
                                    "--output", "results/model_evaluation.csv"])
    exec(compile(tree, str(SCRIPT), "exec"), {"__name__": "__main__"})
    with (tmp_path / "results/model_evaluation.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def fixture_data():
    rng = np.random.default_rng(405)
    n = int(np.arange(1, 49).sum())
    y = rng.binomial(1, 0.23, n)
    predictions = [rng.uniform(0, 1, n), rng.uniform(0, 1, n)]
    # Endpoints, the 0.50 threshold, exact ties and different scores in one bin.
    edge_scores = [0, 1, 0.5, 0.499999, 0.125001, 0.125009, 0.25, 0.25]
    for p in predictions:
        p[:len(edge_scores)] = edge_scores
    return y, predictions


@pytest.mark.parametrize("batch_size", [3, 100_000])
def test_recovered_metrics_match_independent_reference(tmp_path, monkeypatch, batch_size):
    y, predictions = fixture_data()
    rows = run_fixture(tmp_path, monkeypatch, y, predictions, batch_size)
    for row, p in zip(rows, predictions):
        quantized = np.minimum((p * 10_000).astype(np.int64), 9_999)
        # Direct pair comparisons independently check the histogram AUC and ties.
        positive_scores = quantized[y == 1, None]
        negative_scores = quantized[y == 0][None, :]
        pairwise_auc = np.mean(
            (positive_scores > negative_scores) + 0.5 * (positive_scores == negative_scores)
        )
        assert float(row["roc_auc_binned"]) == pytest.approx(pairwise_auc)
        assert float(row["brier"]) == pytest.approx(np.mean((p - y) ** 2))
        clipped = np.clip(p, 1e-15, 1 - 1e-15)
        reference_loss = -np.mean(np.where(y == 1, np.log(clipped), np.log1p(-clipped)))
        assert float(row["log_loss"]) == pytest.approx(reference_loss)
        predicted = p >= 0.5
        tn = int(np.sum((y == 0) & ~predicted))
        fp = int(np.sum((y == 0) & predicted))
        fn = int(np.sum((y == 1) & ~predicted))
        tp = int(np.sum((y == 1) & predicted))
        assert [int(row[k]) for k in ["tn", "fp", "fn", "tp"]] == [tn, fp, fn, tp]
        assert float(row["accuracy"]) == pytest.approx((tn + tp) / len(y))
        assert float(row["precision"]) == pytest.approx(tp / (tp + fp))
        assert float(row["recall"]) == pytest.approx(tp / (tp + fn))


@pytest.mark.parametrize("bad_value", [np.nan, -0.001, 1.001])
def test_recovered_script_rejects_invalid_probabilities(tmp_path, monkeypatch, bad_value):
    y, predictions = fixture_data()
    predictions[1][0] = bad_value
    with pytest.raises(ValueError, match="Invalid full probability"):
        run_fixture(tmp_path, monkeypatch, y, predictions, 3)


@pytest.mark.parametrize("bad_label", [2, None])
def test_recovered_script_rejects_invalid_labels(tmp_path, monkeypatch, bad_label):
    y, predictions = fixture_data()
    labels = y.tolist()
    labels[0] = bad_label
    with pytest.raises(ValueError, match="Invalid labels"):
        run_fixture(tmp_path, monkeypatch, labels, predictions, 3)


def test_recovered_script_rejects_wrong_population(tmp_path, monkeypatch):
    y, predictions = fixture_data()
    with pytest.raises(ValueError, match="Unexpected test counts"):
        run_fixture(tmp_path, monkeypatch, y, predictions, 3, expected_total=len(y) + 1)
    assert not (tmp_path / "results/model_evaluation.csv").exists()


def test_recovered_script_preserves_existing_output(tmp_path, monkeypatch):
    output = tmp_path / "existing.csv"
    output.write_text("existing result\n")
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--predictions-dir", str(tmp_path),
                                    "--output", str(output)])
    with pytest.raises(FileExistsError, match="Output already exists"):
        exec(compile(SCRIPT.read_text(), str(SCRIPT), "exec"), {"__name__": "__main__"})
    assert output.read_text() == "existing result\n"


def test_archived_hashes_metrics_and_run_evidence():
    evidence = json.loads((REPORT / "evaluation_recovery.json").read_text())
    for item in evidence["files"]:
        assert hashlib.sha256((ROOT / item["path"]).read_bytes()).hexdigest() == item["sha256"]
    split = json.loads((REPORT / "split_manifest.json").read_text())
    check = json.loads((REPORT / "predictions_check.json").read_text())
    with (REPORT / "model_evaluation.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["model"] for r in rows] == ["baseline", "full"]
    for row in rows:
        n, positive = int(row["test_rows"]), int(row["positive_labels"])
        assert n == split["totals"]["test"] == check["rows"] == 185_402_600
        assert positive == split["totals"]["test_positive"] == check["positive"] == 36_106_542
        tn, fp, fn, tp = (int(row[k]) for k in ["tn", "fp", "fn", "tp"])
        assert tn + fp + fn + tp == n
        assert tp + fn == positive
        assert float(row["accuracy"]) == pytest.approx((tn + tp) / n)
        assert float(row["precision"]) == pytest.approx(tp / (tp + fp))
        assert float(row["recall"]) == pytest.approx(tp / positive)
    rounded = [[f"{float(r[k]):.4f}" for k in ["roc_auc_binned", "brier", "log_loss"]] for r in rows]
    assert rounded == [["0.5946", "0.1548", "0.4865"], ["0.6240", "0.1524", "0.4782"]]
    output = (REPORT / "logs/evaluate_full_114548.out").read_text().splitlines()
    expected_months = [f"Finished {y}-{m:02d}" for y in range(2022, 2026) for m in range(1, 13)]
    assert output == expected_months + [
        "Verified 185,402,600 test rows and 36,106,542 positive labels.",
        "Saved results/model_evaluation.csv",
    ]
    with (REPORT / "logs/evaluate_full_114548_sacct.txt").open(newline="") as stream:
        jobs = list(csv.DictReader(stream, delimiter="|"))
    assert [j["JobID"] for j in jobs] == ["114548", "114548.batch"]
    assert all(j["State"] == "COMPLETED" and j["ExitCode"] == "0:0" for j in jobs)
    assert all(j["Elapsed"] == "00:00:27" for j in jobs)
