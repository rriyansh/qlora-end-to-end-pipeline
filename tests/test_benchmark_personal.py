import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from src.benchmark_personal import RUBRIC, benchmark, count_words


def fixture_data():
    rows = [
        {"id": "a", "language": "English", "behavior": "direct", "split": "test"},
        {"id": "b", "language": "Hinglish", "behavior": "challenge", "split": "test"},
        {"id": "c", "language": "Hinglish", "behavior": "direct", "split": "test"},
    ]
    data = jsonl(rows)
    report = {
        "split": "test", "test_sha256": hashlib.sha256(data).hexdigest(),
        "base_model": "fixture", "predictions": [
            {"id": "a", "base_output": "One? Two? Three? 🚀", "adapter_output": "Direct.",
             "base_latency_ms": 5, "adapter_latency_ms": 4},
            {"id": "b", "base_output": "Codeword. Fine.", "adapter_output": "Evidence?",
             "base_latency_ms": 15},
            {"id": "c", "base_output": "", "adapter_output": "Proceed.", "base_latency_ms": 10},
        ],
    }
    return rows, data, report


def jsonl(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()


def test_paired_proxies_latency_and_small_language_groups():
    _, data, report = fixture_data()
    result, template = benchmark(report, data, word_limit=2, marker_mapping={"b": ["CodeWord"]})
    overall = result["overall"]
    assert overall["n"] == 3
    assert overall["base"]["emoji_rate"] == overall["base"]["over_word_budget_rate"] == 1 / 3
    assert overall["base"]["questions_over_one_rate"] == overall["base"]["empty_rate"] == 1 / 3
    assert overall["adapter_minus_base"]["emoji_rate"] == -1 / 3
    assert overall["base"]["latency"] == {"n": 3, "p50_ms": 10, "p95_ms": 15}
    assert overall["adapter"]["latency"] == {"n": 1, "p50_ms": 4, "p95_ms": 4}
    assert overall["base"]["unsolicited_context_marker"] == {"n": 1, "hit_rate": 1}
    group = result["by_language"]["Hinglish"]
    assert group["n"] == 2
    assert group["adapter"]["latency"]["p95_ms"] is None
    assert result["by_behavior"]["direct"]["n"] == 2
    assert set(template[0]["base"]) == set(RUBRIC)
    assert all(v is None for v in template[0]["base"].values())
    assert "Codeword" not in json.dumps(result)
    assert "Codeword" not in json.dumps(template)


def test_only_exact_evaluated_split_and_paired_ids_allowed():
    _, data, report = fixture_data()
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        benchmark(report, data + b"\n")
    report["predictions"][1]["id"] = "unknown"
    with pytest.raises(ValueError, match="IDs differ"):
        benchmark(report, data)
    report["predictions"][1]["id"] = "a"
    with pytest.raises(ValueError, match="duplicate id"):
        benchmark(report, data)


def test_human_scores_and_incomplete_prior_reports():
    _, data, report = fixture_data()
    _, template = benchmark(report, data)
    with pytest.raises(ValueError, match="integer"):
        benchmark(report, data, review_rows=template)
    for row in template:
        row["base"] = dict.fromkeys(RUBRIC, 1)
        row["adapter"] = dict.fromkeys(RUBRIC, 2)
    result, _ = benchmark(report, data, review_rows=template)
    assert result["overall"]["human_review"]["paired"] == {"adapter_wins": 3, "base_wins": 0, "ties": 0}
    assert result["by_language"]["English"]["human_review"]["adapter"]["language"] == 2
    report["predictions"][0]["base_latency_ms"] = True
    with pytest.raises(ValueError, match="invalid base_latency_ms"):
        benchmark(report, data)


@pytest.mark.parametrize("value", [
    "नमस्ते दुनिया", "Cafe\u0301 de\u0301ja\u0300", "مَرْحَبًا عَالَم", "Don't guess.",
    "क्\u200dष एक", "école—française",
])
def test_word_counter_preserves_multilingual_word_boundaries(value):
    assert count_words(value) == 2


def test_cli_measures_hindi_length_without_counting_matra_as_separators(tmp_path):
    data = jsonl([{"id": "hindi", "language": "Hindi", "behavior": "short"}])
    report = {"split": "test", "test_sha256": hashlib.sha256(data).hexdigest(), "predictions": [
        {"id": "hindi", "base_output": "नमस्ते दुनिया", "adapter_output": "नमस्ते दुनिया फिर"},
    ]}
    dataset, evaluation, output = (tmp_path / p for p in ("test.jsonl", "eval.json", "out.json"))
    dataset.write_bytes(data)
    evaluation.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    root = Path(__file__).resolve().parents[1]
    process = subprocess.run(
        [sys.executable, "-m", "src.benchmark_personal", "--eval-report", str(evaluation),
         "--data", str(dataset), "--output", str(output), "--word-limit", "2"],
        cwd=root, capture_output=True, text=True, timeout=15,
    )
    assert process.returncode == 0, process.stderr
    summary = json.loads(output.read_text())["by_language"]["Hindi"]
    assert summary["base"]["over_word_budget_rate"] == 0
    assert summary["adapter"]["over_word_budget_rate"] == 1


def test_cli_writes_output_without_overwriting_input(tmp_path):
    _, data, report = fixture_data()
    dataset = tmp_path / "test.jsonl"
    evaluation = tmp_path / "eval.json"
    output = tmp_path / "benchmark.json"
    template = tmp_path / "review.jsonl"
    dataset.write_bytes(data)
    evaluation.write_text(json.dumps(report), encoding="utf-8")
    root = Path(__file__).resolve().parents[1]
    cmd = [sys.executable, "-m", "src.benchmark_personal", "--eval-report", str(evaluation),
           "--data", str(dataset), "--review-template", str(template), "--output"]
    process = subprocess.run(cmd + [str(output)], cwd=root, capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    assert json.loads(output.read_text())["overall"]["n"] == 3
    assert len(template.read_text().splitlines()) == 3
    refused = subprocess.run(cmd + [str(dataset)], cwd=root, capture_output=True, text=True)
    assert refused.returncode == 2
    assert dataset.read_bytes() == data
