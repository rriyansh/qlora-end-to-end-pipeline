"""Tests for cleaning, audit integrity and split reproducibility."""
import hashlib
import json
import subprocess
import sys

import pytest

from src.clean_dataset import clean_dataset, clean_rows, partition
from src.schema import estimate_tokens


def example(index=0, **overrides):
    value = {
        "id": f"example-{index:04}",
        "category": "extraction",
        "difficulty": "easy",
        "system_prompt": "Return a JSON object with the requested field only.",
        "instruction": "Summarize the fictional task entry as requested.",
        "input_context": f"Fixture {index} describes a made-up shipment and a short written note.",
        "expected_output": json.dumps({"reference": f"answer-{index}"}),
    }
    value.update(overrides)
    value.setdefault("token_estimate", estimate_tokens(*[
        value[key] for key in ("system_prompt", "instruction", "input_context", "expected_output")
    ]))
    return value


def as_lines(*rows):
    return [json.dumps(row) for row in rows]


def test_schema_output_leakage_and_token_bounds():
    rows, report = clean_rows([
        "not json",
        *as_lines(
            example(1, difficulty="expert"),
            example(2, expected_output="not an object"),
            example(3, expected_output='{"x":1,"x":2}'),
            example(4, expected_output='{"x":NaN}'),
            example(5, expected_output='{"x":1e999}'),
            example(6, input_context='The answer is { "b": 2, "a": 1 }.', expected_output='{"a":1,"b":2}'),
            example(7, token_estimate=1),
            example(8, input_context="long input " * 1000 + "end"),
            example(9),
        ),
    ])
    assert [row["id"] for row in rows] == ["example-0009"]
    assert report["total_input"] == 10
    assert report["rejected_by_reason"] == {
        "answer_leakage": 1, "invalid_json": 1, "malformed_output": 4, "schema_error": 1,
        "token_estimate_mismatch": 1, "token_outlier": 1,
    }


def test_exact_normalized_near_and_distinct_examples():
    long_prefix = "records in the February collection describe synthetic examples composed with care " * 2
    first = example(1, input_context=f"{long_prefix} before checking the footer note")
    exact = {**first, "id": "duplicate-0002"}
    near_case = example(3, input_context=first["input_context"].upper(), expected_output=first["expected_output"])
    near_shingle = example(4, input_context=f"{long_prefix} before checking the footer notes",
                           expected_output=first["expected_output"])
    distinct = example(5, input_context=f"{long_prefix} before checking the footer notice")
    conflicting = example(6, input_context=first["input_context"])
    duplicate_id = example(7, id=first["id"])
    rows, audit = clean_rows(as_lines(
        first, exact, near_case, near_shingle, distinct, conflicting, duplicate_id,
    ), near_duplicate_threshold=0.8)
    assert [row["id"] for row in rows] == [first["id"], distinct["id"]]
    assert audit["rejected_by_reason"] == {
        "conflicting_label": 1, "duplicate_id": 1, "exact_duplicate": 1, "near_duplicate": 2,
    }


def test_global_and_stratum_quotas_are_deterministic():
    sizes = (37, 21, 17, 13, 12)
    rows = [
        {"id": f"id-{category}-{i}", "category": f"c{category}", "difficulty": "medium"}
        for category, size in enumerate(sizes)
        for i in range(size)
    ]
    splits = partition(rows, 42)
    assert splits == partition(list(reversed(rows)), 42)
    assert splits != partition(rows, 43)
    assert [len(rows) for rows in splits.values()] == [80, 10, 10]
    assert len({item["id"] for split in splits.values() for item in split}) == 100
    for name in ("validation", "test"):
        for category, size in enumerate(sizes):
            count = sum(row["category"] == f"c{category}" for row in splits[name])
            assert abs(count - size / 10) <= 1


def test_audit_and_actual_cli_outputs(tmp_path):
    source = tmp_path / "raw.jsonl"
    source.write_text("\n".join(as_lines(*(example(i) for i in range(20)))) + "\n", encoding="utf-8")
    output = tmp_path / "out"
    command = [sys.executable, "-m", "src.clean_dataset", "--input", str(source), "--output-dir", str(output)]
    subprocess.run(command, check=True, capture_output=True, text=True)
    report_path = output / "data_audit_report.json"
    old_report = report_path.read_bytes()
    report = json.loads(old_report)
    assert report["total_input"] == 20
    assert [report["splits"][name]["rows"] for name in ("train", "validation", "test")] == [16, 2, 2]
    for name in ("train", "validation", "test"):
        contents = (output / f"{name}.jsonl").read_bytes()
        assert hashlib.sha256(contents).hexdigest() == report["splits"][name]["sha256"]
        for row in map(json.loads, contents.splitlines()):
            assert [turn["role"] for turn in row["messages"]] == ["system", "user", "assistant"]
            assert row["messages"][1]["content"].count("Context:") == 1
    subprocess.run(command, check=True, capture_output=True, text=True)
    assert report_path.read_bytes() == old_report


def test_unusable_output_fails_before_publishing(tmp_path):
    source = tmp_path / "raw.jsonl"
    source.write_text(json.dumps(example()), encoding="utf-8")
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="three nonempty"):
        clean_dataset(source, output)
    assert not output.exists()
