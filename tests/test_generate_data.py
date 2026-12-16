import json
import os
import subprocess
import sys
from collections import Counter

import pytest
from pydantic import ValidationError

from src.generate_data import generate, make_example, row_bytes
from src.schema import Example, estimate_tokens


def test_schema_rejects_invalid_records():
    good = make_example(0, 42).model_dump()
    assert Example.model_validate(good).model_dump() == good
    invalid = [
        {"id": " "}, {"category": "NOT AN ID"}, {"difficulty": "advanced"},
        {"instruction": " "}, {"input_context": ""}, {"expected_output": ""},
        {"token_estimate": "36"}, {"token_estimate": 0}, {"unknown": "metadata"},
    ]
    for fields in invalid:
        with pytest.raises(ValidationError):
            Example.model_validate(good | fields)


def test_estimator_is_positive_and_accounts_for_utf8_bytes():
    assert estimate_tokens("") == 1
    assert estimate_tokens("é" * 8) == 4
    assert estimate_tokens("a", "bc", "de") == 2


def test_generate_one_thousand_deterministic_and_balanced(tmp_path):
    output = tmp_path / "synthetic.jsonl"
    assert generate(output, 1000, 42) == 0
    assert generate(output, 1000, 42) == 1000
    rows = [Example.model_validate_json(line) for line in output.read_bytes().splitlines()]
    assert len(rows) == 1000
    assert len({r.id for r in rows}) == 1000
    assert len({r.input_context for r in rows}) == 1000
    assert len({r.expected_output for r in rows}) == 1000
    assert len({r.category for r in rows}) == 8
    distribution = Counter((r.category, r.difficulty) for r in rows)
    assert len(distribution) == 24
    assert set(distribution.values()) == {41, 42}
    assert all(isinstance(json.loads(r.expected_output), dict) for r in rows)
    assert all(r.expected_output not in r.instruction + r.input_context for r in rows)
    assert output.read_bytes() == b"".join(row_bytes(i, 42) for i in range(1000))
    assert make_example(1, 43) != make_example(1, 42)


def test_resume_repairs_only_a_matching_torn_tail(tmp_path):
    output = tmp_path / "partial.jsonl"
    generate(output, 11, -9)
    with output.open("ab") as handle:
        handle.write(row_bytes(11, -9)[:31])
    assert generate(output, 40, -9) == 11
    fresh = tmp_path / "fresh.jsonl"
    generate(fresh, 40, -9)
    assert output.read_bytes() == fresh.read_bytes()


def test_resume_preserves_complete_rows_on_count_mismatch(tmp_path):
    output = tmp_path / "oversize.jsonl"
    generate(output, 4, 17)
    original = output.read_bytes()
    with pytest.raises(ValueError, match="exceeds --count"):
        generate(output, 3, 17)
    assert output.read_bytes() == original


@pytest.mark.parametrize("suffix", [b"unexpected partial", b"{}\n"])
def test_resume_refuses_corrupt_rows_without_editing_data(tmp_path, suffix):
    output = tmp_path / "corrupt.jsonl"
    generate(output, 3, 42)
    with output.open("ab") as handle:
        handle.write(suffix)
    original = output.read_bytes()
    with pytest.raises(ValueError, match="checkpoint untouched"):
        generate(output, 5, 42)
    assert output.read_bytes() == original


def test_manifest_rejects_seed_change_and_unknown_existing_file(tmp_path):
    output = tmp_path / "with-checkpoint.jsonl"
    generate(output, 3, 0)
    original = output.read_bytes()
    with pytest.raises(ValueError, match="seed or generator version differs"):
        generate(output, 4, 2)
    assert output.read_bytes() == original
    unknown = tmp_path / "foreign.jsonl"
    unknown.write_bytes(original)
    with pytest.raises(ValueError, match="without checkpoint"):
        generate(unknown, 4, 0)


@pytest.mark.skipif(os.name == "nt", reason="POSIX lock behavior")
def test_generator_refuses_concurrent_writer(tmp_path):
    from src.generate_data import output_lock

    output = tmp_path / "locked.jsonl"
    with output_lock(output.with_name(output.name + ".lock")):
        with pytest.raises(ValueError, match="Another generator holds"):
            generate(output, 1, 42)


def test_cli_reports_resume(tmp_path):
    output = tmp_path / "cli.jsonl"
    cmd = [sys.executable, "-m", "src.generate_data", "--output", str(output), "--seed", "79"]
    first = subprocess.run([*cmd, "--count", "6"], check=True, capture_output=True, text=True)
    assert "6/6" in first.stderr and "Wrote 6 examples" in first.stdout
    retry = subprocess.run([*cmd, "--count", "9"], check=True, capture_output=True, text=True)
    assert "resumed 6" in retry.stderr and len(output.read_bytes().splitlines()) == 9
