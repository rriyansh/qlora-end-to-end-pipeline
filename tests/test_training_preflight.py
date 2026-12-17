import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

import src.train_qlora as training
from src.training_config import digest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def dataset(tmp_path):
    config = yaml.safe_load((ROOT / "configs" / "qlora_config.yaml").read_text(encoding="utf-8"))
    for key in ("dataset_dir", "output_dir", "adapter_dir"):
        config[key] = str(tmp_path / key)
    directory = Path(config["dataset_dir"])
    directory.mkdir()
    config_path = tmp_path / "test.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    for name in ("train", "validation", "test"):
        row = {
            "id": name, "category": "example", "group": name,
            "messages": [{"role": "user", "content": f"Explain {name}"},
                         {"role": "assistant", "content": "An example answer"}],
        }
        (directory / f"{name}.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    return config_path, directory


def validate(config_path, *args):
    return subprocess.run(
        [sys.executable, "-m", "src.train_qlora", "--config", str(config_path), "--validate-data", *args],
        text=True, capture_output=True, cwd=ROOT, timeout=15,
    )


def test_preflight_reports_all_splits_without_artifacts(dataset):
    config_path, directory = dataset
    result = validate(config_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "Training data validated: train=1, validation=1, test=1"
    assert not (directory.parent / "output_dir").exists()
    assert not (directory.parent / "adapter_dir").exists()


@pytest.mark.parametrize("kind,expected", [
    ("role", "message 2: expected assistant role"),
    ("id", "duplicate normalized id"),
    ("json", "expected valid JSON"),
    ("encoding", "record must be UTF-8 text"),
    ("metadata", "language must be a nonblank string"),
])
def test_cli_explains_invalid_rows_without_printing_record_contents(dataset, kind, expected):
    config_path, directory = dataset
    file = directory / "test.jsonl"
    row = json.loads(file.read_text(encoding="utf-8"))
    row["messages"][0]["content"] = "fixture-marker-do-not-print"
    if kind == "role":
        row["messages"][1]["role"] = "fixture-marker-do-not-print"
    if kind == "metadata":
        row["language"] = ["fixture-marker-do-not-print"]
    raw = (json.dumps(row) + "\n").encode()
    if kind == "id":
        row["id"] = " TEST "
        raw += (json.dumps(row) + "\n").encode()
    elif kind == "json":
        raw = b'{invalid "fixture-marker-do-not-print"}\n'
    elif kind == "encoding":
        raw = b"fixture-marker-do-not-print\xff\n"
    file.write_bytes(raw)
    result = validate(config_path)
    assert result.returncode == 1
    assert f"test.jsonl:{2 if kind == 'id' else 1}: invalid chat record" in result.stderr
    assert expected in result.stderr
    assert "fixture-marker-do-not-print" not in result.stderr
    assert not result.stdout


def test_preflight_rejects_leakage_in_held_out_test_split(dataset):
    config_path, directory = dataset
    test_file = directory / "test.jsonl"
    row = json.loads(test_file.read_text(encoding="utf-8"))
    row["messages"][0]["content"] = " explain  TRAIN "
    test_file.write_text(json.dumps(row) + "\n", encoding="utf-8")
    result = validate(config_path)
    assert result.returncode == 1
    assert "normalized prompt overlap: train and test" in result.stderr
    assert not result.stdout


def test_fit_validates_holdout_before_any_training_work(dataset, monkeypatch, capsys):
    config, directory = dataset
    called = []

    def fake_train(cfg, train, validation, resume, *, dataset_sha256):
        called.append(([r["id"] for r in train], [r["id"] for r in validation], dataset_sha256))

    monkeypatch.setattr(training, "train_model", fake_train)
    arguments = ["--config", str(config)]
    assert training.main(arguments) == 0
    assert called == [(["train"], ["validation"], {
        split: digest(directory / f"{split}.jsonl") for split in ("train", "validation")
    })]
    called.clear()

    test_file = directory / "test.jsonl"
    row = json.loads(test_file.read_text(encoding="utf-8"))
    row["messages"][0]["content"] = " explain  TRAIN "
    test_file.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert training.main(arguments) == 1
    assert "normalized prompt overlap: train and test" in capsys.readouterr().err
    assert not called

    test_file.unlink()
    assert training.main(arguments) == 1
    assert "test.jsonl" in capsys.readouterr().err
    assert not called


def test_preflight_rejects_other_modes_and_resume(dataset):
    config_path, _ = dataset
    assert validate(config_path, "--dry-run").returncode == 2
    result = validate(config_path, "--resume-from-checkpoint", "checkpoint-1")
    assert result.returncode == 1
    assert "--validate-data cannot resume training" in result.stderr
