"""Local and mock-only tests for the Hub dataset publisher."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from src import push_to_hub as hub


def row(identifier):
    return {
        "id": identifier,
        "category": "formatting",
        "difficulty": "easy",
        "messages": [
            {"role": "system", "content": "Follow instructions."},
            {"role": "user", "content": "Format one input."},
            {"role": "assistant", "content": "An example value."},
        ],
    }


@pytest.fixture
def splits(tmp_path):
    for split in hub.SPLITS:
        (tmp_path / f"{split}.jsonl").write_text(
            json.dumps(row(split)) + "\n", encoding="utf-8"
        )
    return tmp_path


def test_dry_run_no_hub_connection(splits, monkeypatch, capsys):
    connect = Mock(side_effect=AssertionError("dry-run must not connect"))
    monkeypatch.setattr(hub, "_connect", connect)
    assert hub.main(["--data-dir", str(splits), "--repo-id", "test-owner/test", "--dry-run"]) == 0
    card = capsys.readouterr().out
    data = yaml.safe_load(card.split("---\n", 2)[1])
    files = data["configs"][0]["data_files"]
    assert [entry["split"] for entry in files] == list(hub.SPLITS)
    assert "| train | 1 |" in card
    assert '"id": "train"' in card
    assert '"id": "test"' not in card
    connect.assert_not_called()


def test_validation_rejects_duplicate_between_splits(splits):
    (splits / "test.jsonl").write_text(json.dumps(row("train")) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="id already appears"):
        hub.read_splits(splits)


def test_validation_rejects_wrong_roles(splits):
    item = row("test")
    item["messages"][1]["role"] = "assistant"
    (splits / "test.jsonl").write_text(json.dumps(item) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected a user message"):
        hub.read_splits(splits)


def test_upload_is_one_commit_with_readable_parquet(splits, monkeypatch):
    from datasets import Dataset

    records = hub.read_splits(splits)
    api = Mock()
    api.repo_info.return_value = SimpleNamespace(private=True, sha="a" * 40)
    monkeypatch.setattr(hub, "_connect", lambda: api)

    def inspect_upload(**kwargs):
        staging = Path(kwargs["folder_path"])
        assert (staging / "README.md").is_file()
        for split in hub.SPLITS:
            loaded = Dataset.from_parquet(str(staging / hub.parquet_path(split)))
            assert loaded[0]["messages"] == records[split][0]["messages"]
        assert kwargs["parent_commit"] == "a" * 40
        assert kwargs["revision"] == "main"
        assert kwargs["repo_type"] == "dataset"
        assert len(kwargs["allow_patterns"]) == 4

    api.upload_folder.side_effect = inspect_upload
    assert hub.publish_dataset(records, "test-owner/test") == "https://huggingface.co/datasets/test-owner/test"
    api.upload_folder.assert_called_once()
    api.create_repo.assert_called_once_with("test-owner/test", repo_type="dataset", private=True, exist_ok=True)


def test_visibility_mismatch_never_uploads(splits, monkeypatch):
    api = Mock()
    api.repo_info.return_value = SimpleNamespace(private=False, sha="a" * 40)
    monkeypatch.setattr(hub, "_connect", lambda: api)
    export = Mock()
    monkeypatch.setattr(hub, "_write_bundle", export)
    with pytest.raises(hub.HubConfigurationError, match="visibility differs"):
        hub.publish_dataset(hub.read_splits(splits), "test-owner/test")
    export.assert_called_once()
    api.upload_folder.assert_not_called()


def test_hub_response_details_not_printed(splits, monkeypatch, capsys):
    monkeypatch.setattr(hub, "publish_dataset", Mock(side_effect=OSError("secret-token")))
    with pytest.raises(SystemExit) as result:
        hub.main(["--data-dir", str(splits), "--repo-id", "test-owner/test", "--public"])
    assert result.value.code == 1
    assert "secret-token" not in capsys.readouterr().err


def test_env_token_takes_precedence(monkeypatch):
    import huggingface_hub

    monkeypatch.setenv("HF_TOKEN", "local-test-credential")
    fallback = Mock(side_effect=AssertionError("explicit token should win"))
    client = Mock()
    monkeypatch.setattr(huggingface_hub, "get_token", fallback)
    monkeypatch.setattr(huggingface_hub, "HfApi", client)
    assert hub._connect() is client.return_value
    client.assert_called_once_with(endpoint="https://huggingface.co", token="local-test-credential")
