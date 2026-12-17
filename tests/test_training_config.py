import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import yaml
from pydantic import ValidationError

import src.evaluate as evaluator
from src.training_config import Config, UniqueKeyLoader, digest, json_checked, load_config, load_split, load_split_snapshot
from src.train_qlora import main, sft_rows


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "qlora_config.yaml"


def test_config_validates_unknown_keys_wrong_types_and_precision():
    config = load_config(CONFIG)
    assert config.model.compute_dtype == "bfloat16"
    assert len(config.model.revision) == 40
    assert config.train.scheduler == "cosine"
    raw = config.model_dump()
    raw["train"]["batch_size"] = "2"
    with pytest.raises(ValidationError, match="batch_size"):
        Config.model_validate(raw)
    raw["train"]["batch_size"] = 2
    raw["model"]["compute_dtype"] = "float32"
    with pytest.raises(ValidationError, match="compute_dtype"):
        Config.model_validate(raw)
    raw["model"]["compute_dtype"] = "float16"
    assert Config.model_validate(raw).model.compute_dtype == "float16"
    raw["misspelled_option"] = True
    with pytest.raises(ValidationError, match="misspelled_option"):
        Config.model_validate(raw)


@pytest.mark.parametrize("epochs", [float("inf"), float("-inf"), float("nan")])
def test_training_config_rejects_nonfinite_epochs(epochs):
    raw = load_config(CONFIG).model_dump()
    raw["train"]["epochs"] = epochs
    with pytest.raises(ValidationError, match="epochs"):
        Config.model_validate(raw)


def test_training_config_rejects_duplicate_yaml_keys(tmp_path):
    path = tmp_path / "config.yaml"
    original = CONFIG.read_text(encoding="utf-8")
    assert "train:\n" in original
    path.write_text(original.replace("train:\n", "train:\n  batch_size: 999\n", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid YAML") as failure:
        load_config(path)
    assert "duplicate configuration key: batch_size" in str(failure.value.__cause__)
    path.write_text(original + "\ndataset_dir: another-dataset\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid YAML") as failure:
        load_config(path)
    assert "duplicate configuration key: dataset_dir" in str(failure.value.__cause__)


@pytest.mark.parametrize("outer,inner", [
    ("dataset_dir", "output_dir"), ("output_dir", "dataset_dir"),
    ("dataset_dir", "adapter_dir"), ("adapter_dir", "dataset_dir"),
    ("output_dir", "adapter_dir"), ("adapter_dir", "output_dir"),
])
def test_config_rejects_nested_dataset_and_artifact_directories(tmp_path, outer, inner):
    raw = load_config(CONFIG).model_dump()
    raw.update({key: str(tmp_path / key) for key in ("dataset_dir", "output_dir", "adapter_dir")})
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert load_config(path).adapter_dir == raw["adapter_dir"]
    raw[inner] = str(Path(raw[outer]) / "child")
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="distinct, non-overlapping") as failure:
        load_config(path)
    assert outer in str(failure.value) and inner in str(failure.value)


def test_config_checks_overlap_after_resolving_symlinks(tmp_path):
    raw = load_config(CONFIG).model_dump()
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(dataset, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlinks are unavailable")
    raw.update(dataset_dir=str(dataset), output_dir=str(tmp_path / "run"),
               adapter_dir=str(alias / "adapter"))
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="dataset_dir and adapter_dir"):
        load_config(path)


def test_config_yaml_still_allows_ordinary_merge_overrides():
    raw = yaml.load("default: &a {batch_size: 8}\ntrain: {<<: *a, batch_size: 2}\n",
                    Loader=UniqueKeyLoader)
    assert raw["train"] == {"batch_size": 2}


def row(example_id):
    return {"id": example_id, "category": "test", "difficulty": "easy", "messages": [
        {"role": "system", "content": "Respond briefly."},
        {"role": "user", "content": f"In exercise {example_id}, what is two plus five?"},
        {"role": "assistant", "content": "Seven."},
    ]}


def test_split_rejects_role_mismatch_and_duplicates(tmp_path):
    config = load_config(CONFIG).model_copy(update={"dataset_dir": str(tmp_path)})
    train = tmp_path / "train.jsonl"
    train.write_text(json.dumps(row("A")) + "\n" + json.dumps(row("A")) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="train.jsonl:2"):
        load_split(config, "train")
    malformed = row("A")
    malformed["messages"][0]["role"] = "assistant"
    train.write_text(json.dumps(malformed), encoding="utf-8")
    with pytest.raises(ValueError, match="train.jsonl:1"):
        load_split(config, "train")


def test_split_snapshot_hashes_original_utf8_and_crlf_bytes(tmp_path):
    import hashlib

    config = load_config(CONFIG).model_copy(update={"dataset_dir": str(tmp_path)})
    record = row("test-ñ")
    raw = (json.dumps(record, ensure_ascii=False) + "\r\n").encode("utf-8")
    (tmp_path / "test.jsonl").write_bytes(raw)
    rows, sha = load_split_snapshot(config, "test")
    assert rows == [record]
    assert sha == hashlib.sha256(raw).hexdigest()


def test_held_out_metrics_are_deterministic_and_keep_json_types():
    assert evaluator.score(" Result\nFIRST ", "result first")["exact_match"] == 1
    assert evaluator.score("one two", "one other")["token_f1"] == 0.5
    assert evaluator.score('{"a":true,"b":2}', '{"b":2,"a":true}')["json_exact_match"] == 1
    assert evaluator.score('{"a":true}', '{"a":1}')["json_exact_match"] == 0
    assert evaluator.score('{"a":1}', "not JSON")["valid_json"] == 0
    metrics = evaluator.summarize([evaluator.score("plain", "plain"), evaluator.score('{"a":1}', "{}")])
    assert metrics["exact_match"] == {"mean": 0.5, "n": 2}
    assert metrics["json_exact_match"]["n"] == 1


@pytest.mark.parametrize("prediction", [
    '{"value":0,"value":1}', '{"value":NaN}', '{"value":1e9999}', '{"items":[-1e9999]}',
])
def test_structured_evaluation_rejects_ambiguous_or_nonfinite_json(prediction):
    with pytest.raises(ValueError):
        json_checked(prediction)
    assert evaluator.score('{"value":1}', prediction)["valid_json"] == 0
    assert evaluator.score('{"value":1}', prediction)["json_exact_match"] == 0


def test_train_validates_assistant_boundaries():
    pytest.importorskip("datasets")

    class Tokenizer:
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, return_dict=False):
            assert tokenize
            return [1, 2] if add_generation_prompt else [1, 2, 3]

    tokenizer = Tokenizer()
    data = sft_rows(tokenizer, [row("A")], 8)
    assert data[0]["prompt"] == row("A")["messages"][:2]
    assert data[0]["completion"] == row("A")["messages"][2:]
    with pytest.raises(ValueError, match="exceed"):
        sft_rows(tokenizer, [row("A")], 2)


@pytest.mark.parametrize("payload", [
    '{}', '[]', '{"model_id":"a","model_id":"b"}',
    '{"model_id":"a","config":{"model":{"compute_dtype":"float16"}},'
    '"model_revision":"pin","dataset_sha256":{"train":"short","validation":"short"}}',
])
def test_adapter_provenance_rejects_malformed_metadata(tmp_path, payload):
    path = tmp_path / "provenance.json"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError, match="invalid adapter provenance"):
        evaluator.load_provenance(path)


def test_evaluation_uses_only_holdout_for_comparison(tmp_path, monkeypatch):
    from contextlib import contextmanager

    data = tmp_path / "data"
    data.mkdir()
    for split in ("train", "validation", "test"):
        (data / f"{split}.jsonl").write_text(json.dumps(row(split)) + "\n", encoding="utf-8")
    cfg = load_config(CONFIG).model_copy(update={"dataset_dir": str(data)})
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"mock weights")
    (adapter / "provenance.json").write_text(json.dumps({
        "model_id": cfg.model.id,
        "model_revision": "1" * 40,
        "config": cfg.model_dump(mode="json"),
        "dataset_sha256": {split: digest(data / f"{split}.jsonl") for split in ("train", "validation")},
    }), encoding="utf-8")

    class FakePeft:
        enabled = True

        @contextmanager
        def disable_adapter(self):
            self.enabled = False
            try:
                yield
            finally:
                self.enabled = True

        @classmethod
        def from_pretrained(cls, model, path, **opts):
            assert opts == {"is_trainable": False, "local_files_only": True}
            assert Path(path) == adapter
            return cls()

    calls = []
    test_file = data / "test.jsonl"
    consumed_sha = digest(test_file)

    def fake_generate(model, tokenizer, rows, *_):
        assert [item["id"] for item in rows] == ["test"]
        calls.append(model.enabled)
        if not model.enabled:
            test_file.write_text(json.dumps(row("updated-after-load")) + "\n", encoding="utf-8")
        return iter([("Seven." if model.enabled else "Six.", 1.25 if model.enabled else 0.75)])

    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(PeftModel=FakePeft))
    monkeypatch.setattr(evaluator, "load_quantized", lambda config, revision: (object(), object()))
    monkeypatch.setattr(evaluator, "generate", fake_generate)
    output = tmp_path / "eval_report.json"
    evaluator.evaluate(cfg, adapter, output)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert calls == [False, True]
    assert report["split"] == "test"
    assert report["test_sha256"] == consumed_sha
    assert report["test_sha256"] != digest(test_file)
    assert report["overall"]["delta"]["exact_match"] == 1
    assert report["predictions"][0]["base_latency_ms"] == 0.75
    assert report["predictions"][0]["adapter_latency_ms"] == 1.25
    (adapter / "adapter_model.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="adapter_model.safetensors"):
        evaluator.evaluate(cfg, adapter, output)
    (data / "test.jsonl").write_text(json.dumps(row("train")) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="overlap"):
        evaluator.evaluate(cfg, adapter, output)


def test_offline_cpu_entrypoint_shapes(tmp_path, capsys, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import yaml

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    config = load_config(CONFIG).model_dump()
    config["dataset_dir"] = str(tmp_path)
    setup = tmp_path / "config.yaml"
    setup.write_text(yaml.safe_dump(config), encoding="utf-8")
    for i, name in enumerate(("train", "validation")):
        (tmp_path / f"{name}.jsonl").write_text(json.dumps(row(str(i))) + "\n", encoding="utf-8")
    assert main(["--config", str(setup), "--dry-run"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "offline-cpu-smoke" and not out["cuda_quantization_tested"]
    assert out["input_shape"] == out["logits_shape"][:2]
    assert out["input_shape"][0] == 2 and out["logits_shape"][2] > 3
