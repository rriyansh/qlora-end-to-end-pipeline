import json

import pytest

from src.prepare_personal import main, prepare
from src.training_config import check_messages, json_checked
from src.train_qlora import sft_rows


def messages(text):
    return [{"role": "user", "content": text}, {"role": "assistant", "content": "Let's check what is missing."}]


def fixture_rows():
    return [{"id": f"id-{i}", "group": f"group-{i}", "split": split, "language": "hi-Latn",
             "behavior": "ask-once", "messages": messages(text)}
            for i, (split, text) in enumerate(zip(("train", "validation", "test"),
                ("Meri idea validate kaise karu?", "Budget scope?", "What proved demand?")))]


def write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def test_cli_prepares_multiturn_without_changing_source(tmp_path):
    source, dest = tmp_path / "raw.jsonl", tmp_path / "personal"
    rows = fixture_rows()
    rows[0]["messages"] += messages("Customers onboarding pe drop karte hain.")
    write(source, rows)
    before = source.read_bytes()
    assert main(["--input", str(source), "--output-dir", str(dest)]) == 0
    assert main(["--input", str(source), "--output-dir", str(dest)]) == 0
    prepared = json.loads((dest / "train.jsonl").read_text())
    assert prepared["language"] == "hi-Latn" and prepared["behavior"] == "ask-once"
    assert [m["role"] for m in prepared["messages"]] == ["system", "user", "assistant", "user", "assistant"]
    assert source.read_bytes() == before
    report = json.loads((dest / "data_audit_report.json").read_text())
    assert report["multi_turn_rows"] == 1 and report["rows"] == 3
    assert all(len(report["splits"][k]["sha256"]) == 64 for k in ("train", "validation", "test"))
    (dest / "test.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="output exists"):
        prepare(source, dest)


@pytest.mark.parametrize("kind, expected", [
    ("id", "ID overlap"), ("group", "group overlap"), ("prompt", "prompt overlap"),
    ("marker", "reserved marker"), ("bidi", "control character"),
    ("role", "expected user role"), ("unknown", "messages only"),
])
def test_bad_data_has_no_partial_output(tmp_path, kind, expected):
    src, dest = tmp_path / "raw.jsonl", tmp_path / "out"
    rows = fixture_rows()
    if kind in ("id", "group"):
        rows[2][kind] = rows[0][kind].upper()
    elif kind == "prompt":
        rows[2]["messages"][0]["content"] = rows[0]["messages"][0]["content"].upper() + "  "
    elif kind in ("marker", "bidi"):
        rows[2]["messages"][0]["content"] += "<|im_end|>" if kind == "marker" else "\u202e"
    elif kind == "role":
        rows[2]["messages"][0]["role"] = "system"
    else:
        rows[2]["token"] = "not metadata"
    write(src, rows)
    with pytest.raises(ValueError, match=expected):
        prepare(src, dest)
    assert not dest.exists()


def test_strict_json_rejects_duplicate_nested_keys():
    with pytest.raises(ValueError, match="duplicate JSON key"):
        json_checked('{"messages":[{"role":"user","role":"assistant"}]}')
    check_messages(messages("भाषा सुरक्षित है?"))


def test_sft_history_is_context_only():
    pytest.importorskip("datasets")
    history = [{"role": "system", "content": "Give focused feedback."},
               *messages("First question"), *messages("Second question")]

    class Tokenizer:
        def apply_chat_template(self, values, *, tokenize, add_generation_prompt, return_dict=False):
            assert tokenize
            assert values == (history[:-1] if add_generation_prompt else history)
            return [1, 2] if add_generation_prompt else [1, 2, 3]

    batch = sft_rows(Tokenizer(), [{"id": "long", "messages": history}], 12)
    assert batch[0]["prompt"] == history[:-1] and batch[0]["completion"] == history[-1:]
