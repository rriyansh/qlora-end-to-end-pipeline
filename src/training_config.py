"""Strict fit/evaluation configuration and local artifact I/O."""

import hashlib
from itertools import combinations
import json
import math
import re
import unicodedata
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Model(Strict):
    id: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    compute_dtype: Literal["bfloat16", "float16"] = "bfloat16"


class Lora(Strict):
    r: int = Field(gt=0)
    alpha: int = Field(gt=0)
    dropout: float = Field(ge=0, lt=1)
    target_modules: list[str] = Field(min_length=1)


class Train(Strict):
    seed: int = Field(ge=0, le=2**32 - 1)
    max_length: int = Field(ge=32, le=8192)
    learning_rate: float = Field(gt=0, lt=1)
    epochs: float = Field(gt=0)
    gradient_accumulation: int = Field(gt=0)
    save_steps: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    scheduler: Literal["cosine"] = "cosine"


class Evaluation(Strict):
    max_new_tokens: int = Field(ge=1, le=1024)


class Config(Strict):
    dataset_dir: str = Field(min_length=1)
    output_dir: str = Field(min_length=1)
    adapter_dir: str = Field(min_length=1)
    model: Model
    lora: Lora
    train: Train
    evaluation: Evaluation


class UniqueKeyLoader(yaml.SafeLoader):
    """Reject silently overwritten keys while retaining safe YAML types."""

    def flatten_mapping(self, node):
        checked = getattr(self, "_checked_mapping_nodes", None)
        if checked is None:
            self._checked_mapping_nodes = checked = set()
        if node not in checked:
            keys = set()
            for key_node, _ in node.value:
                if not isinstance(key_node, yaml.ScalarNode):
                    continue
                key = key_node.tag, key_node.value
                if key in keys:
                    raise yaml.constructor.ConstructorError(
                        None, None, f"duplicate configuration key: {key_node.value}", key_node.start_mark,
                    )
                keys.add(key)
            checked.add(node)
        return super().flatten_mapping(node)


def load_config(path):
    try:
        cfg = Config.model_validate(yaml.load(Path(path).read_text(encoding="utf-8"), Loader=UniqueKeyLoader))
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: invalid YAML") from exc
    directories = {
        field: Path(getattr(cfg, field)).resolve()
        for field in ("dataset_dir", "output_dir", "adapter_dir")
    }
    for (left, a), (right, b) in combinations(directories.items(), 2):
        if a.is_relative_to(b) or b.is_relative_to(a):
            raise ValueError(f"{left} and {right} must be distinct, non-overlapping directories")
    return cfg


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


MEANINGFUL_SPLITS = ("train", "validation", "test")
CHAT_MARKER = re.compile(r"<\|[^<>]{1,80}\|>|\[/?INST\]|<</?SYS>>", re.I)
BIDI_CONTROLS = frozenset(map(chr, (0x061C, 0x200E, 0x200F, *range(0x202A, 0x202F), *range(0x2066, 0x206A))))


def json_checked(text):
    def pairs(items):
        value = {}
        for key, entry in items:
            if key in value:
                raise ValueError("duplicate JSON key")
            value[key] = entry
        return value

    def bad_number(_):
        raise ValueError("non-finite JSON number")

    def finite_float(raw):
        value = float(raw)
        if not math.isfinite(value):
            bad_number(raw)
        return value

    return json.loads(text, object_pairs_hook=pairs, parse_constant=bad_number, parse_float=finite_float)


def normalize_key(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def check_messages(messages, *, allow_system=True):
    if not isinstance(messages, list) or not 2 <= len(messages) <= 33:
        raise ValueError("expected 1–16 user/assistant turns")
    first = messages[0]
    start = int(allow_system and isinstance(first, dict) and first.get("role") == "system")
    if (len(messages) - start) % 2:
        raise ValueError("messages must end with an assistant response")
    for i, message in enumerate(messages):
        role = "system" if i < start else ("user" if (i - start) % 2 == 0 else "assistant")
        if not isinstance(message, dict) or set(message) != {"role", "content"} or message["role"] != role:
            raise ValueError(f"message {i + 1}: expected {role} role")
        content = message["content"]
        if not isinstance(content, str) or not content.strip() or len(content) > 16_384:
            raise ValueError(f"message {i + 1}: invalid content length")
        if (CHAT_MARKER.search(content)
                or any(ch in BIDI_CONTROLS or (unicodedata.category(ch) in {"Cc", "Cs"} and ch not in "\n\r\t")
                       for ch in content)):
            raise ValueError(f"message {i + 1}: reserved marker or control character")


def assert_disjoint(splits, *, unique_prompts=False):
    identifiers, groups, prompts = {}, {}, {}
    for split, rows in splits.items():
        for row in rows:
            identity = normalize_key(row["id"])
            if identity in identifiers:
                raise ValueError(f"record ID overlap: {identifiers[identity]} and {split}")
            identifiers[identity] = split
            if "group" in row:
                group = normalize_key(row["group"])
                if group in groups and groups[group] != split:
                    raise ValueError(f"scenario group overlap: {groups[group]} and {split}")
                groups[group] = split
            prompt = tuple((m["role"], normalize_key(m["content"])) for m in row["messages"][:-1]
                           if m["role"] != "system")
            if prompt in prompts and (prompts[prompt] != split or unique_prompts):
                raise ValueError(f"normalized prompt overlap: {prompts[prompt]} and {split}")
            prompts[prompt] = split


def load_split(config, split):
    rows, _ = load_split_snapshot(config, split)
    return rows


def _chat_record(raw, seen_ids):
    # Keep diagnostics actionable but never interpolate any input values.
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("record must be UTF-8 text") from None
    try:
        row = json_checked(text)
    except (ValueError, RecursionError):
        raise ValueError("expected valid JSON without duplicate keys or non-finite values") from None
    if not isinstance(row, dict):
        raise ValueError("expected a JSON object")
    for field in ("id", "category", "messages"):
        if field not in row:
            raise ValueError(f"missing {field} field")
    for field in ("id", "category", "group", "language", "behavior"):
        if field in row and (not isinstance(row[field], str) or not row[field].strip()):
            raise ValueError(f"{field} must be a nonblank string")
    identity = normalize_key(row["id"])
    if identity in seen_ids:
        raise ValueError("duplicate normalized id")
    check_messages(row["messages"])
    return row, identity


def load_split_snapshot(config, split):
    """Parse the split and hash the exact bytes consumed in the same pass."""
    if split not in MEANINGFUL_SPLITS:
        raise ValueError(f"unknown split: {split}")
    path = Path(config.dataset_dir) / f"{split}.jsonl"
    rows, ids = [], set()
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for number, raw in enumerate(stream, 1):
            sha.update(raw)
            try:
                row, identity = _chat_record(raw, ids)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: invalid chat record: {exc}") from None
            ids.add(identity)
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: empty split")
    return rows, sha.hexdigest()


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
        try:
            json.dump(payload, tmp, indent=2, ensure_ascii=False, allow_nan=False)
            tmp.write("\n")
            tmp.close()
            name.replace(path)
        finally:
            name.unlink(missing_ok=True)
