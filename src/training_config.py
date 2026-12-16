"""Strict fit/evaluation configuration and local artifact I/O."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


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


def load_config(path):
    try:
        cfg = Config.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: invalid YAML") from exc
    directories = [Path(name).resolve() for name in (cfg.dataset_dir, cfg.output_dir, cfg.adapter_dir)]
    if len(set(directories)) != len(directories):
        raise ValueError("dataset_dir, output_dir and adapter_dir must be distinct")
    return cfg


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def load_split(config, split):
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"unknown split: {split}")
    path = Path(config.dataset_dir) / f"{split}.jsonl"
    rows, ids = [], set()
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                identity, category, messages = row["id"], row["category"], row["messages"]
                valid = (
                    isinstance(identity, str) and bool(identity.strip()) and identity not in ids
                    and isinstance(category, str) and bool(category.strip())
                    and isinstance(messages, list) and len(messages) == 3
                    and all(isinstance(m, dict) and set(m) == {"role", "content"}
                            and m["role"] == role and isinstance(m["content"], str)
                            and bool(m["content"].strip())
                            for m, role in zip(messages, ("system", "user", "assistant")))
                )
                if not valid:
                    raise ValueError("invalid id or messages")
                ids.add(identity)
                rows.append(row)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{number}: invalid chat record") from exc
    if not rows:
        raise ValueError(f"{path}: empty split")
    return rows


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
