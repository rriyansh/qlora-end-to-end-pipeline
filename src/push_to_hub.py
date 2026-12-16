"""Publish validated chat splits to a Hugging Face dataset repository."""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import yaml

SPLITS = ("train", "validation", "test")
ROLES = ("system", "user", "assistant")
DIFFICULTIES = {"easy", "medium", "hard"}
FIELDS = {"id", "category", "difficulty", "messages"}
REPO_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*\Z")
LICENSE_NOTE = "Generated examples only. No source documents or user records are needed."


class HubConfigurationError(RuntimeError):
    """A local, safe-to-display explanation about Hub configuration."""


def parquet_path(split: str) -> str:
    return f"data/{split}-00000-of-00001.parquet"


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _nonblank(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _validate_row(row: Any) -> None:
    if not isinstance(row, dict) or set(row) != FIELDS:
        raise ValueError("expected exactly id, category, difficulty and messages")
    if any(not _nonblank(row[key]) for key in ("id", "category", "difficulty")):
        raise ValueError("id, category and difficulty must be nonblank strings")
    if row["difficulty"] not in DIFFICULTIES:
        raise ValueError("difficulty must be easy, medium or hard")
    messages = row["messages"]
    if not isinstance(messages, list) or len(messages) != len(ROLES):
        raise ValueError("expected exactly three chat messages")
    for message, role in zip(messages, ROLES):
        if (
            not isinstance(message, dict)
            or set(message) != {"role", "content"}
            or message["role"] != role
            or not _nonblank(message["content"])
        ):
            raise ValueError(f"expected a {role} message with nonblank content")


def read_splits(data_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Validate the cleaned data contract and reject split contamination by ID."""
    by_split: dict[str, list[dict[str, Any]]] = {}
    seen_ids: set[str] = set()
    for split in SPLITS:
        path = data_dir / f"{split}.jsonl"
        rows: list[dict[str, Any]] = []
        with path.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                try:
                    row = json.loads(line, object_pairs_hook=_unique_keys)
                    _validate_row(row)
                    if row["id"] in seen_ids:
                        raise ValueError("id already appears in this or another split")
                except ValueError as error:
                    raise ValueError(f"{path.name}:{line_no}: {error}") from error
                seen_ids.add(row["id"])
                rows.append(row)
        if not rows:
            raise ValueError(f"{path.name}: split is empty")
        by_split[split] = rows
    return by_split


def render_card(by_split: dict[str, list[dict[str, Any]]]) -> str:
    """Render reproducible YAML front matter and one example from train only."""
    metadata = {
        "tags": ["synthetic", "instruction-tuning", "qlora"],
        "task_categories": ["text-generation"],
        "configs": [
            {
                "config_name": "default",
                "data_files": [
                    {"split": split, "path": parquet_path(split)} for split in SPLITS
                ],
            }
        ],
    }
    rows = "\n".join(f"| {split} | {len(by_split[split]):,} |" for split in SPLITS)
    categories = len({r["category"] for split in SPLITS for r in by_split[split]})
    example = json.dumps(by_split["train"][0], indent=2, ensure_ascii=False, sort_keys=True)
    fence = "`" * max(3, 1 + max((len(m.group()) for m in re.finditer(r"`+", example)), default=0))
    return (
        f"---\n{yaml.safe_dump(metadata, sort_keys=False)}---\n"
        "# QLoRA synthetic instruction dataset\n\n"
        f"This chat-format dataset contains {categories} task categories for testing "
        f"an instruction-tuning pipeline. {LICENSE_NOTE}\n"
        "Synthetic scores do not establish performance on real-world data. "
        "Use train for tuning, validation for development, and test for final comparison only.\n\n"
        "## Schema\n\n"
        "| Field | Type | Meaning |\n| --- | --- | --- |\n"
        "| id | string | Unique generated record ID |\n"
        "| category | string | Task category |\n"
        "| difficulty | string | easy, medium, or hard |\n"
        "| messages | list of structures | Ordered system, user, and assistant messages; each has role and content strings |\n\n"
        f"## Split counts\n\n| Split | Examples |\n| --- | ---: |\n{rows}\n\n"
        f"## Sample training record\n\n{fence}json\n{example}\n{fence}\n"
    )


def _write_bundle(staging: Path, by_split: dict[str, list[dict[str, Any]]]) -> None:
    from datasets import Dataset, DatasetDict, Features, Value

    features = Features(
        {
            "id": Value("string"),
            "category": Value("string"),
            "difficulty": Value("string"),
            "messages": [{"role": Value("string"), "content": Value("string")}],
        }
    )
    dataset = DatasetDict(
        {split: Dataset.from_list(by_split[split], features=features) for split in SPLITS}
    )
    (staging / "data").mkdir()
    for split in SPLITS:
        dataset[split].to_parquet(str(staging / parquet_path(split)))
    (staging / "README.md").write_text(render_card(by_split), encoding="utf-8")


def _connect():
    from huggingface_hub import HfApi, get_token

    token = os.environ.get("HF_TOKEN", "").strip() or get_token()
    if not token:
        raise HubConfigurationError("No Hugging Face credentials found. Set HF_TOKEN locally or run hf auth login.")
    return HfApi(endpoint="https://huggingface.co", token=token)


def publish_dataset(
    by_split: dict[str, list[dict[str, Any]]], repo_id: str, *, public: bool = False
) -> str:
    """Export locally first, then commit Parquet and the card together."""
    with TemporaryDirectory(prefix="qlora-hub-") as folder:
        staging = Path(folder)
        _write_bundle(staging, by_split)
        api = _connect()
        api.create_repo(repo_id, repo_type="dataset", private=not public, exist_ok=True)
        info = api.repo_info(repo_id, repo_type="dataset", revision="main")
        if info.private is not (not public):
            raise HubConfigurationError(
                "Existing dataset visibility differs from the requested setting. "
                "Select the correct --private/--public option or a different repository."
            )
        if not info.sha:
            raise HubConfigurationError("Could not verify the current Hub revision; nothing was uploaded.")
        api.upload_folder(
            repo_id=repo_id,
            repo_type="dataset",
            revision="main",
            parent_commit=info.sha,
            folder_path=str(staging),
            allow_patterns=["README.md", *(parquet_path(s) for s in SPLITS)],
            commit_message="Sync generated training dataset and card",
        )
    return f"https://huggingface.co/datasets/{repo_id}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/clean"))
    parser.add_argument("--repo-id", required=True, metavar="OWNER/NAME")
    visibility = parser.add_mutually_exclusive_group()
    visibility.add_argument("--private", dest="public", action="store_false", help="Keep data private (default).")
    visibility.add_argument("--public", dest="public", action="store_true", help="Explicitly publish data publicly.")
    parser.set_defaults(public=False)
    parser.add_argument("--dry-run", action="store_true", help="Validate locally and print the dataset card; no network.")
    args = parser.parse_args(argv)
    if not REPO_ID_RE.fullmatch(args.repo_id):
        parser.error("--repo-id must be a Hugging Face OWNER/NAME dataset identifier")
    try:
        by_split = read_splits(args.data_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Dataset validation failed: {error}\n")
    if args.dry_run:
        print(render_card(by_split), end="")
        return 0
    try:
        print(publish_dataset(by_split, args.repo_id, public=args.public))
    except HubConfigurationError as error:
        parser.exit(1, f"Dataset sync failed: {error}\n")
    except Exception as error:
        # Do not print request URLs, headers, or server response bodies.
        parser.exit(1, f"Dataset sync failed ({type(error).__name__}); recheck Hub access and repository settings.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
