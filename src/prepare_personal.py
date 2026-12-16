"""Prepare synthetic personal-coaching conversations for offline training."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from src.training_config import (
    MEANINGFUL_SPLITS, assert_disjoint, check_messages, digest, json_checked,
    normalize_key, write_json,
)

SYSTEM = (
    "Be a concise, professional thinking partner. Reply in the user's language when you can. "
    "Do not use emojis or flatter. Challenge unsupported assumptions politely. Answer clear "
    "questions directly. Ask one focused follow-up only if a missing fact materially changes "
    "the recommendation. Distinguish evidence from guesses and do not invent facts."
)
FIELDS = {"id", "group", "language", "behavior", "split", "messages"}
MAX_BYTES = 16 * 1024 * 1024


def _label(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 100:
        raise ValueError("invalid label")
    if any(not (ch.isalnum() or ch in " _.-") for ch in value):
        raise ValueError("unsupported character in label")
    return value.strip()


def parse_rows(source, instruction):
    rows = {split: [] for split in MEANINGFUL_SPLITS}
    initial = {"role": "system", "content": instruction}
    check_messages([initial, {"role": "user", "content": "check"}, {"role": "assistant", "content": "ok"}])
    if source.stat().st_size > MAX_BYTES:
        raise ValueError("source is larger than 16 MiB")
    raw = source.read_bytes()
    if len(raw) > MAX_BYTES:
        raise ValueError("source is larger than 16 MiB")
    for number, line in enumerate(raw.decode("utf-8").removesuffix("\n").split("\n"), 1):
        try:
            example = json_checked(line)
            if not isinstance(example, dict) or set(example) != FIELDS:
                raise ValueError("expected id, group, language, behavior, split and messages only")
            split = example["split"]
            if not isinstance(split, str) or split not in rows:
                raise ValueError("unknown split")
            original = example["messages"]
            check_messages(original, allow_system=False)
            row = {field: _label(example[field]) for field in ("id", "group", "language", "behavior")}
            row["category"] = row["behavior"]
            row["messages"] = [initial, *original]
            rows[split].append(row)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"line {number}: {exc}") from None
    if any(not items for items in rows.values()):
        raise ValueError("train, validation and test must all be nonempty")
    assert_disjoint(rows, unique_prompts=True)
    from hashlib import sha256
    return rows, sha256(raw).hexdigest()


def prepare(source, destination, instruction=SYSTEM):
    source = Path(source)
    destination = Path(destination)
    rows, source_sha = parse_rows(source, instruction)
    if destination.resolve() == source.resolve() or source.resolve().is_relative_to(destination.resolve()):
        raise ValueError("output directory must not contain the raw source")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".personal-prep-", dir=destination.parent) as temp:
        staged = Path(temp) / "complete"
        staged.mkdir()
        summaries = {}
        for split, records in rows.items():
            output = staged / f"{split}.jsonl"
            with output.open("w", encoding="utf-8", newline="\n") as stream:
                for record in records:
                    stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
            summaries[split] = {
                "rows": len(records),
                "groups": len({normalize_key(row["group"]) for row in records}),
                "languages": dict(sorted(Counter(row["language"] for row in records).items())),
                "behaviors": dict(sorted(Counter(row["behavior"] for row in records).items())),
                "sha256": digest(output),
            }
        report = {"schema_version": 1, "source_sha256": source_sha,
                  "rows": sum(len(r) for r in rows.values()), "splits": summaries,
                  "multi_turn_rows": sum(len(r["messages"]) > 3 for split in rows.values() for r in split)}
        write_json(staged / "data_audit_report.json", report)
        if destination.exists() or destination.is_symlink():
            names = {p.name for p in staged.iterdir()}
            if (not destination.is_dir() or destination.is_symlink()
                    or {p.name for p in destination.iterdir()} != names
                    or any((destination / name).is_symlink() or not (destination / name).is_file()
                           or digest(destination / name) != digest(staged / name) for name in names)):
                raise ValueError("output exists and differs; select a new output directory")
        else:
            staged.rename(destination)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="notebooks/examples.jsonl")
    parser.add_argument("--output-dir", default="data/personal")
    parser.add_argument("--system-prompt-file", help="Optional trusted local text; never read from raw data")
    args = parser.parse_args(argv)
    try:
        instruction = (Path(args.system_prompt_file).read_text(encoding="utf-8").strip()
                       if args.system_prompt_file else SYSTEM)
        report = prepare(args.input, args.output_dir, instruction)
    except (OSError, ValueError) as exc:
        print(f"Preparation failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"rows": report["rows"],
                      "splits": {s: v["rows"] for s, v in report["splits"].items()}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
