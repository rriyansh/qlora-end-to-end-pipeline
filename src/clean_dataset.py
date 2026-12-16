"""Validate and deduplicate synthetic JSONL, then write deterministic chat splits."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import tempfile
import unicodedata
from typing import Iterable, Sequence

from pydantic import ValidationError

from src.schema import Example, estimate_tokens

SPLITS = ("train", "validation", "test")
WEIGHTS = (8, 1, 1)
LEXEMES = re.compile(r"\w+", re.UNICODE)


def normalize(text: str) -> str:
    return " ".join(LEXEMES.findall(unicodedata.normalize("NFKC", text).casefold()))


def shingles(text: str, width: int = 3) -> set[tuple[str, ...]]:
    tokens = normalize(text).split()
    if len(tokens) < width:
        return {(token,) for token in tokens}
    return {tuple(tokens[i:i + width]) for i in range(len(tokens) - width + 1)}


def canonical_json(text: str) -> str:
    """Reject non-JSON, duplicate keys, NaN/Infinity, and empty/non-object labels."""
    def unique_pairs(items: list[tuple[str, object]]) -> dict[str, object]:
        out: dict[str, object] = {}
        for key, value in items:
            if key in out:
                raise ValueError("duplicate JSON key")
            out[key] = value
        return out

    def bad_constant(value: str) -> None:
        raise ValueError(f"invalid JSON constant: {value}")

    value = json.loads(text, object_pairs_hook=unique_pairs, parse_constant=bad_constant)
    if not isinstance(value, dict) or not value:
        raise ValueError("expected a populated JSON object")
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def digest(items: Sequence[str]) -> str:
    return hashlib.sha256(json.dumps(items, ensure_ascii=False, separators=(",", ":"))
                          .encode("utf-8")).hexdigest()


def similarity(left: set[tuple[str, ...]], right: set[tuple[str, ...]]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


class DedupIndex:
    """First valid row wins, using an inverted shingle index to avoid all-pairs comparison."""

    def __init__(self, threshold: float):
        self.threshold = threshold
        self.hashes: set[str] = set()
        self.ids: set[str] = set()
        self.normalized_labels: dict[tuple[str, str], str] = {}
        self.contexts: list[set[tuple[str, ...]]] = []
        self.labels: list[str] = []
        self.postings: dict[tuple[str, ...], list[int]] = defaultdict(list)

    def classify(self, row: Example, target: str) -> str | None:
        raw_context = (row.instruction, row.input_context)
        exact = digest((*raw_context, target))
        if exact in self.hashes:
            return "exact_duplicate"
        if row.id in self.ids:
            return "duplicate_id"
        key = tuple(map(normalize, raw_context))
        if key in self.normalized_labels:
            return "near_duplicate" if self.normalized_labels[key] == target else "conflicting_label"

        # For unstructured lookalikes, require the same label AND overlapping
        # context. Otherwise a single changed amount or record ID could turn
        # an apparently similar prompt into a different, useful example.
        features = shingles(row.input_context) | shingles(row.instruction)
        candidates = {index for feature in features for index in self.postings[feature]}
        for index in sorted(candidates):
            if self.labels[index] == target and similarity(features, self.contexts[index]) >= self.threshold:
                return "near_duplicate"
        index = len(self.contexts)
        self.hashes.add(exact)
        self.ids.add(row.id)
        self.normalized_labels[key] = target
        self.contexts.append(features)
        self.labels.append(target)
        for feature in features:
            self.postings[feature].append(index)
        return None


def partition(rows: list[dict], seed: int) -> dict[str, list[dict]]:
    """Largest-remainder quotas overall; distribute stratum remainders under those quotas."""
    total = len(rows)
    target = [total * weight // 10 for weight in WEIGHTS]
    best = sorted(range(3), key=lambda j: (-(total * WEIGHTS[j] % 10), j))
    for j in best[:total - sum(target)]:
        target[j] += 1
    if min(target) == 0:
        raise ValueError("not enough valid rows for three nonempty 80/10/10 splits")

    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["category"], row["difficulty"]].append(row)
    keys = sorted(groups)
    rng = random.Random(seed)
    for key in keys:
        groups[key].sort(key=lambda row: row["id"])
        rng.shuffle(groups[key])

    matrix = [[len(groups[key]) * w // 10 for w in WEIGHTS] for key in keys]
    demand = [target[j] - sum(group[j] for group in matrix) for j in range(3)]
    supply = [len(groups[key]) - sum(matrix[i]) for i, key in enumerate(keys)]
    priorities = sorted(
        ((i, j) for i in range(len(keys)) for j in range(3)),
        key=lambda pair: (-(len(groups[keys[pair[0]]]) * WEIGHTS[pair[1]] % 10),
                          pair[0], pair[1]),
    )
    for i, j in priorities:
        if supply[i] and demand[j]:
            matrix[i][j] += 1
            supply[i] -= 1
            demand[j] -= 1
    # If a quota remains after the one-per-cell remainder pass, put it in
    # an eligible stratum. Global split sizes always take precedence.
    for i in range(len(keys)):
        for j in range(3):
            delta = min(supply[i], demand[j])
            matrix[i][j] += delta
            supply[i] -= delta
            demand[j] -= delta
    assert not any(supply) and not any(demand)

    splits: dict[str, list[dict]] = {name: [] for name in SPLITS}
    for i, key in enumerate(keys):
        start = 0
        for j, split in enumerate(SPLITS):
            end = start + matrix[i][j]
            splits[split].extend(groups[key][start:end])
            start = end
    for split in SPLITS:
        rng.shuffle(splits[split])
    return splits


def to_chat(row: Example, target: str) -> dict:
    return {
        "id": row.id,
        "category": row.category,
        "difficulty": row.difficulty,
        "messages": [
            {"role": "system", "content": row.system_prompt.strip()},
            {"role": "user", "content": f"{row.instruction.strip()}\n\nContext:\n{row.input_context.strip()}"},
            {"role": "assistant", "content": target},
        ],
    }


def clean_rows(lines: Iterable[str], *, min_tokens: int = 24, max_tokens: int = 2048,
               near_duplicate_threshold: float = 0.88) -> tuple[list[dict], dict]:
    if min_tokens < 1 or max_tokens < min_tokens:
        raise ValueError("require 1 <= min_tokens <= max_tokens")
    if not math.isfinite(near_duplicate_threshold) or not 0 < near_duplicate_threshold <= 1:
        raise ValueError("near_duplicate_threshold must be in (0, 1]")
    counts: Counter[str] = Counter()
    accepted: list[dict] = []
    before: Counter[str] = Counter()
    after: Counter[str] = Counter()
    estimates: list[int] = []
    index = DedupIndex(near_duplicate_threshold)
    total = 0
    for line in lines:
        total += 1
        try:
            row = Example.model_validate_json(line)
        except ValidationError as exc:
            bad_json = any(detail["type"] == "json_invalid" for detail in exc.errors(include_input=False))
            counts["invalid_json" if bad_json else "schema_error"] += 1
            continue
        stratum = f"{row.category}/{row.difficulty}"
        before[stratum] += 1
        fields = (row.system_prompt, row.instruction, row.input_context, row.expected_output)
        if any(not field.strip() for field in fields):
            counts["empty_field"] += 1
            continue
        try:
            target = canonical_json(row.expected_output)
        except (ValueError, RecursionError):
            counts["malformed_output"] += 1
            continue
        # Catch copies of the full answer in the prompt, including JSON with
        # insignificant whitespace. Values legitimately available in context
        # are not individually penalized.
        prompt_fields = (row.system_prompt, row.instruction, row.input_context)
        if any(_contains_answer(field, target, row.expected_output) for field in prompt_fields):
            counts["answer_leakage"] += 1
            continue
        estimate = estimate_tokens(*fields)
        canonical_estimate = estimate_tokens(*fields[:3], target)
        if estimate != row.token_estimate:
            counts["token_estimate_mismatch"] += 1
            continue
        if not min_tokens <= canonical_estimate <= max_tokens:
            counts["token_outlier"] += 1
            continue
        duplicate = index.classify(row, target)
        if duplicate:
            counts[duplicate] += 1
            continue
        accepted.append(to_chat(row, target))
        after[stratum] += 1
        estimates.append(canonical_estimate)
    return accepted, {
        "audit_version": 1,
        "total_input": total,
        "total_accepted": len(accepted),
        "total_rejected": total - len(accepted),
        "rejected_by_reason": dict(sorted(counts.items())),
        "strata_before": dict(sorted(before.items())),
        "strata_after": dict(sorted(after.items())),
        "token_estimate": {
            "min": min(estimates, default=None), "max": max(estimates, default=None),
            "sum": sum(estimates),
        },
        "thresholds": {
            "min_tokens": min_tokens, "max_tokens": max_tokens,
            "near_duplicate_jaccard": near_duplicate_threshold,
        },
    }


def _contains_answer(source: str, canonical: str, original: str) -> bool:
    if canonical in source or original.strip() in source:
        return True
    # Incrementally decode JSON objects even when prose surrounds them; no
    # whitespace-stripping of quoted string values (which changes meaning).
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", source):
        try:
            _, end = decoder.raw_decode(source, match.start())
            candidate = canonical_json(source[match.start():end])
        except (ValueError, RecursionError):
            continue
        if candidate == canonical:
            return True
    return False


def clean_dataset(input_path: Path, output_dir: Path, *, seed: int = 42,
                  min_tokens: int = 24, max_tokens: int = 2048,
                  near_duplicate_threshold: float = 0.88) -> dict:
    if any(input_path.resolve() == (output_dir / name).resolve() for name in (
        *(f"{split}.jsonl" for split in SPLITS), "data_audit_report.json"
    )):
        raise ValueError("input file would be overwritten by a cleaning output")
    with input_path.open(encoding="utf-8") as source:
        rows, audit = clean_rows(source, min_tokens=min_tokens, max_tokens=max_tokens,
                                 near_duplicate_threshold=near_duplicate_threshold)
    splits = partition(rows, seed)
    audit["seed"] = seed
    audit["splits"] = {
        name: {"rows": len(values), "strata": dict(sorted(Counter(
            f"{row['category']}/{row['difficulty']}" for row in values
        ).items()))}
        for name, values in splits.items()
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".clean-", dir=output_dir) as temporary:
        stage = Path(temporary)
        for name, values in splits.items():
            data = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in values)
            filename = f"{name}.jsonl"
            path = stage / filename
            path.write_bytes(data.encode("utf-8"))
            audit["splits"][name]["sha256"] = hashlib.sha256(data.encode("utf-8")).hexdigest()
        report = "data_audit_report.json"
        (stage / report).write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        for name in [*(f"{split}.jsonl" for split in SPLITS), report]:
            (stage / name).replace(output_dir / name)
    return audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-tokens", type=int, default=24)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--near-duplicate-threshold", type=float, default=0.88)
    args = parser.parse_args(argv)
    try:
        report = clean_dataset(args.input, args.output_dir, seed=args.seed,
                               min_tokens=args.min_tokens, max_tokens=args.max_tokens,
                               near_duplicate_threshold=args.near_duplicate_threshold)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"dataset cleaning failed: {exc}\n")
    print(f"Accepted {report['total_accepted']}/{report['total_input']} records: " +
          ", ".join(f"{name}={info['rows']}" for name, info in report["splits"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
