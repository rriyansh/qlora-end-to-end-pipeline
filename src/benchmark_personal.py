"""Aggregate transparent behavior proxies and optional human reviews on held-out cases."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys
import tempfile
import unicodedata

MODELS = ("base", "adapter")
RUBRIC = {
    "evidence": "Claims are grounded in the supplied context or identify what evidence is missing.",
    "challenge": "Challenges unsupported assumptions respectfully when useful; avoids reflexive disagreement.",
    "uncertainty": "Distinguishes known facts, assumptions, and unknowns without bluffing.",
    "directness": "Answers straightforward cases directly; asks only a useful follow-up when needed.",
    "language": "Natural user-matched language, register, and concision; does not force a translation.",
}
# Transparent common-emoji proxy, not a full Unicode support or sentiment detector.
EMOJI = re.compile(
    "[\U0001F1E6-\U0001F1FF\U0001F300-\U0001FAFF\u2600-\u26FF\u2700-\u27BF]"
    r"|[0-9#*]\ufe0f?\u20e3"
)
QUESTIONS = re.compile(r"[?؟？]+")
MAX_FILE_BYTES = 32 * 1024 * 1024


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def read_bytes(path):
    with Path(path).open("rb") as stream:
        data = stream.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise ValueError(f"{path}: input exceeds {MAX_FILE_BYTES} bytes")
    return data


def load_json(data):
    def reject_constant(value):
        raise ValueError(f"invalid JSON number: {value}")

    return json.loads(data, object_pairs_hook=unique_keys, parse_constant=reject_constant)


def index(rows, label):
    result = {}
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"{label} row {number}: expected an object")
        identity = row.get("id")
        if not isinstance(identity, str) or not identity.strip() or identity in result:
            raise ValueError(f"{label} row {number}: missing or duplicate id")
        result[identity] = row
    if not result:
        raise ValueError(f"{label}: no rows")
    return result


def same_ids(expected, actual, label):
    if set(expected) != set(actual):
        raise ValueError(
            f"{label} IDs differ from test: {len(set(expected) - set(actual))} missing, "
            f"{len(set(actual) - set(expected))} extra"
        )


def read_jsonl(data):
    return [load_json(line) for line in data.decode("utf-8").split("\n") if line.strip()]


def validate_data(data):
    rows = index(read_jsonl(data), "test")
    for identity, row in rows.items():
        for key in ("language", "behavior"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"{identity}: test row requires {key}")
        if row.get("split", "test") != "test":
            raise ValueError(f"{identity}: not a held-out test row")
    return rows


def validate_review(review, rows):
    idx = index(review, "reviews")
    same_ids(rows, idx, "review")
    for identity, row in idx.items():
        for model in MODELS:
            ratings = row.get(model)
            if not isinstance(ratings, dict) or set(ratings) != set(RUBRIC):
                raise ValueError(f"{identity}: incomplete rubric for {model}")
            for rating in ratings.values():
                if type(rating) is not int or not 0 <= rating <= 2:
                    raise ValueError(f"{identity}: rubric scores must be an integer from 0 to 2")
    return idx


def validate_markers(marker_mapping, rows):
    if not isinstance(marker_mapping, dict) or set(marker_mapping) - set(rows):
        raise ValueError("context markers must map only held-out IDs to phrase lists")
    for identity, terms in marker_mapping.items():
        if (not isinstance(terms, list) or not terms or
                any(not isinstance(term, str) or not term.strip() for term in terms)):
            raise ValueError(f"{identity}: context markers must be a nonempty list of phrases")
    return {identity: [term.strip().casefold() for term in terms]
            for identity, terms in marker_mapping.items()}


def count_words(text):
    """Approximate words without splitting a word at combining marks or joiners."""
    words = 0
    in_word = False
    for i, char in enumerate(text):
        if char.isalnum():
            if not in_word:
                words += 1
            in_word = True
        elif unicodedata.category(char).startswith("M"):
            # Vowel signs and diacritics continue a word but cannot start one.
            continue
        elif (in_word and char in "'’\u200c\u200d"
              and i + 1 < len(text) and text[i + 1].isalnum()):
            continue
        else:
            in_word = False
    return words


def measure(row, model, word_limit, markers=None):
    output = row.get(f"{model}_output")
    if not isinstance(output, str):
        raise ValueError(f"{row['id']}: missing or invalid {model}_output")
    latency = row.get(f"{model}_latency_ms")
    if latency is not None and (
        type(latency) not in (float, int) or latency < 0 or latency > sys.float_info.max
        or not math.isfinite(latency)
    ):
        raise ValueError(f"{row['id']}: invalid {model}_latency_ms")
    return {
        "empty": not output.strip(),
        "emoji": bool(EMOJI.search(output)),
        "questions": len(QUESTIONS.findall(output)),
        "questions_over_one": len(QUESTIONS.findall(output)) > 1,
        "over_word_budget": count_words(output) > word_limit,
        "unsolicited_context_marker_hit": (
            any(term in output.casefold() for term in markers) if markers else None
        ),
        "latency_ms": latency,
    }


def summarize(metrics):
    count = len(metrics)
    latency = sorted(m["latency_ms"] for m in metrics if m["latency_ms"] is not None)
    pct95 = latency[math.ceil(len(latency) * .95) - 1] if latency else None
    markers = [m["unsolicited_context_marker_hit"] for m in metrics
               if m["unsolicited_context_marker_hit"] is not None]
    result = {
        f"{key}_rate": sum(m[key] for m in metrics) / count
        for key in ("empty", "emoji", "questions_over_one", "over_word_budget")
    }
    result.update(
        mean_question_marks=sum(m["questions"] for m in metrics) / count,
        latency={"n": len(latency), "p50_ms": statistics.median(latency) if latency else None,
                 "p95_ms": pct95},
        unsolicited_context_marker={"n": len(markers), "hit_rate": sum(markers) / len(markers)
                                    if markers else None},
    )
    return result


def human_summary(ids, review):
    result = {
        model: {k: sum(review[i][model][k] for i in ids) / len(ids) for k in RUBRIC}
        for model in MODELS
    }
    result["paired"] = {"adapter_wins": 0, "base_wins": 0, "ties": 0}
    for identity in ids:
        base, adapter = (sum(review[identity][m].values()) for m in MODELS)
        key = "adapter_wins" if adapter > base else "base_wins" if base > adapter else "ties"
        result["paired"][key] += 1
    return result


def benchmark(report, test_data, word_limit=120, marker_mapping=None, review_rows=None):
    rows = validate_data(test_data)
    digest = hashlib.sha256(test_data).hexdigest()
    if not isinstance(report, dict) or report.get("split") != "test":
        raise ValueError("evaluation report must declare split=test")
    if report.get("test_sha256") != digest:
        raise ValueError("evaluation/test SHA-256 mismatch; use the exact evaluated split")
    candidates = report.get("predictions")
    if not isinstance(candidates, list):
        raise ValueError("evaluation predictions must be a list")
    predictions = index(candidates, "predictions")
    same_ids(rows, predictions, "prediction")
    markers = validate_markers({} if marker_mapping is None else marker_mapping, rows)
    review = validate_review(review_rows, rows) if review_rows is not None else None
    metrics = {i: {m: measure(predictions[i], m, word_limit, markers.get(i)) for m in MODELS}
               for i in sorted(rows)}

    def section(ids):
        result = {"n": len(ids), **{
            m: summarize([metrics[i][m] for i in ids]) for m in MODELS
        }}
        result["adapter_minus_base"] = {
            k: result["adapter"][k] - result["base"][k]
            for k in ("empty_rate", "emoji_rate", "questions_over_one_rate", "over_word_budget_rate")
        }
        if review is not None:
            result["human_review"] = human_summary(ids, review)
        return result

    def grouped(field):
        groups = defaultdict(list)
        for i in sorted(rows):
            groups[rows[i][field]].append(i)
        return {label: section(ids) for label, ids in sorted(groups.items())}

    result = {
        "format_version": 1, "test_sha256": digest, "base_model": report.get("base_model"),
        "base_revision": report.get("base_revision"), "adapter_sha256": report.get("adapter_sha256"),
        "overall": section(sorted(rows)), "by_language": grouped("language"),
        "by_behavior": grouped("behavior"),
        "interpretation": {
            "automatic_checks_are_proxies": True,
            "question_marks_count_clusters": True,
            "word_budget": word_limit,
            "word_count_is_approximate": True,
            "word_count_method": "alphanumeric runs; combining marks and internal apostrophes/joiners do not split words",
            "latency_p95_method": "nearest-rank; missing observations excluded",
            "unsolicited_context_markers":
                "Optional reviewer-supplied literal phrases; not a semantic relevance classifier.",
            "rubric": RUBRIC, "rubric_scale": {"0": "misses", "1": "partly meets", "2": "meets"},
            "small_group_warning": "Do not generalize from small groups; inspect per-group sample size.",
            "output_texts_retained": False,
            "has_human_review": review is not None,
        }
    }
    template = [
        {"id": i, "language": rows[i]["language"], "behavior": rows[i]["behavior"],
         **{m: dict.fromkeys(RUBRIC) for m in MODELS}}
        for i in sorted(rows)
    ]
    return result, template


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as temp:
        tmp = Path(temp.name)
        try:
            temp.write(text)
            temp.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--eval-report", required=True)
    cli.add_argument("--data", required=True)
    cli.add_argument("--output", required=True)
    cli.add_argument("--review-template", help="Write a blank JSONL rubric (outputs not copied)")
    cli.add_argument("--reviews", help="Read a completed JSONL rubric; ratings 0, 1 or 2")
    cli.add_argument("--context-markers", help="Optional JSON map of held-out IDs to context phrases")
    cli.add_argument("--word-limit", type=int, default=120)
    args = cli.parse_args(argv)
    inputs = {Path(path).resolve() for path in (args.eval_report, args.data, args.reviews, args.context_markers) if path}
    outputs = [Path(path).resolve() for path in (args.output, args.review_template) if path]
    if any(p in inputs for p in outputs) or len(outputs) != len(set(outputs)):
        cli.error("outputs must be distinct and must not overwrite inputs")
    if not 1 <= args.word_limit <= 5000:
        cli.error("--word-limit must be between 1 and 5000")
    try:
        report = load_json(read_bytes(args.eval_report))
        markers = load_json(read_bytes(args.context_markers)) if args.context_markers else None
        reviews = read_jsonl(read_bytes(args.reviews)) if args.reviews else None
        result, template = benchmark(report, read_bytes(args.data), args.word_limit, markers, reviews)
        write_text(args.output, json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        if args.review_template:
            write_text(args.review_template, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in template))
    except (OSError, ValueError) as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 1
    print(f"Benchmarked {result['overall']['n']} held-out examples; results: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
