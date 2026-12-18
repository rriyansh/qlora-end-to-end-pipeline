"""Generate and score held-out continuations with and without a LoRA adapter."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
from time import perf_counter
import unicodedata

from src.training_config import assert_disjoint, digest, json_checked, load_config, load_split_snapshot, write_json
from src.train_qlora import load_quantized


def normalize(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def parse_structure(value):
    try:
        parsed = json_checked(value)
    except ValueError:
        return None
    return parsed if isinstance(parsed, (dict, list)) else None


def is_structured(value):
    return parse_structure(value) is not None


def score(reference, prediction):
    reference_json = parse_structure(reference)
    if reference_json is not None:
        prediction_json = parse_structure(prediction)
        # Canonical JSON ignores formatting and key order without folding
        # case or spaces inside values (which can change structured answers).
        ref = json.dumps(reference_json, sort_keys=True, ensure_ascii=False)
        pred = (json.dumps(prediction_json, sort_keys=True, ensure_ascii=False)
                if prediction_json is not None else prediction)
    else:
        ref, pred = normalize(reference), normalize(prediction)

    a, b = (Counter(re.findall(r"\w+|[^\w\s]", x)) for x in (ref, pred))
    overlap = sum((a & b).values())
    denom = sum(a.values()) + sum(b.values())
    exact = ref == pred and (reference_json is None or prediction_json is not None)
    result = {"exact_match": float(exact), "token_f1": 2 * overlap / denom if denom else 1.0}
    if reference_json is not None:
        result["valid_json"] = float(prediction_json is not None)
        result["json_exact_match"] = float(exact)
    return result


def summarize(scores):
    metrics = defaultdict(list)
    for row in scores:
        for key, value in row.items():
            metrics[key].append(value)
    return {"examples": len(scores), **{k: {"mean": sum(v) / len(v), "n": len(v)} for k, v in metrics.items()}}


def generate(model, tokenizer, rows, max_length, max_new_tokens):
    import torch

    model.eval()
    device = model.get_input_embeddings().weight.device
    for row in rows:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = perf_counter()
        prompt = tokenizer.apply_chat_template(row["messages"][:-1], tokenize=True,
                                              add_generation_prompt=True, return_dict=True,
                                              return_tensors="pt")
        tokens = prompt["input_ids"].shape[-1]
        if tokens >= max_length:
            raise ValueError(f"{row['id']}: test prompt leaves no room for a continuation")
        context_limit = getattr(model.config, "max_position_embeddings", max_length + max_new_tokens)
        available = min(max_new_tokens, context_limit - tokens, max_length - tokens)
        if available < 1:
            raise ValueError(f"{row['id']}: test prompt exceeds the model context window")
        inputs = {k: v.to(device) for k, v in prompt.items()}
        with torch.inference_mode():
            out = model.generate(**inputs, do_sample=False, max_new_tokens=available,
                                 pad_token_id=tokenizer.pad_token_id, temperature=None,
                                 top_p=None, top_k=None)
        result = tokenizer.decode(out[0, tokens:], skip_special_tokens=True).strip()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        yield result, (perf_counter() - started) * 1000


def load_provenance(path):
    try:
        meta = json_checked(path.read_text(encoding="utf-8"))
        model_id = meta["model_id"]
        dtype = meta["config"]["model"]["compute_dtype"]
        revision = meta["model_revision"]
        digests = meta["dataset_sha256"]
        if (not isinstance(model_id, str) or not model_id.strip()
                or dtype not in ("float16", "bfloat16")
                or not isinstance(revision, str)
                or any(not isinstance(digests[split], str)
                       or not re.fullmatch(r"[0-9a-f]{64}", digests[split])
                       for split in ("train", "validation"))):
            raise ValueError("malformed provenance fields")
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"{path}: invalid adapter provenance") from exc
    return meta


def evaluate(cfg, adapter, destination):
    from peft import PeftModel

    adapter = Path(adapter)
    destination = Path(destination)
    if any(destination.resolve().is_relative_to(root.resolve())
           for root in (adapter, Path(cfg.dataset_dir))):
        raise ValueError("report must be outside the adapter and dataset directories")
    meta = load_provenance(adapter / "provenance.json")
    if (meta["model_id"] != cfg.model.id or
            meta["config"]["model"]["compute_dtype"] != cfg.model.compute_dtype):
        raise ValueError("Evaluation base model/dtype differs from adapter provenance")
    revision = meta["model_revision"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Adapter provenance must specify an immutable model revision")
    rows, test_sha = load_split_snapshot(cfg, "test")
    splits = {"test": rows}
    for split in ("train", "validation"):
        splits[split], split_sha = load_split_snapshot(cfg, split)
        if split_sha != meta["dataset_sha256"][split]:
            raise ValueError(f"{split} data drifted since training")
    assert_disjoint(splits)
    # Check the safe-format weights before invoking PEFT; never allow a .bin fallback.
    adapter_sha = digest(adapter / "adapter_model.safetensors")
    model, tokenizer = load_quantized(cfg, revision)
    adapted = PeftModel.from_pretrained(model, str(adapter), is_trainable=False, local_files_only=True)
    args = (tokenizer, rows, cfg.train.max_length, cfg.evaluation.max_new_tokens)
    with adapted.disable_adapter():
        baseline = list(generate(adapted, *args))
    improved = list(generate(adapted, *args))
    predictions, grouped = [], defaultdict(list)
    for row, (base, base_ms), (tuned, tuned_ms) in zip(rows, baseline, improved, strict=True):
        target = row["messages"][-1]["content"]
        pair = {"id": row["id"], "category": row["category"], "base_output": base, "adapter_output": tuned,
                "base": score(target, base), "adapter": score(target, tuned),
                "base_latency_ms": base_ms, "adapter_latency_ms": tuned_ms}
        pair.update({key: row[key] for key in ("language", "behavior") if key in row})
        predictions.append(pair)
        grouped[row["category"]].append(pair)

    def combined(items):
        result = {k: summarize([p[k] for p in items]) for k in ("base", "adapter")}
        result["delta"] = {k: result["adapter"][k]["mean"] - result["base"][k]["mean"]
                           for k in result["base"] if k != "examples"}
        return result

    report = {"split": "test", "base_model": cfg.model.id, "base_revision": revision,
              "adapter_sha256": adapter_sha,
              "test_sha256": test_sha,
              "generation": {"strategy": "greedy", "max_new_tokens": cfg.evaluation.max_new_tokens,
                             "latency_scope": "tokenization, inference, decoding; CUDA synchronized",
                             "latency_order": "all base, then all adapter; no warm-up or interleaving"},
              "overall": combined(predictions), "by_category": {k: combined(v) for k, v in sorted(grouped.items())},
              "predictions": predictions}
    write_json(destination, report)
    print(f"Test evaluation ({len(rows)} examples) saved to {destination}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare a quantized base model and its adapter on held-out test")
    parser.add_argument("--config", default="configs/qlora_config.yaml")
    parser.add_argument("--adapter")
    parser.add_argument("--output", default="eval_report.json")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        evaluate(cfg, args.adapter or cfg.adapter_dir, args.output)
    except (OSError, KeyError, ValueError, RuntimeError, ImportError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
