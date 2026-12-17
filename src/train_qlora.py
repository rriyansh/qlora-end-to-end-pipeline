"""Run QLoRA SFT on CUDA, or a deliberately tiny offline CPU smoke test."""

import argparse
import json
import sys
from pathlib import Path

from src.training_config import assert_disjoint, load_config, load_split, load_split_snapshot, write_json


def dry_run(cfg, train, validation):
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    torch.manual_seed(cfg.train.seed)
    template = (
        "{% for m in messages %}{{ m['role'] ~ ' : ' ~ m['content'] ~ ' <eos> ' }}"
        "{% endfor %}{% if add_generation_prompt %}{{ 'assistant : ' }}{% endif %}"
    )
    reserved = ["<pad>", "<unk>", "<eos>"]
    words = set("system user assistant :".split())
    for row in train[:2] + validation[:2]:
        for message in row["messages"]:
            words.update(message["content"].split())
    vocab = {word: i for i, word in enumerate(reserved + sorted(words.difference(reserved)))}
    engine = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    engine.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=engine, pad_token="<pad>",
                                       unk_token="<unk>", eos_token="<eos>", chat_template=template)
    rendered = [tokenizer.apply_chat_template(r["messages"], tokenize=False)
                for r in train[:1] + validation[:1]]
    batch = tokenizer(rendered, padding=True, truncation=True, max_length=cfg.train.max_length,
                      return_tensors="pt")
    size = len(tokenizer)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=size, hidden_size=32, intermediate_size=64,
                                       num_hidden_layers=1, num_attention_heads=4,
                                       num_key_value_heads=2,
                                       max_position_embeddings=cfg.train.max_length)).eval()
    with torch.inference_mode():
        logits = model(**batch).logits
    expected = (*batch.input_ids.shape, size)
    if tuple(logits.shape) != expected or not torch.isfinite(logits).all():
        raise RuntimeError("offline CPU forward pass produced invalid logits")
    print(json.dumps({"mode": "offline-cpu-smoke", "input_shape": list(batch.input_ids.shape),
                      "logits_shape": list(logits.shape), "train_rows": len(train),
                      "validation_rows": len(validation), "cuda_quantization_tested": False}))


def load_quantized(cfg, revision):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for 4-bit QLoRA. Training --dry-run checks the CPU path.")
    if cfg.model.compute_dtype == "bfloat16" and torch.cuda.get_device_capability()[0] < 8:
        raise RuntimeError("GPU lacks native BF16; set model.compute_dtype: float16 for a T4.")
    dtype = getattr(torch, cfg.model.compute_dtype)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    args = dict(revision=revision, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.id, **args)
    if not tokenizer.chat_template or tokenizer.eos_token_id is None:
        raise ValueError("The base tokenizer needs a chat template and an EOS token")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(cfg.model.id, **args, torch_dtype=dtype,
                                               quantization_config=quant, use_safetensors=True,
                                               device_map={"": torch.cuda.current_device()})
    return model, tokenizer


def sft_rows(tokenizer, rows, max_length):
    from datasets import Dataset

    items = []
    for row in rows:
        messages = row["messages"]
        prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True, return_dict=False)
        full = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, return_dict=False)
        if len(full) > max_length:
            raise ValueError(f"{row['id']}: {len(full)} chat tokens exceed max_length={max_length}")
        if len(full) <= len(prompt) or full[:len(prompt)] != prompt:
            raise ValueError(f"{row['id']}: chat template cannot preserve an exact assistant prefix")
        items.append({"prompt": messages[:-1], "completion": messages[-1:]})
    return Dataset.from_list(items)


def train_model(cfg, train, validation, resume, *, dataset_sha256):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for 4-bit QLoRA. Use --dry-run for offline CPU checks.")
    from huggingface_hub import HfApi
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import set_seed
    from trl import SFTConfig, SFTTrainer

    set_seed(cfg.train.seed)
    revision = HfApi().model_info(cfg.model.id, revision=cfg.model.revision).sha
    if not revision:
        raise ValueError("Could not resolve the requested model revision to an immutable commit")
    run_dir, adapter_dir = Path(cfg.output_dir), Path(cfg.adapter_dir)
    manifest = {"model_id": cfg.model.id, "model_revision": revision,
                "config": cfg.model_dump(mode="json"),
                "dataset_sha256": dataset_sha256}
    manifest_file = run_dir / "provenance.json"
    if resume:
        checkpoint = Path(resume).resolve()
        if (checkpoint.parent != run_dir.resolve() or not checkpoint.name.startswith("checkpoint-")
                or not (checkpoint / "trainer_state.json").is_file()):
            raise ValueError("--resume-from-checkpoint must name a Trainer checkpoint inside output_dir")
        if json.loads(manifest_file.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Checkpoint provenance differs from current configuration, model or data")
    else:
        checkpoint = None
        if run_dir.exists() and any(run_dir.iterdir()):
            raise ValueError("output_dir is nonempty; select a new directory or resume its checkpoint")
    if adapter_dir.exists() and any(adapter_dir.iterdir()):
        raise ValueError("adapter_dir is nonempty; refusing to overwrite an existing adapter")
    model, tokenizer = load_quantized(cfg, revision)
    train_dataset = sft_rows(tokenizer, train, cfg.train.max_length)
    eval_dataset = sft_rows(tokenizer, validation, cfg.train.max_length)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                           gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = cfg.lora
    model = get_peft_model(model, LoraConfig(r=lora.r, lora_alpha=lora.alpha, lora_dropout=lora.dropout,
                                           target_modules=lora.target_modules, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    settings = cfg.train
    args = SFTConfig(output_dir=str(run_dir), max_length=settings.max_length, packing=False,
                     completion_only_loss=True, seed=settings.seed, data_seed=settings.seed,
                     per_device_train_batch_size=settings.batch_size, per_device_eval_batch_size=1,
                     gradient_accumulation_steps=settings.gradient_accumulation,
                     learning_rate=settings.learning_rate, num_train_epochs=settings.epochs,
                     lr_scheduler_type=settings.scheduler, eval_strategy="epoch",
                     save_strategy="steps", save_steps=settings.save_steps, save_total_limit=2,
                     gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
                     bf16=cfg.model.compute_dtype == "bfloat16", fp16=cfg.model.compute_dtype == "float16",
                     logging_steps=5, report_to=[], push_to_hub=False)
    trainer = SFTTrainer(model=model, args=args, train_dataset=train_dataset,
                         eval_dataset=eval_dataset, processing_class=tokenizer)
    write_json(manifest_file, manifest)
    trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(adapter_dir)
    write_json(adapter_dir / "provenance.json", manifest)
    print(f"Adapter saved to {adapter_dir}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train a CUDA QLoRA adapter or run an offline CPU smoke")
    parser.add_argument("--config", default="configs/qlora_config.yaml")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--validate-data", action="store_true",
                      help="Check config and all dataset splits without model dependencies or writes")
    parser.add_argument("--resume-from-checkpoint")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        if args.validate_data:
            if args.resume_from_checkpoint:
                raise ValueError("--validate-data cannot resume training")
            splits = {name: load_split(cfg, name) for name in ("train", "validation", "test")}
            assert_disjoint(splits)
            counts = ", ".join(f"{name}={len(rows)}" for name, rows in splits.items())
            print(f"Training data validated: {counts}")
            return 0
        train, train_sha = load_split_snapshot(cfg, "train")
        validation, validation_sha = load_split_snapshot(cfg, "validation")
        splits = {"train": train, "validation": validation}
        if not args.dry_run:
            splits["test"] = load_split(cfg, "test")
        assert_disjoint(splits)
        if args.dry_run:
            if args.resume_from_checkpoint:
                raise ValueError("--dry-run cannot resume training")
            dry_run(cfg, train, validation)
        else:
            train_model(cfg, train, validation, args.resume_from_checkpoint,
                        dataset_sha256={"train": train_sha, "validation": validation_sha})
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"Training failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
