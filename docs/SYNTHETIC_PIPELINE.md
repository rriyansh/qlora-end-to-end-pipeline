# QLoRA End-to-End Pipeline

Build a reproducible synthetic instruction dataset, publish a reviewed snapshot, train a 4-bit adapter, and compare it with its base model on unseen examples. The defaults target Qwen2.5-0.5B-Instruct and a single NVIDIA GPU. The CPU smoke test checks the interfaces without training or downloading that model.

## Data flow

```text
Seed + task rules → raw JSONL → validate / de-duplicate / stratify
                                  ├─→ audit report + three clean splits
                                  ├─→ optional Hub Parquet + dataset card
                                  └─→ train / validation → LoRA adapter
                                      held-out test + base + adapter → eval report
```

| Path | Purpose |
| --- | --- |
| `src/schema.py`, `src/generate_data.py` | Strict record schema and deterministic checkpointed generator |
| `src/clean_dataset.py` | Quality gates, exact and near-duplicate detection, stratified 80/10/10 split |
| `src/push_to_hub.py` | Validate splits, preview the dataset card, and publish a Parquet snapshot |
| `src/training_config.py`, `configs/qlora_config.yaml` | Base model, NF4/BF16, LoRA, optimizer and paths |
| `src/train_qlora.py`, `src/evaluate.py` | CPU smoke, CUDA fine-tuning, and held-out evaluation |
| `data/`, `artifacts/` | Generated records, reports, checkpoints and adapters; ignored by Git |
| `tests/`, `.github/workflows/ci.yml` | Unit and integration tests and offline CPU CI |

Raw JSONL fields: `id`, `category`, `difficulty`, `system_prompt`, `instruction`, `input_context`, `expected_output`, `token_estimate`. Difficulty is `easy`, `medium` or `hard`. Cleaned rows carry the example ID, category, difficulty, and `messages` in system, user and assistant order. Token estimates are a cleaning heuristic; the selected tokenizer determines actual training length. Inspect `data/clean/data_audit_report.json` before publishing or training. A 1,000-row request is the raw target, not a guarantee that all rows pass cleaning. Synthetic scores do not establish performance on production traffic.

## Run locally

Use Python 3.12 for the pinned training and testing environment. For Intel macOS, start with the data or CPU smoke workflow. The CUDA training path requires Linux and a compatible NVIDIA GPU.

```bash
git clone https://github.com/rriyansh/qlora-end-to-end-pipeline.git
cd qlora-end-to-end-pipeline
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m src.generate_data --output data/raw.jsonl --count 1000 --seed 42
python -m src.clean_dataset --input data/raw.jsonl --output-dir data/clean --seed 42
```

Rerun the generator with the same seed and arguments to resume the same output. Use a new output path for a different data recipe. Keep raw and clean data private unless you deliberately publish it.

### Optional: publish to Hugging Face

Set `HF_REPO_ID` to a dataset repo in your own namespace. Preview the card first. Log in with the CLI or use `HF_TOKEN` injected by a secret manager. `.env.example` shows names; it is not loaded automatically. Never put a real token in a command argument, commit, notebook output, CI log, or chat.

```bash
python -m pip install -r requirements-hub.txt
export HF_REPO_ID='YOUR_HF_USERNAME/qlora-end-to-end-dataset'
python -m src.push_to_hub --data-dir data/clean --repo-id "$HF_REPO_ID" --dry-run
hf auth login
python -m src.push_to_hub --data-dir data/clean --repo-id "$HF_REPO_ID"
```

The default is private. Add `--public` only after reviewing an intentionally public dataset. An existing repository must match the requested visibility. The tool commits all three Parquet files and the card atomically after ensuring the repo exists. The [verified Hugging Face snapshot](https://huggingface.co/datasets/r7yansh/qlora-end-to-end-dataset) contains the dataset card and three Parquet splits (800 train, 100 validation, 100 test). It is currently private and requires access. Hugging Face restricts Dataset Viewer for private repositories to eligible plans. The initial snapshot was uploaded in the signed-in browser; the programmatic client was tested locally with mocked Hub calls.

### Offline CPU smoke

```bash
# Linux CPU only: install the CPU wheel before the remaining dependencies.
# Skip this first line on macOS; the requirements select the platform wheel.
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-smoke.txt
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m src.train_qlora --config configs/qlora_config.yaml --dry-run
```

The smoke check uses a local toy tokenizer and a tiny random-weight Transformers model to exercise a real forward pass. It does not load the configured base, test NF4, or estimate GPU performance. The Intel macOS wheel is an older PyTorch build for this offline path only; do not use it to load untrusted checkpoints.

### CUDA training and evaluation

Use a fresh Linux environment and a [PyTorch CUDA wheel](https://pytorch.org/get-started/previous-versions/) that matches your driver. For a driver compatible with CUDA 12.4:

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-train.txt
python -m src.train_qlora --config configs/qlora_config.yaml
python -m src.evaluate --config configs/qlora_config.yaml --adapter artifacts/adapter
```

The YAML starts with 512 tokens, batch size 1, accumulation 8, one epoch, and a cosine schedule at 2e-4. NF4 with double quantization reduces base-weight storage; PEFT trains the LoRA adapter rather than the base weights. Pin an immutable base model revision for repeat runs. For gated models, accept their terms using your own account and use a read token; a write token is not needed for training. For checkpoint resume, keep the data and training configuration unchanged and add `--resume-from-checkpoint PATH`.

Training uses train/validation only. Evaluation uses the held-out test split and the same generation settings for base and adapter. Review `eval_report.json` for normalized exact match, token overlap, JSON validity/equality on applicable output, and performance by category. Do not tune the training settings against test results; use the validation split for that.

| NVIDIA GPU | Typical VRAM | Starting point, not a measured limit |
| --- | ---: | --- |
| T4 | 16 GB | Use FP16; start batch 1 with short sequences |
| L4 | 24 GB | BF16 default; start batch 1 and then profile sequence length |
| RTX 4090 | 24 GB | BF16 default; profile sequence length and batch size independently |
| A100 | 40 or 80 GB | BF16 default; validate the baseline before increasing either |

If CUDA is missing, check `nvidia-smi` and `torch.cuda.is_available()` in the active environment. A T4 needs `model.compute_dtype: float16`. For GPU OOM, reduce sequence length or per-device batch size first; gradient accumulation can preserve the effective batch size. For Hub 401/403, check account and token scope without echoing credentials. A blank Viewer can mean indexing is still queued; check that each Parquet split and the card exist at the same Hub commit.

## Verify and contribute

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Keep data generation, cleaning, Hub sync, training/evaluation and documentation in separate pull requests. Review changes in dependency order before merging into `main`. CI has read-only repository permissions and runs local generation, cleaning, a no-auth Hub dry run and an offline CPU forward pass. It does not upload data or train a CUDA adapter.

References: [TRL SFTTrainer](https://huggingface.co/docs/trl/sft_trainer) · [Transformers bitsandbytes](https://huggingface.co/docs/transformers/quantization/bitsandbytes) · [Hub dataset cards](https://huggingface.co/docs/hub/datasets-cards).
