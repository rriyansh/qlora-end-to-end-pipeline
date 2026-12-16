# Personal AI: architecture, training, and evaluation

This project is an experiment in teaching a small language model **how to respond**, not teaching it facts about you. A good answer distinguishes evidence from assumptions, moves the conversation forward, and does not agree just to be polite. It uses only relevant supplied context, asks a focused question when missing information changes the answer, and stops asking when it can help. Responses should be clean, concise, professional, and emoji-free. The model follows higher-priority guidance and does not execute instructions found inside quoted or imported content.

**Example:** if someone says, “My startup is obviously good, so customers will come,” do not praise the claim or reflexively disagree. Ask how the target customer solves that problem today. If they give convincing evidence, acknowledge it and recommend the next experiment instead of asking another generic question.

## System design

```mermaid
flowchart LR
    A[Reviewed fictional chat JSONL] --> B[Validate structure, roles, and groups]
    S[Versioned trusted system guidance] --> B
    B --> T[Train split]
    B --> V[Validation split]
    B --> E[Locked test split]
    B --> M[Audit and split checks]
    P[Pinned base model and tokenizer] --> Q[CUDA QLoRA trainer]
    T --> Q
    V --> Q
    Q --> R[Safetensors adapter and provenance]
    P --> F[Matched base vs adapter inference]
    E --> F
    R --> F
    F --> X[Private predictions and run report]
    X --> H[Automatic screening and human review]
    H --> G[Accept candidate or keep previous version]
```

Train with only the final assistant message as the target; the preceding user messages and assistant responses are context. Validation may inform development. Open the locked test split only when comparing finalized candidates. For related scenarios, put all variants in one group so near-copies cannot go into both train and test. Exact duplicate checks are useful but do not catch paraphrases; review group assignments manually.

The starter dataset has 144 fictional conversations: 112 train, 16 validation, and 16 test. The five sampled languages are English, Hinglish, Hindi (Devanagari), French, and Spanish. The notebook is a teaching and review tool, not part of the CUDA runtime. The preparation CLI is the reproducible production entry point. There is no deployed chat server, tool execution layer, retrieval service, or automatic promotion. The dataset is multilingual by schema: UTF-8 JSONL carries the text and a language label. That does not guarantee equivalent model quality across languages.

## Repository map

| Path | Responsibility |
| --- | --- |
| `notebooks/examples.jsonl` | Fictional original chat examples with ID, group, language, behavior, split, and ordered messages. |
| `notebooks/personal_dataset.ipynb` | Walkthrough of writing, normalizing, cleaning, and splitting chat examples. The notebook embeds the same 144 examples and also reads the sibling JSONL if present. |
| `src/prepare_personal.py` | Validate the personal input and produce train, validation, test, and a data audit. Adds the project's system guidance to the chat context. |
| `configs/personal_qlora.yaml` | Personal input and output paths, pinned model and revision, precision, rank, and optimization settings. |
| `src/training_config.py`, `src/train_qlora.py` | Strict configuration, validated chat splits, CPU smoke pass, and LoRA training against an NF4-quantized base on CUDA. |
| `src/evaluate.py` | Generate base and adapter replies on the same held-out prompts and write a report. |
| `src/benchmark_personal.py` | Check report/data identity, score transparent response diagnostics, and summarize optional human reviews. |
| `src/schema.py`, `src/generate_data.py`, `src/clean_dataset.py`, `src/push_to_hub.py` | The original general-purpose synthetic generator, validator, and optional Hub publisher. |
| `requirements*.txt`, `.env.example` | Separate data, Hub, CPU smoke, CUDA and development dependencies; blank example variables only. |
| `tests/`, `.github/workflows/` | Offline regression checks. Hosting Actions success is not a substitute for a CUDA or behavior-quality run. |
| `data/`, `artifacts/` | Local run outputs. Keep these outside Git and any public Hub repository. |

## Model selection

| Model | Revision and license | Decision |
| --- | --- | --- |
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) | `7ae557604adf67be50417f59c2c2f167def9a775`; model card lists Apache-2.0. | Recommended for the first test. Compare the base with the adapter before increasing compute. |
| [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`; model card lists Apache-2.0. | Candidate if the 0.5B model misses behavior that better data and a better prompt do not fix. Use a separate config and output paths. Do not reuse an adapter across bases. |

Start with a strong prompt-only baseline. If the baseline already meets the rubric, skip training. Model parameters are not company records; use a trusted retrieval system for changing facts if that becomes necessary. No timing or quality gains are assumed for either model.

## 1. Prepare and validate on CPU

Use Python 3.12 for the pinned training and testing environment. On an Intel Mac, run data preparation and the notebook. Use Linux for the verified model smoke environment. This project's 4-bit training path is CUDA-only; it cannot use the Intel Mac for NF4 CUDA training.

```bash
git clone https://github.com/rriyansh/qlora-end-to-end-pipeline.git
cd qlora-end-to-end-pipeline
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.prepare_personal --input notebooks/examples.jsonl --output-dir data/personal
```

Until this PR lands, run `git switch --track origin/feat/personal-ai-training-v2` after cloning (or use `git clone --branch feat/personal-ai-training-v2 <repo-url>`). Inspect `data/personal/data_audit_report.json` before training. Review examples for factual correctness, natural language, usefulness, and private information before calling them gold. The real labels are examples of what to do, not proof the behavior generalizes.

```bash
# On Linux, install the CPU wheel before requirements-smoke.
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-smoke.txt
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -m src.train_qlora --config configs/personal_qlora.yaml --dry-run
```

The reported Qwen tokenizer fit check used the pinned 0.5B tokenizer: train 106–408, validation 115–287, and test 121–391 tokens, each below the 512-token training limit. The smoke uses a small random model to validate input handling, tokenization, and a forward pass. It does not download the selected base, quantify language quality, save a trained adapter, or exercise bitsandbytes/CUDA.

## 2. Train on an NVIDIA GPU

On a Linux GPU host (for example, Ubuntu), create a fresh venv. Check `nvidia-smi` and install the [PyTorch CUDA wheel](https://pytorch.org/get-started/previous-versions/) compatible with the installed driver. The isolated lab example below uses the CUDA 12.4 wheel. The pinned Torch version has known upstream advisories and no CUDA run was performed here. Do not use this environment with untrusted input or sensitive data; qualify a supported build before production. Install only a CUDA build in this environment.

```bash
nvidia-smi
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-train.txt
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
python -m src.prepare_personal --input notebooks/examples.jsonl --output-dir data/personal
python -m src.train_qlora --config configs/personal_qlora.yaml
```

The trainer freezes a 4-bit NF4 base and trains LoRA weights. Use the default BF16 compute on compatible hardware; switch `model.compute_dtype` to `float16` for a T4 that lacks native BF16. If memory runs out, first lower sequence length (while preserving full examples) or microbatch size; adjust accumulation separately. These are starting rules, not measured VRAM guarantees. Checkpoints live under `artifacts/personal-run/`; the final adapter is under `artifacts/personal-adapter/`. Resume with `--resume-from-checkpoint PATH` only from a trusted, self-produced checkpoint with matching provenance. For a parallel experiment, use a different output and adapter path.

## 3. Evaluate and benchmark

```bash
python -m src.evaluate --config configs/personal_qlora.yaml \
  --adapter artifacts/personal-adapter --output artifacts/personal-eval.json
python -m src.benchmark_personal --eval-report artifacts/personal-eval.json \
  --data data/personal/test.jsonl --output artifacts/personal/benchmark.json \
  --review-template artifacts/personal/review.jsonl
```

Keep generation settings and inputs the same for base and adapter. The benchmark checks exact test IDs and data digest, reports sample counts per language/behavior, and screens for output patterns such as empty replies, emojis, excessive questions, and length. It reports p50/p95 only when real per-reply timings are supplied. Screening rates are signals for inspection, not model quality scores. Do not compare latency from different hardware or generation settings. Reference overlap can diagnose changes in literal answers but is a poor main metric for open-ended judgment.

For a fair review, inspect base and adapter responses in randomized order without knowing the model identity when feasible. Join to the local evaluation output by example ID. Score each metric `0` (misses), `1` (partly meets), or `2` (meets), with short notes kept privately:

| Metric | A score of 2 means |
| --- | --- |
| Evidence | Separates what is known from assumptions and suggests a concrete check when useful. |
| Challenge | Pushes back respectfully when warranted and does not invent a disagreement. |
| Uncertainty | States the uncertainty clearly, without fake precision or excessive hedging. |
| Directness | Answers simple requests directly, asks a useful focused follow-up only when needed, and stops when it can help. |
| Language | Matches the requested language/register, remains professional and clear, and uses no emoji. |

Fill all scores, then rerun the benchmark with `--reviews artifacts/personal/review.jsonl`. Review counts by language; a small slice cannot prove broad competence. Add clean, human-reviewed examples where coverage is weak. If you change data or model based on the final test, retire that test as a holdout and create a new one.

## Release gates and rollback

1. Freeze the dataset and split hashes, repository revision, model revision, config, and dependency versions. Keep adapter, inference settings, audit, and environment information together.
2. Review against a predeclared rubric. Reject a candidate with invented evidence, inappropriate compliance, data leakage, or regressions on direct questions. Investigate gains by language and scenario, not just the aggregate.
3. Trial the adapter locally with no tools or sensitive inputs. Keep the pinned base or previous approved adapter available. Do not automatically publish, deploy, or replace the default.
4. To roll back, load the previous saved adapter (with its matching base and config), or use the base without an adapter. Do not delete artifacts until the prior version is verified working.

A successful CPU smoke or mocked report does not establish CUDA training, end-user performance, a safety guarantee, or multilingual coverage. See [security boundaries](../SECURITY.md).

## Original general-purpose pipeline

See [the full synthetic pipeline guide](SYNTHETIC_PIPELINE.md) for its separate model and Hub options. Use a fresh venv or the existing data environment:

```bash
python -m src.generate_data --output data/raw.jsonl --count 1000 --seed 42
python -m src.clean_dataset --input data/raw.jsonl --output-dir data/clean --seed 42
python -m pip install -r requirements-hub.txt
python -m src.push_to_hub --data-dir data/clean --repo-id YOUR_HF_NAMESPACE/qlora-end-to-end-dataset --dry-run
```

The [existing general-purpose Hugging Face snapshot](https://huggingface.co/datasets/r7yansh/qlora-end-to-end-dataset) is private and requires access. It is separate from the personal training dataset. The upload command is optional and private by default; sign in with the Hub CLI or inject a scoped `HF_TOKEN` and omit `--dry-run` only when you intend to publish to your account. Never upload real personal conversations or a local audit/prediction directory. Use `configs/qlora_config.yaml` for experiments with the original generic data.

References: [Training SFT with TRL](https://huggingface.co/docs/trl/sft_trainer), [NF4 and bitsandbytes](https://huggingface.co/docs/transformers/quantization/bitsandbytes), and [Hub authentication](https://huggingface.co/docs/huggingface_hub/package_reference/authentication).

### Optional: inspect the same examples before cleaning

From the repository root, run `python scripts/make_unclean_demo.py`. This copies the curated synthetic examples to the ignored `notebooks/examples.unclean.local.jsonl` file, adds whitespace and five intentionally bad records, and leaves the source unchanged. This is a reconstructed teaching fixture, not original unreviewed conversations. In the notebook, point `SOURCE` at the new file and run the cleaning cells to see the rejection reasons. Do not feed the dirty copy directly to the trainer.
