# QLoRA End-to-End Pipeline

Build a reproducible synthetic dataset, train a personal thinking partner with QLoRA, and compare its behavior with the original instruction model. The assistant is trained to challenge weak assumptions respectfully, ask focused follow-ups when needed, answer simple questions directly, and avoid dragging unrelated context into its replies.

**Start with [the Personal AI guide](docs/PERSONAL_AI_GUIDE.md).** It covers the architecture, file map, model choice, security boundaries, and exact commands. See [SECURITY.md](SECURITY.md) before adding your own conversations or loading model artifacts.

## Technology stack

| Layer | Implementation |
| --- | --- |
| Data preparation | Python, Pydantic and PyYAML validate synthetic chat examples and configuration. The [Jupyter notebook](notebooks/personal_dataset.ipynb) walks through cleaning and dataset splits on CPU. |
| Optional dataset publishing | Hugging Face Datasets and Hub tooling are in [the Hub requirements](requirements-hub.txt). Preparing data locally does not publish it; uploading a dataset is a separate operation. |
| Training | PyTorch and Transformers load the [pinned Qwen2.5-0.5B-Instruct baseline](configs/personal_qlora.yaml). The [training environment](requirements-train.txt) adds TRL, PEFT, Accelerate, and bitsandbytes for CUDA QLoRA. A CPU smoke run is not a 4-bit GPU training run. |
| Evaluation | [The evaluator](src/evaluate.py) compares baseline and adapter behavior on held-out examples. Reported checks and reviewer scores do not on their own establish real-world model quality. |

## Choose a path

| Goal | Start here |
| --- | --- |
| Learn how chat datasets are built and cleaned | [Jupyter notebook](notebooks/personal_dataset.ipynb) and [raw JSONL](notebooks/examples.jsonl). Run all cells; no GPU or credentials are needed. |
| Run local checks on an Intel Mac | [Data prep and notebook](docs/PERSONAL_AI_GUIDE.md#1-prepare-and-validate-on-cpu). The model smoke was verified on Linux CPU. |
| Train a personal adapter | [CUDA training](docs/PERSONAL_AI_GUIDE.md#2-train-on-an-nvidia-gpu). Start with the pinned Qwen2.5-0.5B-Instruct model. |
| Compare base and adapter on unseen examples | [Evaluation and review](docs/PERSONAL_AI_GUIDE.md#3-evaluate-and-benchmark). Use a human-scored review before drawing conclusions about behavior. |
| Reproduce the original synthetic pipeline | [Original workflow](docs/PERSONAL_AI_GUIDE.md#original-general-purpose-pipeline). See also the [full synthetic pipeline guide](docs/SYNTHETIC_PIPELINE.md). Keep its dataset separate from the personal holdout. |

The examples are fictional, not human-approved gold or a multilingual coverage claim. The repository does not upload personal data or serve a public chatbot by default. A GPU run and a reviewed comparison are required before claiming the adapter improves the model.

### Check data on your laptop before training

From the repository root, after preparing the JSONL splits:

```bash
python -m pip install -r requirements.txt
python -m src.train_qlora --config configs/qlora_config.yaml --validate-data
```

Use your personal training YAML instead if it points to a different dataset directory. This checks the YAML and the chat records in all three splits, detects ID and prompt overlap and scenario groups shared across splits, and prints the row counts. It performs no downloads, writes, tokenization, or model calls, and does not require PyTorch or CUDA. A passing result is not a training smoke test; use `--dry-run` separately for that.
