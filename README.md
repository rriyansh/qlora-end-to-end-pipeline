# QLoRA End-to-End Pipeline

Build a reproducible synthetic dataset, train a personal thinking partner with QLoRA, and compare its behavior with the original instruction model. The assistant is trained to challenge weak assumptions respectfully, ask focused follow-ups when needed, answer simple questions directly, and avoid dragging unrelated context into its replies.

**Start with [the Personal AI guide](docs/PERSONAL_AI_GUIDE.md).** It covers the architecture, file map, model choice, security boundaries, and exact commands. See [SECURITY.md](SECURITY.md) before adding your own conversations or loading model artifacts.

## Choose a path

| Goal | Start here |
| --- | --- |
| Learn how chat datasets are built and cleaned | [Jupyter notebook](notebooks/personal_dataset.ipynb) and [raw JSONL](notebooks/examples.jsonl). Run all cells; no GPU or credentials are needed. |
| Run local checks on an Intel Mac | [Data prep and CPU smoke](docs/PERSONAL_AI_GUIDE.md#1-prepare-and-validate-on-cpu). CPU smoke validates interfaces, not QLoRA. |
| Train a personal adapter | [CUDA training](docs/PERSONAL_AI_GUIDE.md#2-train-on-an-nvidia-gpu). Start with the pinned Qwen2.5-0.5B-Instruct model. |
| Compare base and adapter on unseen examples | [Evaluation and review](docs/PERSONAL_AI_GUIDE.md#3-evaluate-and-benchmark). Use a human-scored review before drawing conclusions about behavior. |
| Reproduce the original synthetic pipeline | [Original workflow](docs/PERSONAL_AI_GUIDE.md#original-general-purpose-pipeline). See also the [full synthetic pipeline guide](docs/SYNTHETIC_PIPELINE.md). Keep its dataset separate from the personal holdout. |

The examples are fictional, not human-approved gold or a multilingual coverage claim. The repository does not upload personal data or serve a public chatbot by default. A GPU run and a reviewed comparison are required before claiming the adapter improves the model.
