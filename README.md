# QLoRA End-to-End Pipeline

Reproducible synthetic datasets, Hugging Face Hub sync, and QLoRA training and evaluation.

## Build and clean a personal assistant dataset

A dataset is a collection of examples. For a chat assistant, each example holds user messages and the replies you would want the assistant to give. A **golden dataset** means a person has reviewed those replies against clear rules. The included rows are synthetic draft examples, not personal chat history or a human-approved benchmark.

This lab demonstrates a concise, professional thinking partner that asks questions when key context is missing, challenges unsupported assumptions, and answers straightforward questions without interrogating the user. The assistant examples avoid emoji and aim to reply naturally in the user's language. An included language label is not evidence of broad multilingual performance.

The starting set contains 42 synthetic conversations: 30 train, 6 validation, and 6 test. Examples cover Hinglish, English, French, and Spanish.

## Open the notebook

1. Download [`personal_dataset.ipynb`](notebooks/personal_dataset.ipynb). It embeds its starting examples; no other file is needed. You can also download [`examples.jsonl`](notebooks/examples.jsonl) to edit the source without editing the notebook.
2. In a terminal in that folder, run:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install jupyterlab
   python -m jupyterlab
   ```

3. Open the notebook and choose **Kernel → Restart Kernel and Run All Cells**. The notebook has no extra package requirements, does not use an API, and can run offline once JupyterLab is installed. It reads a sibling `examples.jsonl` first. Keep that file out of the folder if you want to run the embedded copy. For another file, edit the notebook's `SOURCE` path.

## Make your own examples

1. **Pick one behavior.** For a business idea, should the assistant ask about audience, evidence of demand, or the alternative customers already use? For an easy factual question, should it simply answer?
2. **Write realistic conversations.** Format one conversation per JSONL line. Multiple turns teach follow-through: when the user answers the first question, the assistant should use that answer rather than repeat the same question.
3. **Write the ideal reply yourself.** Check tone, accuracy, and the next step. Edit AI-generated examples before treating them as gold. Examples should cover both cases where a follow-up helps and cases where it is unnecessary.
4. **Label each row.** Give it a unique `id`, a scenario `group`, a `language` label, a `behavior` label, and a `split`: `train`, `validation`, or `test`. Put every variant of a scenario in the same split. Do not split one conversation across files.
5. **Keep the dataset safe.** Use fictional details or redact private information before sharing or training. Do not commit real chats, credentials, or company records.

Example row (keep it on one line in a JSONL file):

```json
{"id":"my-001","group":"idea-demand","language":"hinglish","behavior":"challenge-assumption","split":"train","messages":[{"role":"user","content":"Mera startup acha hai, customers aa jayenge."},{"role":"assistant","content":"Acha idea hona demand ka proof nahi hai. Aaj tumhare target customers is problem ko kaise solve karte hain?"}]}
```

## What cleaning does

| Step | What the notebook checks |
| --- | --- |
| Read | Detects invalid JSON, duplicate JSON keys, and malformed rows. |
| Normalize | Merges whitespace and removes selected invisible formatting marks while preserving scripts and accents. |
| Validate | Rejects blank content, incorrect role order, missing/extra fields, and invalid split labels. |
| Tone guard | Rejects common emoji forms in assistant replies only. This is a heuristic, not a full tone checker. |
| Deduplicate | Removes exact normalized repetitions, flags conflicting final replies to the same prompt, and rejects groups or exact prompts that cross scenario boundaries. |
| Review | Requires manual checks for paraphrases, subtle privacy issues, translation quality and whether responses are actually useful. |

The notebook includes separate intentionally broken examples so you can see rejection reasons without polluting the training data.

## Outputs and what to do next

`personal_dataset_output/train.jsonl` is for training. `validation.jsonl` is for comparing development choices. Keep `test.jsonl` untouched until final evaluation. `audit.json` reports before/after counts, removals, split sizes, languages and row-level rejection reasons.

Start with a baseline prompt, then compare any tuned model on the same held-out conversations. Score whether it responds directly where possible, challenges politely when needed, asks the right follow-up, and avoids inventing facts. The repository's existing QLoRA loader expects one system, user and assistant turn. **These multi-turn examples are not drop-in inputs for that loader.** No model is trained by this notebook.
