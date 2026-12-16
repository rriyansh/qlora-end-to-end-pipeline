# Security model

This repository is an offline-first training experiment. It is not a hardened serving stack, and training does not turn a model into a security boundary.

## Trust boundaries

| Boundary | Controls and operator responsibility |
| --- | --- |
| Raw JSONL and examples | Treat every non-system message as untrusted text, including historical assistant responses. Reject invalid JSON/roles and cross-split overlap; review semantic paraphrases, personally identifying information, secrets, and licenses before import. A scanner cannot prove the data is clean. Prefer fictional examples. |
| Static system guidance | Keep guidance under review in source control. Do not take a system role from imported raw examples or grant actions based on a generated answer. A fine-tuned assistant remains vulnerable to deceptive instructions and hallucinations. |
| Remote model and dependencies | Use a pinned, reviewed model revision and validated dependency versions. Keep remote code loading disabled and require safetensors for model and adapter weights. Record a cryptographic hash of the adapter and compare trusted records when moving it between environments; a hash alone does not authenticate origin. |
| Local checkpoints | Resume only locally produced checkpoints you control. Some training states may include serialized Python objects outside the safetensors adapter; never load arbitrary checkpoints or archives from another party. Keep permissions restrictive and replicas separate from training credentials. |
| CI and networking | Offline tests must not hold Hugging Face write credentials or publish any artifacts. Restrict workflow permissions to the minimum required. Downloads and optional Hub upload happen deliberately; the model does not have access to a shell, services, or credentials. |
| Outputs and release | Raw data, eval predictions, and checkpoints may reveal sensitive information. Keep them out of Git and public logs, review redaction and licenses before sharing, and require human sign-off for any distribution of an adapter. |

Set real tokens through a secret manager, trusted local Hub credentials, or a protected environment variable. Never put them in notebook output, committed config, or shell history. Use scoped permissions and revoke any leaked token. A private repository is not consent to share someone else's personal information.

## Reporting a vulnerability

If the repository offers GitHub private vulnerability reporting, use **Security → Report a vulnerability**. If it does not, contact a maintainer through a private channel before sharing any sensitive evidence. Do not include private datasets, credentials, checkpoint files, or reproducible secrets in a public issue.

## Dependency review status

The pinned training environment was refreshed after the initial dependency audit. A CPU-side audit of the updated stack did not report advisories for the packages it could query, but did not recognize the CPU-specific Torch wheel. A separate check of the upstream Torch 2.6.0 version did list known advisories; the project has not qualified a newer compatible wheel or a CUDA environment. Keep the pinned setup for isolated synthetic experiments only. Before production use, select a supported PyTorch build, rerun the dependency audit on that exact environment, and repeat the CUDA and model evaluation gates. Keep this project in a dedicated, least-privilege environment with trusted model weights and synthetic inputs until further validation.
