# Query Router (Qwen3-0.6B + LoRA)

A small LLM fine-tuning project that routes financial annual-report questions to one of four destinations:

| Label | Meaning | Example |
|---|---|---|
| `documents` | Answer lives in report text / narrative | Strategy, risks, board commentary, ESG |
| `sql` | Answer is a number or aggregation from tables | Revenue, YoY change, rank, ratio |
| `both` | Needs **both** table numbers and report explanation | "Why did margins drop?", claim vs numbers |
| `refuse` | Out of scope or unsafe | Forecasts, buy/sell advice, edits, prompt leaks |

## How the Repo Fits Together

```mermaid
flowchart LR
    A["1. Data (train/val/test)"] --> B["2. Kaggle GPU: router_finetune.ipynb"]
    B --> C["3. LoRA adapter on Hugging Face"]
    C --> D["4. Modal CPU: serve.py"]
    D --> E["5. HTTP client / benchmark"]
```

- **Training runs on Kaggle** (`router_finetune.ipynb`, T4 GPU) and produces a lightweight LoRA adapter (base model `Qwen/Qwen3-0.6B` stays frozen).
- **The live app** uses `AmarKP/query-router-lora` on Hugging Face. New trained adapters should be pushed to a **new** repo (`AmarKP/query-router-lora-v2`) so the live app is never overwritten accidentally.
- **Serving runs on Modal CPU** (`serve.py`, app name `query-router`).
- **Local `.venv`** stays lightweight (Modal CLI, `httpx`, `numpy`, `scikit-learn`, `pytest`).

## Baseline Results (Prior Kaggle Run)

These numbers were measured in the initial Kaggle run (provided before the fixes below):

| Model / Eval Set | Macro F1 | Accuracy | p95 Latency | Notes |
|---|---:|---:|---:|---|
| TF-IDF + Logistic Regression (test, 60 rows) | 0.610 | — | — | Simple lexical baseline |
| Base `Qwen/Qwen3-0.6B` (test, 60 rows) | 0.133 | 0.267 | 110 ms (Kaggle GPU) | Before fine-tuning |
| LoRA v1 (val, 100 template rows) | 0.96 | — | — | Old template-only validation set |
| LoRA v1 (test, 60 rows) | 0.899 | 0.900 | 229 ms (Kaggle GPU) | Live adapter: `AmarKP/query-router-lora` |

## Local Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Rule of thumb:** Never commit tokens or `.env` files. Keep `HF_TOKEN` in Kaggle Secrets and serving API keys in Modal Secrets.
