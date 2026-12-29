# Query Router (Qwen3-0.6B + LoRA)

A learning-focused LLM fine-tuning project that routes financial annual-report questions to one of four destinations:

| Label | Meaning | Example |
|---|---|---|
| `documents` | Answer lives in report text / narrative | Strategy, risks, board commentary, ESG |
| `sql` | Answer is a number or aggregation from tables | Revenue, YoY change, rank, ratio |
| `both` | Needs **both** table numbers and report explanation | "Why did margins drop?", claim vs numbers |
| `refuse` | Out of scope or unsafe | Forecasts, buy/sell advice, edits, prompt leaks |

## How the Repo Fits Together

```mermaid
flowchart LR
    A["1. data/ (templates + varied JSONL)"] --> B["2. Kaggle GPU: router_finetune.ipynb"]
    B --> C["3. New HF repo: AmarKP/query-router-lora-v2"]
    C --> D["4. Modal CPU: serve.py (uses prompts.py)"]
    D --> E["5. scripts/benchmark.py + clients"]
```

| File | What it teaches / does |
|---|---|
| `prompts.py` | Single source of truth for `SYSTEM`, `LABELS`, strict `parse_label()`, Qwen3 first-token IDs, confidence helpers, API-key check, and sliding-window rate limiter |
| `data/train_varied.jsonl` | 240 varied training queries (60/label): typos, short queries, Hinglish, hard `both` and `refuse` |
| `data/val_varied.jsonl` | 100 varied validation queries (25/label) written separately with disjoint companies |
| `data/test_fresh.jsonl` | **Empty file** for 100+ hand-written test queries (never generated) |
| `router_finetune.ipynb` | Kaggle T4 training: fair baselines (TF-IDF, Base, LoRA v1), epoch 1/2/3 comparison on validation, confidence threshold sweep, single final test eval, and gated push to `query-router-lora-v2` |
| `serve.py` | Modal CPU FastAPI endpoint: explicit `"invalid"` + logging, confidence scoring (threshold off until validated), Modal Secret auth, and single-container rate limiting |
| `scripts/benchmark.py` | Measures cold-start latency and warm p50 / p95 / p99 over 50 calls |
| `tests/test_router.py` | Guards prompt parity, zero exact leakage, strict parsing, confidence logic, auth/rate limits, and benchmark stats |

## Honest Data Disclosure

- The original 800 train / 100 val rows inside `router_finetune.ipynb` are template-generated, and the original 60 test rows were written separately in the notebook.
- **`data/train_varied.jsonl` (240 rows) and `data/val_varied.jsonl` (100 rows) were AI-drafted and reviewed by me.** They were drafted independently using disjoint company pools (`train_varied`, `val_varied`, `old_train`, and `old_test` share zero companies) and checked for exact overlaps and near-duplicates.
- `data/test_fresh.jsonl` is intentionally left empty so I can write 100+ real test queries by hand.

## Experiments Results Table

Only actually measured numbers are recorded here. Pending rows stay marked `TBD` until run.

| Experiment | Train Data | Eval Set | Macro F1 | Accuracy | Invalid | p95 Latency | Notes |
|---|---|---|---:|---:|---:|---:|---|
| TF-IDF + LogReg (v1) | `old_train` (800 template) | `old_test` (60) | **0.610** | — | 0 | — | Prior Kaggle run |
| Base `Qwen/Qwen3-0.6B` (v1) | none | `old_test` (60) | **0.133** | **0.267** | — | 110 ms (Kaggle GPU) | Prior Kaggle run |
| LoRA v1 (`AmarKP/query-router-lora`, 3 ep) | `old_train` (800 template) | `val_old` (100 template) | **0.96** | — | — | — | Prior Kaggle run (template-only val) |
| LoRA v1 (`AmarKP/query-router-lora`, 3 ep) | `old_train` (800 template) | `old_test` (60) | **0.899** | **0.900** | — | 229 ms (Kaggle GPU) | Prior Kaggle run (live adapter) |
| TF-IDF + LogReg (v1 data, rerun) | `old_train` (800) | `val_varied` / `val_combined` / `test_fresh` | TBD | TBD | 0 | — | Run in updated notebook |
| TF-IDF + LogReg (v2 data) | `old_train` + `train_varied` (1,040) | `val_varied` / `val_combined` / `old_test` / `test_fresh` | TBD | TBD | 0 | — | Run in updated notebook |
| LoRA v1 (fair re-score) | `old_train` (800) | `val_varied` / `val_combined` / `test_fresh` | TBD | TBD | TBD | TBD | Before/after comparison |
| LoRA v2 — Epoch 1 | `old_train` + `train_varied` (1,040) | `val_varied` / `val_combined` | TBD | TBD | TBD | TBD | Validation-only selection |
| LoRA v2 — Epoch 2 | `old_train` + `train_varied` (1,040) | `val_varied` / `val_combined` | TBD | TBD | TBD | TBD | Validation-only selection |
| LoRA v2 — Epoch 3 | `old_train` + `train_varied` (1,040) | `val_varied` / `val_combined` | TBD | TBD | TBD | TBD | Validation-only selection |
| LoRA v2 — Confidence threshold sweep | best epoch | `val_varied` / `val_combined` | TBD | TBD | TBD | — | Leave off if it doesn't help |
| LoRA v2 — Winner | best epoch | `old_test` (60) / `test_fresh` (100+) | TBD | TBD | TBD | TBD | Read once after selection |
| Modal CPU cold start (live) | — | 1 call after >120s idle | — | — | — | TBD | Run `scripts/benchmark.py --cold-start` |
| Modal CPU warm (live) | — | 50 calls | — | — | TBD | TBD | Run `scripts/benchmark.py --runs 50` |

## Important Technical Notes Learned

1. **Qwen3-0.6B label tokens are NOT all single tokens:** verified directly against `tokenizer.json` (`add_special_tokens=False`):
   - `"documents"` → `[50778]` (1 token)
   - `"sql"` → `[3544]` (1 token)
   - `"both"` → `[21028]` (1 token)
   - `"refuse"` → `[1097, 810]` (`'ref'`, `'use'` — **2 tokens**)
   First token IDs are still distinct (`50778, 3544, 21028, 1097`), which allows step-0 confidence softmax over the 4 labels, while `parse_label()` checks the full decoded word so `"refusal"` or `"refund"` becomes `"invalid"`.
2. **Confidence threshold is OFF by default (`None`):** only enable `CONFIDENCE_THRESHOLD` if the Kaggle validation sweep actually beats `None` on macro F1.
3. **Why `max_containers=1` in `serve.py`:** the sliding-window rate limiter stores timestamps in memory, so capping at 1 container keeps the limit exact across all requests. Tradeoff: resets on container cold start and doesn't scale horizontally (switch to `modal.Dict` or Redis if you need multiple containers).
4. **Live adapter protection:** `serve.py` still points to `AmarKP/query-router-lora`, and `router_finetune.ipynb` pushes (when `PUSH_TO_HUB = True`) to a **new** repo `AmarKP/query-router-lora-v2`.

## Local Setup & Tests

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
```

## Running Training on Kaggle

1. Review `data/train_varied.jsonl` and `data/val_varied.jsonl` and edit anything you want changed.
2. Hand-write 100+ lines in `data/test_fresh.jsonl` (`{"question": "...", "label": "documents|sql|both|refuse"}`).
3. Upload `data/` as a private Kaggle dataset named `query-router-data` (or uncomment the `git clone` block once pushed).
4. Open `router_finetune.ipynb` on Kaggle (Accelerator: GPU T4 x2, Internet: On) and run cell by cell.
5. Keep `PUSH_TO_HUB = False` until you're happy with the numbers; when ready, add Kaggle secret `HF_TOKEN` and push to **`AmarKP/query-router-lora-v2`**.

## Deploying `serve.py` (only when ready)

```bash
# 1. Create the Modal secret once (replace with a strong random key)
modal secret create query-router-auth ROUTER_API_KEY="replace-with-random-key"

# 2. Deploy
modal deploy serve.py

# 3. Benchmark (wait >120s idle first for a true cold start; --delay-s respects 30 req/min limit)
ROUTER_API_KEY="replace-with-random-key" python scripts/benchmark.py --cold-start --runs 50 --delay-s 2.1 --output bench.json
```

> Never commit API keys, tokens, `.env`, or `bench.json` if it contains sensitive URLs/data.
