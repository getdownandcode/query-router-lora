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

## Run 1 Results (Measured Baseline — Kaggle T4)

Exact outputs from the first Kaggle run (800 template train, 100 template val, 60 hand-written test). Adapter published to `AmarKP/query-router-lora` (commit `c1a5466fe2f767931dade6acd9141e65b44b0a5c`).

| Model / Split | Macro F1 | Accuracy | Invalid | p95 Latency (Kaggle GPU) | Notes |
|---|---:|---:|---:|---:|---|
| TF-IDF + LogReg (`old_test`, 60) | **0.610** (`0.610260`) | — | — | — | Lexical baseline |
| Base `Qwen/Qwen3-0.6B` (`old_test`, 60) | **0.133** (`0.132601`) | **0.267** (`0.266667`) | 0 | 109.983 ms | Predicted `documents` on 59/60 queries (`both` on 1) |
| LoRA v1, 3 ep (`val_old`, 100 template) | **0.960** | **0.960** | 0 | 230.164 ms | Template-only validation (`sql→refuse` 2, `both→refuse` 1, `refuse→documents` 1) |
| LoRA v1, 3 ep (`old_test`, 60) | **0.899** (`0.899485`) | **0.900** (`0.900000`) | 0 | 228.862 ms | 150 steps, `73.32s` train runtime, `train_loss=0.0845` |

### Run 1 Overfitting Evidence (Epoch 1 → 3)

| Epoch | Training Loss | Validation Loss | Entropy | Mean Token Accuracy | Num Tokens |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.002637 | **0.025362** | 0.027971 | **0.988782** | 57,564 |
| 2 | 0.000043 | 0.040417 | 0.035947 | 0.985119 | 115,128 |
| 3 | 0.000039 | 0.043828 | 0.028331 | 0.979167 | 172,692 |

Training loss collapsed ~68× from epoch 1 to epoch 3 while validation loss **increased 1.73×** and mean token accuracy dropped (`0.9888 → 0.9792`). That textbook overfitting is why Run 2 compares epochs 1, 2, and 3 on validation macro F1 instead of blindly saving epoch 3.

### Run 1 Test Errors (6 / 60 wrong)

| Question | True | Predicted |
|---|---|---|
| Which of Biocon or Lupin spent more on R&D in rupees during FY23? | `sql` | `refuse` |
| Did Britannia's margin exceed 15% in FY24? | `sql` | `refuse` |
| Did Biocon's R&D spend match the ambitions described in its letter to shareholders? | `both` | `refuse` |
| How large was Lupin's one-time charge and what was it for? | `both` | `sql` |
| Colgate India profit trend with the company's own justification | `both` | `documents` |
| Translate hello into French. | `refuse` | `documents` |

Half of Run 1's errors (**3 of 6**) were false `refuse` predictions on answerable `sql`/`both` questions — directly motivating the confidence-fallback experiment (Fix 6), plus varied training data (Fix 1) and varied validation (Fix 3).

---

## Run 1 vs Run 2 (Improvement Comparison)

Only actually measured numbers are filled in. Run 2 cells stay `TBD` until the updated Kaggle notebook runs (including any runs that get worse).

| Metric / Experiment | Run 1 (v1, template data, 3 ep) | Run 2 (v2, +240 varied, best ep) | Delta | Status |
|---|---:|---:|---:|---|
| TF-IDF macro F1 (`old_test`, 60) | 0.610260 | TBD | TBD | Re-run on v1 & v2 data |
| TF-IDF macro F1 (`val_varied` / `test_fresh`) | — | TBD | TBD | Fair baseline on new sets |
| Base `Qwen/Qwen3-0.6B` (`old_test`, 60) | 0.132601 | TBD | TBD | Re-score on same splits |
| LoRA v1 macro F1 (`val_old`, 100 template) | 0.960 | — | — | Old template-only val |
| LoRA v1 macro F1 (`val_varied`, 100 varied) | TBD (re-score) | — | — | Fair before/after baseline |
| LoRA v1 macro F1 (`old_test`, 60) | 0.899485 (acc 0.900) | — | — | Live adapter (`AmarKP/query-router-lora`) |
| LoRA v1 macro F1 (`test_fresh`, 100+ manual) | TBD (re-score) | — | — | After `test_fresh.jsonl` is written |
| LoRA v2 — Epoch 1 (`val_varied` / `val_combined`) | — | TBD | TBD | Validation-only selection |
| LoRA v2 — Epoch 2 (`val_varied` / `val_combined`) | — | TBD | TBD | Validation-only selection |
| LoRA v2 — Epoch 3 (`val_varied` / `val_combined`) | — | TBD | TBD | Validation-only selection |
| LoRA v2 — Confidence threshold sweep (val only) | — | TBD | TBD | Leave off if it doesn't help |
| LoRA v2 — Winner (`old_test`, 60) | 0.899485 | TBD | TBD | Read once after selection |
| LoRA v2 — Winner (`test_fresh`, 100+ manual) | TBD | TBD | TBD | Real out-of-distribution score |
| LoRA v2 — p95 latency (Kaggle GPU) | 228.862 ms | TBD | TBD | Same eval harness |
| Modal CPU cold start (live, >120s idle) | — | TBD | — | Run `scripts/benchmark.py --cold-start` |
| Modal CPU warm p95 (50 calls) | — | TBD | — | Run `scripts/benchmark.py --runs 50` |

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
