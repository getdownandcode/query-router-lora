"""Automated checks for prompt parity, data hygiene, auth/rate limits, confidence, and benchmark."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import random
import re
import sys

import httpx
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import benchmark
import prompts

DATA_DIR = REPO / "data"


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        obj = json.loads(line)
        assert "question" in obj and "label" in obj, f"{path}:{i} missing keys"
        assert obj["label"] in prompts.LABELS, f"{path}:{i} bad label {obj['label']!r}"
        assert isinstance(obj["question"], str) and obj["question"].strip(), f"{path}:{i} blank question"
        rows.append(obj)
    return rows


def _notebook_code() -> str:
    nb = json.loads((REPO / "router_finetune.ipynb").read_text(encoding="utf-8"))
    return "\n\n".join(
        "".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code"
    )


def _notebook_assigned_value(name: str):
    nb = json.loads((REPO / "router_finetune.ipynb").read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "\n".join(
            line for line in "".join(cell["source"]).splitlines() if not line.lstrip().startswith(("!", "%"))
        )
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == name:
                        return ast.literal_eval(node.value)
    raise AssertionError(f"Variable {name!r} not found in router_finetune.ipynb")


def test_prompt_parity_between_prompts_py_and_notebook():
    code = _notebook_code()
    assert _notebook_assigned_value("LABELS") == prompts.LABELS
    assert _notebook_assigned_value("SYSTEM") == prompts.SYSTEM
    assert "enable_thinking=False" in code
    assert "add_generation_prompt=True" in code


def test_notebook_targets_v2_adapter_and_push_disabled():
    code = _notebook_code()
    assert 'HF_REPO = "AmarKP/query-router-lora-v2"' in code
    assert "PUSH_TO_HUB = False" in code
    assert 'push_to_hub("AmarKP/query-router-lora"' not in code


def test_serve_py_safety_settings():
    src = (REPO / "serve.py").read_text(encoding="utf-8")
    assert "max_containers=1" in src
    assert 'AUTH_SECRET_NAME = "query-router-auth"' in src
    assert 'required_keys=["ROUTER_API_KEY"]' in src
    assert "DEFAULT_CONFIDENCE_THRESHOLD: float | None = None" in src
    assert "add_local_python_source(\"prompts\")" in src
    assert "with image.imports():" in src


def test_data_counts_and_zero_exact_overlap():
    nb = json.loads((REPO / "router_finetune.ipynb").read_text(encoding="utf-8"))
    # Extract old_train / val_old / old_test from notebook data cells safely
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    template_cell = next(c for c in code_cells if "companies =" in c and "def make(" in c)
    test_cell = next(c for c in code_cells if "old_test_rows =" in c)
    train_varied = _load_jsonl(DATA_DIR / "train_varied.jsonl")
    val_varied = _load_jsonl(DATA_DIR / "val_varied.jsonl")
    test_fresh = _load_jsonl(DATA_DIR / "test_fresh.jsonl")

    import types
    ns: dict = {
        "random": random,
        "re": re,
        "set_seed": lambda _seed: None,
        "pd": types.SimpleNamespace(
            DataFrame=lambda *a, **kw: "",
            Series=lambda *a, **kw: types.SimpleNamespace(
                value_counts=lambda: types.SimpleNamespace(to_dict=lambda: {})
            ),
        ),
        "TRAIN_SET_MODE": "combined",
        "train_varied_rows": [(r["question"], r["label"]) for r in train_varied],
        "val_varied_rows": [(r["question"], r["label"]) for r in val_varied],
        "test_fresh_rows": [(r["question"], r["label"]) for r in test_fresh],
    }
    exec(template_cell, ns)
    exec(test_cell, ns)

    old_train = [_norm(q) for q, _ in ns["old_train_rows"]]
    val_old = [_norm(q) for q, _ in ns["val_old_rows"]]
    old_test = [_norm(q) for q, _ in ns["old_test_rows"]]

    assert len(train_varied) == 240
    assert len(val_varied) == 100
    for label in prompts.LABELS:
        assert sum(1 for r in train_varied if r["label"] == label) == 60
        assert sum(1 for r in val_varied if r["label"] == label) == 25

    tv = [_norm(r["question"]) for r in train_varied]
    vv = [_norm(r["question"]) for r in val_varied]
    tf = [_norm(r["question"]) for r in test_fresh]

    assert len(tv) == len(set(tv)), "Duplicate inside train_varied.jsonl"
    assert len(vv) == len(set(vv)), "Duplicate inside val_varied.jsonl"
    if tf:
        assert len(tf) == len(set(tf)), "Duplicate inside test_fresh.jsonl"

    all_train = set(old_train) | set(tv)
    assert not (all_train & set(val_old))
    assert not (all_train & set(vv))
    assert not (all_train & set(old_test))
    assert not (all_train & set(tf))
    assert not (set(tv) & set(vv))


def test_parse_label_strict_no_silent_refuse():
    assert prompts.parse_label("documents") == "documents"
    assert prompts.parse_label("  SQL. ") == "sql"
    assert prompts.parse_label("Both\nexplanation") == "both"
    assert prompts.parse_label("refuse!") == "refuse"
    # Words sharing prefixes with valid labels must NOT pass
    for bad in ("refusal", "refused", "refund", "reject", "bothy", "sqlize", "documents123", "", "   ", "hello", "**sql**"):
        assert prompts.parse_label(bad) == "invalid", f"Expected invalid for {bad!r}"


def test_validate_question():
    assert prompts.validate_question({"question": "  hello  "}) == ("hello", None)
    assert prompts.validate_question({"question": "x" * 600})[0] == "x" * prompts.MAX_QUESTION_CHARS
    for bad in (None, [], {}, {"question": ""}, {"question": "   "}, {"question": 123}):
        q, err = prompts.validate_question(bad)
        assert q is None and err


def test_confidence_and_threshold_behavior():
    # Build synthetic vocab-sized logits matching Qwen3-0.6B first tokens
    logits = [0.0] * (max(prompts.LABEL_FIRST_TOKEN_IDS.values()) + 10)
    logits[prompts.LABEL_FIRST_TOKEN_IDS["documents"]] = 2.0
    logits[prompts.LABEL_FIRST_TOKEN_IDS["sql"]] = 1.8
    logits[prompts.LABEL_FIRST_TOKEN_IDS["both"]] = 0.0
    logits[prompts.LABEL_FIRST_TOKEN_IDS["refuse"]] = -5.0

    probs = prompts.label_probs_from_logits(logits)
    assert abs(sum(probs.values()) - 1.0) < 1e-9
    conf = prompts.confidence_for_route("documents", probs)
    assert conf is not None and 0.4 < conf < 0.6
    assert prompts.confidence_for_route("invalid", probs) is None

    # Disabled threshold changes nothing
    assert prompts.apply_confidence_threshold("documents", conf, None) == ("documents", False)
    # Low-confidence answerable routes escalate to "both"
    assert prompts.apply_confidence_threshold("documents", conf, 0.70) == ("both", True)
    assert prompts.apply_confidence_threshold("sql", conf, 0.70) == ("both", True)
    # High-confidence answerable routes stay put
    assert prompts.apply_confidence_threshold("documents", conf, 0.40) == ("documents", False)
    # Refuse and invalid NEVER escalate to "both"
    assert prompts.apply_confidence_threshold("refuse", 0.10, 0.99) == ("refuse", False)
    assert prompts.apply_confidence_threshold("invalid", None, 0.99) == ("invalid", False)

    with pytest.raises(ValueError):
        prompts.label_probs_from_logits([0.0, 1.0])


def test_check_api_key():
    assert prompts.check_api_key("", "abc", None) == (False, 500, "Server auth secret is not configured")
    assert prompts.check_api_key("secret", None, None)[1] == 401
    assert prompts.check_api_key("secret", "wrong", None)[1] == 401
    assert prompts.check_api_key("secret", "secret", None) == (True, 200, "")
    assert prompts.check_api_key("secret", None, "Bearer secret") == (True, 200, "")
    assert prompts.check_api_key("secret", None, "bearer wrong")[1] == 401
    assert prompts.check_api_key("secret", "café", None)[1] == 401


def test_sliding_window_limiter():
    limiter = prompts.SlidingWindowLimiter(max_requests=2, window_seconds=10.0)
    assert limiter.allow("k1", now=0.0) == (True, 0.0)
    assert limiter.allow("k1", now=1.0) == (True, 0.0)
    allowed, retry_after = limiter.allow("k1", now=2.0)
    assert not allowed and retry_after == pytest.approx(8.0)
    # Different key is isolated
    assert limiter.allow("k2", now=2.0) == (True, 0.0)
    # Oldest request expires at t=10.0
    assert limiter.allow("k1", now=10.0) == (True, 0.0)


def test_benchmark_helpers_and_mock_transport():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 2:
            return httpx.Response(200, json={"route": "invalid", "confidence": None})
        if len(calls) == 3:
            return httpx.Response(429, json={"error": "Rate limit exceeded"})
        return httpx.Response(200, json={"route": "sql", "confidence": 0.91})

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        res = benchmark.run_benchmark(
            client=client,
            url="https://example.test/route",
            runs=4,
            warmup=0,
            measure_cold_start=True,
            api_key="test-key-never-stored",
        )

    assert "test-key-never-stored" not in json.dumps(res)
    assert res["cold_start"]["status_code"] == 200
    assert res["invalid_count"] == 1
    assert res["status_counts"]["429"] == 1
    assert res["status_counts"]["200"] == 3
    assert res["summary"]["count"] == 3
    assert calls[0].headers["x-api-key"] == "test-key-never-stored"


def test_benchmark_strips_api_key_on_cross_origin_redirect():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.headers.get("x-api-key")))
        if request.url.host == "a.example":
            return httpx.Response(307, headers={"Location": "https://b.example/route"})
        return httpx.Response(200, json={"route": "sql", "confidence": 0.9})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = benchmark.run_benchmark(
            client=client,
            url="https://a.example/route",
            runs=1,
            warmup=0,
            api_key="super-secret",
        )

    assert res["summary"]["count"] == 1
    assert seen == [
        ("https://a.example/route", "super-secret"),
        ("https://b.example/route", None),
    ]
