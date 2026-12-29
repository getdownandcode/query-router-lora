"""Serve the query router on Modal CPU.

Run locally to deploy (only when ready): modal deploy serve.py
"""
from __future__ import annotations

import hashlib
import logging
import math
import os
import modal

from prompts import (
    ADAPTER_V2,
    BASE_MODEL,
    LABEL_FIRST_TOKEN_IDS,
    LABELS,
    SlidingWindowLimiter,
    apply_confidence_threshold,
    build_messages,
    check_api_key,
    confidence_for_route,
    label_probs_from_logits,
    parse_label,
    validate_question,
)

logger = logging.getLogger("query_router")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# Serve validated v2 adapter (Epoch 3) from its dedicated repo; live v1 repo stays untouched.
ADAPTER = ADAPTER_V2

# Leave disabled (None) until validation macro F1 proves a threshold actually helps.
DEFAULT_CONFIDENCE_THRESHOLD: float | None = None


def _read_confidence_threshold() -> float | None:
    raw = os.environ.get("CONFIDENCE_THRESHOLD", "").strip()
    if not raw:
        return DEFAULT_CONFIDENCE_THRESHOLD
    val = float(raw)
    if not 0.0 <= val <= 1.0:
        raise ValueError(f"CONFIDENCE_THRESHOLD must be in [0, 1], got {val}")
    return val

# Modal secret holding ROUTER_API_KEY (create once via: modal secret create query-router-auth ROUTER_API_KEY=...)
AUTH_SECRET_NAME = "query-router-auth"
RATE_LIMIT_MAX_REQUESTS = 30
RATE_LIMIT_WINDOW_SECONDS = 60.0

image = (
    modal.Image.debian_slim()
    .pip_install("torch", "transformers", "peft", "accelerate", "fastapi[standard]")
    .add_local_python_source("prompts")
)
app = modal.App("query-router", image=image)

with image.imports():
    import fastapi
    from fastapi.responses import JSONResponse
    from starlette.concurrency import run_in_threadpool


# max_containers=1 keeps the in-memory sliding-window rate limit exact across all requests.
# Tradeoff: limits horizontal scaling and resets on container cold start (use modal.Dict/Redis to scale out).
@app.cls(
    cpu=2,
    memory=4096,
    scaledown_window=120,
    max_containers=1,
    secrets=[modal.Secret.from_name(AUTH_SECRET_NAME, required_keys=["ROUTER_API_KEY"])],
)
class Router:
    @modal.enter()
    def load(self):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(BASE_MODEL)
        # Verify the 4 labels still start with the expected distinct Qwen3 token IDs.
        # Note: "refuse" is 2 tokens ([1097, 810]); full decoded text is still checked by parse_label.
        runtime_first_ids = {
            label: self.tok.encode(label, add_special_tokens=False)[0] for label in LABELS
        }
        if len(set(runtime_first_ids.values())) != len(LABELS):
            raise RuntimeError(f"Label first tokens are not distinct: {runtime_first_ids}")
        if runtime_first_ids != LABEL_FIRST_TOKEN_IDS:
            logger.warning(
                "Runtime first-token IDs %s differ from constants %s; using runtime IDs.",
                runtime_first_ids,
                LABEL_FIRST_TOKEN_IDS,
            )
        self.label_token_ids = runtime_first_ids

        self.confidence_threshold = _read_confidence_threshold()
        self.expected_api_key = os.environ.get("ROUTER_API_KEY", "").strip()
        self.limiter = SlidingWindowLimiter(
            max_requests=int(os.environ.get("RATE_LIMIT_MAX_REQUESTS", RATE_LIMIT_MAX_REQUESTS)),
            window_seconds=float(os.environ.get("RATE_LIMIT_WINDOW_SECONDS", RATE_LIMIT_WINDOW_SECONDS)),
        )
        # Explicitly use float32 to match Kaggle eval and avoid slow emulated bfloat16 on CPU
        # (transformers v5 defaults to dtype="auto" and Qwen3-0.6B config specifies bfloat16).
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32).to("cpu")
        self.model = PeftModel.from_pretrained(base, ADAPTER).eval()
        logger.info(
            "Loaded base=%s adapter=%s threshold=%s rate_limit=%d/%ss",
            BASE_MODEL,
            ADAPTER,
            self.confidence_threshold,
            self.limiter.max_requests,
            self.limiter.window_seconds,
        )

    def _infer(self, question: str) -> dict:
        import torch

        msgs = build_messages(question)
        text = self.tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.tok(text, return_tensors="pt", add_special_tokens=False).to("cpu")
        with torch.no_grad():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=5,
                do_sample=False,
                pad_token_id=self.tok.eos_token_id,
                return_dict_in_generate=True,
                output_scores=True,
            )
        raw_out = self.tok.decode(
            generated.sequences[0, inputs.input_ids.shape[1]:],
            skip_special_tokens=True,
        ).strip()
        raw_label = parse_label(raw_out)
        if raw_label == "invalid":
            logger.warning("Invalid model output %r for question_len=%d", raw_out, len(question))

        step0_logits = generated.scores[0][0].detach().float().cpu().tolist()
        probs = label_probs_from_logits(step0_logits, token_ids=self.label_token_ids)
        confidence = confidence_for_route(raw_label, probs)
        final_route, fallback_applied = apply_confidence_threshold(
            raw_label, confidence, self.confidence_threshold
        )
        return {
            "route": final_route,
            "confidence": round(confidence, 4) if confidence is not None else None,
            "probs": {k: round(v, 4) for k, v in probs.items()},
            "fallback_applied": fallback_applied,
        }

    @modal.fastapi_endpoint(method="POST")
    async def route(self, request: fastapi.Request):
        ok, status_code, auth_err = check_api_key(
            self.expected_api_key,
            request.headers.get("x-api-key"),
            request.headers.get("authorization"),
        )
        if not ok:
            logger.warning("Auth rejected status=%d reason=%s", status_code, auth_err)
            return JSONResponse(status_code=status_code, content={"error": auth_err})

        # Key buckets by a SHA-256 prefix of the authenticated API key (avoids spoofable IP headers).
        key_id = hashlib.sha256(self.expected_api_key.encode("utf-8")).hexdigest()[:16]
        allowed, retry_after = self.limiter.allow(key_id)
        if not allowed:
            retry_header = str(max(1, math.ceil(retry_after)))
            logger.warning("Rate limit hit for key_id=%s retry_after=%s", key_id, retry_header)
            return JSONResponse(
                status_code=429,
                content={"error": "Rate limit exceeded"},
                headers={"Retry-After": retry_header},
            )

        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": "Request body must be valid JSON"})

        question, err = validate_question(body)
        if err is not None:
            return JSONResponse(status_code=400, content={"error": err})

        return await run_in_threadpool(self._infer, question)
