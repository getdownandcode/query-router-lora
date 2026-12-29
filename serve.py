"""Serve the query router on Modal CPU.

Run locally to deploy (only when ready): modal deploy serve.py
"""
from __future__ import annotations

import logging
import os
import modal

from prompts import (
    ADAPTER_V1,
    BASE_MODEL,
    LABEL_FIRST_TOKEN_IDS,
    LABELS,
    apply_confidence_threshold,
    build_messages,
    confidence_for_route,
    label_probs_from_logits,
    parse_label,
    validate_question,
)

logger = logging.getLogger("query_router")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# Override here only when deploying a new validated adapter (do NOT overwrite v1 on HF).
ADAPTER = ADAPTER_V1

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

image = (
    modal.Image.debian_slim()
    .pip_install("torch", "transformers", "peft", "accelerate", "fastapi[standard]")
    .add_local_python_source("prompts")
)
app = modal.App("query-router", image=image)


@app.cls(cpu=2, memory=4096, scaledown_window=120)
class Router:
    @modal.enter()
    def load(self):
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
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL).to("cpu")
        self.model = PeftModel.from_pretrained(base, ADAPTER).eval()
        logger.info("Loaded base=%s adapter=%s threshold=%s", BASE_MODEL, ADAPTER, self.confidence_threshold)

    @modal.fastapi_endpoint(method="POST")
    def route(self, body: dict):
        import torch
        from fastapi.responses import JSONResponse

        question, err = validate_question(body)
        if err is not None:
            return JSONResponse(status_code=400, content={"error": err})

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
