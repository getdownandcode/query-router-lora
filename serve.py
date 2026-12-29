"""Serve the query router on Modal CPU.

Run locally to deploy (only when ready): modal deploy serve.py
"""
from __future__ import annotations

import logging
import modal

from prompts import ADAPTER_V1, BASE_MODEL, build_messages, parse_label, validate_question

logger = logging.getLogger("query_router")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# Override here only when deploying a new validated adapter (do NOT overwrite v1 on HF).
ADAPTER = ADAPTER_V1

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
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL).to("cpu")
        self.model = PeftModel.from_pretrained(base, ADAPTER).eval()
        logger.info("Loaded base=%s adapter=%s", BASE_MODEL, ADAPTER)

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
            )
        raw_out = self.tok.decode(
            generated[0, inputs.input_ids.shape[1]:],
            skip_special_tokens=True,
        ).strip()
        label = parse_label(raw_out)
        if label == "invalid":
            logger.warning("Invalid model output %r for question_len=%d", raw_out, len(question))
        return {"route": label}
