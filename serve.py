"""Serve the router on Modal.  Run: modal deploy serve.py"""
import modal

ADAPTER = "AmarKP/query-router-lora"   # change this (public repo)
BASE = "Qwen/Qwen3-0.6B"
LABELS = ["documents", "sql", "both", "refuse"]
# Must be identical to the training prompt
SYSTEM = ("Route the question. Reply with one word: documents (report text), sql (numbers from tables), "
          "both (numbers and explanation), or refuse (prediction, advice, off-topic, or an action).")

image = modal.Image.debian_slim().pip_install("torch", "transformers", "peft", "accelerate", "fastapi[standard]")
app = modal.App("query-router", image=image)


@app.cls(cpu=2, memory=4096, scaledown_window=120)
class Router:
    @modal.enter()
    def load(self):
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(BASE)
        base = AutoModelForCausalLM.from_pretrained(BASE).to("cpu")
        self.model = PeftModel.from_pretrained(base, ADAPTER).eval()

    @modal.fastapi_endpoint(method="POST")
    def route(self, body: dict):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": str(body["question"])[:500]}]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        x = self.tok(text, return_tensors="pt", add_special_tokens=False).to("cpu")
        y = self.model.generate(**x, max_new_tokens=5, do_sample=False, pad_token_id=self.tok.eos_token_id)
        out = self.tok.decode(y[0, x.input_ids.shape[1]:], skip_special_tokens=True).strip().lower()
        return {"route": next((l for l in LABELS if out.startswith(l)), "refuse")}
