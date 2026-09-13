"""
Serves the LoRA-fine-tuned Nuer<->English model on Modal.

Loads the base model once (kept warm via a class + @modal.enter), applies
the LoRA adapter saved by train_nuer_lora.py, and exposes both a
Python method (callable via .remote()) and an HTTP endpoint.

DEPLOY:
    modal deploy serve_nuer_lora.py

After deploying, Modal prints a URL like:
    https://<your-workspace>--nuer-lora-serve-nuertranslator-web.modal.run

Call it with:
    curl -X POST <url> -H "Content-Type: application/json" \
        -d '{"text": "Hello, how are you?", "direction": "en2nuer"}'
"""

import modal

app = modal.App("nuer-lora-serve")

MODEL_ID = "dayomtechnologies/MT_Nuer_to_English_Bidirectional"
ADAPTER_DIR = "/outputs/lora_adapter"  # written by train_nuer_lora.py

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.4.0",
        "transformers==4.44.2",
        "peft==0.12.0",
        "accelerate==0.33.0",
        "sentencepiece==0.2.0",
        "fastapi[standard]==0.115.4",
    )
)

model_cache_vol = modal.Volume.from_name("nuer-lora-hf-cache", create_if_missing=True)
output_vol = modal.Volume.from_name("nuer-lora-outputs", create_if_missing=True)

CACHE_DIR = "/cache"
OUTPUT_DIR = "/outputs"

LANG_CODES = {
    "en2nuer": ("eng_Latn", "nus_Latn"),
    "nuer2en": ("nus_Latn", "eng_Latn"),
}


@app.cls(
    image=image,
    gpu="A10G",
    volumes={CACHE_DIR: model_cache_vol, OUTPUT_DIR: output_vol},
    scaledown_window=60 * 5,  # keep warm 5 min after last request
)
class NuerTranslator:
    @modal.enter()
    def load(self):
        import os

        import torch
        from peft import PeftModel
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        os.environ.setdefault("HF_HOME", CACHE_DIR)

        print("Loading base model...")
        base_model = AutoModelForSeq2SeqLM.from_pretrained(
            MODEL_ID, cache_dir=CACHE_DIR, torch_dtype=torch.bfloat16
        )

        print(f"Loading LoRA adapter from {ADAPTER_DIR} ...")
        self.model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
        self.model.eval()
        self.model.to("cuda")

        # Tokenizer was saved alongside the adapter in train_nuer_lora.py
        self.tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)
        print("Ready.")

    def _translate(self, text: str, direction: str, max_length: int = 128) -> str:
        import torch

        if direction not in LANG_CODES:
            raise ValueError(f"direction must be one of {list(LANG_CODES)}")
        src_lang, tgt_lang = LANG_CODES[direction]

        self.tokenizer.src_lang = src_lang
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length).to("cuda")

        forced_bos_token_id = self.tokenizer.convert_tokens_to_ids(tgt_lang)

        with torch.no_grad():
            generated = self.model.generate(
                **inputs,
                forced_bos_token_id=forced_bos_token_id,
                max_length=max_length,
                num_beams=5,
            )

        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)[0]

    @modal.method()
    def translate(self, text: str, direction: str = "en2nuer") -> str:
        return self._translate(text, direction)

    @modal.fastapi_endpoint(method="POST")
    def web(self, item: dict):
        text = item.get("text", "")
        direction = item.get("direction", "en2nuer")
        if not text:
            return {"error": "missing 'text'"}
        try:
            result = self._translate(text, direction)
        except ValueError as e:
            return {"error": str(e)}
        return {"input": text, "direction": direction, "translation": result}