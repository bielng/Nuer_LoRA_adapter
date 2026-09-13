"""
Quick smoke test for the fine-tuned Nuer<->English LoRA model.

Spins up the NuerTranslator class (from serve_nuer_lora.py) as an
ephemeral app — you don't need to `modal deploy` first, this works
straight off the trained adapter in the Modal Volume.

RUN:
    modal run test_nuer_lora.py
    modal run test_nuer_lora.py --text "Good morning" --direction en2nuer
"""

import modal

from serve_nuer_lora import app, NuerTranslator

TEST_PAIRS = [
    ("Hello, how are you?", "en2nuer"),
    ("What is your name?", "en2nuer"),
    ("I am going to the market.", "en2nuer"),
    ("Thank you very much.", "en2nuer"),
]


@app.local_entrypoint()
def main(text: str = "", direction: str = "en2nuer"):
    translator = NuerTranslator()

    if text:
        result = translator.translate.remote(text, direction)
        print(f"\n[{direction}] {text!r}\n  -> {result!r}\n")
        return

    print("Running default smoke test set...\n")
    for sentence, direction in TEST_PAIRS:
        result = translator.translate.remote(sentence, direction)
        print(f"[{direction}] {sentence!r}\n  -> {result!r}\n")