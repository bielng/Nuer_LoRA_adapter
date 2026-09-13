# Nuer ↔ English LoRA Fine-Tuning (Modal)

LoRA fine-tuning, serving, and testing pipeline for a bidirectional
Nuer ↔ English translation model, built on top of
[`dayomtechnologies/MT_Nuer_to_English_Bidirectional`](https://huggingface.co/dayomtechnologies/MT_Nuer_to_English_Bidirectional)
(an NLLB-200-distilled-600M checkpoint) and trained on
[`dayomtechnologies/nuer_high_quality_pairs`](https://huggingface.co/datasets/dayomtechnologies/nuer_high_quality_pairs).

All heavy compute runs on [Modal](https://modal.com) — no local GPU required.

## Files

| File | Purpose |
|---|---|
| `train_nuer_lora.py` | Fine-tunes the base model with a LoRA adapter, in both `en→nus` and `nus→en` directions. Saves the adapter to a Modal Volume (optionally pushes to the Hugging Face Hub). |
| `serve_nuer_lora.py` | Loads the base model + LoRA adapter and exposes a warm, callable translation endpoint (Python `.remote()` method and an HTTP endpoint). |
| `test_nuer_lora.py` | Ephemeral smoke test — spins up the serving class without deploying, runs a handful of example translations. |

## Prerequisites

```bash
pip install modal
modal setup   # authenticates this machine with Modal
```

Optional — only needed if you want the trained adapter pushed to the Hugging Face Hub:

```bash
modal secret create huggingface-secret HF_TOKEN=hf_xxx
export HF_TOKEN=hf_xxx   # set locally before using --push-to-hub
```

## 1. Train

```bash
modal run train_nuer_lora.py
```

Override defaults as needed:

```bash
modal run train_nuer_lora.py --epochs 5 --lr 2e-4
modal run train_nuer_lora.py --push-to-hub --hub-repo-id you/nuer-lora
```

**What it does:**
- Downloads `english_nuer_pairs.json` from the dataset repo.
- Filters out empty/placeholder rows (e.g. `"nuër transcription nëëdëd"`, `"example needed"`).
- Builds training examples in **both** directions (`eng_Latn→nus_Latn` and `nus_Latn→eng_Latn`) since the source data is just paired sentences.
- Applies a LoRA adapter (`r=16`, `alpha=32`, targeting `q_proj/k_proj/v_proj/out_proj/fc1/fc2`) to the base seq2seq model.
- Trains with `Seq2SeqTrainer`, evaluating/saving each epoch, keeping the best checkpoint by eval loss.
- Saves the adapter + tokenizer to `/outputs/lora_adapter` on the `nuer-lora-outputs` Modal Volume.

Key default hyperparameters (all overridable as CLI flags):

| Param | Default |
|---|---|
| `epochs` | 3 |
| `lr` | 1e-4 |
| `batch_size` | 8 |
| `grad_accum` | 2 |
| `lora_r` / `lora_alpha` / `lora_dropout` | 16 / 32 / 0.05 |
| `max_length` | 128 |
| `val_split` | 0.1 |

Download the trained adapter locally when done:

```bash
modal volume get nuer-lora-outputs lora_adapter ./nuer_lora_adapter
```

## 2. Test (no deploy needed)

```bash
modal run test_nuer_lora.py
modal run test_nuer_lora.py --text "Good morning" --direction en2nuer
```

Runs the `NuerTranslator` class ephemerally, straight off the adapter already saved in the Modal Volume. With no `--text`, it runs a small built-in smoke-test set (greetings, basic questions).

## 3. Deploy for serving

```bash
modal deploy serve_nuer_lora.py
```

This prints a persistent HTTPS URL, e.g.:

```
https://<your-workspace>--nuer-lora-serve-nuertranslator-web.modal.run
```

Call it:

```bash
curl -X POST <url> \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello, how are you?", "direction": "en2nuer"}'
```

`direction` is one of `en2nuer` or `nuer2en`. Response:

```json
{"input": "Hello, how are you?", "direction": "en2nuer", "translation": "..."}
```

The model class stays warm for 5 minutes after the last request (`scaledown_window`) to avoid cold starts on bursty traffic, and runs on an A10G GPU.

## Infrastructure notes

- Two Modal Volumes are shared across all three scripts:
  - `nuer-lora-hf-cache` — caches the ~2.4 GB base model download.
  - `nuer-lora-outputs` — stores the trained LoRA adapter + tokenizer.
- Pinned dependency versions: `torch==2.4.0`, `transformers==4.44.2`, `peft==0.12.0`, `accelerate==0.33.0`.
- Language codes follow NLLB convention: `eng_Latn` (English), `nus_Latn` (Nuer).
