"""
LoRA fine-tuning of dayomtechnologies/MT_Nuer_to_English_Bidirectional
on dayomtechnologies/nuer_high_quality_pairs, run on Modal.

The base model is an NLLB-200-distilled-600M checkpoint (loaded with the
M2M100/NLLB seq2seq classes) already using the language codes
"eng_Latn" and "nus_Latn". We fine-tune it in BOTH directions
(English -> Nuer and Nuer -> English) since the dataset gives pairs, not
a single direction.

SETUP (run these once, locally, before launching):
    pip install modal
    modal setup                     # authenticate this machine with Modal
    modal secret create huggingface-secret HF_TOKEN=hf_xxx   # optional,
        only needed if you want the trained adapter pushed to the Hub.
        If you skip this, the adapter is just saved to a Modal Volume
        and you download it with `modal volume get` at the end.

RUN:
    modal run train_nuer_lora.py
    modal run train_nuer_lora.py --epochs 5 --lr 2e-4          # override defaults
    modal run train_nuer_lora.py --push-to-hub --hub-repo-id you/nuer-lora
"""

import os
import modal

# --------------------------------------------------------------------------
# Modal app / image / volume
# --------------------------------------------------------------------------

app = modal.App("nuer-lora-finetune")

MODEL_ID = "dayomtechnologies/MT_Nuer_to_English_Bidirectional"
DATASET_ID = "dayomtechnologies/nuer_high_quality_pairs"
DATASET_FILE = "english_nuer_pairs.json"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.4.0",
        "transformers==4.44.2",
        "peft==0.12.0",
        "accelerate==0.33.0",
        "datasets==2.20.0",
        "sentencepiece==0.2.0",
        "huggingface_hub==0.24.6",
    )
)

# Persistent storage for the HF cache (avoids re-downloading the 2.4GB
# base model every run) and for the trained LoRA adapter.
model_cache_vol = modal.Volume.from_name("nuer-lora-hf-cache", create_if_missing=True)
output_vol = modal.Volume.from_name("nuer-lora-outputs", create_if_missing=True)

CACHE_DIR = "/cache"
OUTPUT_DIR = "/outputs"


# --------------------------------------------------------------------------
# Training function
# --------------------------------------------------------------------------

@app.function(
    image=image,
    gpu="A10G",
    timeout=60 * 60 * 3,  # 3 hours
    volumes={CACHE_DIR: model_cache_vol, OUTPUT_DIR: output_vol},
)
def train(
    epochs: int = 3,
    lr: float = 1e-4,
    batch_size: int = 8,
    grad_accum: int = 2,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    max_length: int = 128,
    val_split: float = 0.1,
    seed: int = 42,
    push_to_hub: bool = False,
    hub_repo_id: str = "",
    hf_token: str = "",
):
    import json
    import random

    import torch
    from datasets import Dataset
    from huggingface_hub import hf_hub_download
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
    )

    os.environ.setdefault("HF_HOME", CACHE_DIR)
    random.seed(seed)

    # ---------------------------------------------------------------- data
    print(f"Downloading dataset file {DATASET_FILE} from {DATASET_ID} ...")
    local_path = hf_hub_download(
        repo_id=DATASET_ID,
        filename=DATASET_FILE,
        repo_type="dataset",
        cache_dir=CACHE_DIR,
    )
    with open(local_path, "r", encoding="utf-8") as f:
        raw_pairs = json.load(f)

    print(f"Loaded {len(raw_pairs)} raw pairs.")

    examples = []
    for row in raw_pairs:
        eng = (row.get("english") or "").strip()
        nus = (row.get("nus") or "").strip()
        if not eng or not nus:
            continue
        # Skip the placeholder rows that show up in the raw data.
        if "nuër transcription nëëdëd" in nus.lower() or "example needed" in eng.lower():
            continue
        # Train BOTH directions since the model is bidirectional.
        examples.append({"src_lang": "eng_Latn", "tgt_lang": "nus_Latn", "src_text": eng, "tgt_text": nus})
        examples.append({"src_lang": "nus_Latn", "tgt_lang": "eng_Latn", "src_text": nus, "tgt_text": eng})

    random.shuffle(examples)
    print(f"Built {len(examples)} training examples (both directions).")

    dataset = Dataset.from_list(examples)
    split = dataset.train_test_split(test_size=val_split, seed=seed)
    train_ds, eval_ds = split["train"], split["test"]
    print(f"Train: {len(train_ds)}  Eval: {len(eval_ds)}")

    # --------------------------------------------------------------- model
    print(f"Loading base model/tokenizer: {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=CACHE_DIR)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_ID, cache_dir=CACHE_DIR, torch_dtype=torch.bfloat16
    )
    model.config.use_cache = False  # required for gradient checkpointing / training

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ------------------------------------------------------------ tokenize
    def tokenize_example(ex):
        tokenizer.src_lang = ex["src_lang"]
        model_inputs = tokenizer(
            ex["src_text"], max_length=max_length, truncation=True
        )
        tokenizer.tgt_lang = ex["tgt_lang"]
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(ex["tgt_text"], max_length=max_length, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    train_tok = train_ds.map(tokenize_example, remove_columns=train_ds.column_names)
    eval_tok = eval_ds.map(tokenize_example, remove_columns=eval_ds.column_names)

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model, padding=True)

    # -------------------------------------------------------------- train
    run_dir = os.path.join(OUTPUT_DIR, "run")
    os.makedirs(run_dir, exist_ok=True)

    training_args = Seq2SeqTrainingArguments(
        output_dir=run_dir,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=epochs,
        learning_rate=lr,
        warmup_ratio=0.05,
        weight_decay=0.01,
        logging_steps=20,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        bf16=True,
        predict_with_generate=False,
        report_to=[],
        remove_unused_columns=False,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=eval_tok,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    print("Starting training...")
    trainer.train()

    # ------------------------------------------------------------- saving
    adapter_dir = os.path.join(OUTPUT_DIR, "lora_adapter")
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    output_vol.commit()
    print(f"LoRA adapter saved to volume path: {adapter_dir}")

    if push_to_hub:
        if not hub_repo_id:
            raise ValueError("--push-to-hub requires --hub-repo-id to be set")
        if not hf_token:
            raise ValueError(
                "--push-to-hub requires a token. Create a Modal secret "
                "`huggingface-secret` with key HF_TOKEN and pass --hf-token "
                "(the local_entrypoint reads it for you)."
            )
        print(f"Pushing adapter to hub: {hub_repo_id}")
        model.push_to_hub(hub_repo_id, token=hf_token)
        tokenizer.push_to_hub(hub_repo_id, token=hf_token)

    return {"adapter_path": adapter_dir, "train_examples": len(train_ds), "eval_examples": len(eval_ds)}


# --------------------------------------------------------------------------
# Local entrypoint
# --------------------------------------------------------------------------

@app.local_entrypoint()
def main(
    epochs: int = 3,
    lr: float = 1e-4,
    batch_size: int = 8,
    grad_accum: int = 2,
    push_to_hub: bool = False,
    hub_repo_id: str = "",
):
    hf_token = ""
    if push_to_hub:
        # Pull the token from the local environment so it can be forwarded
        # into the remote call. Set it locally with:
        #   export HF_TOKEN=hf_xxx
        hf_token = os.environ.get("HF_TOKEN", "")
        if not hf_token:
            raise SystemExit(
                "Set the HF_TOKEN environment variable locally before "
                "running with --push-to-hub."
            )

    result = train.remote(
        epochs=epochs,
        lr=lr,
        batch_size=batch_size,
        grad_accum=grad_accum,
        push_to_hub=push_to_hub,
        hub_repo_id=hub_repo_id,
        hf_token=hf_token,
    )
    print("Done:", result)
    print(
        "\nTo download the adapter locally, run:\n"
        f"  modal volume get nuer-lora-outputs lora_adapter ./nuer_lora_adapter\n"
    )
