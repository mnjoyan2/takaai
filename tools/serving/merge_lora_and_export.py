"""Merge LoRA adapters into base model and export for inference."""

import os
import sys
import json
import shutil

import peft
import torch
import transformers
from absl import logging

logging.set_verbosity(logging.INFO)

EXPERIMENT_DIR = sys.argv[1] if len(sys.argv) > 1 else "/root/inworld-tts/experiments/russian_test_v1"
CHECKPOINT_NAME = sys.argv[2] if len(sys.argv) > 2 else "final_model.pt"
OUTPUT_DIR = os.path.join(EXPERIMENT_DIR, "serving")

config_path = os.path.join(EXPERIMENT_DIR, "training_config.json")
with open(config_path) as f:
    config = json.load(f)

model_name = config["modeling"]["parameters"]["model_name"]
vocab_size = config["vocab_size"]
lora_config_data = config.get("lora")

logging.info(f"Loading base model: {model_name}")
base_model = transformers.AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map="cpu",
)
base_model.resize_token_embeddings(vocab_size)

checkpoint_path = os.path.join(EXPERIMENT_DIR, CHECKPOINT_NAME)
logging.info(f"Loading checkpoint: {checkpoint_path}")
checkpoint = torch.load(checkpoint_path, weights_only=False, map_location="cpu")
model_state = checkpoint.get("model", checkpoint)

if lora_config_data:
    logging.info("Applying LoRA config via peft library...")

    target_modules = lora_config_data.get("target_modules", [])
    if not target_modules:
        target_modules = list({
            name.split(".")[-1]
            for name, mod in base_model.named_modules()
            if isinstance(mod, torch.nn.Linear)
        })
        logging.info("Auto-detected target modules: %s", target_modules)

    peft_config = peft.LoraConfig(
        task_type=lora_config_data.get("task_type", "CAUSAL_LM"),
        r=lora_config_data["r"],
        lora_alpha=lora_config_data["lora_alpha"],
        target_modules=target_modules,
        lora_dropout=lora_config_data.get("lora_dropout", 0.0),
        bias=lora_config_data.get("bias", "none"),
    )
    peft_model = peft.get_peft_model(base_model, peft_config)

    lora_and_trainable_keys = {
        k for k in model_state
        if "lora_" in k or "embed_tokens" in k or "lm_head" in k
    }
    filtered_state = {k: v for k, v in model_state.items() if k in lora_and_trainable_keys}

    peft_keys = set(peft_model.state_dict().keys())
    loadable = {k: v for k, v in filtered_state.items() if k in peft_keys}

    logging.info(
        "Loading %d LoRA/trainable keys from checkpoint (skipped %d quantized base keys)",
        len(loadable), len(model_state) - len(loadable),
    )

    incompatible = peft_model.load_state_dict(loadable, strict=False)
    missing_lora = [k for k in incompatible.missing_keys if "lora" in k]
    if missing_lora:
        logging.error("Missing LoRA keys! First 5: %s", missing_lora[:5])
    else:
        logging.info("All LoRA keys loaded successfully.")

    logging.info("Merging LoRA adapters into base model via merge_and_unload()...")
    merged_model = peft_model.merge_and_unload()
else:
    logging.info("No LoRA config found, loading weights directly.")
    merged_model = base_model
    merged_model.load_state_dict(model_state, strict=False)

os.makedirs(OUTPUT_DIR, exist_ok=True)

logging.info(f"Saving merged model to: {OUTPUT_DIR}")
merged_model.save_pretrained(OUTPUT_DIR)

tokenizer_files = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                    "added_tokens.json", "vocab.json", "merges.txt", "chat_template.jinja"]
for f in tokenizer_files:
    src = os.path.join(EXPERIMENT_DIR, f)
    if os.path.exists(src):
        shutil.copy2(src, os.path.join(OUTPUT_DIR, f))

shutil.copy2(config_path, os.path.join(OUTPUT_DIR, "training_config.json"))

logging.info("Done!")
