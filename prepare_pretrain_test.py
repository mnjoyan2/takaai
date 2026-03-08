"""Prepare a 50-hour Russian subset for pre-training test.

Creates:
1. samples.jsonl with 50h of Russian audio samples
2. Tokenizes text data into pretraining_tokens.npy
"""
import json
import os
import numpy as np
import transformers

DATA_DIR = "/root/inworld-tts/data/pretrain_test_50h"
RUSSIAN_DATA = "/root/inworld-tts/data/russian_500k/samples.jsonl"
TEXT_RU = "/root/inworld-tts/data/pretrain_text/ru_wiki.jsonl"
TEXT_EN = "/root/inworld-tts/data/pretrain_text/en_wiki.jsonl"
MODEL_NAME = "meta-llama/Llama-3.2-1B-Instruct"

os.makedirs(DATA_DIR, exist_ok=True)

print("=== Step 1: Select 50h of Russian audio ===")
samples = []
total_duration = 0
target_hours = 50
target_seconds = target_hours * 3600

with open(RUSSIAN_DATA) as f:
    for line in f:
        s = json.loads(line)
        samples.append(s)
        total_duration += s["duration"]
        if total_duration >= target_seconds:
            break

print(f"Selected {len(samples)} samples, {total_duration/3600:.1f} hours")

with open(os.path.join(DATA_DIR, "samples.jsonl"), "w") as f:
    for s in samples:
        f.write(json.dumps(s, ensure_ascii=False) + "\n")

print("=== Step 2: Tokenize text data ===")
tokenizer = transformers.AutoTokenizer.from_pretrained(
    MODEL_NAME, cache_dir="/root/inworld-tts/hf_cache"
)

all_token_ids = []
audio_tokens_estimate = int(total_duration * 50)
text_tokens_target = int(audio_tokens_estimate * 0.1)
print(f"Audio tokens estimate: {audio_tokens_estimate:,}")
print(f"Text tokens target (10%): {text_tokens_target:,}")

for text_file in [TEXT_RU, TEXT_EN]:
    with open(text_file) as f:
        for line in f:
            text = json.loads(line)["text"]
            tokens = tokenizer.encode(text, add_special_tokens=False)
            all_token_ids.extend(tokens)
            if len(all_token_ids) >= text_tokens_target:
                break
    if len(all_token_ids) >= text_tokens_target:
        break

all_token_ids = all_token_ids[:text_tokens_target]
print(f"Collected {len(all_token_ids):,} text tokens")

split_idx = int(len(all_token_ids) * 0.999)
train_tokens = np.array(all_token_ids[:split_idx], dtype=np.int32)
val_tokens = np.array(all_token_ids[split_idx:], dtype=np.int32)

vectorized_dir = os.path.join(DATA_DIR, "vectorized")
os.makedirs(vectorized_dir, exist_ok=True)

train_path = os.path.join(vectorized_dir, "train_pretraining_tokens.npy")
val_path = os.path.join(vectorized_dir, "val_pretraining_tokens.npy")

train_mm = np.memmap(train_path, dtype=np.int32, mode="w+", shape=train_tokens.shape)
train_mm[:] = train_tokens
train_mm.flush()

val_mm = np.memmap(val_path, dtype=np.int32, mode="w+", shape=val_tokens.shape)
val_mm[:] = val_tokens
val_mm.flush()

print(f"Saved train tokens: {len(train_tokens):,} to {train_path}")
print(f"Saved val tokens: {len(val_tokens):,} to {val_path}")

print("\n=== Summary ===")
print(f"Audio: {total_duration/3600:.1f}h ({len(samples)} samples)")
print(f"Text: {len(all_token_ids):,} tokens (10% of audio)")
print(f"Data dir: {DATA_DIR}")
print(f"Vectorized dir: {vectorized_dir}")
print(f"\nNext step: vectorize the audio using data_vectorizer.py")
print(f"  uv run python tools/data/data_vectorizer.py \\")
print(f"    --dataset_path={DATA_DIR} \\")
print(f"    --output_dir={vectorized_dir} \\")
print(f"    --codec_model_path=./codec/xcodec2/ckpt/epoch=4-step=1400000.ckpt")
