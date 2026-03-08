"""Download text data for pre-training (10% of training mix)."""
import json
import os
from datasets import load_dataset

os.makedirs("data/pretrain_text", exist_ok=True)

print("Downloading Russian Wikipedia...")
ds = load_dataset("wikimedia/wikipedia", "20231101.ru", split="train", streaming=True)
texts = []
total_chars = 0
for i, sample in enumerate(ds):
    texts.append(sample["text"])
    total_chars += len(sample["text"])
    if total_chars > 5_000_000:
        break
    if (i + 1) % 500 == 0:
        print(f"  {i+1} articles, {total_chars/1e6:.1f}M chars")

with open("data/pretrain_text/ru_wiki.jsonl", "w") as f:
    for t in texts:
        f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
print(f"Russian: {len(texts)} articles, {total_chars} chars")

print("\nDownloading English Wikipedia...")
ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
texts = []
total_chars = 0
for i, sample in enumerate(ds):
    texts.append(sample["text"])
    total_chars += len(sample["text"])
    if total_chars > 5_000_000:
        break
    if (i + 1) % 500 == 0:
        print(f"  {i+1} articles, {total_chars/1e6:.1f}M chars")

with open("data/pretrain_text/en_wiki.jsonl", "w") as f:
    for t in texts:
        f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
print(f"English: {len(texts)} articles, {total_chars} chars")

print("\nDone!")
