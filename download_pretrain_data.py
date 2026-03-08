"""Download audio data for pre-training: ~500h English + ~500h Russian."""

import os
import subprocess
import sys
import tarfile
import shutil
from pathlib import Path

BASE_DIR = Path("/root/inworld-tts/data")
ENGLISH_DIR = BASE_DIR / "pretrain_english"
RUSSIAN_DIR = BASE_DIR / "pretrain_russian"


def run(cmd, **kwargs):
    print(f"[CMD] {cmd}")
    subprocess.run(cmd, shell=True, check=True, **kwargs)


def download_librispeech():
    """Download LibriSpeech train-clean-100 (100h) and train-clean-360 (360h)."""
    urls = [
        ("https://www.openslr.org/resources/12/train-clean-100.tar.gz", "train-clean-100.tar.gz"),
        ("https://www.openslr.org/resources/12/train-clean-360.tar.gz", "train-clean-360.tar.gz"),
    ]

    for url, filename in urls:
        dest = ENGLISH_DIR / filename
        if dest.exists():
            print(f"[SKIP] {filename} already downloaded")
            continue

        print(f"\n[DOWNLOAD] {filename} from {url}")
        run(f"wget -c -O {dest} {url}")

        print(f"[EXTRACT] {filename}")
        with tarfile.open(dest, "r:gz") as tar:
            tar.extractall(path=ENGLISH_DIR)

        dest.unlink()
        print(f"[DONE] {filename} extracted and archive removed")


def download_common_voice_russian():
    """Download Common Voice Russian using HuggingFace datasets."""
    cv_dir = RUSSIAN_DIR / "common_voice"
    if cv_dir.exists() and any(cv_dir.iterdir()):
        print("[SKIP] Common Voice Russian already downloaded")
        return

    cv_dir.mkdir(parents=True, exist_ok=True)

    print("\n[DOWNLOAD] Common Voice Russian via HuggingFace datasets...")
    script = '''
import os
os.environ["HF_DATASETS_CACHE"] = "/root/inworld-tts/data/pretrain_russian/hf_cache"

from datasets import load_dataset
import soundfile as sf
import json

ds = load_dataset(
    "mozilla-foundation/common_voice_17_0",
    "ru",
    split="train",
    trust_remote_code=True,
)

output_dir = "/root/inworld-tts/data/pretrain_russian/common_voice/wavs"
os.makedirs(output_dir, exist_ok=True)

samples = []
for i, item in enumerate(ds):
    audio = item["audio"]
    wav_path = os.path.join(output_dir, f"cv_ru_{i:06d}.wav")
    sf.write(wav_path, audio["array"], audio["sampling_rate"])

    samples.append({
        "transcript": item.get("sentence", ""),
        "language": "ru",
        "wav_path": wav_path,
        "duration": len(audio["array"]) / audio["sampling_rate"],
        "sample_rate": audio["sampling_rate"],
    })

    if (i + 1) % 5000 == 0:
        print(f"  Processed {i+1} samples...")

with open("/root/inworld-tts/data/pretrain_russian/common_voice/samples.jsonl", "w") as f:
    for s in samples:
        f.write(json.dumps(s, ensure_ascii=False) + "\\n")

print(f"Done: {len(samples)} samples saved")
'''
    run(f'cd /root/inworld-tts && uv run python -c "{script}"')


def main():
    ENGLISH_DIR.mkdir(parents=True, exist_ok=True)
    RUSSIAN_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("STEP 1: Download LibriSpeech English (460 hours, ~29GB)")
    print("=" * 60)
    download_librispeech()

    print("\n" + "=" * 60)
    print("STEP 2: Download Common Voice Russian (~250 hours, ~6.5GB)")
    print("=" * 60)
    download_common_voice_russian()

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"English data: {ENGLISH_DIR}")
    print(f"Russian data: {RUSSIAN_DIR}")
    print(f"Existing Russian data: {BASE_DIR / 'russian_500k'} (93 hours)")
    print("Total target: ~1,000 hours (460h EN + 250h CV-RU + 93h existing RU)")


if __name__ == "__main__":
    main()
