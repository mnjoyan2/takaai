"""Download Balalaika Russian speech dataset (studio-quality, 500h subset).

Source: https://huggingface.co/datasets/MTUCI/Balalaika
This dataset contains studio-quality Russian speech with proper transcriptions.
"""

import json
import soundfile as sf
import numpy as np
from io import BytesIO
from pathlib import Path
from datasets import load_dataset, Audio

OUT_DIR = Path("/root/inworld-tts/data/russian_balalaika")
WAV_DIR = OUT_DIR / "wavs"
WAV_DIR.mkdir(parents=True, exist_ok=True)

MAX_SAMPLES = 500000
TARGET_SR = 24000
MIN_DURATION = 1.0
MAX_DURATION = 20.0

print(f"Downloading Balalaika dataset (max {MAX_SAMPLES} samples)...")
ds = load_dataset("MTUCI/Balalaika", "500h", split="train", streaming=True)
ds = ds.cast_column("audio", Audio(decode=False))

samples = []
count = 0
skipped = 0

for item in ds:
    if count >= MAX_SAMPLES:
        break

    audio_bytes = item["audio"]["bytes"]
    text = item.get("transcription", item.get("text", item.get("sentence", "")))

    if not text or not audio_bytes:
        skipped += 1
        continue

    try:
        audio_data, sr = sf.read(BytesIO(audio_bytes))
        if audio_data.ndim > 1:
            audio_data = audio_data.mean(axis=1)

        duration = len(audio_data) / sr
        if duration < MIN_DURATION or duration > MAX_DURATION:
            skipped += 1
            continue

        if sr != TARGET_SR:
            import librosa
            audio_data = librosa.resample(audio_data, orig_sr=sr, target_sr=TARGET_SR)
            sr = TARGET_SR

        wav_path = WAV_DIR / f"bal_{count:06d}.wav"
        sf.write(str(wav_path), audio_data, sr)

        samples.append({
            "transcript": text,
            "language": "ru",
            "wav_path": str(wav_path.absolute()),
            "duration": round(duration, 3),
            "sample_rate": sr,
        })
        count += 1

        if count % 5000 == 0:
            total_dur = sum(s["duration"] for s in samples)
            print(f"  Downloaded {count}/{MAX_SAMPLES} ({total_dur/3600:.1f}h), skipped {skipped}")

    except Exception as e:
        skipped += 1
        continue

jsonl_path = OUT_DIR / "samples.jsonl"
with open(jsonl_path, "w", encoding="utf-8") as f:
    for s in samples:
        f.write(json.dumps(s, ensure_ascii=False) + "\n")

total_dur = sum(s["duration"] for s in samples)
print(f"\nDone! {count} samples, {total_dur/3600:.1f} hours, skipped {skipped}")
print(f"Saved to: {jsonl_path}")
