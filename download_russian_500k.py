"""Download 500K Russian speech samples from multiple sources.

Sources:
1. RuLibriSpeech (bond005/rulibrispeech) - audiobooks
2. GOLOS (SberDevices/Golos) - crowd-sourced speech
3. Common Voice Russian (mozilla-foundation/common_voice_17_0)
"""

import json
import soundfile as sf
import numpy as np
from io import BytesIO
from pathlib import Path
from datasets import load_dataset, Audio

OUT_DIR = Path("/root/inworld-tts/data/russian_500k")
WAV_DIR = OUT_DIR / "wavs"
WAV_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SR = 24000
MIN_DURATION = 1.0
MAX_DURATION = 20.0

samples = []
count = 0
skipped = 0

def process_item(item, text_key, count, skipped):
    audio_bytes = item["audio"]["bytes"]
    text = item.get(text_key, "")
    if not text:
        for k in ["transcription", "text", "sentence"]:
            text = item.get(k, "")
            if text:
                break

    if not text or not audio_bytes:
        return None, count, skipped + 1

    try:
        audio_data, sr = sf.read(BytesIO(audio_bytes))
        if audio_data.ndim > 1:
            audio_data = audio_data.mean(axis=1)

        duration = len(audio_data) / sr
        if duration < MIN_DURATION or duration > MAX_DURATION:
            return None, count, skipped + 1

        if sr != TARGET_SR:
            import librosa
            audio_data = librosa.resample(audio_data, orig_sr=sr, target_sr=TARGET_SR)
            sr = TARGET_SR

        wav_path = WAV_DIR / f"ru_{count:06d}.wav"
        sf.write(str(wav_path), audio_data, sr)

        sample = {
            "transcript": text,
            "language": "ru",
            "wav_path": str(wav_path.absolute()),
            "duration": round(duration, 3),
            "sample_rate": sr,
        }
        return sample, count + 1, skipped

    except Exception:
        return None, count, skipped + 1


print("=" * 60)
print("Source 1: RuLibriSpeech (target: 300K samples)")
print("=" * 60)
ds = load_dataset("bond005/rulibrispeech", split="train", streaming=True)
ds = ds.cast_column("audio", Audio(decode=False))

for item in ds:
    if count >= 300000:
        break
    sample, count, skipped = process_item(item, "transcription", count, skipped)
    if sample:
        samples.append(sample)
    if count % 10000 == 0 and count > 0:
        total_dur = sum(s["duration"] for s in samples)
        print(f"  {count} samples ({total_dur/3600:.1f}h), skipped {skipped}")

total_dur = sum(s["duration"] for s in samples)
print(f"  RuLibriSpeech done: {count} samples, {total_dur/3600:.1f}h")

print()
print("=" * 60)
print("Source 2: GOLOS crowd (target: +200K samples)")
print("=" * 60)
target_golos = count + 200000
try:
    ds2 = load_dataset("SberDevices/Golos", "crowd", split="train", streaming=True)
    ds2 = ds2.cast_column("audio", Audio(decode=False))

    for item in ds2:
        if count >= target_golos:
            break
        text = item.get("transcription", item.get("text", ""))
        if not text:
            skipped += 1
            continue
        sample, count, skipped = process_item(item, "transcription", count, skipped)
        if sample:
            samples.append(sample)
        if count % 10000 == 0:
            total_dur = sum(s["duration"] for s in samples)
            print(f"  {count} samples ({total_dur/3600:.1f}h), skipped {skipped}")
except Exception as e:
    print(f"  GOLOS error: {e}, continuing with what we have...")

total_dur = sum(s["duration"] for s in samples)
print(f"  Total so far: {count} samples, {total_dur/3600:.1f}h")

jsonl_path = OUT_DIR / "samples.jsonl"
with open(jsonl_path, "w", encoding="utf-8") as f:
    for s in samples:
        f.write(json.dumps(s, ensure_ascii=False) + "\n")

total_dur = sum(s["duration"] for s in samples)
print(f"\nDone! {count} samples, {total_dur/3600:.1f} hours, skipped {skipped}")
print(f"Saved to: {jsonl_path}")
