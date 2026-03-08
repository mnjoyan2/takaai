"""Automated quality gate -- tests a checkpoint by generating speech and measuring WER.

Run after a checkpoint is saved to verify the model is learning correctly.
Exit codes:
  0 = PASS (model is generating speech that matches the input text)
  1 = WARN (model generates speech but WER is high)
  2 = FAIL (model generates silence, garbage, or completely wrong text)
"""

import sys
import os
import torch
import torchaudio
import transformers
from absl import logging

logging.set_verbosity(logging.INFO)

CHECKPOINT_PATH = sys.argv[1] if len(sys.argv) > 1 else None
ENCODER_PATH = sys.argv[2] if len(sys.argv) > 2 else "codec/xcodec2/ckpt/epoch=4-step=1400000.ckpt"

if not CHECKPOINT_PATH:
    print("Usage: python quality_gate.py <checkpoint_dir_or_file> [encoder_path]")
    sys.exit(2)

TEST_CASES = [
    {
        "prompt_wav": "data/russian_50k/wavs/ru_000000.wav",
        "prompt_text": "Я человек больной. Я злой человек. Непривлекательный я человек.",
        "target_text": "Привет, как дела?",
    },
]

WER_PASS_THRESHOLD = 0.5
WER_WARN_THRESHOLD = 0.8
MIN_AUDIO_DURATION = 0.5

def compute_wer(reference: str, hypothesis: str) -> float:
    ref_words = reference.lower().strip().split()
    hyp_words = hypothesis.lower().strip().split()
    if not ref_words:
        return 1.0

    d = [[0] * (len(hyp_words) + 1) for _ in range(len(ref_words) + 1)]
    for i in range(len(ref_words) + 1):
        d[i][0] = i
    for j in range(len(hyp_words) + 1):
        d[0][j] = j

    for i in range(1, len(ref_words) + 1):
        for j in range(1, len(hyp_words) + 1):
            if ref_words[i - 1] == hyp_words[j - 1]:
                d[i][j] = d[i - 1][j - 1]
            else:
                d[i][j] = 1 + min(d[i - 1][j], d[i][j - 1], d[i - 1][j - 1])

    return d[len(ref_words)][len(hyp_words)] / len(ref_words)


def run_quality_gate():
    from tts.core import constants, prompting
    from tts.core.codec import encoding, decoding
    from tts.core.modeling import load_tokenizer_config_and_model
    from tts.data import data_utils
    from tts.inference import inferencing

    checkpoint_dir = CHECKPOINT_PATH if os.path.isdir(CHECKPOINT_PATH) else os.path.dirname(CHECKPOINT_PATH)

    print(f"Loading model from {CHECKPOINT_PATH}...")

    is_serving_dir = os.path.exists(os.path.join(checkpoint_dir, "model.safetensors"))

    if is_serving_dir:
        tokenizer = transformers.AutoTokenizer.from_pretrained(checkpoint_dir)
        model = transformers.AutoModelForCausalLM.from_pretrained(
            checkpoint_dir, torch_dtype=torch.float32
        )
    else:
        tokenizer, config, model, lora_config = load_tokenizer_config_and_model(CHECKPOINT_PATH)
        if lora_config:
            model = model.merge_and_unload()

    model.eval()
    device = torch.device("cpu")

    encoder = encoding.CachingAudioEncoder(model_path=ENCODER_PATH, device=device)
    decoder = decoding.create(model_path=ENCODER_PATH, device=device)

    print("Loading ASR model (whisper-small)...")
    asr = transformers.pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-small",
        device="cpu",
    )

    compiler = prompting.InferencePromptCompiler()

    settings = inferencing.InferenceSettings(
        temperature=0.7,
        max_tokens=2048,
        min_tokens=50,
        top_p=1.0,
        top_k=50,
        repetition_penalty=1.1,
        frequency_penalty=0.0,
        seed=42,
    )

    tts = inferencing.LocalTtsModel(
        model=model,
        device=device,
        tokenizer=tokenizer,
        audio_encoder=encoder,
        audio_decoder=decoder,
        prompt_compiler=compiler,
    )

    worst_wer = 0.0
    all_pass = True

    for i, tc in enumerate(TEST_CASES):
        print(f"\n--- Test {i+1}: '{tc['target_text']}' ---")

        prompt_exists = os.path.exists(tc["prompt_wav"])
        if not prompt_exists:
            alt_paths = list(sorted(
                p for p in os.listdir("data/russian_500k/wavs/")[:1]
            )) if os.path.exists("data/russian_500k/wavs/") else []
            if alt_paths:
                tc["prompt_wav"] = f"data/russian_500k/wavs/{alt_paths[0]}"
            else:
                print("  SKIP: No prompt audio available")
                continue

        prompt_wav, _ = data_utils.load_wav(tc["prompt_wav"], target_sample_rate=constants.CODEC_SAMPLE_RATE)

        result = tts.synthesize_speech(
            inference_settings=settings,
            text_to_synthesize=tc["target_text"],
            prompt_id=f"test_{i}",
            prompt_wav=prompt_wav,
            audio_prompt_transcription=tc["prompt_text"],
        )

        wav = result.wav
        duration = wav.shape[1] / decoder.sample_rate
        print(f"  Generated audio: {duration:.2f}s")

        if duration < MIN_AUDIO_DURATION:
            print(f"  FAIL: Audio too short ({duration:.2f}s < {MIN_AUDIO_DURATION}s)")
            all_pass = False
            worst_wer = 1.0
            continue

        transcription = asr(
            {"array": wav.squeeze().numpy(), "sampling_rate": decoder.sample_rate},
            generate_kwargs={"language": "russian"},
        )["text"].strip()

        wer = compute_wer(tc["target_text"], transcription)
        worst_wer = max(worst_wer, wer)

        print(f"  Expected:     '{tc['target_text']}'")
        print(f"  Transcribed:  '{transcription}'")
        print(f"  WER: {wer:.2f}")

        if wer <= WER_PASS_THRESHOLD:
            print(f"  PASS (WER {wer:.2f} <= {WER_PASS_THRESHOLD})")
        elif wer <= WER_WARN_THRESHOLD:
            print(f"  WARN (WER {wer:.2f} <= {WER_WARN_THRESHOLD})")
        else:
            print(f"  FAIL (WER {wer:.2f} > {WER_WARN_THRESHOLD})")
            all_pass = False

    print(f"\n{'='*50}")
    if worst_wer <= WER_PASS_THRESHOLD:
        print(f"QUALITY GATE: PASS (worst WER={worst_wer:.2f})")
        return 0
    elif worst_wer <= WER_WARN_THRESHOLD:
        print(f"QUALITY GATE: WARN (worst WER={worst_wer:.2f})")
        return 1
    else:
        print(f"QUALITY GATE: FAIL (worst WER={worst_wer:.2f})")
        return 2


if __name__ == "__main__":
    sys.exit(run_quality_gate())
