#!/usr/bin/env python3
"""Gradio-based UI for TTS inference."""

import json
import os
import tempfile
import time

import gradio as gr
import numpy as np
import torch
import torchaudio
import transformers
from absl import logging

from tts.core import constants, prompting
from tts.core.codec import decoding, encoding
from tts.data import data_utils
from tts.inference import inferencing

logging.set_verbosity(logging.INFO)

MODEL_CHECKPOINT_PATH = "/root/inworld-tts/experiments/russian_50k_20260302_185748/serving"
CODEC_CHECKPOINT_PATH = "/root/inworld-tts/codec/xcodec2/ckpt/epoch=4-step=1400000.ckpt"
SAMPLES_JSONL = "/root/inworld-tts/data/russian/samples.jsonl"

_tts_model = None
_audio_decoder = None


def _load_preset_voices(path: str, max_voices: int = 10) -> dict[str, dict]:
    voices = {}
    try:
        with open(path) as f:
            for i, line in enumerate(f):
                if i >= max_voices:
                    break
                sample = json.loads(line)
                name = f"Voice {i+1} — {sample['transcript'][:50]}..."
                voices[name] = {
                    "wav_path": sample["wav_path"],
                    "transcript": sample["transcript"],
                }
    except FileNotFoundError:
        pass
    return voices


PRESET_VOICES = _load_preset_voices(SAMPLES_JSONL)


def load_model():
    global _tts_model, _audio_decoder

    if _tts_model is not None:
        return "Model already loaded."

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info("Loading model on %s...", device)

    start = time.time()
    tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL_CHECKPOINT_PATH)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        MODEL_CHECKPOINT_PATH, torch_dtype=torch.float16, device_map="auto"
    )
    model.eval()
    num_params = sum(p.numel() for p in model.parameters()) / 1e6
    logging.info("SpeechLM loaded: %.1fM params in %.1fs", num_params, time.time() - start)

    audio_encoder = encoding.CachingAudioEncoder(
        model_path=CODEC_CHECKPOINT_PATH, device=device
    )
    _audio_decoder = decoding.create(model_path=CODEC_CHECKPOINT_PATH, device=device)

    _tts_model = inferencing.LocalTtsModel(
        model=model,
        device=device,
        tokenizer=tokenizer,
        audio_encoder=audio_encoder,
        audio_decoder=_audio_decoder,
        prompt_compiler=prompting.InferencePromptCompiler(),
    )
    return f"Model loaded ({num_params:.0f}M params, device: {device})"


def _load_prompt_wav(prompt_audio, preset_wav_path: str) -> torch.Tensor:
    """Load prompt wav from preset path or uploaded Gradio audio."""
    if preset_wav_path and os.path.exists(preset_wav_path):
        wav, _ = data_utils.load_wav(
            preset_wav_path, target_sample_rate=constants.CODEC_SAMPLE_RATE
        )
        return wav

    if prompt_audio is None:
        raise gr.Error("Please upload or select a prompt audio file.")

    if isinstance(prompt_audio, str):
        wav, _ = data_utils.load_wav(
            prompt_audio, target_sample_rate=constants.CODEC_SAMPLE_RATE
        )
        return wav

    sr_in, audio_np = prompt_audio
    audio_tensor = torch.tensor(audio_np, dtype=torch.float32)
    if audio_tensor.dim() == 1:
        audio_tensor = audio_tensor.unsqueeze(0)
    elif audio_tensor.shape[0] > audio_tensor.shape[1]:
        audio_tensor = audio_tensor.T
    if audio_tensor.abs().max() > 1.0:
        audio_tensor = audio_tensor / 32768.0
    if sr_in != constants.CODEC_SAMPLE_RATE:
        audio_tensor = torchaudio.functional.resample(
            audio_tensor, sr_in, constants.CODEC_SAMPLE_RATE
        )
    return audio_tensor


def synthesize(
    prompt_audio,
    prompt_transcription: str,
    text: str,
    preset_wav_path: str,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    frequency_penalty: float,
    max_tokens: int,
    seed: int,
):
    if _tts_model is None:
        raise gr.Error("Model not loaded yet. Click 'Load Model' first.")
    if not prompt_transcription.strip():
        raise gr.Error("Prompt transcription is required.")
    if not text.strip():
        raise gr.Error("Text to synthesize is required.")

    audio_tensor = _load_prompt_wav(prompt_audio, preset_wav_path)

    settings = inferencing.InferenceSettings(
        temperature=temperature,
        max_tokens=int(max_tokens),
        min_tokens=50,
        top_p=top_p,
        top_k=int(top_k),
        repetition_penalty=repetition_penalty,
        frequency_penalty=frequency_penalty,
        seed=int(seed),
    )

    start = time.time()
    result = _tts_model.synthesize_speech(
        inference_settings=settings,
        text_to_synthesize=text,
        prompt_id=f"ui_{hash(preset_wav_path or 'upload') % 10000}",
        prompt_wav=audio_tensor,
        audio_prompt_transcription=prompt_transcription,
        voice_description="",
        enable_instruction=True,
    )
    elapsed = time.time() - start

    wav = result.wav
    sample_rate = _audio_decoder.sample_rate

    if wav.numel() == 0:
        raise gr.Error(
            "Model generated no speech tokens (only text). "
            "Try a longer text, lower temperature, or different prompt."
        )

    wav_np = wav.squeeze(0).numpy() if wav.dim() > 1 else wav.numpy()
    wav_int16 = (np.clip(wav_np, -1.0, 1.0) * 32767).astype(np.int16)

    status = (
        f"Generated in {elapsed:.1f}s "
        f"(encode: {result.encoding_time:.2f}s, decode: {result.decoding_time:.2f}s)"
    )
    return (sample_rate, wav_int16), status


def on_preset_selected(preset_name: str):
    if not preset_name or preset_name not in PRESET_VOICES:
        return None, "", ""
    voice = PRESET_VOICES[preset_name]
    wav_path = voice["wav_path"]
    waveform, sr = torchaudio.load(wav_path)
    audio_np = waveform.squeeze(0).numpy()
    audio_int16 = (np.clip(audio_np, -1.0, 1.0) * 32767).astype(np.int16)
    return (sr, audio_int16), voice["transcript"], wav_path


def on_audio_upload(audio):
    return ""


def build_ui():
    with gr.Blocks(title="Inworld TTS", theme=gr.themes.Soft()) as app:
        gr.Markdown("# Inworld TTS Inference")
        preset_wav_path = gr.State(value="")

        with gr.Row():
            load_btn = gr.Button("Reload Model", variant="secondary", scale=1)
            initial_status = "Model loaded" if _tts_model is not None else "Not loaded"
            model_status = gr.Textbox(
                label="Model Status", value=initial_status, interactive=False, scale=3
            )
        load_btn.click(fn=load_model, outputs=model_status)

        gr.Markdown("---")

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Voice Prompt")
                preset_dropdown = gr.Dropdown(
                    choices=[""] + list(PRESET_VOICES.keys()),
                    label="Preset Voices (from training data)",
                    value="",
                )
                prompt_audio = gr.Audio(label="Prompt Audio", type="numpy")
                prompt_transcription = gr.Textbox(
                    label="Prompt Transcription",
                    placeholder="Exact transcription of the audio prompt...",
                    lines=3,
                )
                preset_dropdown.change(
                    fn=on_preset_selected,
                    inputs=preset_dropdown,
                    outputs=[prompt_audio, prompt_transcription, preset_wav_path],
                )
                prompt_audio.upload(
                    fn=on_audio_upload,
                    inputs=prompt_audio,
                    outputs=preset_wav_path,
                )

            with gr.Column(scale=1):
                gr.Markdown("### Synthesis")
                text_input = gr.Textbox(
                    label="Text to Synthesize",
                    placeholder="Enter the text you want to convert to speech...",
                    lines=5,
                )
                generate_btn = gr.Button("Generate Speech", variant="primary", size="lg")
                output_audio = gr.Audio(label="Generated Audio", type="numpy")
                status_text = gr.Textbox(label="Status", interactive=False)

        with gr.Accordion("Advanced Settings", open=False):
            with gr.Row():
                temperature = gr.Slider(0.1, 2.0, value=0.7, step=0.05, label="Temperature")
                top_k = gr.Slider(1, 200, value=50, step=1, label="Top K")
                top_p = gr.Slider(0.1, 1.0, value=1.0, step=0.05, label="Top P")
            with gr.Row():
                repetition_penalty = gr.Slider(1.0, 2.0, value=1.1, step=0.05, label="Repetition Penalty")
                frequency_penalty = gr.Slider(0.0, 1.0, value=0.0, step=0.05, label="Frequency Penalty")
                max_tokens = gr.Slider(256, 3072, value=1792, step=64, label="Max Tokens")
            with gr.Row():
                seed = gr.Number(value=42, label="Seed", precision=0)

        generate_btn.click(
            fn=synthesize,
            inputs=[
                prompt_audio,
                prompt_transcription,
                text_input,
                preset_wav_path,
                temperature,
                top_k,
                top_p,
                repetition_penalty,
                frequency_penalty,
                max_tokens,
                seed,
            ],
            outputs=[output_audio, status_text],
        )

    return app


if __name__ == "__main__":
    print("Loading model on startup (this may take a minute)...")
    status = load_model()
    print(status)
    app = build_ui()
    app.launch(server_name="0.0.0.0", server_port=7860, share=False)
