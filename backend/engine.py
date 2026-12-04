"""
Higgs Studio — TTS engine, expression tags, audio post-processing, and WAV/MP3 export.
"""

import io
import os
import shutil
import subprocess
import tempfile
import threading
import logging
from typing import Optional

import numpy as np
import soundfile as sf
import torch
import torchaudio
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    AutoTokenizer,
    MoonshineForConditionalGeneration,
)

logger = logging.getLogger("higgs_studio.engine")

_MODEL = None
_TOKENIZER = None
_SR = 24000
_MODEL_LOCK = threading.Lock()
_SYNTH_LOCK = threading.Lock()

_ASR_MODEL = None
_ASR_PROCESSOR = None
_ASR_LOCK = threading.Lock()
ASR_SAMPLE_RATE = 16000

LANGUAGES = [
    {"code": "pt-BR", "label": "Português (Brasil)", "preset": "stable"},
    {"code": "en-US", "label": "English (US)", "preset": "balanced"},
    {"code": "es-ES", "label": "Español", "preset": "stable"},
    {"code": "fr-FR", "label": "Français", "preset": "balanced"},
    {"code": "de-DE", "label": "Deutsch", "preset": "balanced"},
    {"code": "it-IT", "label": "Italiano", "preset": "balanced"},
    {"code": "ja-JP", "label": "日本語", "preset": "balanced"},
    {"code": "zh-CN", "label": "中文", "preset": "balanced"},
]

PRESETS = {
    "stable": {"label": "Estável (recomendado PT-BR)", "temperature": 0.4, "top_p": 0.85, "top_k": 35},
    "balanced": {"label": "Padrão", "temperature": 0.7, "top_p": 0.95, "top_k": 50},
    "expressive": {"label": "Expressivo", "temperature": 0.9, "top_p": 0.95, "top_k": 80},
}

EMOTION_TAGS = [
    "elation", "amusement", "enthusiasm", "determination",
    "pride", "contentment", "affection", "relief", "contemplation",
    "confusion", "surprise", "awe", "longing", "arousal",
    "anger", "fear", "disgust", "bitterness", "sadness",
    "shame", "helplessness",
]

STYLE_TAGS = ["singing", "shouting", "whispering"]

PROSODY_LEAD_TAGS = [
    "expressive_high", "expressive_low",
    "speed_very_slow", "speed_slow", "speed_fast", "speed_very_fast",
    "pitch_low", "pitch_high",
]

SFX_TOKENS = [
    {"id": "cough", "label": "Tosse", "token": "<|sfx:cough|>"},
    {"id": "laughter", "label": "Risada", "token": "<|sfx:laughter|>"},
    {"id": "crying", "label": "Choro", "token": "<|sfx:crying|>"},
    {"id": "screaming", "label": "Grito", "token": "<|sfx:screaming|>"},
    {"id": "burping", "label": "Arroto", "token": "<|sfx:burping|>"},
    {"id": "humming", "label": "Cantarolar", "token": "<|sfx:humming|>"},
    {"id": "sigh", "label": "Suspiro", "token": "<|sfx:sigh|>"},
    {"id": "sniff", "label": "Fungada", "token": "<|sfx:sniff|>"},
    {"id": "sneeze", "label": "Espirro", "token": "<|sfx:sneeze|>"},
]

PAUSE_TOKENS = [
    {"id": "pause", "label": "Pausa (~0.5s)", "token": "<|prosody:pause|>"},
    {"id": "long_pause", "label": "Pausa longa (~1s)", "token": "<|prosody:long_pause|>"},
]


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_ffmpeg_path() -> Optional[str]:
    return shutil.which("ffmpeg")


def load_higgs(higgs_path: str):
    global _MODEL, _TOKENIZER, _SR
    with _MODEL_LOCK:
        if _MODEL is not None:
            return _MODEL, _TOKENIZER
        if not os.path.isdir(higgs_path):
            raise FileNotFoundError(
                "Pesos do Higgs Audio v3 não encontrados. Baixe os modelos na aba Configuração."
            )
        logger.info(f"Loading Higgs Audio v3 from {higgs_path} ...")
        _TOKENIZER = AutoTokenizer.from_pretrained(higgs_path)
        _MODEL = (
            AutoModelForCausalLM.from_pretrained(
                higgs_path, trust_remote_code=True, dtype=torch.bfloat16
            )
            .to(_device())
            .eval()
        )
        _MODEL.get_audio_codec()
        _SR = getattr(_MODEL.config, "sample_rate", 24000)
        logger.info(f"Higgs loaded. Sample rate = {_SR} Hz.")
        return _MODEL, _TOKENIZER


def load_asr(moonshine_path: str):
    global _ASR_MODEL, _ASR_PROCESSOR
    with _ASR_LOCK:
        if _ASR_MODEL is not None:
            return _ASR_MODEL, _ASR_PROCESSOR
        src = moonshine_path if os.path.isdir(moonshine_path) else "UsefulSensors/moonshine-base"
        logger.info(f"Loading Moonshine ASR from {src} ...")
        _ASR_PROCESSOR = AutoProcessor.from_pretrained(src)
        _ASR_MODEL = MoonshineForConditionalGeneration.from_pretrained(src).eval()
        return _ASR_MODEL, _ASR_PROCESSOR


def transcribe_audio(audio_path: str, moonshine_path: str) -> str:
    asr_model, asr_proc = load_asr(moonshine_path)
    data, sr = sf.read(audio_path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(data).mean(dim=1)
    if sr != ASR_SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=ASR_SAMPLE_RATE)
    inputs = asr_proc(wav.numpy(), sampling_rate=ASR_SAMPLE_RATE, return_tensors="pt")
    with torch.no_grad():
        tokens = asr_model.generate(**inputs)
    return asr_proc.decode(tokens[0], skip_special_tokens=True).strip()


def apply_post_effects(
    wav_np: np.ndarray,
    sr: int,
    speed: float = 1.0,
    pitch_semitones: float = 0.0,
    normalize: bool = True,
    filter_preset: str = "none",
    reverb: float = 0.0,
) -> tuple[np.ndarray, int]:
    """
    Apply optional post-processing audio effects using ffmpeg (when available)
    and numpy peak normalization.
    """
    audio = wav_np.astype(np.float32)

    needs_ffmpeg = (
        abs(speed - 1.0) > 0.01
        or abs(pitch_semitones) > 0.05
        or filter_preset in ("radio", "telephone", "warm", "bright")
        or reverb > 0.01
    )

    ffmpeg = get_ffmpeg_path()
    if needs_ffmpeg and ffmpeg:
        filters = []
        if abs(pitch_semitones) > 0.05:
            # Shift pitch while preserving tempo via asetrate + atempo compensation
            ratio = 2.0 ** (pitch_semitones / 12.0)
            new_rate = int(round(sr * ratio))
            filters.append(f"asetrate={new_rate},aresample={sr}")
            inv_ratio = 1.0 / ratio
            # Chain atempo if outside [0.5, 2.0]
            while inv_ratio < 0.5:
                filters.append("atempo=0.5")
                inv_ratio /= 0.5
            while inv_ratio > 2.0:
                filters.append("atempo=2.0")
                inv_ratio /= 2.0
            filters.append(f"atempo={inv_ratio:.4f}")

        if abs(speed - 1.0) > 0.01:
            s = max(0.5, min(2.0, float(speed)))
            filters.append(f"atempo={s:.4f}")

        if filter_preset == "telephone":
            filters.append("highpass=f=350,lowpass=f=3400,acompressor=threshold=-18dB:ratio=4")
        elif filter_preset == "radio":
            filters.append("highpass=f=220,lowpass=f=4800,acompressor=threshold=-16dB:ratio=3,volume=1.2")
        elif filter_preset == "warm":
            filters.append("lowshelf=g=4:f=180,highshelf=g=-2:f=6500")
        elif filter_preset == "bright":
            filters.append("highshelf=g=4:f=4500,highpass=f=85")

        if reverb > 0.01:
            wet = min(0.8, max(0.05, float(reverb)))
            delay_ms = int(45 + wet * 45)
            decay = round(0.25 + wet * 0.35, 2)
            filters.append(f"aecho=0.8:0.88:{delay_ms}:{decay}")

        if filters:
            with tempfile.TemporaryDirectory() as tmp:
                in_wav = os.path.join(tmp, "in.wav")
                out_wav = os.path.join(tmp, "out.wav")
                sf.write(in_wav, audio, sr, subtype="PCM_16")
                cmd = [
                    ffmpeg, "-y", "-loglevel", "error",
                    "-i", in_wav,
                    "-af", ",".join(filters),
                    "-ar", str(sr),
                    "-ac", "1",
                    out_wav,
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode == 0 and os.path.exists(out_wav):
                    audio, sr = sf.read(out_wav, dtype="float32")
                else:
                    logger.warning(f"ffmpeg effect filter failed: {proc.stderr}")

    if normalize:
        peak = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
        if peak > 1e-5:
            audio = audio * (0.92 / peak)

    audio = np.clip(audio, -1.0, 1.0)
    return audio, sr


def synthesize_to_wav(
    higgs_path: str,
    text: str,
    output_wav_path: str,
    reference_audio: Optional[str] = None,
    reference_text: Optional[str] = None,
    emotion: Optional[str] = None,
    style: Optional[str] = None,
    prosody: Optional[str] = None,
    temperature: float = 0.4,
    top_p: float = 0.85,
    top_k: int = 35,
    max_new_tokens: int = 2048,
    seed: int = -1,
    speed: float = 1.0,
    pitch_semitones: float = 0.0,
    normalize: bool = True,
    filter_preset: str = "none",
    reverb: float = 0.0,
) -> float:
    """Synthesize speech to a WAV file and return duration in seconds."""
    clean_text = (text or "").strip()
    if not clean_text:
        raise ValueError("Texto vazio para síntese.")

    prefix = ""
    if emotion:
        prefix += f"<|emotion:{emotion.strip()}|>"
    if style:
        prefix += f"<|style:{style.strip()}|>"
    if prosody:
        prefix += f"<|prosody:{prosody.strip()}|>"
    full_text = prefix + clean_text

    model, tokenizer = load_higgs(higgs_path)

    with _SYNTH_LOCK:
        if seed is not None and int(seed) >= 0:
            torch.manual_seed(int(seed))

        kwargs = dict(
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
            top_p=float(top_p) if float(top_p) < 1.0 else None,
            top_k=int(top_k) if int(top_k) > 0 else None,
        )

        if reference_audio and os.path.isfile(reference_audio):
            data, ref_sr = sf.read(reference_audio, dtype="float32", always_2d=True)
            wav = torch.from_numpy(data).mean(dim=1)
            kwargs["reference_audio"] = wav
            kwargs["reference_sample_rate"] = ref_sr
            if reference_text and reference_text.strip():
                kwargs["reference_text"] = reference_text.strip()

        audio = model.generate_speech(full_text, tokenizer, **kwargs)

    if audio.numel() == 0:
        raise RuntimeError("A geração não produziu áudio — tente ajustar o texto ou parâmetros.")

    audio_np = audio.cpu().numpy()
    audio_np, out_sr = apply_post_effects(
        audio_np,
        _SR,
        speed=speed,
        pitch_semitones=pitch_semitones,
        normalize=normalize,
        filter_preset=filter_preset,
        reverb=reverb,
    )

    os.makedirs(os.path.dirname(output_wav_path), exist_ok=True)
    sf.write(output_wav_path, audio_np, out_sr, subtype="PCM_16")
    duration = float(len(audio_np)) / float(out_sr)
    return round(duration, 2)


def wav_to_mp3_bytes(wav_path: str, bitrate: str = "192k") -> bytes:
    """Convert a WAV file to MP3 bytes using ffmpeg."""
    ffmpeg = get_ffmpeg_path()
    if not ffmpeg:
        raise RuntimeError("ffmpeg não encontrado no sistema para converter para MP3.")
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        tmp_mp3 = tmp.name
    try:
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-i", wav_path,
            "-codec:a", "libmp3lame",
            "-b:a", bitrate,
            tmp_mp3,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Falha ao converter para MP3: {proc.stderr}")
        with open(tmp_mp3, "rb") as f:
            return f.read()
    finally:
        if os.path.exists(tmp_mp3):
            os.remove(tmp_mp3)


def wav_to_mp3_file(wav_path: str, mp3_path: str, bitrate: str = "192k") -> str:
    data = wav_to_mp3_bytes(wav_path, bitrate=bitrate)
    os.makedirs(os.path.dirname(mp3_path), exist_ok=True)
    with open(mp3_path, "wb") as f:
        f.write(data)
    return mp3_path

