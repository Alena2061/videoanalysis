"""Видео -> звуковая дорожка WAV (моно, 16 кГц)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import imageio_ffmpeg


def ffmpeg_exe() -> str:
    """Путь к ffmpeg. Его приносит пакет imageio-ffmpeg, отдельно ставить не нужно."""
    return imageio_ffmpeg.get_ffmpeg_exe()


def extract_audio(video_path: str | Path, wav_path: str | Path | None = None,
                  sample_rate: int = 16000, channels: int = 1) -> Path:
    """Достать звук из видео (или перекодировать аудиофайл) в WAV моно.

    16 кГц — частота, на которой работает модель распознавания;
    для измерения высоты тона её тоже хватает.
    """
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Файл не найден: {video_path}")
    wav_path = Path(wav_path) if wav_path else video_path.with_suffix(".wav")
    wav_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg_exe(), "-y", "-loglevel", "error",
        "-i", str(video_path),
        "-vn",                      # без видео
        "-ac", str(channels),       # 1 — моно
        "-ar", str(sample_rate),
        "-c:a", "pcm_s16le",
        str(wav_path),
    ]
    done = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if done.returncode != 0 or not wav_path.is_file():
        raise RuntimeError(f"ffmpeg не смог прочитать {video_path.name}:\n{done.stderr.strip()}")
    return wav_path
