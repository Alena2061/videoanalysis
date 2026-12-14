"""Акустика: кривая высоты тона (F0). Считает Praat через parselmouth."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import parselmouth


def pitch_track(wav_path: str | Path, floor: float = 75.0, ceiling: float = 500.0,
                time_step: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """Кривая высоты тона. Возвращает (время в секундах, F0 в Гц); где голоса нет — NaN.

    Порог тишины ниже, чем у Praat по умолчанию (0,01 вместо 0,03): он считается
    от самого громкого места записи, и в сцене с криком тихие реплики иначе
    целиком уходят в «тишину».
    """
    sound = parselmouth.Sound(str(wav_path))
    pitch = sound.to_pitch_ac(time_step=time_step, pitch_floor=floor, pitch_ceiling=ceiling,
                              silence_threshold=0.01, voicing_threshold=0.40)
    f0 = pitch.selected_array["frequency"].astype(float)
    f0[f0 == 0] = np.nan
    return pitch.xs(), f0


def speaker_range(f0: np.ndarray) -> tuple[float, float]:
    """Рабочий диапазон голосов в записи: 5-й и 95-й процентили F0 (отсекает сбои измерения)."""
    voiced = f0[~np.isnan(f0)]
    if voiced.size < 10:
        raise ValueError("В записи почти нет голоса — высоту тона измерить не удалось.")
    return float(np.percentile(voiced, 5)), float(np.percentile(voiced, 95))


def median_f0(times: np.ndarray, f0: np.ndarray, start: float, end: float) -> float:
    """Медиана F0 на отрезке, Гц. NaN — если голоса на отрезке почти нет."""
    mask = (times >= start) & (times <= end) & ~np.isnan(f0)
    return float(np.median(f0[mask])) if mask.sum() >= 3 else float("nan")
