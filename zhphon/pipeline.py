"""Весь путь: видео -> реплики по говорящим -> фонетика и просодия."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import acoustics, diarize, phonetics, prosody, separate
from .audio import extract_audio
from .transcribe import Segment, transcribe


@dataclass
class Result:
    video_path: Path
    wav_path: Path
    segments: list[Segment]      # реплики: текст, время, номер говорящего
    utterances: list             # измерения каждой реплики (prosody.Utterance)
    syllables: pd.DataFrame      # по строке на слог (иероглиф)
    pitch_times: np.ndarray      # кривая F0 всей записи
    pitch_hz: np.ndarray
    f_min: float                 # диапазон голосов в записи, Гц
    f_max: float

    def set_speaker(self, utterance: int, speaker: int) -> None:
        """Поправить вручную, кто произносит реплику (номер реплики с нуля)."""
        self.segments[utterance].speaker = speaker
        for u in self.utterances:
            if u.index == utterance:
                u.speaker = speaker

    @property
    def text(self) -> str:
        return "\n".join(s.text for s in self.segments)


def _timed_chars(segment: Segment) -> list[tuple[str, float, float]]:
    """Иероглифы реплики с временем. Модель даёт время слова; внутри слова
    оно делится между иероглифами поровну (один иероглиф = один слог)."""
    out = []
    for w in segment.words:
        chars = phonetics.HANZI.findall(w.text)
        if not chars:
            continue
        step = (w.end - w.start) / len(chars)
        for i, ch in enumerate(chars):
            out.append((ch, w.start + i * step, w.start + (i + 1) * step))
    return out


def build_table(segments: list[Segment]) -> pd.DataFrame:
    rows = []
    for seg_no, seg in enumerate(segments):
        timed = _timed_chars(seg)
        syls = phonetics.annotate("".join(w.text for w in seg.words))
        if len(syls) != len(timed):          # страховка: разбор по одному иероглифу
            syls = [s for ch, _, _ in timed for s in phonetics.annotate(ch)[:1]]
            if len(syls) != len(timed):
                continue
        for syl, (_, start, end) in zip(syls, timed):
            rows.append(dict(
                segment=seg_no, speaker=seg.speaker, hanzi=syl.hanzi,
                word=syl.word, word_index=syl.word_index,
                pinyin=syl.pinyin, pinyin_num=syl.pinyin_num,
                tone=syl.tone, tone_sandhi=syl.tone_sandhi,
                initial=syl.initial, final=syl.final, ipa=syl.ipa,
                start=round(start, 3), end=round(end, 3), duration=round(end - start, 3),
            ))
    return pd.DataFrame(rows)


def analyze_video(video_path: str | Path, out_dir: str | Path | None = None,
                  model_size: str = "large-v3-turbo", num_speakers: int | None = None,
                  separate_music: bool = True, hints: str | None = None,
                  verbose: bool = True) -> Result:
    """Разобрать видео с китайской речью.

    out_dir        — куда положить WAV (по умолчанию `output/<имя видео>/`).
    model_size     — модель распознавания: large-v3-turbo (точная) или small (быстрая).
    num_speakers   — сколько человек говорит, если известно; иначе подбирается само.
    separate_music — сначала отделить голос от музыки и шумов (для фильмов, аниме).
                     Для чистой записи голоса можно выключить: будет быстрее.
    hints          — имена и редкие слова через пробел, подсказка распознаванию.
    """
    video_path = Path(video_path)
    out_dir = Path(out_dir) if out_dir else Path("output") / video_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    say = print if verbose else (lambda *a, **k: None)

    if separate_music:
        say("1/5  звук из видео, голос отдельно от музыки…")
        mix = extract_audio(video_path, out_dir / "mix.wav", sample_rate=44100, channels=2)
        voice = separate.separate_vocals(mix, out_dir / "voice.wav")
        wav = extract_audio(voice, out_dir / "audio.wav")
        mix.unlink()
        voice.unlink()
    else:
        say("1/5  звук из видео…")
        wav = extract_audio(video_path, out_dir / "audio.wav")

    say(f"2/5  распознавание речи (модель {model_size})…")
    segments = transcribe(wav, model_size=model_size, hints=hints)
    if not segments:
        raise RuntimeError("Речь в записи не найдена.")

    say("3/5  кто говорит…")
    segments = diarize.to_utterances(segments, diarize.diarize(wav, num_speakers=num_speakers))

    say("4/5  пиньинь, тоны, МФА…")
    table = build_table(segments)
    if table.empty:
        raise RuntimeError("В распознанном тексте нет иероглифов — проверьте язык записи.")

    say("5/5  высота тона, громкость, темп…")
    times, f0 = acoustics.pitch_track(wav)
    f_min, f_max = acoustics.speaker_range(f0)
    table["f0_hz"] = [round(v) if v == v else np.nan for v in
                      (acoustics.median_f0(times, f0, a, b) for a, b in zip(table["start"], table["end"]))]

    utterances = prosody.measure(wav, segments, table, times, f0)
    speakers = len({s.speaker for s in segments})
    say(f"готово: реплик {len(segments)}, говорящих {speakers}, слогов {len(table)}")
    return Result(video_path, wav, segments, utterances, table, times, f0, f_min, f_max)
