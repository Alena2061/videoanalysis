"""WAV -> китайский текст с таймкодами (faster-whisper)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Папка с моделью лежит рядом с проектом, а не в профиле пользователя:
# путь к профилю с нелатинскими буквами ломает загрузку модели на Windows.
DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

# Подсказка модели: упрощённые иероглифы и знаки препинания.
ZH_PROMPT = "以下是普通话的句子，使用简体中文和标点符号。"


@dataclass
class Word:
    text: str
    start: float
    end: float


@dataclass
class Segment:
    text: str
    start: float
    end: float
    words: list[Word] = field(default_factory=list)
    speaker: int | None = None      # номер говорящего (ставит diarize.to_utterances)


def transcribe(wav_path: str | Path, model_size: str = "large-v3-turbo", language: str = "zh",
               model_dir: str | Path | None = None, device: str = "cpu",
               hints: str | None = None) -> list[Segment]:
    """Распознать речь. Возвращает фразы, в каждой — слова с началом и концом в секундах.

    model_size: large-v3-turbo (точная, 1,6 ГБ) или small (0,5 ГБ, быстрее, но
    ошибается в именах и редких словах). Модель скачивается один раз.
    hints: имена и редкие слова через пробел — подсказка модели, как их писать.
    """
    from faster_whisper import WhisperModel

    model_dir = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
    model_dir.mkdir(parents=True, exist_ok=True)
    compute_type = "int8" if device == "cpu" else "float16"
    model = WhisperModel(model_size, device=device, compute_type=compute_type,
                         download_root=str(model_dir))

    # WAV читаем сами и отдаём модели массив: так не зависим от того,
    # какой версией PyAV faster-whisper умеет открывать файлы.
    import soundfile as sf
    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    if sr != 16000:
        raise ValueError(f"Нужен звук 16000 Гц, а в файле {sr} Гц (см. audio.extract_audio).")

    raw_segments, _info = model.transcribe(
        audio[:, 0].copy(),
        language=language,
        word_timestamps=True,
        vad_filter=True,            # выбросить тишину, меньше выдуманных слов
        initial_prompt=ZH_PROMPT if language == "zh" else None,
        hotwords=hints or None,
    )

    segments: list[Segment] = []
    for seg in raw_segments:
        words = [Word(w.word.strip(), float(w.start), float(w.end)) for w in (seg.words or [])]
        segments.append(Segment(seg.text.strip(), float(seg.start), float(seg.end), words))
    return segments
