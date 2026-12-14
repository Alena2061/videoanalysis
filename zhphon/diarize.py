"""Кто говорит: разделение записи по голосам (sherpa-onnx).

Две небольшие модели скачиваются один раз в папку models/:
    сегментация речи   pyannote segmentation 3.0 (ONNX, ~6 МБ)
    «отпечаток» голоса 3D-Speaker ERes2Net, обучена на китайской речи (~40 МБ)
"""

from __future__ import annotations

import re
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .transcribe import DEFAULT_MODEL_DIR, Segment, Word

_BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
SEGMENTATION_URL = f"{_BASE}/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
EMBEDDING_URL = (f"{_BASE}/speaker-recongition-models/"      # опечатка в адресе — настоящая
                 "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx")

SENTENCE_END = "。！？!?…"
MERGE_GAP = 0.6      # куски одного голоса ближе этого (с) склеиваются в одну реплику
MAX_UTTERANCE = 30   # …пока реплика не длиннее стольких иероглифов
_HANZI = re.compile(r"[一-鿿]")


@dataclass
class Turn:
    start: float
    end: float
    speaker: int


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)


def _models(model_dir: Path) -> tuple[Path, Path]:
    seg_model = model_dir / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
    if not seg_model.is_file():
        archive = model_dir / "segmentation.tar.bz2"
        _download(SEGMENTATION_URL, archive)
        with tarfile.open(archive) as tar:
            tar.extractall(model_dir, filter="data")
        archive.unlink()
    emb_model = model_dir / "3dspeaker_eres2net_zh.onnx"
    if not emb_model.is_file():
        _download(EMBEDDING_URL, emb_model)
    return seg_model, emb_model


def diarize(wav_path: str | Path, num_speakers: int | None = None,
            threshold: float = 0.5, model_dir: str | Path | None = None) -> list[Turn]:
    """Отрезки «с … по … говорит голос N».

    num_speakers — число говорящих, если известно (так надёжнее).
    Иначе число подбирается само; threshold больше -> голосов меньше.
    """
    import sherpa_onnx
    import soundfile as sf

    seg_model, emb_model = _models(Path(model_dir) if model_dir else DEFAULT_MODEL_DIR)
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(seg_model)),
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(emb_model)),
        clustering=sherpa_onnx.FastClusteringConfig(
            num_clusters=num_speakers if num_speakers else -1, threshold=threshold),
        min_duration_on=0.2,
        min_duration_off=0.3,
    )
    if not config.validate():
        raise RuntimeError("Модели разделения по голосам не загрузились.")
    sd = sherpa_onnx.OfflineSpeakerDiarization(config)

    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    audio = np.ascontiguousarray(audio[:, 0])
    if sr != sd.sample_rate:
        raise ValueError(f"Нужен звук {sd.sample_rate} Гц, а в файле {sr} Гц.")
    result = sd.process(audio).sort_by_start_time()
    return [Turn(float(r.start), float(r.end), int(r.speaker)) for r in result]


def _speaker_at(turns: list[Turn], start: float, end: float) -> int | None:
    """Голос, который звучит дольше всех на отрезке; если никто — ближайший по времени."""
    if not turns:
        return None
    overlap: dict[int, float] = {}
    for t in turns:
        o = min(end, t.end) - max(start, t.start)
        if o > 0:
            overlap[t.speaker] = overlap.get(t.speaker, 0.0) + o
    if overlap:
        return max(overlap, key=overlap.get)
    mid = (start + end) / 2
    return min(turns, key=lambda t: min(abs(t.start - mid), abs(t.end - mid))).speaker


def _make(words: list[Word], speaker: int | None) -> Segment:
    return Segment("".join(w.text for w in words), words[0].start, words[-1].end, words, speaker)


def to_utterances(segments: list[Segment], turns: list[Turn]) -> list[Segment]:
    """Собрать реплики: фраза режется там, где сменился голос или кончилось
    предложение, а соседние куски одного голоса склеиваются обратно."""
    pieces: list[Segment] = []
    for seg in segments:
        cur: list[Word] = []
        cur_spk: int | None = None
        for w in seg.words:
            spk = _speaker_at(turns, w.start, w.end)
            ended = cur and cur[-1].text[-1:] in SENTENCE_END
            changed = cur and spk != cur_spk and cur[-1].text[-1:] in "，,、"
            if ended or changed:
                pieces.append(_make(cur, cur_spk))
                cur = []
            if not cur:
                cur_spk = spk
            cur.append(w)
        if cur:
            pieces.append(_make(cur, cur_spk))

    merged: list[Segment] = []
    for p in pieces:
        last = merged[-1] if merged else None
        size = len(_HANZI.findall(last.text + p.text)) if last else 0
        if (last and last.speaker == p.speaker and p.start - last.end < MERGE_GAP
                and size <= MAX_UTTERANCE):
            merged[-1] = _make(last.words + p.words, last.speaker)
        else:
            merged.append(p)

    # Номера по порядку появления: первый заговоривший — Speaker 1.
    order: dict[int | None, int] = {}
    for m in merged:
        m.speaker = order.setdefault(m.speaker, len(order) + 1)
    return merged
