"""Голос отдельно от музыки (sherpa-onnx, модель Spleeter 2 stems).

В фильмах и аниме под речью идёт музыка и шумы. Они сбивают измерение
высоты тона и громкости, поэтому перед разбором голос отделяется.
Модель скачивается один раз в папку models/.
"""

from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path

import numpy as np

from .transcribe import DEFAULT_MODEL_DIR

NAME = "sherpa-onnx-spleeter-2stems-fp16"
URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/"
       f"source-separation-models/{NAME}.tar.bz2")


def _models(model_dir: Path) -> tuple[Path, Path]:
    folder = model_dir / NAME
    vocals, accompaniment = folder / "vocals.fp16.onnx", folder / "accompaniment.fp16.onnx"
    if not (vocals.is_file() and accompaniment.is_file()):
        model_dir.mkdir(parents=True, exist_ok=True)
        archive = model_dir / f"{NAME}.tar.bz2"
        urllib.request.urlretrieve(URL, archive)
        with tarfile.open(archive) as tar:
            tar.extractall(model_dir, filter="data")
        archive.unlink()
    return vocals, accompaniment


def separate_vocals(stereo_wav: str | Path, out_wav: str | Path,
                    model_dir: str | Path | None = None, threads: int = 4) -> Path:
    """Из WAV 44,1 кГц стерео (речь + музыка) сделать WAV только с голосом."""
    import sherpa_onnx
    import soundfile as sf

    vocals, accompaniment = _models(Path(model_dir) if model_dir else DEFAULT_MODEL_DIR)
    config = sherpa_onnx.OfflineSourceSeparationConfig(
        model=sherpa_onnx.OfflineSourceSeparationModelConfig(
            spleeter=sherpa_onnx.OfflineSourceSeparationSpleeterModelConfig(
                vocals=str(vocals), accompaniment=str(accompaniment)),
            num_threads=threads, debug=False, provider="cpu",
        )
    )
    if not config.validate():
        raise RuntimeError("Модель отделения голоса не загрузилась.")
    sp = sherpa_onnx.OfflineSourceSeparation(config)

    samples, sr = sf.read(str(stereo_wav), dtype="float32", always_2d=True)
    samples = np.ascontiguousarray(samples.T)            # (каналы, отсчёты)
    out = sp.process(sample_rate=sr, samples=samples)
    voice = np.asarray(out.stems[0].data).T              # stems[0] — голос, stems[1] — остальное
    out_wav = Path(out_wav)
    sf.write(str(out_wav), voice, samplerate=out.sample_rate)
    return out_wav
