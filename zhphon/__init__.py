"""zhphon — видео с китайской речью -> текст -> фонетический разбор.

Шаги:
    audio.extract_audio      видео -> WAV (ffmpeg)
    transcribe.transcribe    WAV -> текст с таймкодами (faster-whisper)
    phonetics.annotate       иероглифы -> пиньинь, тон, инициаль, финаль, МФА
    separate.separate_vocals голос отдельно от музыки (sherpa-onnx)
    diarize.diarize          кто говорит (sherpa-onnx)
    acoustics.pitch_track    высота тона (Praat через parselmouth)
    prosody.measure/describe громкость, темп, интонация реплики и разбор словами
    pipeline.analyze_video   всё вместе
"""

from .pipeline import analyze_video, Result

__all__ = ["analyze_video", "Result"]
