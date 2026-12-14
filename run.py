"""Запуск из командной строки:  python run.py путь/к/видео.mp4

Результаты — в папке output/<имя видео>/:
    analysis.md      реплики по говорящим и разбор каждой словами
    utterances.md    карточка на каждую реплику: слоги, график высоты тона, описание
    transcript.txt   реплики с пиньинем
    utterances.csv   измерения по репликам
    syllables.csv    таблица слогов: пиньинь, тон, МФА, время, высота тона
    summary.json     сводка
    *.png            графики
"""

import argparse
import sys

import matplotlib

matplotlib.use("Agg")   # графики только в файлы

from zhphon import analyze_video, report  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Видео с китайской речью -> текст и фонетический разбор")
    ap.add_argument("video", help="видео- или аудиофайл")
    ap.add_argument("--model", default="large-v3-turbo",
                    help="модель распознавания: large-v3-turbo (по умолчанию, точная) "
                         "или small (втрое меньше и быстрее, но ошибается в именах)")
    ap.add_argument("--speakers", type=int, default=None,
                    help="сколько человек говорит (если известно — разделение по голосам точнее)")
    ap.add_argument("--hints", default=None,
                    help='имена и редкие слова через пробел — подсказка распознаванию: "魏无羡 蓝湛"')
    ap.add_argument("--no-separate", action="store_true",
                    help="не отделять голос от музыки (для чистой записи голоса — быстрее)")
    ap.add_argument("--out", default=None, help="папка для результатов")
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    res = analyze_video(args.video, out_dir=args.out, model_size=args.model,
                        num_speakers=args.speakers, separate_music=not args.no_separate,
                        hints=args.hints)
    out = report.save(res)
    print()
    print(report.document(res))
    print(f"Файлы: {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
