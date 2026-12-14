"""Просодия реплик: громкость, темп, мелодика, конец фразы, выделенное слово,
паузы — и то, что видно в самом тексте (эризация, частицы, вопрос, повторы).

Каждая реплика получает набор чисел (`measure`) и описание словами (`describe`).
Описание говорит только то, что измерено; толкование («ирония», «досада»)
остаётся исследователю.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import jieba
import numpy as np
import pandas as pd
import parselmouth

from .transcribe import Segment

PAUSE_SEC = 0.25          # тишина между словами длиннее этого — пауза
LONG_PAUSE_SEC = 0.6      # …а на знаке препинания — только длиннее этого
PUNCT = "，。！？、；：,.!?;:…"
LOUD_DB = 2.0             # отличие громкости от средней, которое стоит назвать
TEMPO_REL = 0.18          # отличие темпа от среднего (доля)
PITCH_ST = 2.0            # сдвиг высоты голоса, полутоны
FINAL_ST = 2.0            # изменение тона в конце реплики, полутоны
STRESS_SCORE = 3.0        # порог выделенности слова (сумма трёх z-оценок)
STRESS_MARGIN = 1.0       # …и отрыв от следующего по выделенности слова
RANGE_REL = 0.3           # отличие размаха мелодики от обычного по записи (доля)

PARTICLES = {
    "吧": "смягчает побуждение или выражает предположение",
    "吗": "оформляет общий вопрос",
    "呢": "придаёт реплике разговорный, уточняющий оттенок",
    "啊": "добавляет эмоциональную окраску",
    "呀": "добавляет эмоциональную окраску",
    "嘛": "подаёт сказанное как очевидное",
    "啦": "сообщает о перемене, с эмоциональной окраской",
    "哦": "привлекает внимание, смягчает тон",
    "了": "",   # слишком частая и многозначная — не комментируется
}
QUESTION_WORDS = ["什么", "怎么", "为什么", "哪儿", "哪里", "多少", "谁", "啥", "哪", "几"]
# 儿 здесь — отдельный слог со своим значением, а не эризация.
NOT_ERHUA = {"女儿", "儿子", "婴儿", "幼儿", "孤儿", "少儿", "胎儿", "健儿", "宠儿", "患儿", "男儿", "儿女"}
WEAK = set("的了吗呢吧啊呀嘛着过得地")
STUTTER_PRONE = set("我你他她它这那就是不")
MAX_JUMP_ST = 12.0        # скачок тона больше октавы — сбой измерения, а не интонация


@dataclass
class Utterance:
    index: int
    speaker: int | None
    start: float
    end: float
    text: str
    pinyin: str
    syllables: int
    tempo: float = np.nan              # слогов в секунду, без пауз
    tempo_rel: float = np.nan          # отношение к среднему темпу записи
    loudness_db: float = np.nan
    loudness_rel: float = np.nan       # дБ относительно средней громкости речи в записи
    pitch_hz: float = np.nan           # средняя высота голоса
    pitch_rel_st: float = np.nan       # полутоны относительно обычной высоты этого говорящего
    pitch_range_st: float = np.nan     # размах мелодики, полутоны
    pitch_range_rel: float = np.nan    # отношение к обычному размаху в этой записи
    final_change_st: float = np.nan    # изменение тона на последних слогах, полутоны
    final_syllable: str = ""
    final_tone: int = 0
    stress_word: str = ""
    pauses: list[tuple[str, float]] = field(default_factory=list)   # (после какого слова, сек)
    erhua: list[str] = field(default_factory=list)
    particle: str = ""
    is_question: bool = False
    question_words: list[str] = field(default_factory=list)
    repeats: list[str] = field(default_factory=list)          # запинки
    reduplication: list[str] = field(default_factory=list)    # удвоения: 看看
    sandhi: list[str] = field(default_factory=list)


def _st(f_hz, ref_hz):
    return 12.0 * np.log2(np.asarray(f_hz, dtype=float) / ref_hz)


def _frames(times: np.ndarray, values: np.ndarray, spans) -> np.ndarray:
    """Значения кривой внутри отрезков [(start, end), …], без NaN."""
    mask = np.zeros(len(times), dtype=bool)
    for a, b in spans:
        mask |= (times >= a) & (times <= b)
    v = values[mask]
    return v[~np.isnan(v)]


def _text_features(u: Utterance, part: pd.DataFrame, seg: Segment) -> None:
    text = seg.text
    last = part["hanzi"].iloc[-1]
    if last in PARTICLES:
        u.particle = last
    u.is_question = bool(re.search(r"[？?]", text)) or u.particle == "吗"
    u.question_words = [w for w in QUESTION_WORDS if w in text]
    if "哪儿" in u.question_words or "哪里" in u.question_words:
        u.question_words = [w for w in u.question_words if w != "哪"]

    words = part.groupby("word_index", sort=True)["word"].first().tolist()
    u.erhua = sorted({w for w in words if len(w) > 1 and w.endswith("儿") and w not in NOT_ERHUA},
                     key=words.index)
    # Запинка: слово повторено подряд (这个这个) или через многоточие (他...他).
    # Повтор через запятую или точку — обычное построение фразы, не запинка.
    tokens = [t for t in jieba.lcut(text) if t.strip() and not re.fullmatch(r"[.…]+", t)]
    # Односложное удвоение (看看, 跪跪) — грамматика, а не запинка; исключение —
    # местоимения и служебные слова (他他, 这这).
    for a, b in zip(tokens, tokens[1:]):
        if a != b or not re.search(r"[一-鿿]", a):
            continue
        target = u.repeats if (len(a) >= 2 or a in STUTTER_PRONE) else u.reduplication
        if a not in target:
            target.append(a)

    changed = part[part["tone"] != part["tone_sandhi"]]
    for wi, g in changed.groupby("word_index", sort=True):
        whole = part[part["word_index"] == wi]
        u.sandhi.append(f"{whole['word'].iloc[0]} "
                        f"{'+'.join(map(str, whole['tone']))} → {'+'.join(map(str, whole['tone_sandhi']))}")


def measure(wav_path: str | Path, segments: list[Segment], table: pd.DataFrame,
            pitch_times: np.ndarray, pitch_hz: np.ndarray) -> list[Utterance]:
    """Измерить каждую реплику. `table` — таблица слогов из pipeline.build_table."""
    sound = parselmouth.Sound(str(wav_path))
    intensity = sound.to_intensity(minimum_pitch=100.0, time_step=0.01)
    i_times, i_db = intensity.xs(), intensity.values[0].astype(float)

    all_spans = list(zip(table["start"], table["end"]))
    loud_ref = float(np.mean(_frames(i_times, i_db, all_spans)))
    f_ref_all = float(np.median(_frames(pitch_times, pitch_hz, all_spans)))
    speaker_of = {i: s.speaker for i, s in enumerate(segments)}
    f_ref = {}
    for spk in set(speaker_of.values()):
        rows = table[table["segment"].map(speaker_of) == spk]
        v = _frames(pitch_times, pitch_hz, zip(rows["start"], rows["end"]))
        f_ref[spk] = float(np.median(v)) if len(v) >= 20 else f_ref_all

    out: list[Utterance] = []
    for i, seg in enumerate(segments):
        part = table[table["segment"] == i]
        if part.empty:
            continue
        u = Utterance(i, seg.speaker, seg.start, seg.end, seg.text,
                      " ".join(part["pinyin"]), len(part))
        spans = list(zip(part["start"], part["end"]))
        ref = f_ref[seg.speaker]

        # темп и паузы
        spoken = sum(w.end - w.start for w in seg.words if re.search(r"[一-鿿]", w.text))
        if spoken > 0:
            u.tempo = len(part) / spoken
        # Пауза на знаке препинания — обычная граница фразы; называем её, только
        # если она длинная. Пауза посреди фразы заметна всегда.
        found = []
        for a, b in zip(seg.words, seg.words[1:]):
            gap = b.start - a.end
            at_mark = a.text[-1:] in PUNCT
            if gap >= (LONG_PAUSE_SEC if at_mark else PAUSE_SEC):
                before = part[part["end"] <= a.end + 0.02]
                if len(before):
                    found.append((before["word"].iloc[-1], round(gap, 2)))
        u.pauses = sorted(sorted(found, key=lambda p: -p[1])[:3], key=found.index)

        # громкость
        db = _frames(i_times, i_db, spans)
        if len(db):
            u.loudness_db = float(db.mean())
            u.loudness_rel = u.loudness_db - loud_ref

        # высота и размах мелодики
        f0 = _frames(pitch_times, pitch_hz, spans)
        if len(f0) >= 5:
            u.pitch_hz = float(f0.mean())
            u.pitch_rel_st = float(_st(np.median(f0), ref))
            lo, hi = np.percentile(f0, [10, 90])
            u.pitch_range_st = float(_st(hi, lo))

        # конец реплики: наклон тона на двух последних слогах
        tail = part.tail(2)
        a, b = float(tail["start"].iloc[0]), float(tail["end"].iloc[-1])
        m = (pitch_times >= a) & (pitch_times <= b) & ~np.isnan(pitch_hz)
        u.final_syllable, u.final_tone = part["hanzi"].iloc[-1], int(part["tone_sandhi"].iloc[-1])
        if m.sum() >= 5:
            t, st = pitch_times[m], _st(pitch_hz[m], ref)
            slope = np.polyfit(t, st, 1)[0]
            change = float(slope * (t[-1] - t[0]))
            if abs(change) <= MAX_JUMP_ST:
                u.final_change_st = change

        # выделенное слово: громче, выше и длиннее соседних
        rows = []
        for wi, g in part.groupby("word_index", sort=True):
            word = g["word"].iloc[0]
            if all(ch in WEAK for ch in word):
                continue
            ws = list(zip(g["start"], g["end"]))
            wdb, wf0 = _frames(i_times, i_db, ws), _frames(pitch_times, pitch_hz, ws)
            if len(wdb) and len(wf0):
                rows.append((word, wdb.mean(), float(_st(wf0.max(), ref)), g["duration"].mean()))
        if len(rows) >= 4:
            arr = np.array([r[1:] for r in rows], dtype=float)
            sd = arr.std(axis=0)
            sd[sd == 0] = 1.0
            score = ((arr - arr.mean(axis=0)) / sd).sum(axis=1)
            ranked = np.sort(score)
            if ranked[-1] >= STRESS_SCORE and ranked[-1] - ranked[-2] >= STRESS_MARGIN:
                u.stress_word = rows[int(score.argmax())][0]

        _text_features(u, part, seg)
        out.append(u)

    tempos = np.array([u.tempo for u in out if u.syllables >= 3 and not np.isnan(u.tempo)])
    mean_tempo = float(tempos.mean()) if len(tempos) else np.nan
    ranges = np.array([u.pitch_range_st for u in out if u.syllables >= 4 and not np.isnan(u.pitch_range_st)])
    usual_range = float(np.median(ranges)) if len(ranges) else np.nan
    for u in out:
        u.tempo_rel = u.tempo / mean_tempo if mean_tempo and not np.isnan(u.tempo) else np.nan
        u.pitch_range_rel = u.pitch_range_st / usual_range if usual_range else np.nan
    return out


# ---------- описание словами ----------

def _n(x: float, digits: int = 1, sign: bool = False) -> str:
    s = f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"
    return s.replace(".", ",").replace("-", "−")


def _semitones(x: float) -> str:
    n = int(round(x))
    word = "полутон" if n % 10 == 1 and n % 100 != 11 else \
           "полутона" if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14) else "полутонов"
    return f"{n} {word}"


def describe(u: Utterance) -> str:
    """Абзац о реплике: что слышно в записи, с числами."""
    s: list[str] = []
    quote = f"«{u.text}»"

    # громкость и темп — одной фразой
    bits = []
    if not np.isnan(u.loudness_rel):
        if u.loudness_rel >= LOUD_DB:
            bits.append(f"с повышенной громкостью ({_n(u.loudness_rel, sign=True)} дБ к средней по записи)")
        elif u.loudness_rel <= -LOUD_DB:
            bits.append(f"тише остальных ({_n(u.loudness_rel, sign=True)} дБ к средней по записи)")
        else:
            bits.append("со средней громкостью")
    if u.syllables >= 3 and not np.isnan(u.tempo_rel):
        if u.tempo_rel >= 1 + TEMPO_REL:
            bits.append(f"в ускоренном темпе ({_n(u.tempo)} слога в секунду)")
        elif u.tempo_rel <= 1 - TEMPO_REL:
            bits.append(f"в замедленном темпе ({_n(u.tempo)} слога в секунду)")
        else:
            bits.append(f"в обычном темпе ({_n(u.tempo)} слога в секунду)")
    s.append(f"Реплика {quote} произносится " + (" и ".join(bits) if bits else "коротко") + ".")

    # высота и мелодика
    if not np.isnan(u.pitch_rel_st):
        if u.pitch_rel_st >= PITCH_ST:
            s.append(f"Голос выше обычного для этого говорящего ({_n(u.pitch_rel_st, sign=True)} полутона).")
        elif u.pitch_rel_st <= -PITCH_ST:
            s.append(f"Голос ниже обычного для этого говорящего ({_n(u.pitch_rel_st, sign=True)} полутона).")
    if not np.isnan(u.pitch_range_rel) and u.syllables >= 4:
        if u.pitch_range_rel >= 1 + RANGE_REL:
            s.append(f"Мелодика подвижнее обычного: размах {_semitones(u.pitch_range_st)}.")
        elif u.pitch_range_rel <= 1 - RANGE_REL:
            s.append(f"Мелодика ровнее обычного: размах {_semitones(u.pitch_range_st)}.")

    # конец реплики
    if not np.isnan(u.final_change_st):
        d = u.final_change_st
        if d >= FINAL_ST:
            line = f"К концу тон повышается ({_n(d, sign=True)} полутона на «{u.final_syllable}»)"
            line += (": восходящая интонация" if u.final_tone != 2 else
                     "; часть подъёма — собственный 2-й тон этого слога")
            s.append(line + ".")
        elif d <= -FINAL_ST:
            line = f"К концу тон понижается ({_n(d, sign=True)} полутона на «{u.final_syllable}»)"
            line += (": нисходящая интонация" if u.final_tone != 4 else
                     "; это совпадает с падающим 4-м тоном слога")
            s.append(line + ".")
        else:
            s.append("Конец реплики ровный, без заметного подъёма или спада тона.")

    if u.stress_word:
        s.append(f"Просодически выделено «{u.stress_word}»: оно громче, выше и длиннее соседних слов.")
    for after, dur in u.pauses:
        s.append(f"Пауза {_n(dur)} с после «{after}».")
    if u.repeats:
        s.append("Повтор " + ", ".join(f"«{r}…{r}»" for r in u.repeats) + " — запинка.")
    if u.reduplication:
        s.append("Удвоение " + ", ".join(f"«{r}{r}»" for r in u.reduplication)
                 + " придаёт действию оттенок краткости, непринуждённости.")

    # то, что видно в тексте
    if u.is_question:
        if u.question_words:
            s.append("Это вопрос с вопросительным словом "
                     + ", ".join(f"«{w}»" for w in u.question_words) + ".")
        elif u.particle == "吗" or re.search(r"吗\s*[？?]", u.text):
            s.append("Это общий вопрос с частицей «吗».")
        else:
            s.append("Это вопрос без вопросительного слова: вопросительность передаёт интонация.")
    if u.erhua:
        s.append("Эризация (儿化): " + ", ".join(f"«{w}»" for w in u.erhua)
                 + " — черта разговорной речи северной нормы.")
    if u.particle and PARTICLES[u.particle] and not (u.particle == "吗" and u.is_question):
        s.append(f"Конечная частица «{u.particle}» {PARTICLES[u.particle]}.")
    if u.sandhi:
        s.append("Сандхи тонов: " + "; ".join(u.sandhi) + ".")
    return " ".join(s)


def to_frame(utterances: list[Utterance]) -> pd.DataFrame:
    """Таблица измерений: по строке на реплику."""
    rows = []
    for u in utterances:
        rows.append({
            "speaker": u.speaker, "start": round(u.start, 2), "end": round(u.end, 2),
            "text": u.text, "pinyin": u.pinyin, "syllables": u.syllables,
            "tempo_syl_per_s": round(u.tempo, 2), "loudness_rel_db": round(u.loudness_rel, 1),
            "pitch_hz": round(u.pitch_hz), "pitch_rel_st": round(u.pitch_rel_st, 1),
            "pitch_range_st": round(u.pitch_range_st, 1),
            "final_change_st": round(u.final_change_st, 1), "final_tone": u.final_tone,
            "stress_word": u.stress_word,
            "pauses": "; ".join(f"{a} {d}s" for a, d in u.pauses),
            "erhua": " ".join(u.erhua), "particle": u.particle, "question": u.is_question,
            "sandhi": "; ".join(u.sandhi),
        } if not np.isnan(u.pitch_hz) else {
            "speaker": u.speaker, "start": round(u.start, 2), "end": round(u.end, 2),
            "text": u.text, "pinyin": u.pinyin, "syllables": u.syllables,
        })
    return pd.DataFrame(rows)
