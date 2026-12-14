"""Иероглифы -> пиньинь, тон, инициаль, финаль, МФА.

Тон даётся в двух видах:
    tone        словарный (как в словаре)
    tone_sandhi после правил сандхи (например, 你好: 3+3 -> 2+3; 不 перед 4-м тоном -> 2-й)
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import jieba
from pypinyin import Style, lazy_pinyin

jieba.setLogLevel(logging.WARNING)      # без служебных строк о загрузке словаря

HANZI = re.compile(r"[一-鿿]")

# Числовая запись тона по пятиуровневой шкале Чжао Юаньжэня (образцовое произношение).
CHAO = {1: "55", 2: "35", 3: "214", 4: "51", 5: "—"}
TONE_NAMES = {1: "1 (ровный)", 2: "2 (восходящий)", 3: "3 (нисходяще-восходящий)",
              4: "4 (падающий)", 5: "нейтральный"}


@dataclass
class Syllable:
    hanzi: str
    pinyin: str          # с диакритикой: nǐ
    pinyin_num: str      # с цифрой: ni3
    tone: int            # 1-4, 5 = нейтральный
    tone_sandhi: int     # тон после сандхи
    initial: str         # инициаль (может быть пустой: 爱 ài)
    final: str           # финаль
    ipa: str             # МФА с тоновыми буквами
    word: str = ""       # слово, в которое входит слог (по jieba)
    word_index: int = 0  # номер слова в строке


def _tone_of(pinyin_num: str) -> int:
    return int(pinyin_num[-1]) if pinyin_num and pinyin_num[-1].isdigit() else 5


def to_ipa(pinyin_num: str) -> str:
    """ni3 -> МФА. Пустая строка, если слог не разобран."""
    try:
        from pinyin_to_ipa import pinyin_to_ipa
        variants = pinyin_to_ipa(pinyin_num)
        return "".join(next(iter(variants)))
    except Exception:
        return ""


def annotate(text: str) -> list[Syllable]:
    """Разобрать строку: по одной записи на каждый иероглиф, в порядке текста.

    Знаки препинания, цифры и латиница пропускаются.
    Текст сначала делится на слова (jieba) — так точнее читаются многозначные
    иероглифы (行: xíng / háng) и работает сандхи тонов.
    """
    words = [w for w in jieba.lcut(text) if HANZI.search(w)]
    out: list[Syllable] = []
    for word_index, word in enumerate(words):
        chars = HANZI.findall(word)
        clean = "".join(chars)
        kw = dict(neutral_tone_with_five=True, errors="ignore")
        marks = lazy_pinyin(clean, style=Style.TONE, errors="ignore")
        nums = lazy_pinyin(clean, style=Style.TONE3, **kw)
        sandhi = lazy_pinyin(clean, style=Style.TONE3, tone_sandhi=True, **kw)
        initials = lazy_pinyin(clean, style=Style.INITIALS, strict=False, errors="ignore")
        finals = lazy_pinyin(clean, style=Style.FINALS, strict=False, errors="ignore")
        if not (len(chars) == len(marks) == len(nums) == len(sandhi) == len(initials) == len(finals)):
            continue  # редкий иероглиф, которого нет в словаре pypinyin
        for i, ch in enumerate(chars):
            out.append(Syllable(
                hanzi=ch, pinyin=marks[i], pinyin_num=nums[i],
                tone=_tone_of(nums[i]), tone_sandhi=_tone_of(sandhi[i]),
                initial=initials[i], final=finals[i],
                ipa=to_ipa(sandhi[i]), word=clean, word_index=word_index,
            ))
    return out
