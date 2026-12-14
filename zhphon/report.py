"""Тексты, сводки, графики и сохранение результатов."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import prosody
from .phonetics import CHAO, TONE_NAMES
from .pipeline import Result

# Шрифты с иероглифами: Windows, macOS, Linux.
matplotlib.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC",
    "WenQuanYi Zen Hei", "Arial Unicode MS", "DejaVu Sans",
]
matplotlib.rcParams["axes.unicode_minus"] = False

TONE_COLORS = {1: "#2a78d6", 2: "#1baf7a", 3: "#eda100", 4: "#e34948", 5: "#8a8a8a"}


def _clock(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


# ---------- тексты ----------

def transcript(res: Result, pinyin: bool = False) -> str:
    """Реплики в виде «Speaker 1: 00:00:23 — текст». pinyin=True — с пиньинем под каждой."""
    lines = []
    for i, seg in enumerate(res.segments):
        lines.append(f"Speaker {seg.speaker}: {_clock(seg.start)} — {seg.text}")
        if pinyin:
            part = res.syllables[res.syllables["segment"] == i]
            lines.append("    " + " ".join(part["pinyin"]))
    return "\n".join(lines)


def analysis(res: Result) -> str:
    """Разбор словами: по абзацу на реплику."""
    return "\n\n".join(prosody.describe(u) for u in res.utterances)


def document(res: Result, title: str | None = None, interpretation: str | None = None) -> str:
    """Готовый документ (Markdown): реплики и разбор под ними.

    interpretation — текст толкования (interpret.interpret); если дан, идёт первым
    разделом, а разбор по измерениям — после него, как опора для проверки.
    """
    title = title or res.video_path.stem
    body = transcript(res).replace("\n", "\n\n")
    doc = f"# {title}\n\n{body}\n\n"
    if interpretation:
        doc += f"## Анализ\n\n{interpretation.strip()}\n\n## Измерения по репликам\n\n{analysis(res)}\n"
    else:
        doc += f"## Анализ\n\n{analysis(res)}\n"
    return doc


def utterance_card(res: Result, index: int, image: str | None = None) -> str:
    """Полный разбор одной реплики (Markdown): текст, пиньинь, слоги, график, описание."""
    seg = res.segments[index]
    part = res.syllables[res.syllables["segment"] == index]
    u = next((x for x in res.utterances if x.index == index), None)
    lines = [f"## Реплика {index + 1} — Speaker {seg.speaker}, {_clock(seg.start)}", "",
             f"**{seg.text}**", "", " ".join(part["pinyin"]), ""]
    lines += ["| иероглиф | пиньинь | тон | МФА | длительность, с | высота, Гц |",
              "|---|---|---|---|---|---|"]
    for _, r in part.iterrows():
        tone = str(r["tone"]) if r["tone"] == r["tone_sandhi"] else f"{r['tone']} → {r['tone_sandhi']}"
        f0 = "—" if r["f0_hz"] != r["f0_hz"] else f"{int(r['f0_hz'])}"
        lines.append(f"| {r['hanzi']} | {r['pinyin']} | {tone} | {r['ipa']} | {r['duration']:.2f} | {f0} |")
    lines.append("")
    if image:
        lines += [f"![высота тона реплики {index + 1}]({image})", ""]
    if u is not None:
        lines += [prosody.describe(u), ""]
    return "\n".join(lines)


# ---------- сводки ----------

def summary(res: Result) -> dict:
    t = res.syllables
    us = res.utterances
    total = float(res.segments[-1].end - res.segments[0].start)
    tempos = [u.tempo for u in us if u.syllables >= 3 and u.tempo == u.tempo]
    return {
        "длительность, с": round(total, 1),
        "реплик": len(res.segments),
        "говорящих": len({s.speaker for s in res.segments}),
        "слогов (иероглифов)": int(len(t)),
        "разных слогов": int(t["pinyin_num"].nunique()),
        "средний темп, слогов в секунду": round(float(np.mean(tempos)), 2) if tempos else None,
        "диапазон голосов, Гц": [round(res.f_min), round(res.f_max)],
        "вопросов": sum(u.is_question for u in us),
        "слогов, изменённых сандхи тонов": int((t["tone"] != t["tone_sandhi"]).sum()),
    }


def speakers_table(res: Result) -> pd.DataFrame:
    """По строке на говорящего: сколько сказал и как звучит."""
    rows = []
    for spk in sorted({u.speaker for u in res.utterances}):
        us = [u for u in res.utterances if u.speaker == spk]
        f0 = [u.pitch_hz for u in us if u.pitch_hz == u.pitch_hz]
        tempo = [u.tempo for u in us if u.syllables >= 3 and u.tempo == u.tempo]
        rows.append({
            "говорящий": f"Speaker {spk}",
            "реплик": len(us),
            "слогов": sum(u.syllables for u in us),
            "средняя высота голоса, Гц": round(float(np.mean(f0))) if f0 else None,
            "темп, слогов в секунду": round(float(np.mean(tempo)), 1) if tempo else None,
            "громкость к средней, дБ": round(float(np.nanmean([u.loudness_rel for u in us])), 1),
        })
    return pd.DataFrame(rows)


def tone_table(res: Result) -> pd.DataFrame:
    """Сколько слогов каждого тона (после сандхи) и их средняя длительность."""
    t = res.syllables
    g = t.groupby("tone_sandhi")
    return pd.DataFrame({
        "тон": [TONE_NAMES[k] for k in g.groups],
        "образец (шкала Чжао)": [CHAO[k] for k in g.groups],
        "слогов": g.size().values,
        "доля, %": (g.size().values / len(t) * 100).round(1),
        "средняя длительность, с": g["duration"].mean().round(3).values,
    })


def counts(res: Result, column: str, top: int = 15) -> pd.DataFrame:
    """Частоты инициалей (`initial`), финалей (`final`) или слогов (`pinyin`)."""
    s = res.syllables[column].replace("", "∅ (нет)").value_counts().head(top)
    return pd.DataFrame({column: s.index, "раз": s.values,
                         "доля, %": (s.values / len(res.syllables) * 100).round(1)})


def sandhi_cases(res: Result) -> pd.DataFrame:
    """Слоги, тон которых изменило сандхи."""
    t = res.syllables
    return t.loc[t["tone"] != t["tone_sandhi"],
                 ["word", "hanzi", "pinyin", "tone", "tone_sandhi", "start"]].reset_index(drop=True)


# ---------- графики ----------

def plot_pitch(res: Result, segment: int = 0, ax=None):
    """Кривая высоты тона одной реплики с границами слогов и пиньинем."""
    seg = res.segments[segment]
    part = res.syllables[res.syllables["segment"] == segment]
    ax = ax or plt.subplots(figsize=(max(8, len(part) * 0.6), 3.8))[1]
    m = (res.pitch_times >= seg.start - 0.05) & (res.pitch_times <= seg.end + 0.05)
    ax.plot(res.pitch_times[m], res.pitch_hz[m], ".", color="#333333", ms=3.5)
    voiced = res.pitch_hz[m][np.isfinite(res.pitch_hz[m])]
    top = float(voiced.max()) if len(voiced) else res.f_max
    low = float(voiced.min()) if len(voiced) else res.f_min
    for _, r in part.iterrows():
        color = TONE_COLORS[r["tone_sandhi"]]
        ax.axvspan(r["start"], r["end"], color=color, alpha=0.13, lw=0)
        ax.axvline(r["start"], color="#bbbbbb", lw=0.5)
        mid = (r["start"] + r["end"]) / 2
        ax.text(mid, top * 1.16, r["hanzi"], ha="center", va="bottom", fontsize=12)
        ax.text(mid, top * 1.06, r["pinyin"], ha="center", va="bottom", fontsize=8, color=color)
    ax.set_ylim(low * 0.9, top * 1.34)
    ax.set_xlabel("время, с")
    ax.set_ylabel("F0, Гц")
    ax.set_title(f"Реплика {segment + 1} (Speaker {seg.speaker}): высота тона по слогам", fontsize=10)
    handles = [plt.Rectangle((0, 0), 1, 1, color=TONE_COLORS[k], alpha=0.4) for k in TONE_COLORS]
    ax.legend(handles, ["1", "2", "3", "4", "нейтр."], title="тон слога", fontsize=8,
              title_fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    return ax


def plot_overview(res: Result, ax=None):
    """Вся запись: реплики по времени, высота полосы — громкость, цвет — говорящий."""
    ax = ax or plt.subplots(figsize=(10, 3.2))[1]
    palette = ["#2a78d6", "#e34948", "#1baf7a", "#eda100", "#4a3aa7", "#e87ba4", "#008593"]
    seen = set()
    for u in res.utterances:
        if u.loudness_rel != u.loudness_rel:
            continue
        color = palette[(u.speaker - 1) % len(palette)]
        label = f"Speaker {u.speaker}" if u.speaker not in seen else None
        seen.add(u.speaker)
        ax.bar(u.start, u.loudness_rel, width=u.end - u.start, align="edge",
               color=color, alpha=0.75, label=label)
    ax.axhline(0, color="#555555", lw=0.8)
    ax.set_xlabel("время, с")
    ax.set_ylabel("громкость к средней, дБ")
    ax.set_title("Реплики по времени: кто говорит и насколько громко", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def plot_tone_counts(res: Result, ax=None):
    ax = ax or plt.subplots(figsize=(5.5, 3.4))[1]
    s = res.syllables["tone_sandhi"].value_counts().sort_index()
    bars = ax.bar([TONE_NAMES[k].split(" (")[0] for k in s.index], s.values,
                  color=[TONE_COLORS[k] for k in s.index])
    ax.bar_label(bars, fontsize=9)
    ax.set_ylabel("слогов")
    ax.set_title("Сколько слогов каждого тона", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    return ax


# ---------- сохранение ----------

def save(res: Result, out_dir: str | Path | None = None, interpretation: str | None = None) -> Path:
    """Записать разбор, таблицы, сводку и графики в папку."""
    out = Path(out_dir) if out_dir else res.wav_path.parent
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.md").write_text(document(res, interpretation=interpretation), encoding="utf-8")
    (out / "transcript.txt").write_text(transcript(res, pinyin=True) + "\n", encoding="utf-8")
    prosody.to_frame(res.utterances).to_csv(out / "utterances.csv", index=False, encoding="utf-8-sig")
    res.syllables.to_csv(out / "syllables.csv", index=False, encoding="utf-8-sig")
    (out / "summary.json").write_text(
        json.dumps(summary(res), ensure_ascii=False, indent=2), encoding="utf-8")
    for name, draw in [("overview.png", plot_overview), ("tone_counts.png", plot_tone_counts)]:
        ax = draw(res)
        ax.figure.tight_layout()
        ax.figure.savefig(out / name, dpi=130, bbox_inches="tight")
        plt.close(ax.figure)
    # Каждая реплика отдельно: график высоты тона и карточка с разбором.
    cards = [f"# {res.video_path.stem}: разбор по репликам", ""]
    for i in range(len(res.segments)):
        name = f"pitch_utterance{i + 1}.png"
        ax = plot_pitch(res, segment=i)
        ax.figure.tight_layout()
        ax.figure.savefig(out / name, dpi=110, bbox_inches="tight")
        plt.close(ax.figure)
        cards.append(utterance_card(res, i, image=name))
    (out / "utterances.md").write_text("\n".join(cards), encoding="utf-8")
    return out
