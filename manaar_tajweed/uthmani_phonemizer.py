from __future__ import annotations

import dataclasses
import functools
import json
import os
import urllib.request
import zipfile
from pathlib import Path
from typing import Iterator

from .inventory import (
    BASE_TO_QALQALAH,
    GHUNNAH_MARKS,
    HEAVY_PHONEMES,
    IKHFA_LETTERS,
    ISTILA_LETTERS,
    LONG_TO_SHORT,
    LONG_VOWELS,
    MADD_MARKS,
    NOISE_CHAR,
    NONE_SILENCE,
    QALQALAH_SOUNDS,
    SHADDAH_MARKS,
    SHORT_TO_LONG,
    SHORT_VOWELS,
    SUKUN,
    THROAT_LETTERS,
    VOWEL_TO_HARAKAT,
    VOWELS,
    base_letter,
    encode_sounds,
)

TajweedVec = tuple[float, float, float, float, float, float]

_WAQF_ORNAMENTS: frozenset[str] = frozenset("\u0640\u06d6\u06d7\u06d8\u06d9\u06da\u06db\u06de\u06e9")
_COMBINING_MARKS: frozenset[str] = frozenset(
    "\u064b\u064c\u064d\u064e\u064f\u0650\u0651\u0652\u0653\u0670"
    "\u06dc\u06df\u06e0\u06e1\u06e2\u06e3\u06ea\u06eb\u06ec\u06ed"
    "\u08f0\u08f1\u08f2"
)

MUQATTAAT_LOCATIONS: frozenset[tuple[int, int]] = frozenset({
    (2, 1), (3, 1), (7, 1), (10, 1), (11, 1), (12, 1), (13, 1), (14, 1), (15, 1),
    (19, 1), (20, 1), (26, 1), (27, 1), (28, 1), (29, 1), (30, 1), (31, 1), (32, 1),
    (36, 1), (38, 1), (40, 1), (41, 1), (42, 1), (42, 2), (43, 1), (44, 1), (45, 1),
    (46, 1), (50, 1), (68, 1),
})

_MUQATTAAT_LETTER_SPECS: dict[str, tuple[str, str]] = {
    "ا": ("ءaلiف", "-----"),
    "ح": ("حā", "-m"),
    "ط": ("طā", "-m"),
    "ه": ("هā", "-m"),
    "ي": ("يā", "-m"),
    "ر": ("ʀā", "-m"),
    "ك": ("كāف", "-l-"),
    "ل": ("لāم", "-l-"),
    "م": ("مīم", "-l-"),
    "ن": ("نūن", "-l-"),
    "س": ("سīن", "-l-"),
    "ص": ("صāد", "-l-"),
    "ق": ("قāف", "-l-"),
    "ع": ("عaين", "----"),
}

# The 5 Hafs plural verbs whose original 3rd radical was ya' plus the classic hamzat al-wasl nouns.
_KASRA_WASLA_PREFIXES: tuple[str, ...] = (
    "ٱقْضُو",
    "ٱبْنُو",
    "ٱمْشُو",
    "ٱئْتُو",
    "ٱمْتَازُو",
    "ٱسْم",
    "ٱبْن",
    "ٱمْر",
    "ٱثْن",
)

# Obligatory Hafs sakt word positions: (surah, ayah, 0-based word index).
HAFS_SAKT_POSITIONS: frozenset[tuple[int, int, int]] = frozenset({
    (18, 1, 10),
    (36, 52, 5),
    (75, 27, 1),
    (83, 14, 1),
})


@dataclasses.dataclass(frozen=True)
class WordPhonetics:
    surah: int
    ayah: int
    word_index: int
    text_uthmani: str
    sounds: str
    marks: str
    stops: tuple[str, ...]
    opening: str
    joined: str
    active_sounds: str
    active_marks: str
    phoneme_ids: list[int]
    harakat_target: list[int]
    tajweed_mask: list[TajweedVec]
    start_phoneme: int
    end_phoneme: int

    def to_tsv_entry(self) -> tuple[str, str, str, str, str]:
        stop_str = "|".join(s for s in self.stops if s)
        if stop_str == self.sounds:
            stop_str = ""
        joined_str = self.joined if (self.joined and self.joined != self.sounds) else ""
        return (self.sounds, self.marks, stop_str, self.opening, joined_str)


@dataclasses.dataclass(frozen=True)
class AyahPhonetics:
    surah: int
    ayah: int
    text_uthmani: str
    words: list[WordPhonetics]
    sounds: str
    marks: str
    phoneme_ids: list[int]
    harakat_target: list[int]
    tajweed_mask: list[TajweedVec]


@dataclasses.dataclass
class _Grapheme:
    ch: str
    fatha: bool = False
    kasra: bool = False
    damma: bool = False
    tanween: str = ""
    shaddah: bool = False
    sukun: bool = False
    maddah: bool = False
    dagger_alif: bool = False
    rounded_zero: bool = False
    rect_zero: bool = False
    iqlab: bool = False
    high_seen: bool = False
    low_seen: bool = False
    imalah: bool = False
    ishmam: bool = False
    tashil: bool = False

    @property
    def short_vowel(self) -> str:
        if self.fatha or self.imalah:
            return "a"
        if self.kasra:
            return "i"
        if self.damma:
            return "u"
        return ""

    @property
    def has_own_vowel(self) -> bool:
        return bool(self.fatha or self.kasra or self.damma or self.tanween or self.imalah)


@dataclasses.dataclass
class _Token:
    ch: str
    mark: str = "-"
    from_ta_marbuta: bool = False
    from_tanween: str = ""
    rect_zero_alif: bool = False
    imalah_ra: bool = False
    bare_final_consonant: bool = False


def words_of_ayah(ayah_text: str) -> list[str]:
    return [
        tok
        for tok in ayah_text.strip().split()
        if any("\u0621" <= c <= "\u064a" or c in "\u0670\u0671" for c in tok)
    ]


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _parse_uthmani_file(path: Path) -> dict[tuple[int, int], str]:
    if path.suffix == ".tsv":
        out: dict[tuple[int, int], str] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split("\t", 2)
            if len(parts) < 3 or not parts[0].strip().isdigit():
                continue
            out[(int(parts[0]), int(parts[1]))] = parts[2].strip()
        return out
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            raw = json.loads(zf.read("uthmani.json").decode("utf-8"))
        return {
            (int(k.split(":")[0]), int(k.split(":")[1])): v["text"]
            for k, v in raw.items()
        }
    raw = json.loads(path.read_text(encoding="utf-8"))
    if "verses" in raw:
        return {
            (int(v["verse_key"].split(":")[0]), int(v["verse_key"].split(":")[1])): v["text_uthmani"]
            for v in raw["verses"]
        }
    return {
        (int(k.split(":")[0]), int(k.split(":")[1])): (v["text"] if isinstance(v, dict) else str(v))
        for k, v in raw.items()
    }


@functools.lru_cache(maxsize=4)
def _load_uthmani_cached(resolved_path: str) -> dict[tuple[int, int], str]:
    if resolved_path:
        return _parse_uthmani_file(Path(resolved_path))

    env_path = os.environ.get("MANAAR_UTHMANI_PATH")
    candidates: list[Path] = []
    if env_path:
        candidates.append(Path(env_path))
    root = _repo_root()
    candidates.extend([
        root / "data" / "uthmani_quran.tsv",
        Path.home() / ".cache" / "manaar_tajweed" / "uthmani.json",
    ])

    for path in candidates:
        if path.exists():
            verses = _parse_uthmani_file(path)
            if len(verses) == 6236:
                return verses

    cache_file = Path.home() / ".cache" / "manaar_tajweed" / "uthmani.json"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        "https://api.quran.com/api/v4/quran/verses/uthmani",
        headers={"User-Agent": "ManaarTajweed/1.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    verses_json = {
        v["verse_key"]: {"text": v["text_uthmani"]}
        for v in payload["verses"]
    }
    if len(verses_json) != 6236:
        raise RuntimeError(f"Expected 6236 Uthmani verses, got {len(verses_json)}")
    cache_file.write_text(json.dumps(verses_json, ensure_ascii=False), encoding="utf-8")
    return {
        (int(k.split(":")[0]), int(k.split(":")[1])): v["text"]
        for k, v in verses_json.items()
    }


def load_uthmani_quran(source_path: Path | None = None) -> dict[tuple[int, int], str]:
    key = str(Path(source_path).resolve()) if source_path is not None else ""
    return _load_uthmani_cached(key)


@functools.lru_cache(maxsize=1)
def surah_ayah_counts() -> dict[int, int]:
    quran = load_uthmani_quran()
    counts: dict[int, int] = {}
    for s, a in quran:
        if a > counts.get(s, 0):
            counts[s] = a
    return counts


def ayah_count(surah: int) -> int:
    return surah_ayah_counts().get(int(surah), 0)


def targets_for_sounds(
    sounds: str,
    marks: str | None = None,
) -> tuple[list[int], list[int], list[TajweedVec]]:
    n = len(sounds)
    mrk = marks if (marks is not None and len(marks) == n) else ("-" * n)
    phoneme_ids = encode_sounds(sounds)
    harakat_target: list[int] = []
    tajweed_mask: list[TajweedVec] = []

    for idx, ch in enumerate(sounds):
        mk = mrk[idx]
        if ch == NOISE_CHAR:
            harakat_target.append(NONE_SILENCE)
            tajweed_mask.append((0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
            continue

        if ch in VOWEL_TO_HARAKAT:
            h_cls = VOWEL_TO_HARAKAT[ch]
        elif idx + 1 < n and sounds[idx + 1] in VOWEL_TO_HARAKAT:
            h_cls = VOWEL_TO_HARAKAT[sounds[idx + 1]]
        else:
            h_cls = SUKUN
        harakat_target.append(h_cls)

        is_shaddah = 1.0 if mk in SHADDAH_MARKS else 0.0
        is_ghunnah = 1.0 if (ch in ("ŋ", "ɱ") or mk in GHUNNAH_MARKS) else 0.0
        is_tafkheem = 1.0 if (
            ch in HEAVY_PHONEMES
            or (ch == "ā" and idx > 0 and sounds[idx - 1] in HEAVY_PHONEMES)
        ) else 0.0
        is_qalqalah = 1.0 if (ch in QALQALAH_SOUNDS or mk == "q") else 0.0
        is_madd_hold = 1.0 if (mk in MADD_MARKS or ch in LONG_VOWELS) else 0.0
        tajweed_mask.append((
            is_shaddah,
            is_ghunnah,
            is_tafkheem,
            is_qalqalah,
            is_madd_hold,
            1.0,
        ))

    return phoneme_ids, harakat_target, tajweed_mask


def _parse_graphemes(word: str) -> list[_Grapheme]:
    # In 2:72 فَٱدَّٰرَْٰٔتُمْ (U+0670 + U+0654), superscript alif is the seat of hamza, not long ā.
    word = word.replace("\u0670\u0654", "\u0654")
    gs: list[_Grapheme] = []
    for c in word:
        if c in _WAQF_ORNAMENTS:
            continue
        if c in _COMBINING_MARKS:
            if not gs:
                continue
            g = gs[-1]
            if c == "\u064e":
                g.fatha = True
            elif c == "\u0650":
                g.kasra = True
            elif c == "\u064f":
                g.damma = True
            elif c in "\u064b\u08f0":
                g.tanween = "a"
            elif c in "\u064d\u08f2":
                g.tanween = "i"
            elif c in "\u064c\u08f1":
                g.tanween = "u"
            elif c == "\u0651":
                g.shaddah = True
            elif c in "\u0652\u06e1":
                g.sukun = True
            elif c == "\u0653":
                g.maddah = True
            elif c == "\u0670":
                g.dagger_alif = True
            elif c == "\u06df":
                g.rounded_zero = True
            elif c == "\u06e0":
                g.rect_zero = True
            elif c in "\u06e2\u06ed":
                g.iqlab = True
            elif c == "\u06dc":
                g.high_seen = True
            elif c == "\u06e3":
                g.low_seen = True
            elif c == "\u06ea":
                g.imalah = True
            elif c == "\u06eb":
                g.ishmam = True
            elif c == "\u06ec":
                g.tashil = True
        else:
            gs.append(_Grapheme(c))
    return gs


def _wasla_vowel(word: str, gs: list[_Grapheme]) -> str:
    if len(gs) >= 2 and gs[1].ch == "ل":
        # Form VIII verbs whose root starts with lam (ٱلْتَقَى, ٱلْتَفَّتِ) carry explicit sukun on lam before ت.
        if gs[1].sukun and len(gs) >= 3 and gs[2].ch == "ت":
            return "i"
        return "a"
    if any(word.startswith(p) for p in _KASRA_WASLA_PREFIXES):
        return "i"
    if len(gs) >= 2 and gs[1].shaddah:
        return "u" if gs[1].damma else "i"
    if len(gs) >= 3 and gs[2].damma:
        return "u"
    return "i"


def _is_allah_word(word: str) -> bool:
    plain = "".join(c for c in word if "\u0621" <= c <= "\u064a" or c == "\u0671")
    return plain in (
        "ٱلله", "والله", "فالله", "تالله", "بالله", "لله", "ولله", "فلله",
        "ٱللهم", "ءالله", "أبالله", "أفبالله", "وتالله",
    ) or plain.endswith("ٱلله") or (plain.endswith("لله") and "لَّه" in word)


def _map_consonant(g: _Grapheme) -> str:
    c = g.ch
    if c in "ءأإؤئ\u0654":
        return "ء"
    if c == "\u06e8":
        return "ن"
    if c == "ة":
        return "ت"
    if c == "ص" and g.high_seen:
        return "س"
    if c == "\u06e5":
        return "و"
    if c in "\u06e6\u06e7\u0649":
        return "ي"
    return c


def _compile_muqattaat(
    surah: int,
    ayah: int,
    word: str,
    next_word: str | None,
) -> tuple[str, str, list[str], str, str]:
    letters = [c for c in word if "\u0621" <= c <= "\u064a"]
    parts = [list(_MUQATTAAT_LETTER_SPECS[c]) for c in letters]
    sounds: list[str] = []
    marks: list[str] = []

    for idx, (s_part, m_part) in enumerate(parts):
        s_chars = list(s_part)
        m_chars = list(m_part)
        if idx + 1 < len(parts):
            nxt_first = parts[idx + 1][0][0]
            if s_chars[-1] in ("م", "ن") and nxt_first == "م":
                s_chars.pop()
                m_chars.pop()
                parts[idx + 1][1] = "g" + parts[idx + 1][1][1:]
            elif s_chars[-1] == "ن" and nxt_first in IKHFA_LETTERS:
                s_chars[-1] = "ŋ"
                m_chars[-1] = "h"
        else:
            if s_chars[-1] in BASE_TO_QALQALAH:
                s_chars[-1] = BASE_TO_QALQALAH[s_chars[-1]]
                m_chars[-1] = "q"
        sounds.extend(s_chars)
        marks.extend(m_chars)

    snd = "".join(sounds)
    mrk = "".join(marks)
    stops: list[str] = []
    joined = ""

    # 27:1 طسٓ تِلْكَ: noon of سīن undergoes ikhfa before تِلْكَ in wasl, plain طāسīن on stop.
    if next_word is not None and snd.endswith("ن"):
        nxt_g = _parse_graphemes(next_word)
        if nxt_g and nxt_g[0].ch in IKHFA_LETTERS:
            stops = [snd]
            snd = snd[:-1] + "ŋ"
            mrk = mrk[:-1] + "h"

    # 3:1 الٓمٓ joined into 3:2 ٱللَّهُ opens meem with fatha (ءaلiفلāمīمa).
    if (surah, ayah) == (3, 1):
        joined = snd + "a"

    return snd, mrk, stops, "", joined


def _build_base_tokens(
    word: str,
    raw_gs: list[_Grapheme],
    include_wasla: bool,
) -> tuple[list[_Token], str]:
    gs = [g for g in raw_gs if not g.rounded_zero]
    tokens: list[_Token] = []
    opening = ""
    n = len(gs)
    i = 0

    if n > 0 and gs[0].ch == "\u0671":
        wv = _wasla_vowel(word, gs)
        if include_wasla:
            # Ibdal on ibtida when second letter is sakin hamza (ٱئْتُونِى -> ءīتūنī).
            if n >= 2 and gs[1].ch in "ءأإؤئ\u0654" and not gs[1].has_own_vowel and not gs[1].shaddah:
                tokens.append(_Token("ء"))
                tokens.append(_Token(SHORT_TO_LONG[wv], mark="m"))
                i = 2
            else:
                tokens.append(_Token("ء"))
                tokens.append(_Token(wv))
                i = 1
        else:
            opening = "ء" + wv
            i = 1
        if i == 1 and i < n and gs[i].ch == "ل" and not gs[i].sukun and not gs[i].has_own_vowel and not gs[i].shaddah:
            i += 1
    elif n > 0 and gs[0].ch == "ل" and gs[0].sukun:
        # Graphic alif wasla omitted in Uthmani rasm on لْـَٔيْكَةِ (26:176, 38:13).
        if include_wasla:
            tokens.append(_Token("ء"))
            tokens.append(_Token("a"))
        else:
            opening = "ءa"

    while i < n:
        g = gs[i]
        if g.ch == "\u0671":
            i += 1
            if i < n and gs[i].ch == "ل" and not gs[i].sukun and not gs[i].has_own_vowel and not gs[i].shaddah:
                i += 1
            continue

        # Tashil on 41:44 ءَا۬عْجَمِىٌّ.
        if g.tashil and g.ch == "ا":
            tokens.append(_Token("ء"))
            tokens.append(_Token("a"))
            i += 1
            continue

        # Silent lam shamsiyyah after prefix لِ (لِّلسَّآئِلِينَ).
        if g.ch == "ل" and not g.sukun and not g.has_own_vowel and not g.shaddah and i + 1 < n and gs[i + 1].shaddah:
            i += 1
            continue

        if g.ch == "ا" and not g.has_own_vowel and not g.shaddah and not g.sukun:
            if g.rect_zero:
                if tokens and tokens[-1].ch == "a":
                    tokens[-1].rect_zero_alif = True
            elif tokens and tokens[-1].ch == "a":
                tokens[-1].ch = "ā"
                tokens[-1].mark = "f" if g.maddah else "m"
            i += 1
            continue

        if g.ch in ("و", "\u06e5") and not g.has_own_vowel and not g.shaddah and not g.sukun:
            if g.dagger_alif:
                if tokens and tokens[-1].ch == "a":
                    tokens[-1].ch = "ā"
                    tokens[-1].mark = "f" if g.maddah else "m"
                i += 1
                continue
            if tokens and tokens[-1].ch == "u":
                tokens[-1].ch = "ū"
                tokens[-1].mark = "f" if g.maddah else "m"
                i += 1
                continue

        if g.ch in ("ي", "ى", "\u06e6", "\u06e7") and not g.has_own_vowel and not g.shaddah and not g.sukun:
            if g.dagger_alif:
                if tokens and tokens[-1].ch == "a":
                    tokens[-1].ch = "ā"
                    tokens[-1].mark = "f" if g.maddah else "m"
                i += 1
                continue
            if tokens and tokens[-1].ch == "i":
                tokens[-1].ch = "ī"
                tokens[-1].mark = "f" if g.maddah else "m"
                i += 1
                continue
            if g.ch == "ى" and tokens and tokens[-1].ch == "a":
                tokens[-1].ch = "ā"
                tokens[-1].mark = "f" if g.maddah else "m"
                i += 1
                continue
            if g.ch == "ى" and tokens and tokens[-1].from_tanween:
                i += 1
                continue

        cons = _map_consonant(g)
        c_mark = "-"
        # Initial shaddah at utterance start marks cross-ayah assimilation in the Mushaf, not gemination on ibtida.
        if g.shaddah and not (include_wasla and not tokens):
            c_mark = "g" if cons in ("ن", "م") else "d"

        tok = _Token(
            cons,
            mark=c_mark,
            from_ta_marbuta=(g.ch == "ة"),
            imalah_ra=(cons == "ر" and g.imalah),
        )
        tokens.append(tok)

        sv = g.short_vowel
        if sv:
            if sv == "a" and g.dagger_alif:
                tokens.append(_Token("ā", mark="f" if g.maddah else "m"))
            else:
                tokens.append(_Token(sv))
        elif g.dagger_alif and not g.tanween:
            tokens.append(_Token("ā", mark="f" if g.maddah else "m"))
        elif g.tanween:
            tokens.append(_Token(g.tanween))
            n_tok = _Token("ن", from_tanween=g.tanween)
            if g.iqlab:
                n_tok.ch = "ɱ"
                n_tok.mark = "b"
            tokens.append(n_tok)
        else:
            if not g.sukun and i + 1 < n:
                nxt = gs[i + 1]
                nxt_cons = _map_consonant(nxt)
                if g.iqlab:
                    tok.ch = "ɱ"
                    tok.mark = "b"
                elif cons == "ن":
                    if nxt_cons in "ينمولر":
                        tokens.pop()
                    elif nxt_cons == "ب":
                        tok.ch = "ɱ"
                        tok.mark = "b"
                    elif nxt_cons in IKHFA_LETTERS:
                        tok.ch = "ŋ"
                        tok.mark = "h"
                elif cons == "م" and nxt_cons == "ب":
                    tok.ch = "ɱ"
                    tok.mark = "v"
                elif cons == "م" and nxt_cons == "م" and nxt.shaddah:
                    tokens.pop()
                elif nxt.shaddah and cons not in ("ن", "م"):
                    # Complete intra-word idgham (نَخْلُقكُّم).
                    tokens.pop()
            elif not g.sukun and i == n - 1:
                if g.iqlab and cons == "ن":
                    tok.ch = "ɱ"
                    tok.mark = "b"
                else:
                    tok.bare_final_consonant = True

        i += 1

    return tokens, opening


def _refine_intra_word(
    word: str,
    raw_gs: list[_Grapheme],
    tokens: list[_Token],
    prev_vowel_for_allah: str = "",
) -> None:
    if _is_allah_word(word):
        for idx in range(len(tokens) - 2):
            if (
                tokens[idx].ch == "ل"
                and tokens[idx].mark in ("d", "r")
                and tokens[idx + 1].ch == "a"
                and tokens[idx + 2].ch == "ه"
            ):
                tokens[idx + 1].ch = "ā"
                tokens[idx + 1].mark = "m"
                pv = prev_vowel_for_allah
                for k in range(idx - 1, -1, -1):
                    if tokens[k].ch in VOWELS:
                        pv = tokens[k].ch
                        break
                if pv in ("a", "ā", "u", "ū"):
                    tokens[idx].ch = "ɫ"
                break

    m = len(tokens)
    is_vocative_munfasil = word.startswith(("يَـٰٓ", "وَيَـٰٓ", "هَـٰٓ", "وَهَـٰٓ", "أَهَـٰٓ", "هَآؤُمُ"))
    first_long_idx = next((idx for idx, t in enumerate(tokens) if t.ch in LONG_VOWELS), -1)

    for idx, t in enumerate(tokens):
        if t.ch in LONG_VOWELS and idx + 1 < m:
            nxt = tokens[idx + 1]
            nxt_has_vowel = idx + 2 < m and tokens[idx + 2].ch in VOWELS
            if nxt.mark in ("d", "g") or not nxt_has_vowel:
                if t.mark == "f" or nxt.mark in ("d", "g"):
                    t.mark = "l"
            elif nxt.ch == "ء" and t.mark == "f":
                t.mark = "f" if (is_vocative_munfasil and idx == first_long_idx) else "t"

    for idx, t in enumerate(tokens):
        has_vowel = idx + 1 < m and tokens[idx + 1].ch in VOWELS
        if not has_vowel:
            if t.ch == "ن" and idx + 1 < m:
                nxt_c = tokens[idx + 1].ch
                if nxt_c in THROAT_LETTERS or nxt_c in ("ي", "و"):
                    t.mark = "z"
            elif t.ch in BASE_TO_QALQALAH and not t.bare_final_consonant:
                t.ch = BASE_TO_QALQALAH[t.ch]
                if t.mark == "-":
                    t.mark = "q"

    starts_with_wasla = bool(raw_gs and raw_gs[0].ch == "\u0671")
    for idx, t in enumerate(tokens):
        if t.ch != "ر":
            continue
        if t.imalah_ra:
            t.ch = "ر"
            continue
        nxt_v = tokens[idx + 1].ch if (idx + 1 < m and tokens[idx + 1].ch in VOWELS) else ""
        if nxt_v in ("a", "ā", "u", "ū"):
            t.ch = "ʀ"
        elif nxt_v in ("i", "ī"):
            t.ch = "ر"
        else:
            if starts_with_wasla and (
                idx == 0 or (idx == 2 and tokens[0].ch == "ء" and tokens[1].ch in SHORT_VOWELS)
            ):
                t.ch = "ʀ"
                continue
            prev_ch = tokens[idx - 1].ch if idx > 0 else ""
            if prev_ch in ("a", "ā", "u", "ū"):
                t.ch = "ʀ"
            elif prev_ch == "ī":
                t.ch = "ر"
            elif prev_ch == "i":
                t.ch = "ʀ" if (idx + 1 < m and tokens[idx + 1].ch in ISTILA_LETTERS) else "ر"
            else:
                if prev_ch == "ي":
                    t.ch = "ر"
                else:
                    prev2 = tokens[idx - 2].ch if idx >= 2 else ""
                    t.ch = "ʀ" if (prev2 in ("a", "ā", "u", "ū") or prev_ch in ("ص", "ط", "T")) else "ر"


def _make_stop_variants(
    surah: int,
    ayah: int,
    word: str,
    raw_gs: list[_Grapheme],
    base_tokens: list[_Token],
    is_ayah_last: bool,
) -> list[tuple[str, str]]:
    gs = [g for g in raw_gs if not g.rounded_zero]
    plain_letters = "".join(g.ch for g in gs)
    toks = [dataclasses.replace(t, bare_final_consonant=False) for t in base_tokens]

    if toks and toks[-1].rect_zero_alif and toks[-1].ch == "a":
        toks[-1].ch = "ā"
        toks[-1].mark = "m"
    elif len(toks) >= 2 and toks[-1].from_tanween:
        tw = toks[-1].from_tanween
        toks.pop()
        toks.pop()
        if toks and toks[-1].from_ta_marbuta:
            toks[-1].ch = "ه"
            toks[-1].mark = "-"
        elif tw == "a":
            toks.append(_Token("ā", mark="m"))
    elif toks and toks[-1].ch in SHORT_VOWELS:
        dropped_v = toks.pop().ch
        if toks and toks[-1].from_ta_marbuta:
            toks[-1].ch = "ه"
            toks[-1].mark = "-"
        elif (
            dropped_v == "i"
            and len(gs) >= 2
            and plain_letters.endswith("حى")
            and gs[-2].sukun
            and gs[-1].kasra
            and toks
            and toks[-1].ch == "ي"
        ):
            # Form IV imperfective يُحْىِ / تُحْىِ / وَأُحْىِ / نُحْىِ restores deleted final ī on waqf.
            toks.append(_Token("ī", mark="m"))
        elif len(toks) >= 2 and toks[-1].ch == "ي" and toks[-1].mark == "-" and toks[-2].ch == "i":
            toks.pop()
            toks[-1].ch = "ī"
            toks[-1].mark = "m"
        elif len(toks) >= 2 and toks[-1].ch == "و" and toks[-1].mark == "-" and toks[-2].ch == "u":
            toks.pop()
            toks[-1].ch = "ū"
            toks[-1].mark = "m"
    elif toks and toks[-1].from_ta_marbuta:
        toks[-1].ch = "ه"
        toks[-1].mark = "-"

    # Ha al-kinayah madd silah (لَهُۥ -> لaه, بِهِۦ -> بiه) drops on stop.
    if (
        len(gs) >= 2
        and gs[-1].ch in ("\u06e5", "\u06e6")
        and not gs[-1].has_own_vowel
        and gs[-2].ch == "ه"
        and len(toks) >= 2
        and toks[-2].ch == "ه"
        and toks[-1].ch in ("ū", "ī")
    ):
        toks.pop()

    if toks and toks[-1].ch in LONG_VOWELS and toks[-1].mark == "f":
        toks[-1].mark = "m"

    # Cross-word iqlab noon (مِنۢ, مَنۢ, لَئِنۢ) stops on plain sakin noon.
    if toks and toks[-1].ch == "ɱ" and not toks[-1].from_tanween:
        toks[-1].ch = "ن"
        toks[-1].mark = "-"

    if toks and toks[-1].ch not in VOWELS:
        last_t = toks[-1]
        base_c = base_letter(last_t.ch)
        if base_c in BASE_TO_QALQALAH:
            last_t.ch = BASE_TO_QALQALAH[base_c]
            if last_t.mark == "-":
                last_t.mark = "q"
        elif base_c == "ر":
            if (
                plain_letters in ("يسر", "أسر", "فأسر")
                and gs
                and not gs[-1].shaddah
                and gs[-1].kasra
            ):
                last_t.ch = "ر"
            else:
                prev_ch = toks[-2].ch if len(toks) >= 2 else ""
                if prev_ch in ("a", "ā", "u", "ū"):
                    last_t.ch = "ʀ"
                elif prev_ch in ("i", "ī", "ي"):
                    last_t.ch = "ر"
                else:
                    prev2 = toks[-3].ch if len(toks) >= 3 else ""
                    last_t.ch = "ʀ" if (prev2 in ("a", "ā", "u", "ū") or prev_ch in ("ص", "ط", "T")) else "ر"

        if is_ayah_last and len(toks) >= 2 and toks[-2].ch in LONG_VOWELS and toks[-2].mark != "l":
            toks[-2].mark = "s"

    s_main = "".join(t.ch for t in toks)
    m_main = "".join(t.mark for t in toks)
    variants = [(s_main, m_main)]

    if (surah, ayah) == (30, 54) and plain_letters in ("ضعف", "ضعفا") and s_main.startswith("ضaعف"):
        variants.append(("ضu" + s_main[2:], m_main))
    elif word == "سَلَـٰسِلَا۟":
        variants = [("سaلāسiل", "---m---"), ("سaلāسiلā", "---m---m")]
    elif word == "ءَاتَىٰنِۦَ":
        variants = [("ءāتāنī", "-m-m-m"), ("ءāتāن", "-m-m-")]
    elif word.startswith("ءَآل"):
        variants.append(("ءaءa" + s_main[2:], "--" + m_main[2:]))
    elif "\u06e3" in word:
        variants.append((s_main.replace("ص", "س", 1), m_main))

    return variants


def _compile_word_sequence(
    surah: int,
    ayah: int,
    words: list[str],
    next_ayah_first_word: str | None = None,
) -> list[tuple[tuple[str, str, tuple[str, ...], str, str], tuple[str, str]]]:
    n_words = len(words)
    ext_words = words + ([next_ayah_first_word] if next_ayah_first_word else [])
    n_ext = len(ext_words)
    parsed = [_parse_graphemes(w) for w in ext_words]

    if (surah, ayah) in MUQATTAAT_LOCATIONS and n_words == 1:
        snd, mrk, st_list, op, jnd = _compile_muqattaat(surah, ayah, words[0], None)
        stops_tup = tuple(st_list) if st_list else (snd,)
        wasl_s = jnd if (next_ayah_first_word and jnd) else snd
        wasl_m = (mrk + "-") if len(wasl_s) == len(mrk) + 1 else mrk
        return [((snd, mrk, stops_tup, op, jnd), (wasl_s, wasl_m))]

    base_list: list[list[_Token]] = []
    openings: list[str] = []
    for wi, (w, gs) in enumerate(zip(ext_words, parsed)):
        if (surah, ayah) in MUQATTAAT_LOCATIONS and wi == 0:
            base_list.append([])
            openings.append("")
            continue
        bt, op = _build_base_tokens(w, gs, include_wasla=(wi == 0))
        base_list.append(bt)
        openings.append(op)

    wasl_list = [[dataclasses.replace(t) for t in bt] for bt in base_list]
    incoming_mark: list[str] = [""] * n_ext

    for wi in range(n_ext):
        if (surah, ayah) in MUQATTAAT_LOCATIONS and wi == 0:
            continue
        w = ext_words[wi]
        gs = parsed[wi]
        prev_v = ""
        if wi > 0 and wasl_list[wi - 1]:
            prev_toks = wasl_list[wi - 1]
            if prev_toks[-1].from_tanween and gs and gs[0].ch == "\u0671":
                prev_v = "i"
            else:
                for pt in reversed(prev_toks):
                    if pt.ch in VOWELS:
                        prev_v = pt.ch
                        break
        _refine_intra_word(w, gs, base_list[wi], prev_vowel_for_allah=prev_v)
        wasl_list[wi] = [dataclasses.replace(t) for t in base_list[wi]]

        if wi > 0 and _is_allah_word(w) and gs and gs[0].ch == "\u0671":
            if wasl_list[wi] and wasl_list[wi][0].ch == "ل":
                openings[wi] = ""

    for wi in range(n_ext - 1):
        if (surah, ayah) in MUQATTAAT_LOCATIONS and wi == 0:
            continue
        cur = wasl_list[wi]
        nxt = wasl_list[wi + 1]
        nxt_gs = [g for g in parsed[wi + 1] if not g.rounded_zero]
        if not cur or not nxt or not nxt_gs:
            continue

        nxt_starts_wasla = nxt_gs[0].ch == "\u0671" or (nxt_gs[0].ch == "ل" and nxt_gs[0].sukun)
        nxt_first_base = base_letter(nxt[0].ch)

        if nxt_starts_wasla:
            nxt_is_cluster = (nxt[0].mark in ("d", "g")) or (len(nxt) >= 2 and nxt[1].ch not in VOWELS)
            if nxt_is_cluster:
                if cur[-1].from_tanween:
                    cur[-1].ch = "ن"
                    cur[-1].mark = "-"
                    cur.append(_Token("i"))
                    continue
                if cur[-1].ch in LONG_VOWELS:
                    cur[-1].ch = LONG_TO_SHORT[cur[-1].ch]
                    cur[-1].mark = "-"
                    continue

        if (surah, ayah, wi) in HAFS_SAKT_POSITIONS:
            continue

        if cur[-1].ch == "ن" or cur[-1].from_tanween:
            if cur[-1].ch == "ɱ":
                continue
            if cur[-1].ch == "ن":
                if nxt_first_base in "ينمو":
                    cur.pop()
                    incoming_mark[wi + 1] = "n"
                elif nxt_first_base in "لر":
                    cur.pop()
                    incoming_mark[wi + 1] = "r"
                elif nxt_first_base == "ب":
                    cur[-1].ch = "ɱ"
                    cur[-1].mark = "b"
                elif nxt_first_base in IKHFA_LETTERS:
                    cur[-1].ch = "ŋ"
                    cur[-1].mark = "h"
                elif nxt_first_base in THROAT_LETTERS:
                    cur[-1].mark = "z"
                continue

        if cur[-1].ch == "م":
            if nxt_first_base == "م":
                cur.pop()
                incoming_mark[wi + 1] = "e"
            elif nxt_first_base == "ب":
                cur[-1].ch = "ɱ"
                cur[-1].mark = "v"
            continue

        if cur[-1].bare_final_consonant:
            cur.pop()
            incoming_mark[wi + 1] = "g" if nxt_first_base in ("م", "ن") else "d"

    for wi in range(1, n_ext):
        if incoming_mark[wi] and wasl_list[wi]:
            wasl_list[wi][0].mark = incoming_mark[wi]

    out: list[tuple[tuple[str, str, tuple[str, ...], str, str], tuple[str, str]]] = []
    for wi in range(n_words):
        w = words[wi]
        gs = parsed[wi]
        is_last = wi == n_words - 1

        if (surah, ayah) in MUQATTAAT_LOCATIONS and wi == 0:
            nxt_w = words[1] if n_words > 1 else None
            snd, mrk, st_list, op, jnd = _compile_muqattaat(surah, ayah, w, nxt_w)
            stops_tup = tuple(st_list) if st_list else (snd,)
            out.append(((snd, mrk, stops_tup, op, jnd), (snd, mrk)))
            continue

        stop_variants = _make_stop_variants(surah, ayah, w, gs, base_list[wi], is_ayah_last=is_last)
        if is_last and incoming_mark[wi]:
            s0, m0 = stop_variants[0]
            if m0:
                stop_variants[0] = (s0, incoming_mark[wi] + m0[1:])

        wasl_snd = "".join(t.ch for t in wasl_list[wi])
        wasl_mrk = "".join(t.mark for t in wasl_list[wi])
        stops_tup = tuple(sv[0] for sv in stop_variants)

        if not is_last:
            out.append(((wasl_snd, wasl_mrk, stops_tup, openings[wi], ""), (wasl_snd, wasl_mrk)))
        else:
            joined_toks = [dataclasses.replace(t) for t in base_list[wi]]
            if joined_toks and joined_toks[-1].ch == "ɱ":
                joined_toks[-1].ch = "ن"
                joined_toks[-1].mark = "-"
            if joined_toks and joined_toks[-1].ch in BASE_TO_QALQALAH:
                joined_toks[-1].ch = BASE_TO_QALQALAH[joined_toks[-1].ch]
                if joined_toks[-1].mark == "-":
                    joined_toks[-1].mark = "q"
            joined_snd = "".join(t.ch for t in joined_toks)
            joined_mrk = "".join(t.mark for t in joined_toks)
            if incoming_mark[wi] and joined_mrk:
                joined_mrk = incoming_mark[wi] + joined_mrk[1:]

            stop_primary_snd, stop_primary_mrk = stop_variants[0]
            joined_field = "" if joined_snd == stop_primary_snd else joined_snd
            active_wasl = (wasl_snd, wasl_mrk) if next_ayah_first_word else (joined_snd, joined_mrk)
            out.append((
                (stop_primary_snd, stop_primary_mrk, stops_tup, openings[wi], joined_field),
                active_wasl,
            ))

    return out


def _compile_ayah_from_map(
    quran: dict[tuple[int, int], str],
    surah: int,
    ayah: int,
    join_next: bool,
) -> AyahPhonetics:
    if (surah, ayah) not in quran:
        raise KeyError(f"Unknown Quranic ayah ({surah}, {ayah})")
    ayah_text = quran[(surah, ayah)]
    words = words_of_ayah(ayah_text)

    next_first: str | None = None
    if join_next and (surah, ayah + 1) in quran:
        nxt_words = words_of_ayah(quran[(surah, ayah + 1)])
        if nxt_words:
            next_first = nxt_words[0]

    compiled = _compile_word_sequence(surah, ayah, words, next_ayah_first_word=next_first)

    word_objs: list[WordPhonetics] = []
    all_sounds_parts: list[str] = []
    all_marks_parts: list[str] = []
    all_ids: list[int] = []
    all_harakat: list[int] = []
    all_tajweed: list[TajweedVec] = []
    cursor = 0

    for wi, (w_txt, (entry, wasl_pair)) in enumerate(zip(words, compiled)):
        snd, mrk, stops_tup, op, jnd = entry
        is_last = wi == len(words) - 1
        if is_last and join_next:
            act_snd, act_mrk = wasl_pair
        else:
            act_snd, act_mrk = snd, mrk

        pids, h_tgt, t_msk = targets_for_sounds(act_snd, act_mrk)
        start_p = cursor
        end_p = cursor + len(pids)
        cursor = end_p

        word_objs.append(WordPhonetics(
            surah=surah,
            ayah=ayah,
            word_index=wi,
            text_uthmani=w_txt,
            sounds=snd,
            marks=mrk,
            stops=stops_tup,
            opening=op,
            joined=jnd,
            active_sounds=act_snd,
            active_marks=act_mrk,
            phoneme_ids=pids,
            harakat_target=h_tgt,
            tajweed_mask=t_msk,
            start_phoneme=start_p,
            end_phoneme=end_p,
        ))
        all_sounds_parts.append(act_snd)
        all_marks_parts.append(act_mrk)
        all_ids.extend(pids)
        all_harakat.extend(h_tgt)
        all_tajweed.extend(t_msk)

    return AyahPhonetics(
        surah=surah,
        ayah=ayah,
        text_uthmani=ayah_text,
        words=word_objs,
        sounds="".join(all_sounds_parts),
        marks="".join(all_marks_parts),
        phoneme_ids=all_ids,
        harakat_target=all_harakat,
        tajweed_mask=all_tajweed,
    )


@functools.lru_cache(maxsize=16384)
def phonemize_ayah(surah: int, ayah: int, join_next: bool = False) -> AyahPhonetics:
    return _compile_ayah_from_map(load_uthmani_quran(), surah, ayah, join_next=join_next)


def phonemize_span(
    surah: int,
    ayah: int,
    start_word: int = 0,
    end_word: int | None = None,
    stop_at_end: bool = True,
) -> AyahPhonetics:
    quran = load_uthmani_quran()
    full_words = words_of_ayah(quran[(surah, ayah)])
    hi = len(full_words) if end_word is None else min(len(full_words), end_word)
    lo = max(0, start_word)
    if lo >= hi:
        raise ValueError(f"Empty word span [{lo}, {hi}) for {surah}:{ayah}")
    sub_words = full_words[lo:hi]
    next_first = full_words[hi] if (not stop_at_end and hi < len(full_words)) else None
    if not stop_at_end and hi == len(full_words) and (surah, ayah + 1) in quran:
        nxt_ayah_words = words_of_ayah(quran[(surah, ayah + 1)])
        if nxt_ayah_words:
            next_first = nxt_ayah_words[0]

    # Only treat word 0 as muqatta'at if lo == 0.
    loc_surah = surah if lo == 0 else -1
    compiled = _compile_word_sequence(loc_surah, ayah, sub_words, next_ayah_first_word=next_first)

    word_objs: list[WordPhonetics] = []
    all_sounds_parts: list[str] = []
    all_marks_parts: list[str] = []
    all_ids: list[int] = []
    all_harakat: list[int] = []
    all_tajweed: list[TajweedVec] = []
    cursor = 0

    for idx_in_span, (w_txt, (entry, wasl_pair)) in enumerate(zip(sub_words, compiled)):
        snd, mrk, stops_tup, op, jnd = entry
        is_last = idx_in_span == len(sub_words) - 1
        act_snd, act_mrk = (snd, mrk) if (not is_last or stop_at_end) else wasl_pair
        pids, h_tgt, t_msk = targets_for_sounds(act_snd, act_mrk)
        start_p = cursor
        end_p = cursor + len(pids)
        cursor = end_p
        word_objs.append(WordPhonetics(
            surah=surah,
            ayah=ayah,
            word_index=lo + idx_in_span,
            text_uthmani=w_txt,
            sounds=snd,
            marks=mrk,
            stops=stops_tup,
            opening=op,
            joined=jnd,
            active_sounds=act_snd,
            active_marks=act_mrk,
            phoneme_ids=pids,
            harakat_target=h_tgt,
            tajweed_mask=t_msk,
            start_phoneme=start_p,
            end_phoneme=end_p,
        ))
        all_sounds_parts.append(act_snd)
        all_marks_parts.append(act_mrk)
        all_ids.extend(pids)
        all_harakat.extend(h_tgt)
        all_tajweed.extend(t_msk)

    return AyahPhonetics(
        surah=surah,
        ayah=ayah,
        text_uthmani=" ".join(sub_words),
        words=word_objs,
        sounds="".join(all_sounds_parts),
        marks="".join(all_marks_parts),
        phoneme_ids=all_ids,
        harakat_target=all_harakat,
        tajweed_mask=all_tajweed,
    )


def phonemize_text(text_uthmani: str, stop_at_end: bool = True) -> AyahPhonetics:
    words = words_of_ayah(text_uthmani)
    if not words:
        return AyahPhonetics(0, 0, text_uthmani, [], "", "", [], [], [])
    compiled = _compile_word_sequence(0, 0, words, next_ayah_first_word=None)
    word_objs: list[WordPhonetics] = []
    all_sounds_parts: list[str] = []
    all_marks_parts: list[str] = []
    all_ids: list[int] = []
    all_harakat: list[int] = []
    all_tajweed: list[TajweedVec] = []
    cursor = 0

    for wi, (w_txt, (entry, wasl_pair)) in enumerate(zip(words, compiled)):
        snd, mrk, stops_tup, op, jnd = entry
        is_last = wi == len(words) - 1
        act_snd, act_mrk = (snd, mrk) if (not is_last or stop_at_end) else wasl_pair
        pids, h_tgt, t_msk = targets_for_sounds(act_snd, act_mrk)
        start_p = cursor
        end_p = cursor + len(pids)
        cursor = end_p
        word_objs.append(WordPhonetics(
            surah=0,
            ayah=0,
            word_index=wi,
            text_uthmani=w_txt,
            sounds=snd,
            marks=mrk,
            stops=stops_tup,
            opening=op,
            joined=jnd,
            active_sounds=act_snd,
            active_marks=act_mrk,
            phoneme_ids=pids,
            harakat_target=h_tgt,
            tajweed_mask=t_msk,
            start_phoneme=start_p,
            end_phoneme=end_p,
        ))
        all_sounds_parts.append(act_snd)
        all_marks_parts.append(act_mrk)
        all_ids.extend(pids)
        all_harakat.extend(h_tgt)
        all_tajweed.extend(t_msk)

    return AyahPhonetics(
        surah=0,
        ayah=0,
        text_uthmani=text_uthmani,
        words=word_objs,
        sounds="".join(all_sounds_parts),
        marks="".join(all_marks_parts),
        phoneme_ids=all_ids,
        harakat_target=all_harakat,
        tajweed_mask=all_tajweed,
    )


def iter_all_ayahs(
    join_next: bool = False,
    source_path: Path | None = None,
) -> Iterator[AyahPhonetics]:
    if source_path is None:
        counts = surah_ayah_counts()
        for surah in range(1, 115):
            for ayah in range(1, counts[surah] + 1):
                yield phonemize_ayah(surah, ayah, join_next=join_next)
        return

    quran = load_uthmani_quran(source_path)
    counts_custom: dict[int, int] = {}
    for s, a in quran:
        if a > counts_custom.get(s, 0):
            counts_custom[s] = a
    for surah in range(1, 115):
        for ayah in range(1, counts_custom.get(surah, 0) + 1):
            yield _compile_ayah_from_map(quran, surah, ayah, join_next=join_next)
