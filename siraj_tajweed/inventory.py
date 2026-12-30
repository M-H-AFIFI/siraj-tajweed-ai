from __future__ import annotations

from typing import Iterable

# 1-based Hafs phoneme inventory (ID 0 is CTC blank / silence).
SOUNDS_ALL = "ءهعحغخقكجشيضلɫرʀنمتدطسزصثذظفبوŋɱaiuāīū§QTBJD"
BLANK_ID = 0
SILENCE_ID = 0
NUM_PHONEMES = len(SOUNDS_ALL) + 1  # 45 (0=blank, 1..44=SOUNDS_ALL)
SOUNDS_COUNT = NUM_PHONEMES
PHONEME_VOCAB_SIZE = NUM_PHONEMES

SHORT_VOWELS = "aiu"
LONG_VOWELS = "āīū"
VOWELS = SHORT_VOWELS + LONG_VOWELS
SHORT_TO_LONG: dict[str, str] = {"a": "ā", "i": "ī", "u": "ū"}
LONG_TO_SHORT: dict[str, str] = {"ā": "a", "ī": "i", "ū": "u"}

NOISE_CHAR = "§"
CHAR_TO_ID: dict[str, int] = {ch: idx + 1 for idx, ch in enumerate(SOUNDS_ALL)}
_CHAR_TO_ID = CHAR_TO_ID
ID_TO_CHAR: dict[int, str] = {idx + 1: ch for idx, ch in enumerate(SOUNDS_ALL)}
NOISE_ID = CHAR_TO_ID[NOISE_CHAR]

QALQALAH_LETTERS = "قطبجد"
QALQALAH_SOUNDS = "QTBJD"
BASE_TO_QALQALAH: dict[str, str] = {
    "ق": "Q",
    "ط": "T",
    "ب": "B",
    "ج": "J",
    "د": "D",
}
QALQALAH_TO_BASE: dict[str, str] = {v: k for k, v in BASE_TO_QALQALAH.items()}
SOUND_TO_BASE: dict[str, str] = {
    "ɫ": "ل",
    "ʀ": "ر",
    **QALQALAH_TO_BASE,
}

ISTILA_LETTERS: frozenset[str] = frozenset("خصضغطقظ")
HEAVY_PHONEMES: frozenset[str] = frozenset("خصضغطقظɫʀQT")
THROAT_LETTERS: frozenset[str] = frozenset("ءهعحغخ")
IKHFA_LETTERS: frozenset[str] = frozenset("تثجدذزسشصضطظفقك")

# 8-class Harakat head
HARAKAT_CLASSES = 8
NUM_HARAKAT = HARAKAT_CLASSES
NONE_SILENCE = 0
SUKUN = 1
FATHA = 2
KASRA = 3
DAMMA = 4
MADD_ALIF = 5
MADD_YA = 6
MADD_WAW = 7

HARAKAT_NONE = NONE_SILENCE
HARAKAT_SUKUN = SUKUN
HARAKAT_FATHA = FATHA
HARAKAT_KASRA = KASRA
HARAKAT_DAMMA = DAMMA
HARAKAT_MADD_ALIF = MADD_ALIF
HARAKAT_MADD_YA = MADD_YA
HARAKAT_MADD_WAW = MADD_WAW

HARAKAT_NAMES: tuple[str, ...] = (
    "NONE_SILENCE",
    "SUKUN",
    "FATHA",
    "KASRA",
    "DAMMA",
    "MADD_ALIF",
    "MADD_YA",
    "MADD_WAW",
)

VOWEL_TO_HARAKAT: dict[str, int] = {
    "a": FATHA,
    "i": KASRA,
    "u": DAMMA,
    "ā": MADD_ALIF,
    "ī": MADD_YA,
    "ū": MADD_WAW,
}
HARAKAT_TO_VOWEL: dict[int, str] = {v: k for k, v in VOWEL_TO_HARAKAT.items()}

# 6-channel Tajweed articulatory head (independent sigmoids)
TAJWEED_CHANNELS = 6
NUM_TAJWEED = TAJWEED_CHANNELS
SHADDAH = 0
GHUNNAH = 1
TAFKHEEM = 2
QALQALAH = 3
MADD_HOLD = 4
QUALITY = 5

TAJWEED_SHADDAH = SHADDAH
TAJWEED_GHUNNAH = GHUNNAH
TAJWEED_TAFKHEEM = TAFKHEEM
TAJWEED_QALQALAH = QALQALAH
TAJWEED_MADD_HOLD = MADD_HOLD
TAJWEED_QUALITY = QUALITY

TAJWEED_NAMES: tuple[str, ...] = (
    "SHADDAH",
    "GHUNNAH",
    "TAFKHEEM",
    "QALQALAH",
    "MADD_HOLD",
    "QUALITY",
)

# Per-phoneme tajweed marks stored in data/sounds.txt
MARK_NONE = "-"
MARK_MADD_NATURAL = "m"
MARK_MADD_SEPARATE = "f"
MARK_MADD_CONNECTED = "t"
MARK_MADD_LONGEST = "l"
MARK_MADD_STOP = "s"
MARK_MADD_LIN = "y"
MARK_GHUNNAH = "g"
MARK_IDGHAM = "n"
MARK_IDGHAM_MEEM = "e"
MARK_IDGHAM_PLAIN = "r"
MARK_IKHFA = "h"
MARK_IQLAB = "b"
MARK_IKHFA_MEEM = "v"
MARK_IZHAR = "z"
MARK_SHADDAH = "d"
MARK_QALQALAH = "q"

MADD_MARKS: frozenset[str] = frozenset("mftlsy")
SHADDAH_MARKS: frozenset[str] = frozenset("dgner")
GHUNNAH_MARKS: frozenset[str] = frozenset("gnehbv")


def sound_to_id(sound: str) -> int:
    if not sound:
        return BLANK_ID
    return CHAR_TO_ID[sound]


def id_to_sound(token_id: int) -> str:
    if token_id == BLANK_ID:
        return ""
    return SOUNDS_ALL[token_id - 1]


def encode_sounds(sounds: str) -> list[int]:
    return [CHAR_TO_ID[ch] for ch in sounds]


def decode_ids(token_ids: Iterable[int], collapse_repeats: bool = False) -> str:
    out: list[str] = []
    prev = -1
    for tid in token_ids:
        if collapse_repeats and tid == prev:
            continue
        prev = tid
        if tid != BLANK_ID and tid != NOISE_ID:
            out.append(SOUNDS_ALL[tid - 1])
    return "".join(out)


def is_vowel(sound: str) -> bool:
    return len(sound) == 1 and sound in VOWELS


def base_letter(sound: str) -> str:
    return SOUND_TO_BASE.get(sound, sound)
