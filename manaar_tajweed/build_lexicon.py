from __future__ import annotations

import argparse
import collections
from pathlib import Path
from typing import Any

from .inventory import IKHFA_LETTERS, SOUNDS_ALL, THROAT_LETTERS, VOWELS, base_letter
from .uthmani_phonemizer import iter_all_ayahs

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = REPO_ROOT / "data" / "uthmani_quran.tsv"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "sounds.txt"

SUKUN_MARKS = "\u06e1\u0652"
TANWEEN_MARKS = "\u064b\u064c\u064d\u08f0\u08f1\u08f2"
SAKT = (75, 27, 1)  # 0-based word index of مَنْ before رَاقٍ
VALID_SOUNDS = frozenset(SOUNDS_ALL)
VALID_MARKS = frozenset("-mftlsygnerhbvzdq")


def _closing_nasal(written: str) -> str:
    letters = [c for c in written if c not in "\u06d6\u06d7\u06d8\u06d9\u06da\u06db\u06dc\u06de\u06e9 "]
    for i in range(len(letters) - 1, -1, -1):
        c = letters[i]
        if c in TANWEEN_MARKS or c in "\u06e2\u06ed":
            return "n"
        if c in "\u064e\u064f\u0650\u0670\u06e5\u06e6\u0653\u0654\u0655":
            return ""
        if c in SUKUN_MARKS or c == "\u0651" or c in "\u06df\u06e0":
            continue
        if c == "ن":
            return "n"
        if c == "م":
            return "m"
        if c in "اى":
            continue
        return ""
    return ""


def _expected_cross_word_rule(end: str, first_sound: str, next_written: str) -> tuple[str, str | None]:
    if (next_written.startswith("\u0671") or next_written.startswith("لْ")) and end == "n":
        return "", None
    first = base_letter(first_sound)
    if end == "n":
        if first in "ينمو":
            return "idgham", ""
        if first in "لر":
            return "idgham_plain", ""
        if first == "ب":
            return "iqlab", "ɱ"
        if first in IKHFA_LETTERS:
            return "ikhfa", "ŋ"
        if first in THROAT_LETTERS:
            return "izhar", "ن"
    if end == "m":
        if first == "م":
            return "idgham_meem", ""
        if first == "ب":
            return "ikhfa_meem", "ɱ"
        return "izhar_meem", "م"
    return "", None


def compile_lexicon(
    input_path: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    src = input_path if input_path is not None else DEFAULT_INPUT
    dst = output_path if output_path is not None else DEFAULT_OUTPUT

    faults: list[tuple[object, ...]] = []
    met: collections.Counter[str] = collections.Counter()
    lines: dict[tuple[str, str, str, str, str], int] = {}
    order: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
    total_words = 0

    for ayah_phon in iter_all_ayahs(join_next=False, source_path=src):
        surah = ayah_phon.surah
        ayah = ayah_phon.ayah
        words = ayah_phon.words
        total_words += len(words)

        for wi, w in enumerate(words):
            entry = w.to_tsv_entry()
            sounds, marks, stop_str, opening, joined = entry

            if not sounds or len(sounds) != len(marks):
                faults.append(("length_mismatch", surah, ayah, wi, w.text_uthmani, sounds, marks))
            if any(ch not in VALID_SOUNDS for ch in sounds + stop_str.replace("|", "") + opening + joined):
                faults.append(("invalid_sound", surah, ayah, wi, w.text_uthmani, entry))
            if any(mk not in VALID_MARKS for mk in marks):
                faults.append(("invalid_mark", surah, ayah, wi, w.text_uthmani, marks))

            if wi + 1 < len(words):
                after = words[wi + 1]
                # 27:1 muqatta'at طسٓ ends phonetically in 'ن' even though its rasm ends in 'سٓ'.
                end = "n" if (surah, ayah, wi) == (27, 1, 0) else _closing_nasal(w.text_uthmani)
                rule, left = _expected_cross_word_rule(end, after.sounds[0], after.text_uthmani)
                if rule and (surah, ayah, wi) != SAKT:
                    met[rule] += 1
                    last = sounds[-1]
                    if rule == "idgham":
                        right = after.marks[0] == "n" and last in VOWELS
                    elif rule == "idgham_plain":
                        right = after.marks[0] == "r" and last in VOWELS
                    elif rule == "idgham_meem":
                        right = after.marks[0] == "e" and last in VOWELS
                    else:
                        right = last == left
                    if not right:
                        faults.append((
                            rule, surah, ayah, wi + 1,
                            w.text_uthmani, sounds, after.text_uthmani, after.sounds, after.marks,
                        ))

            order[surah, ayah].append(lines.setdefault(entry, len(lines)))

    if faults:
        sample = "; ".join(str(f) for f in faults[:5])
        raise ValueError(f"{len(faults)} Hafs rule disagreements found: {sample}")

    if len(order) != 6236:
        raise RuntimeError(f"Expected 6236 ayahs, compiled {len(order)}")

    uses = collections.Counter(n for ayah_ids in order.values() for n in ayah_ids)
    entries = list(lines)
    rank = {n: r for r, (n, _) in enumerate(uses.most_common())}
    body = ["\t".join(entries[n]).rstrip("\t") for n, _ in uses.most_common()]

    surahs: list[str] = []
    for surah in range(1, 115):
        ayahs = sorted(a for s, a in order if s == surah)
        if ayahs != list(range(1, len(ayahs) + 1)):
            raise RuntimeError(f"Non-contiguous ayahs in surah {surah}")
        surahs.append(
            "\t".join(" ".join(str(rank[n]) for n in order[surah, a]) for a in ayahs)
        )

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(body) + "\n\n" + "\n".join(surahs) + "\n", encoding="utf-8", newline="\n")

    return {
        "input_path": str(src),
        "output_path": str(dst),
        "distinct_words": len(entries),
        "surahs": len(surahs),
        "ayahs": len(order),
        "total_words": total_words,
        "disagreements": len(faults),
        "rule_counts": dict(met),
        "bytes": dst.stat().st_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile Uthmani Quran TSV into Hafs phonetic lexicon (sounds.txt).")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Path to uthmani_quran.tsv.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Destination path for sounds.txt.")
    args = parser.parse_args()

    summary = compile_lexicon(input_path=args.input, output_path=args.output)
    print(summary["rule_counts"])
    print(f"{summary['disagreements']} disagreements across {summary['ayahs']} ayahs / {summary['total_words']} words")
    print(f"{summary['distinct_words']} distinct words, {summary['bytes']} bytes -> {summary['output_path']}")


if __name__ == "__main__":
    main()
