from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import io
import math
import os
from pathlib import Path
import subprocess
from typing import Any, Sequence
import urllib.request

import numpy as np
from scipy import signal
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

from . import augment as aug
from . import features as feat
from . import inventory as inv

SAMPLE_RATE = 16_000
CMVN_CONTEXT_SAMPLES = feat.PAST * feat.STEP  # 160,000 samples (10.0s) covers the full 1000-frame CMVN ring buffer.


@dataclass(frozen=True)
class ReciterSpec:
    slug: str
    canonical_speaker: str
    split: str
    tarteel_cdn_slug: str | None = None
    fallback_slug: str | None = None


EVERYAYAH_RECITERS: tuple[ReciterSpec, ...] = (
    # 10 training reciters (Husary & Husary_Muallim share canonical speaker 'husary' so both stay in train)
    ReciterSpec("Husary_128kbps", "husary", "train", "husary", "Husary_64kbps"),
    ReciterSpec("Husary_Muallim_128kbps", "husary", "train", None, None),
    ReciterSpec("Ayman_Sowaid_64kbps", "ayman_sowaid", "train", None, None),
    ReciterSpec("Minshawy_Murattal_128kbps", "minshawi", "train", "minshawyMurattal", None),
    ReciterSpec("Abdul_Basit_Murattal_64kbps", "abdul_basit", "train", None, "Abdul_Basit_Murattal_192kbps"),
    ReciterSpec("Alafasy_128kbps", "alafasy", "train", "alafasy", "Alafasy_64kbps"),
    ReciterSpec("Abu_Bakr_Ash-Shaatree_128kbps", "shatri", "train", "abuBakrAlShatri", "Abu_Bakr_Ash-Shaatree_64kbps"),
    ReciterSpec("MaherAlMuaiqly128kbps", "muaiqly", "train", "maherAlMuaiqly", "Maher_AlMuaiqly_64kbps"),
    ReciterSpec("Saood_ash-Shuraym_128kbps", "shuraim", "train", "saudAlShuraim", "Saood_ash-Shuraym_64kbps"),
    ReciterSpec("Abdullah_Basfar_64kbps", "basfar", "train", None, "Abdullah_Basfar_192kbps"),
    # 2 unseen validation reciters
    ReciterSpec("Hudhaify_128kbps", "hudhaify", "val", None, "Hudhaify_64kbps"),
    ReciterSpec("Ghamadi_40kbps", "ghamdi", "val", "ghamadi", None),
    # 2 unseen evaluation reciters
    ReciterSpec("Muhammad_Jibreel_128kbps", "jibreel", "eval", None, "Muhammad_Jibreel_64kbps"),
    ReciterSpec("Muhsin_Al_Qasim_192kbps", "muhsin_al_qasim", "eval", None, None),
)

TRAIN_SPEAKERS = frozenset(r.canonical_speaker for r in EVERYAYAH_RECITERS if r.split == "train") | {
    "tablawi",
    "rifai",
    "sudais",
    "akhdar",
}
VAL_SPEAKERS = frozenset(r.canonical_speaker for r in EVERYAYAH_RECITERS if r.split == "val")
EVAL_SPEAKERS = frozenset(r.canonical_speaker for r in EVERYAYAH_RECITERS if r.split == "eval") | {"dussary"}

_SPEAKER_ALIASES: tuple[tuple[str, str], ...] = (
    ("husary", "husary"),
    ("husari", "husary"),
    ("حصري", "husary"),
    ("sowaid", "ayman_sowaid"),
    ("suwayd", "ayman_sowaid"),
    ("سويد", "ayman_sowaid"),
    ("minshaw", "minshawi"),
    ("منشاوي", "minshawi"),
    ("basit", "abdul_basit"),
    ("باسط", "abdul_basit"),
    ("afasy", "alafasy"),
    ("عفاسي", "alafasy"),
    ("shaatree", "shatri"),
    ("shatri", "shatri"),
    ("شاطري", "shatri"),
    ("muaiqly", "muaiqly"),
    ("معيقلي", "muaiqly"),
    ("shuraym", "shuraim"),
    ("shuraim", "shuraim"),
    ("شريم", "shuraim"),
    ("basfar", "basfar"),
    ("بصفر", "basfar"),
    ("hudhaify", "hudhaify"),
    ("huzaifi", "hudhaify"),
    ("حذيفي", "hudhaify"),
    ("ghamadi", "ghamdi"),
    ("ghamdi", "ghamdi"),
    ("غامدي", "ghamdi"),
    ("jibreel", "jibreel"),
    ("jibril", "jibreel"),
    ("جبريل", "jibreel"),
    ("qasim", "muhsin_al_qasim"),
    ("قاسم", "muhsin_al_qasim"),
    ("dussary", "dussary"),
    ("dosari", "dussary"),
    ("دوسري", "dussary"),
    ("tablaw", "tablawi"),
    ("طبلاوي", "tablawi"),
    ("rifai", "rifai"),
    ("رفاعي", "rifai"),
    ("sudais", "sudais"),
    ("سديس", "sudais"),
    ("akhdar", "akhdar"),
)


def canonical_speaker_id(raw_name: str) -> str:
    low = raw_name.strip().lower()
    if low.startswith("qdat_"):
        return low
    for needle, canon in _SPEAKER_ALIASES:
        if needle in low:
            return canon
    digest = hashlib.sha1(low.encode("utf-8")).hexdigest()[:10]
    return f"spk_{digest}"


def assign_speaker_split(raw_speaker: str) -> str:
    canon = canonical_speaker_id(raw_speaker)
    if canon.startswith("qdat_") or canon in EVAL_SPEAKERS:
        return "eval"
    if canon in VAL_SPEAKERS:
        return "val"
    if canon in TRAIN_SPEAKERS:
        return "train"
    bucket = int(hashlib.sha1(canon.encode("utf-8")).hexdigest()[:8], 16) % 20
    if bucket == 0:
        return "eval"
    if bucket == 1:
        return "val"
    return "train"


@dataclass
class SoundWordEntry:
    sounds: str
    marks: str
    stops: tuple[str, ...]
    opening: str
    joined: str | None = None


@dataclass
class WordSlicePhonetics:
    phoneme_ids: list[int]
    harakat_targets: list[int]
    tajweed_targets: np.ndarray
    word_end_indices: list[int]
    marks: str


@dataclass
class TeachingStopPart:
    word_start: int
    word_end: int
    start_ms: int
    end_ms: int | None


@dataclass
class UtteranceRecord:
    clip_id: str
    source: str
    speaker: str
    split: str
    surah: int
    ayah: int
    audio_path: Path | None = None
    audio_array: np.ndarray | None = None
    word_segments_ms: tuple[tuple[int, int, int], ...] = ()
    teaching_parts: tuple[TeachingStopPart, ...] = ()
    override_phonetics: WordSlicePhonetics | None = None


@dataclass
class QdatClip:
    clip_id: str
    speaker_id: str
    audio: np.ndarray
    separate_tide: int
    the_tight_noon: int
    concealment: int
    age: int
    gender: int


def decode_audio_bytes_16k(raw_bytes: bytes) -> np.ndarray:
    try:
        pcm, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        if pcm.ndim == 2:
            pcm = pcm.mean(axis=1, dtype=np.float32)
        if sr != SAMPLE_RATE and pcm.size > 0:
            g = math.gcd(int(sr), SAMPLE_RATE)
            pcm = signal.resample_poly(pcm, SAMPLE_RATE // g, int(sr) // g).astype(np.float32, copy=False)
        return np.clip(pcm, -1.0, 1.0).astype(np.float32, copy=False)
    except Exception:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                "pipe:0",
                "-ac",
                "1",
                "-ar",
                str(SAMPLE_RATE),
                "-f",
                "f32le",
                "pipe:1",
            ],
            input=raw_bytes,
            capture_output=True,
            check=True,
        )
        pcm = np.frombuffer(proc.stdout, dtype=np.float32).copy()
        return np.clip(pcm, -1.0, 1.0)


def save_cached_pcm(cache_path: Path, pcm_16k: np.ndarray) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, pcm16=pcm_16k.astype(np.float16))
    tmp.replace(cache_path)


def load_cached_pcm(cache_path: Path) -> np.ndarray:
    with np.load(cache_path) as data:
        return data["pcm16"].astype(np.float32)


def _targets_from_sounds_and_marks(
    sounds: str,
    marks: str,
    word_end_positions: Sequence[int],
    quality: float = 1.0,
) -> WordSlicePhonetics:
    pids: list[int] = []
    clean_chars: list[str] = []
    clean_marks: list[str] = []
    remapped_ends: list[int] = []
    end_set = set(word_end_positions)

    for idx, ch in enumerate(sounds):
        if ch not in inv.CHAR_TO_ID:
            continue
        pids.append(inv.sound_to_id(ch))
        clean_chars.append(ch)
        mk = marks[idx] if idx < len(marks) else "-"
        clean_marks.append(mk)
        if idx in end_set:
            remapped_ends.append(len(pids) - 1)

    n = len(pids)
    harakat = [inv.NONE_SILENCE] * n
    tajweed = np.zeros((n, inv.TAJWEED_CHANNELS), dtype=np.float32)
    tajweed[:, inv.QUALITY] = float(quality)

    for i, (ch, mk) in enumerate(zip(clean_chars, clean_marks)):
        if ch == inv.NOISE_CHAR:
            harakat[i] = inv.NONE_SILENCE
            tajweed[i, :] = 0.0
            continue

        if ch in inv.VOWEL_TO_HARAKAT:
            harakat[i] = inv.VOWEL_TO_HARAKAT[ch]
            if ch in inv.LONG_VOWELS or mk in inv.MADD_MARKS:
                tajweed[i, inv.MADD_HOLD] = 1.0
            if ch == "ā" and i > 0 and clean_chars[i - 1] in inv.HEAVY_PHONEMES:
                tajweed[i, inv.TAFKHEEM] = 1.0
        else:
            nxt = clean_chars[i + 1] if i + 1 < n else ""
            if nxt in inv.VOWEL_TO_HARAKAT:
                harakat[i] = inv.VOWEL_TO_HARAKAT[nxt]
            else:
                harakat[i] = inv.SUKUN

            if mk in inv.SHADDAH_MARKS:
                tajweed[i, inv.SHADDAH] = 1.0
            if mk in inv.GHUNNAH_MARKS or ch in ("ŋ", "ɱ"):
                tajweed[i, inv.GHUNNAH] = 1.0
            if ch in inv.HEAVY_PHONEMES:
                tajweed[i, inv.TAFKHEEM] = 1.0
            if mk == inv.MARK_QALQALAH or ch in inv.QALQALAH_SOUNDS:
                tajweed[i, inv.QALQALAH] = 1.0

    return WordSlicePhonetics(
        phoneme_ids=pids,
        harakat_targets=harakat,
        tajweed_targets=tajweed,
        word_end_indices=remapped_ends,
        marks="".join(clean_marks),
    )


def _phonemizer_module() -> Any:
    from . import uthmani_phonemizer as _up

    return _up


class QuranPhoneticsBook:
    def __init__(self, repo_root: Path | None = None, sounds_path: Path | None = None) -> None:
        self.repo_root = repo_root or Path(__file__).resolve().parents[1]
        self._sound_book: dict[tuple[int, int], list[SoundWordEntry]] = {}
        self._ayah_counts: dict[int, int] = {}
        sounds_txt = sounds_path or (self.repo_root / "data" / "sounds.txt")
        if sounds_txt.exists():
            self._load_sounds_txt(sounds_txt)
        else:
            up = _phonemizer_module()
            self._ayah_counts = dict(up.surah_ayah_counts())

    def _load_sounds_txt(self, path: Path) -> None:
        lines = path.read_text(encoding="utf-8").splitlines()
        vocab: list[SoundWordEntry] = []
        surah_lines: list[str] = []
        in_words = True
        for line in lines:
            if in_words and line == "":
                in_words = False
            elif in_words:
                fields = line.split("\t")
                snd = fields[0]
                mks = fields[1] if len(fields) > 1 else "-" * len(snd)
                stops_raw = fields[2] if len(fields) > 2 and fields[2] else ""
                stops = tuple(stops_raw.split("|")) if stops_raw else (snd,)
                opening = fields[3] if len(fields) > 3 else ""
                joined = fields[4] if len(fields) > 4 and fields[4] else None
                vocab.append(SoundWordEntry(snd, mks, stops, opening, joined))
            else:
                surah_lines.append(line)

        for s_idx, s_line in enumerate(surah_lines, start=1):
            ayah_strs = s_line.split("\t")
            self._ayah_counts[s_idx] = len(ayah_strs)
            for a_idx, a_str in enumerate(ayah_strs, start=1):
                if not a_str.strip():
                    continue
                entries = [vocab[int(tok)] for tok in a_str.split(" ")]
                self._sound_book[(s_idx, a_idx)] = entries

    def ayah_count(self, surah: int) -> int:
        if surah in self._ayah_counts:
            return self._ayah_counts[surah]
        return int(_phonemizer_module().ayah_count(surah))

    def words_of(self, surah: int, ayah: int) -> list[SoundWordEntry]:
        if (surah, ayah) in self._sound_book:
            return list(self._sound_book[(surah, ayah)])
        res = _phonemizer_module().phonemize_ayah(surah, ayah, join_next=False)
        return [
            SoundWordEntry(
                str(w.sounds),
                str(w.marks),
                tuple(w.stops) if w.stops else (str(w.sounds),),
                str(w.opening),
                w.joined or None,
            )
            for w in res.words
        ]

    def phonemize_uthmani_text(self, text_uthmani: str, stop_at_end: bool = True) -> WordSlicePhonetics | None:
        ap = _phonemizer_module().phonemize_text(text_uthmani, stop_at_end=stop_at_end)
        if not ap.phoneme_ids:
            return None
        word_ends = [w.end_phoneme - 1 for w in ap.words[:-1] if w.end_phoneme > w.start_phoneme]
        return WordSlicePhonetics(
            phoneme_ids=list(ap.phoneme_ids),
            harakat_targets=list(ap.harakat_target),
            tajweed_targets=np.asarray(ap.tajweed_mask, dtype=np.float32),
            word_end_indices=word_ends,
            marks=str(ap.marks),
        )

    def slice_phonetics(
        self,
        surah: int,
        ayah: int,
        word_start: int = 0,
        word_end: int | None = None,
        starts_after_pause: bool = True,
        stops_at_end: bool = True,
    ) -> WordSlicePhonetics:
        if starts_after_pause:
            try:
                ap = _phonemizer_module().phonemize_span(
                    surah=surah,
                    ayah=ayah,
                    start_word=word_start,
                    end_word=word_end,
                    stop_at_end=stops_at_end,
                )
                if ap.phoneme_ids:
                    words_for_ends = ap.words[:-1] if stops_at_end else ap.words
                    word_ends = [w.end_phoneme - 1 for w in words_for_ends if w.end_phoneme > w.start_phoneme]
                    return WordSlicePhonetics(
                        phoneme_ids=list(ap.phoneme_ids),
                        harakat_targets=list(ap.harakat_target),
                        tajweed_targets=np.asarray(ap.tajweed_mask, dtype=np.float32),
                        word_end_indices=word_ends,
                        marks=str(ap.marks),
                    )
            except Exception:
                pass

        words = self.words_of(surah, ayah)
        if not words:
            raise KeyError(f"Missing phonetics for ({surah}:{ayah}); ensure data/sounds.txt is present.")

        n_words = len(words)
        w0 = max(0, min(n_words - 1, int(word_start)))
        w1 = n_words if word_end is None else max(w0 + 1, min(n_words, int(word_end)))

        sounds_parts: list[str] = []
        marks_parts: list[str] = []
        word_ends: list[int] = []
        cursor = 0

        for wi in range(w0, w1):
            entry = words[wi]
            is_first = wi == w0
            is_last = wi == (w1 - 1)

            prefix_snd = entry.opening if (is_first and starts_after_pause and entry.opening) else ""
            prefix_mks = "-" * len(prefix_snd)

            if is_last and stops_at_end and entry.stops:
                body_snd = entry.stops[0]
                common = 0
                while common < min(len(body_snd), len(entry.sounds)) and body_snd[common] == entry.sounds[common]:
                    common += 1
                body_mks = entry.marks[:common] + ("q" if (body_snd and body_snd[-1] in inv.QALQALAH_SOUNDS) else "-") * max(
                    0, len(body_snd) - common
                )
                body_mks = (body_mks + "-" * len(body_snd))[: len(body_snd)]
            elif is_last and not stops_at_end and wi == n_words - 1 and entry.joined:
                body_snd = entry.joined
                body_mks = (entry.marks + "-" * len(body_snd))[: len(body_snd)]
            else:
                body_snd = entry.sounds
                body_mks = (entry.marks + "-" * len(body_snd))[: len(body_snd)]

            full_snd = prefix_snd + body_snd
            full_mks = prefix_mks + body_mks
            if not full_snd:
                continue
            sounds_parts.append(full_snd)
            marks_parts.append(full_mks)
            cursor += len(full_snd)
            if not (is_last and stops_at_end):
                word_ends.append(cursor - 1)

        return _targets_from_sounds_and_marks("".join(sounds_parts), "".join(marks_parts), word_ends)


def build_tajweed_curriculum_ayahs(
    book: QuranPhoneticsBook,
    max_ayahs_per_reciter: int | None = None,
    reciter_offset: int = 0,
    max_words_concise: int = 13,
) -> list[tuple[int, int]]:
    priority: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()

    def _add(s: int, a: int) -> None:
        cnt = book.ayah_count(s)
        if 1 <= a <= cnt and (s, a) not in seen:
            seen.add((s, a))
            priority.append((s, a))

    for a in range(1, book.ayah_count(1) + 1):
        _add(1, a)

    landmarks = (
        (2, 1),
        (2, 10),
        (2, 32),
        (2, 255),
        (3, 1),
        (7, 1),
        (11, 41),
        (12, 11),
        (12, 16),
        (18, 1),
        (18, 2),
        (19, 1),
        (20, 1),
        (27, 36),
        (30, 54),
        (36, 1),
        (36, 2),
        (36, 52),
        (41, 44),
        (42, 1),
        (42, 2),
        (50, 1),
        (68, 1),
        (75, 27),
        (76, 4),
        (83, 14),
        (105, 4),
    )
    for s, a in landmarks:
        _add(s, a)

    for s in range(93, 115):
        for a in range(1, book.ayah_count(s) + 1):
            _add(s, a)

    # Round-robin anchor across surahs 2..92 so a 10-reciter union covers all 114 surahs.
    for s in range(2 + (int(reciter_offset) % 10), 93, 10):
        best_a = min(range(1, book.ayah_count(s) + 1), key=lambda a_i: abs(len(book.words_of(s, a_i)) - 7))
        _add(s, best_a)

    rng = np.random.default_rng(2026 + int(reciter_offset) * 7919)
    concise_pool: list[tuple[int, int]] = []
    long_pool: list[tuple[int, int]] = []
    for s in range(2, 93):
        for a in range(1, book.ayah_count(s) + 1):
            if (s, a) in seen:
                continue
            w_cnt = len(book.words_of(s, a))
            if 0 < w_cnt <= max_words_concise:
                concise_pool.append((s, a))
            else:
                long_pool.append((s, a))

    if concise_pool:
        for idx in rng.permutation(len(concise_pool)):
            priority.append(concise_pool[int(idx)])
    if long_pool:
        for idx in rng.permutation(len(long_pool)):
            priority.append(long_pool[int(idx)])

    if max_ayahs_per_reciter is not None and max_ayahs_per_reciter > 0:
        return priority[:max_ayahs_per_reciter]
    return priority


def _download_one_everyayah(
    spec: ReciterSpec,
    surah: int,
    ayah: int,
    cache_root: Path,
    timeout: float = 12.0,
) -> Path | None:
    out_path = cache_root / "everyayah_16k" / spec.slug / f"{surah:03d}{ayah:03d}.npz"
    if out_path.exists() and out_path.stat().st_size > 256:
        return out_path
    if spec.fallback_slug:
        alt_cached = cache_root / "everyayah_16k" / spec.fallback_slug / f"{surah:03d}{ayah:03d}.npz"
        if alt_cached.exists() and alt_cached.stat().st_size > 256:
            return alt_cached

    urls = [f"https://everyayah.com/data/{spec.slug}/{surah:03d}{ayah:03d}.mp3"]
    if spec.fallback_slug:
        urls.append(f"https://everyayah.com/data/{spec.fallback_slug}/{surah:03d}{ayah:03d}.mp3")
    if spec.tarteel_cdn_slug:
        urls.append(f"https://audio-cdn.tarteel.ai/quran/{spec.tarteel_cdn_slug}/{surah:03d}{ayah:03d}.mp3")

    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ManaarTajweedTrainer/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
            if len(raw) < 512:
                continue
            pcm = decode_audio_bytes_16k(raw)
            if pcm.size < int(0.35 * SAMPLE_RATE):
                continue
            save_cached_pcm(out_path, pcm)
            return out_path
        except Exception:
            continue
    return None


def fetch_everyayah_corpus(
    book: QuranPhoneticsBook,
    cache_root: Path,
    repo_root: Path | None = None,
    reciters: Sequence[ReciterSpec] = EVERYAYAH_RECITERS,
    max_ayahs_train_reciter: int = 320,
    max_ayahs_eval_reciter: int = 220,
    num_workers: int = 16,
) -> list[UtteranceRecord]:
    _ = repo_root
    jobs: list[tuple[ReciterSpec, int, int]] = []

    for r_idx, spec in enumerate(reciters):
        limit = max_ayahs_train_reciter if spec.split == "train" else max_ayahs_eval_reciter
        offset = r_idx if spec.split == "train" else 0
        ayah_list = build_tajweed_curriculum_ayahs(
            book,
            max_ayahs_per_reciter=limit,
            reciter_offset=offset,
            max_words_concise=12,
        )
        for s, a in ayah_list:
            jobs.append((spec, s, a))

    records: list[UtteranceRecord] = []
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        fut_to_job = {
            pool.submit(_download_one_everyayah, spec, s, a, cache_root): (spec, s, a)
            for (spec, s, a) in jobs
        }
        for fut in as_completed(fut_to_job):
            spec, s, a = fut_to_job[fut]
            npz_path = fut.result()
            if npz_path is None:
                continue
            records.append(
                UtteranceRecord(
                    clip_id=f"ea_{spec.slug}_{s:03d}{a:03d}",
                    source="everyayah",
                    speaker=spec.canonical_speaker,
                    split=spec.split,
                    surah=s,
                    ayah=a,
                    audio_path=npz_path,
                )
            )

    records.sort(key=lambda r: r.clip_id)
    return records


def _extract_audio_bytes_from_hf_cell(audio_cell: Any) -> tuple[np.ndarray | None, bytes | None]:
    if isinstance(audio_cell, dict):
        if audio_cell.get("bytes"):
            return None, bytes(audio_cell["bytes"])
        if audio_cell.get("array") is not None:
            arr = np.asarray(audio_cell["array"], dtype=np.float32)
            sr = int(audio_cell.get("sampling_rate", SAMPLE_RATE))
            if sr != SAMPLE_RATE and arr.size > 0:
                g = math.gcd(sr, SAMPLE_RATE)
                arr = signal.resample_poly(arr, SAMPLE_RATE // g, sr // g).astype(np.float32)
            return arr, None
    return None, None


def fetch_hf_muaalem_shards(
    book: QuranPhoneticsBook,
    cache_root: Path,
    shards: Sequence[str] | None = None,
    max_rows_per_shard: int = 1300,
    max_shards: int = 9,
) -> list[UtteranceRecord]:
    try:
        from huggingface_hub import hf_hub_download, list_repo_files
        import pyarrow.parquet as pq
    except ImportError:
        return []

    resolved_shards = list(shards) if shards else []
    if not resolved_shards:
        try:
            all_files = list_repo_files("obadx/muaalem-annotated-v3", repo_type="dataset")
            pq_files = sorted(
                f
                for f in all_files
                if f.endswith(".parquet")
                and f.startswith("moshaf_")
                and not f.startswith("moshaf_metadata")
            )
            by_reciter: dict[str, list[str]] = {}
            for f in pq_files:
                parent = f.rsplit("/", 1)[0] if "/" in f else ""
                rec_key = parent.split(".", 1)[0] if "." in parent else parent
                by_reciter.setdefault(rec_key, []).append(f)
            rec_keys = sorted(by_reciter.keys())
            round_idx = 0
            while len(resolved_shards) < max_shards and rec_keys:
                added_any = False
                for rk in rec_keys:
                    bucket = by_reciter[rk]
                    if round_idx < len(bucket):
                        pick_idx = -(round_idx // 2 + 1) if (round_idx % 2 == 1) else (round_idx // 2)
                        cand = bucket[pick_idx]
                        if cand not in resolved_shards:
                            resolved_shards.append(cand)
                            added_any = True
                            if len(resolved_shards) >= max_shards:
                                break
                if not added_any:
                    break
                round_idx += 1
            if not resolved_shards:
                resolved_shards = pq_files[:max_shards]
        except Exception:
            resolved_shards = [
                "moshaf_0.0/train-00000-of-00007.parquet",
                "moshaf_0.1/train-00000-of-00010.parquet",
            ]

    out_records: list[UtteranceRecord] = []
    pcm_cache_dir = cache_root / "muaalem_16k"

    for shard_rel in resolved_shards:
        try:
            local_pq = hf_hub_download(
                repo_id="obadx/muaalem-annotated-v3",
                filename=shard_rel,
                repo_type="dataset",
                cache_dir=str(cache_root / "hf_hub"),
            )
            pf = pq.ParquetFile(local_pq)
        except Exception:
            continue

        kept_in_shard = 0
        for batch in pf.iter_batches(batch_size=128):
            rows = batch.to_pylist()
            for row in rows:
                if kept_in_shard >= max_rows_per_shard:
                    break
                if not row.get("has_quran", False):
                    continue
                dur = float(row.get("duration_seconds") or 0.0)
                if dur < 1.0 or dur > 11.0 or float(row.get("match_ratio") or 0.0) < 0.88:
                    continue
                st_span = row.get("start_span") or {}
                en_span = row.get("end_span") or {}
                s0, a0 = int(st_span.get("sura_idx") or 0), int(st_span.get("aya_idx") or 0)
                s1, a1 = int(en_span.get("sura_idx") or 0), int(en_span.get("aya_idx") or 0)
                if s0 <= 0 or a0 <= 0:
                    continue

                uthmani_seg = str(row.get("uthmani") or "").strip()
                if not uthmani_seg:
                    continue

                words = book.words_of(s0, a0)
                seg_word_count = len([w for w in uthmani_seg.split() if any("\u0621" <= c <= "\u064a" for c in w)])
                override_phon: WordSlicePhonetics | None = None
                if (s0, a0) != (s1, a1) or not words or seg_word_count != len(words):
                    if dur > 9.0:
                        continue
                    override_phon = book.phonemize_uthmani_text(uthmani_seg, stop_at_end=True)
                    if override_phon is None or len(override_phon.phoneme_ids) < 3:
                        continue

                reciter_name = str(row.get("reciter_english_name") or row.get("reciter_arabic_name") or f"muaalem_{row.get('reciter_id', 0)}")
                canon_spk = canonical_speaker_id(reciter_name)
                split = assign_speaker_split(canon_spk)

                raw_seg_idx = row.get("segment_index")
                seg_tag = str(raw_seg_idx) if raw_seg_idx is not None else f"{Path(shard_rel).stem}_{kept_in_shard}"
                seg_id = f"muaalem_{row.get('moshaf_id', '0')}_{seg_tag}".replace("/", "_")
                npz_path = pcm_cache_dir / f"{seg_id}.npz"
                if not npz_path.exists():
                    arr, raw_b = _extract_audio_bytes_from_hf_cell(row.get("audio"))
                    if raw_b is not None:
                        arr = decode_audio_bytes_16k(raw_b)
                    if arr is None or arr.size < int(0.8 * SAMPLE_RATE):
                        continue
                    save_cached_pcm(npz_path, arr)

                out_records.append(
                    UtteranceRecord(
                        clip_id=seg_id,
                        source="muaalem_v3",
                        speaker=canon_spk,
                        split=split,
                        surah=s0,
                        ayah=a0,
                        audio_path=npz_path,
                        override_phonetics=override_phon,
                    )
                )
                kept_in_shard += 1
            if kept_in_shard >= max_rows_per_shard:
                break

    return out_records


def fetch_hf_everyayah_parquet(
    book: QuranPhoneticsBook,
    cache_root: Path,
    shards: Sequence[str] = ("data/train-00000-of-00192-9359eafa3660d8ad.parquet",),
    max_rows: int = 800,
) -> list[UtteranceRecord]:
    try:
        from huggingface_hub import hf_hub_download
        import pyarrow.parquet as pq
    except ImportError:
        return []

    records: list[UtteranceRecord] = []
    pcm_cache_dir = cache_root / "hf_everyayah_16k"
    for shard_rel in shards:
        try:
            local_pq = hf_hub_download(
                repo_id="Salama1429/tarteel-ai-everyayah-Quran",
                filename=shard_rel,
                repo_type="dataset",
                cache_dir=str(cache_root / "hf_hub"),
            )
            pf = pq.ParquetFile(local_pq)
        except Exception:
            continue

        for batch in pf.iter_batches(batch_size=128):
            for idx, row in enumerate(batch.to_pylist()):
                if len(records) >= max_rows:
                    break
                dur = float(row.get("duration") or 0.0)
                if dur < 1.0 or dur > 6.5:
                    continue
                txt = str(row.get("text") or "").strip()
                if not txt:
                    continue
                phon = book.phonemize_uthmani_text(txt, stop_at_end=True)
                if phon is None or len(phon.phoneme_ids) < 3:
                    continue
                reciter = str(row.get("reciter") or "everyayah_hf")
                canon_spk = canonical_speaker_id(reciter)
                split = assign_speaker_split(canon_spk)
                cid = f"hfea_{canon_spk}_{hashlib.sha1((reciter + txt + str(idx)).encode('utf-8')).hexdigest()[:10]}"
                npz_path = pcm_cache_dir / f"{cid}.npz"
                if not npz_path.exists():
                    arr, raw_b = _extract_audio_bytes_from_hf_cell(row.get("audio"))
                    if raw_b is not None:
                        arr = decode_audio_bytes_16k(raw_b)
                    if arr is None or arr.size < int(0.8 * SAMPLE_RATE):
                        continue
                    save_cached_pcm(npz_path, arr)
                records.append(
                    UtteranceRecord(
                        clip_id=cid,
                        source="hf_everyayah",
                        speaker=canon_spk,
                        split=split,
                        surah=0,
                        ayah=0,
                        audio_path=npz_path,
                        override_phonetics=phon,
                    )
                )
            if len(records) >= max_rows:
                break
    return records


def fetch_hf_tlog_shards(
    book: QuranPhoneticsBook,
    cache_root: Path,
    shards: Sequence[str] = ("data/clean-00000-of-00411.parquet",),
    max_rows: int = 800,
) -> list[UtteranceRecord]:
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token:
        return []
    try:
        from huggingface_hub import hf_hub_download
        import pyarrow.parquet as pq
    except ImportError:
        return []

    records: list[UtteranceRecord] = []
    pcm_cache_dir = cache_root / "tlog_16k"
    for shard_rel in shards:
        try:
            local_pq = hf_hub_download(
                repo_id="tarteel-ai/tlog",
                filename=shard_rel,
                repo_type="dataset",
                token=hf_token,
                cache_dir=str(cache_root / "hf_hub"),
            )
            pf = pq.ParquetFile(local_pq)
        except Exception:
            continue

        for batch in pf.iter_batches(batch_size=128):
            for idx, row in enumerate(batch.to_pylist()):
                if len(records) >= max_rows:
                    break
                surah = int(row.get("surah") or row.get("surah_num") or 0)
                ayah = int(row.get("ayah") or row.get("ayah_num") or 0)
                if surah <= 0 or ayah <= 0 or not book.words_of(surah, ayah):
                    continue
                uid = str(row.get("user_id") or row.get("session_id") or f"tlog_u{idx}")
                canon_spk = canonical_speaker_id(f"tlog_{uid}")
                split = assign_speaker_split(canon_spk)
                cid = f"tlog_{surah:03d}{ayah:03d}_{hashlib.sha1(str(row.get('id', idx)).encode()).hexdigest()[:8]}"
                npz_path = pcm_cache_dir / f"{cid}.npz"
                if not npz_path.exists():
                    arr, raw_b = _extract_audio_bytes_from_hf_cell(row.get("audio"))
                    if raw_b is not None:
                        arr = decode_audio_bytes_16k(raw_b)
                    if arr is None or arr.size < int(0.8 * SAMPLE_RATE):
                        continue
                    save_cached_pcm(npz_path, arr)
                records.append(
                    UtteranceRecord(
                        clip_id=cid,
                        source="tlog",
                        speaker=canon_spk,
                        split=split,
                        surah=surah,
                        ayah=ayah,
                        audio_path=npz_path,
                    )
                )
            if len(records) >= max_rows:
                break
    return records


def fetch_qdat_benchmark(cache_root: Path, max_clips: int | None = None) -> list[QdatClip]:
    from huggingface_hub import hf_hub_download, list_repo_files
    import pyarrow.parquet as pq

    try:
        shard_files = sorted(f for f in list_repo_files("obadx/qdat", repo_type="dataset") if f.endswith(".parquet"))
    except Exception:
        shard_files = []
    if not shard_files:
        shard_files = [f"data/train-{idx:05d}-of-00002.parquet" for idx in (0, 1)]

    clips: list[QdatClip] = []
    seen_ids: set[str] = set()
    for rel in shard_files:
        local_pq = hf_hub_download(
            repo_id="obadx/qdat",
            filename=rel,
            repo_type="dataset",
            cache_dir=str(cache_root / "hf_hub"),
        )
        pf = pq.ParquetFile(local_pq)
        for batch in pf.iter_batches(batch_size=128):
            for row in batch.to_pylist():
                cid = str(row.get("id") or "")
                orig = str(row.get("original_id") or cid)
                if cid in seen_ids:
                    continue
                seen_ids.add(cid)
                arr, raw_b = _extract_audio_bytes_from_hf_cell(row.get("audio"))
                if raw_b is not None:
                    arr = decode_audio_bytes_16k(raw_b)
                if arr is None or arr.size < int(0.8 * SAMPLE_RATE):
                    continue
                spk_prefix = orig.split("_")[0] if "_" in orig else orig
                clips.append(
                    QdatClip(
                        clip_id=cid,
                        speaker_id=f"qdat_{spk_prefix}",
                        audio=arr,
                        separate_tide=int(round(float(row.get("separate_tide") or 0))),
                        the_tight_noon=int(round(float(row.get("the_tight_noon") or 0))),
                        concealment=int(round(float(row.get("concealment") or 0))),
                        age=int(row.get("age") or 0),
                        gender=int(row.get("gender") or 0),
                    )
                )
                if max_clips is not None and len(clips) >= max_clips:
                    return clips
    return clips


def verify_zero_speaker_leakage(records: Sequence[UtteranceRecord]) -> dict[str, Any]:
    by_split: dict[str, set[str]] = {"train": set(), "val": set(), "eval": set()}
    counts: dict[str, int] = {"train": 0, "val": 0, "eval": 0}
    for r in records:
        if r.split not in by_split:
            raise ValueError(f"Unknown split {r.split!r} on record {r.clip_id}")
        by_split[r.split].add(r.speaker)
        counts[r.split] += 1

    tv = by_split["train"] & by_split["val"]
    te = by_split["train"] & by_split["eval"]
    ve = by_split["val"] & by_split["eval"]
    if tv or te or ve:
        raise AssertionError(f"Speaker leakage detected across splits! train&val={tv}, train&eval={te}, val&eval={ve}")

    return {
        "counts": counts,
        "train_speakers": sorted(by_split["train"]),
        "val_speakers": sorted(by_split["val"]),
        "eval_speakers": sorted(by_split["eval"]),
    }


def _active_voice_bounds(pcm: np.ndarray) -> tuple[int, int]:
    n = int(pcm.size)
    frame = 320  # 20ms at 16 kHz
    n_fr = n // frame
    if n_fr < 6:
        return 0, n
    fr_rms = np.sqrt(np.mean(pcm[: n_fr * frame].reshape(n_fr, frame) ** 2, axis=1) + 1e-12)
    peak_ref = float(np.percentile(fr_rms, 96))
    if peak_ref < 2e-3:
        return 0, n
    thr = max(1.0e-3, 0.015 * peak_ref)
    active = np.flatnonzero(fr_rms >= thr)
    if active.size < 2:
        return 0, n
    s0 = max(0, int(active[0]) * frame)
    s1 = min(n, int(active[-1] + 1) * frame)
    return s0, max(s0 + frame * 4, s1)


def _compute_voice_mask_20ms(clean_pcm: np.ndarray, t20_len: int) -> np.ndarray:
    mask = np.zeros((t20_len,), dtype=np.float32)
    frame = 320
    n_fr = min(t20_len, int(clean_pcm.size) // frame)
    if n_fr < 2:
        return mask
    fr_rms = np.sqrt(np.mean(clean_pcm[: n_fr * frame].reshape(n_fr, frame) ** 2, axis=1) + 1e-12)
    peak_ref = float(np.percentile(fr_rms, 96))
    if peak_ref < 1.5e-3:
        return mask
    voiced = fr_rms >= max(1.0e-3, 0.016 * peak_ref)
    dilated = voiced.copy()
    for shift in (-2, -1, 1, 2):
        if shift < 0:
            dilated[:shift] |= voiced[-shift:]
        else:
            dilated[shift:] |= voiced[:-shift]
    mask[:n_fr] = dilated.astype(np.float32)
    return mask


def _select_breath_crop(
    rec: UtteranceRecord,
    full_audio: np.ndarray,
    book: QuranPhoneticsBook,
    rng: np.random.Generator,
    is_train: bool,
    min_sec: float = 1.5,
    max_sec: float = 4.5,
    jitter_ms: float = 160.0,
) -> tuple[int, int, WordSlicePhonetics] | None:
    n_samples = int(full_audio.size)
    dur_sec = n_samples / float(SAMPLE_RATE)
    if rec.override_phonetics is not None:
        v0, v1 = _active_voice_bounds(full_audio)
        pre = int(rng.uniform(0.08, 0.24) * SAMPLE_RATE) if is_train else int(0.16 * SAMPLE_RATE)
        post = int(rng.uniform(0.10, 0.26) * SAMPLE_RATE) if is_train else int(0.18 * SAMPLE_RATE)
        c0 = max(0, v0 - pre)
        c1 = min(n_samples, max(c0 + int(0.8 * SAMPLE_RATE), v1 + post))
        return c0, c1, rec.override_phonetics

    words = book.words_of(rec.surah, rec.ayah)
    n_words = len(words)
    if n_words == 0:
        return None

    jitter_samp = int(round(jitter_ms * 0.001 * SAMPLE_RATE)) if is_train else 0

    if rec.word_segments_ms and len(rec.word_segments_ms) == n_words:
        segs = rec.word_segments_ms
        valid_windows: list[tuple[int, int, int, int, bool, bool]] = []
        for w0 in range(n_words):
            for span_w in range(1, min(5, n_words - w0 + 1)):
                w1 = w0 + span_w
                s0_ms = segs[w0][1]
                s1_ms = segs[w1 - 1][2]
                span_sec = (s1_ms - s0_ms) * 0.001
                if (min_sec <= span_sec <= max_sec) or (w0 == 0 and w1 == n_words and span_sec <= 5.8):
                    prev_gap = s0_ms - (segs[w0 - 1][2] if w0 > 0 else 0)
                    next_gap = (segs[w1][1] - s1_ms) if w1 < n_words else 9999
                    starts_pause = (w0 == 0) or (prev_gap >= 180)
                    stops_end = (w1 == n_words) or (next_gap >= 220)
                    valid_windows.append((w0, w1, s0_ms, s1_ms, starts_pause, stops_end))

        if valid_windows:
            idx = int(rng.integers(0, len(valid_windows))) if is_train else (len(valid_windows) // 2)
            w0, w1, s0_ms, s1_ms, starts_pause, stops_end = valid_windows[idx]
            j0 = int(rng.integers(-jitter_samp, jitter_samp + 1)) if is_train else 0
            j1 = int(rng.integers(-jitter_samp, jitter_samp + 1)) if is_train else 0
            pad_lead = int(0.08 * SAMPLE_RATE)
            pad_tail = int(0.10 * SAMPLE_RATE)
            c0 = max(0, min(n_samples - 1600, int(s0_ms * 16) - pad_lead + j0))
            c1 = max(c0 + 1600, min(n_samples, int(s1_ms * 16) + pad_tail + j1))
            phon = book.slice_phonetics(
                rec.surah,
                rec.ayah,
                word_start=w0,
                word_end=w1,
                starts_after_pause=starts_pause,
                stops_at_end=stops_end,
            )
            return c0, c1, phon

    if rec.teaching_parts:
        good_parts = []
        for tp in rec.teaching_parts:
            s0 = int(tp.start_ms * 16)
            s1 = n_samples if tp.end_ms is None else min(n_samples, int(tp.end_ms * 16))
            p_sec = (s1 - s0) / float(SAMPLE_RATE)
            if 0.9 <= p_sec <= 6.2 and tp.word_end <= n_words and tp.word_start < tp.word_end:
                good_parts.append((tp, s0, s1))
        if good_parts:
            tp, s0, s1 = good_parts[int(rng.integers(0, len(good_parts))) if is_train else 0]
            j0 = int(rng.integers(-jitter_samp, jitter_samp + 1)) if is_train else 0
            j1 = int(rng.integers(-jitter_samp, jitter_samp + 1)) if is_train else 0
            c0 = max(0, min(n_samples - 1600, s0 + j0))
            c1 = max(c0 + 1600, min(n_samples, s1 + j1))
            phon = book.slice_phonetics(
                rec.surah,
                rec.ayah,
                word_start=tp.word_start,
                word_end=tp.word_end,
                starts_after_pause=True,
                stops_at_end=True,
            )
            return c0, c1, phon

    # Trim >300ms studio silence pads and verify plausible sec/phoneme rate (rejects unannotated Isti'adhah prefixes).
    if dur_sec <= 9.5:
        phon = book.slice_phonetics(rec.surah, rec.ayah, 0, n_words, starts_after_pause=True, stops_at_end=True)
        n_ph = len(phon.phoneme_ids)
        if n_ph < 2:
            return None
        v0, v1 = _active_voice_bounds(full_audio)
        voiced_sec = max(0.4, (v1 - v0) / float(SAMPLE_RATE))
        sec_per_ph = voiced_sec / float(n_ph)
        if sec_per_ph < 0.038 or sec_per_ph > 0.42:
            return None
        pre = int(rng.uniform(0.08, 0.26) * SAMPLE_RATE) if is_train else int(0.18 * SAMPLE_RATE)
        post = int(rng.uniform(0.10, 0.28) * SAMPLE_RATE) if is_train else int(0.20 * SAMPLE_RATE)
        c0 = max(0, v0 - pre)
        c1 = min(n_samples, max(c0 + int(0.8 * SAMPLE_RATE), v1 + post))
        return c0, c1, phon

    return None


class ManaarRecitationDataset(Dataset):
    def __init__(
        self,
        records: Sequence[UtteranceRecord],
        book: QuranPhoneticsBook,
        is_train: bool = True,
        noise_crop_prob: float = 0.08,
        counterfactual_prob: float = 0.38,
        mobile_aug_prob: float = 0.85,
        samples_per_epoch: int | None = None,
        seed: int = 2026,
    ) -> None:
        self.book = book
        self.is_train = is_train
        self.noise_crop_prob = noise_crop_prob if is_train else 0.0
        self.counterfactual_prob = counterfactual_prob if is_train else 0.0
        self.mobile_aug_prob = mobile_aug_prob if is_train else 0.0
        self.seed = seed
        self._epoch = 0
        self._shared_state = torch.tensor(
            [0.0, self.counterfactual_prob, self.noise_crop_prob, self.mobile_aug_prob],
            dtype=torch.float64,
        ).share_memory_()
        self.synthesizer = aug.CounterfactualSynthesizer()

        self.records = list(records)
        if not self.records:
            raise ValueError("ManaarRecitationDataset received 0 records.")
        self.samples_per_epoch = samples_per_epoch or len(self.records)
        self._pcm16_cache: dict[str, np.ndarray] = {}
        self._max_cached_clips = 6000

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)
        self._shared_state[0] = float(epoch)

    def set_augmentation_schedule(
        self,
        counterfactual_prob: float | None = None,
        noise_crop_prob: float | None = None,
        mobile_aug_prob: float | None = None,
    ) -> None:
        if not self.is_train:
            return
        if counterfactual_prob is not None:
            self.counterfactual_prob = float(counterfactual_prob)
            self._shared_state[1] = float(counterfactual_prob)
        if noise_crop_prob is not None:
            self.noise_crop_prob = float(noise_crop_prob)
            self._shared_state[2] = float(noise_crop_prob)
        if mobile_aug_prob is not None:
            self.mobile_aug_prob = float(mobile_aug_prob)
            self._shared_state[3] = float(mobile_aug_prob)

    def __len__(self) -> int:
        return self.samples_per_epoch if self.is_train else len(self.records)

    def _load_waveform(self, rec: UtteranceRecord) -> np.ndarray:
        if rec.audio_array is not None:
            return rec.audio_array
        cached = self._pcm16_cache.get(rec.clip_id)
        if cached is not None:
            return cached.astype(np.float32)
        if rec.audio_path is None:
            raise FileNotFoundError(f"Record {rec.clip_id} has neither audio_array nor audio_path.")
        with np.load(rec.audio_path) as data:
            pcm16 = data["pcm16"]
            if len(self._pcm16_cache) < self._max_cached_clips:
                self._pcm16_cache[rec.clip_id] = pcm16
            return pcm16.astype(np.float32)

    def __getitem__(self, index: int) -> dict[str, Any]:
        cur_epoch = int(self._shared_state[0].item())
        cf_prob = float(self._shared_state[1].item()) if self.is_train else 0.0
        noise_prob = float(self._shared_state[2].item()) if self.is_train else 0.0
        mob_prob = float(self._shared_state[3].item()) if self.is_train else 0.0
        rng = np.random.default_rng(self.seed + cur_epoch * 1_000_003 + index * 97)

        if self.is_train and rng.random() < noise_prob:
            dur = float(rng.uniform(1.5, 3.8))
            nc = aug.generate_noise_crop(dur, rng)
            rows = feat.extract_features(nc.audio)
            t_20_nc = (rows.shape[0] + 1) // 2
            return self._pack_item(
                rows=rows,
                phoneme_ids=nc.phoneme_ids,
                harakat_targets=nc.harakat_targets,
                tajweed_targets=nc.tajweed_targets,
                clean_harakat_targets=nc.orig_harakat_targets,
                clean_tajweed_targets=nc.orig_tajweed_targets,
                voice_mask_20ms=np.zeros((t_20_nc,), dtype=np.float32),
                is_noise_only=True,
                error_kind="noise_only",
            )

        for attempt in range(6):
            rec_idx = int((index + attempt * 131) % len(self.records)) if not self.is_train else int(rng.integers(0, len(self.records)))
            rec = self.records[rec_idx]
            full_audio = self._load_waveform(rec)
            crop = _select_breath_crop(rec, full_audio, self.book, rng, is_train=self.is_train)
            if crop is None:
                continue
            c0, c1, phon = crop
            crop_audio = full_audio[c0:c1].astype(np.float32, copy=True)

            # Warm up running CMVN with up to 10.0s of preceding utterance audio before slicing the crop.
            ctx_start = max(0, c0 - CMVN_CONTEXT_SAMPLES)
            prefix_audio = full_audio[ctx_start:c0]

            pids = list(phon.phoneme_ids)
            htargets = list(phon.harakat_targets)
            ttargets = phon.tajweed_targets.copy()
            clean_htargets = list(htargets)
            clean_ttargets = ttargets.copy()
            error_kind = "clean"

            if self.is_train and rng.random() < cf_prob:
                cf = self.synthesizer.synthesize(
                    audio=crop_audio,
                    phoneme_ids=pids,
                    harakat_targets=htargets,
                    tajweed_targets=ttargets,
                    word_end_indices=phon.word_end_indices,
                    rng=rng,
                )
                if cf.is_counterfactual:
                    crop_audio = cf.audio
                    pids = cf.phoneme_ids
                    htargets = cf.harakat_targets
                    ttargets = cf.tajweed_targets
                    error_kind = cf.error_kind
                    clean_htargets, clean_ttargets = _align_clean_reference_targets(cf)
            else:
                if self.is_train:
                    spans = aug.estimate_phoneme_spans(crop_audio, pids, ttargets)
                    self.synthesizer.donor_bank.harvest(crop_audio, pids, spans, rng=rng)

            t_20 = (crop_audio.size // feat.STEP + 1) // 2
            clean_voice_mask_raw = _compute_voice_mask_20ms(crop_audio, max(1, t_20 + 2))

            combined = np.concatenate([prefix_audio, crop_audio]) if prefix_audio.size > 0 else crop_audio
            snr_db = 40.0
            if self.is_train and rng.random() < mob_prob:
                combined, snr_db = aug.apply_mobile_channel(combined, rng)

            all_rows = feat.extract_features(combined)
            prefix_frames = prefix_audio.size // feat.STEP
            rows = all_rows[prefix_frames:]
            if rows.shape[0] < 24:
                continue

            if snr_db < 9.0 and ttargets.shape[0] > 0:
                q_val = max(0.35, min(1.0, (snr_db - 2.0) / 8.0))
                ttargets[:, inv.QUALITY] = q_val
                clean_ttargets[:, inv.QUALITY] = q_val

            t_20 = (rows.shape[0] + 1) // 2
            repeats = sum(1 for k in range(1, len(pids)) if pids[k] == pids[k - 1])
            if len(pids) == 0 or t_20 < (len(pids) + repeats + 1):
                continue

            vm_20 = np.zeros((t_20,), dtype=np.float32)
            copy_n = min(t_20, clean_voice_mask_raw.size)
            vm_20[:copy_n] = clean_voice_mask_raw[:copy_n]

            return self._pack_item(
                rows=rows,
                phoneme_ids=pids,
                harakat_targets=htargets,
                tajweed_targets=ttargets,
                clean_harakat_targets=clean_htargets,
                clean_tajweed_targets=clean_ttargets,
                voice_mask_20ms=vm_20,
                is_noise_only=False,
                error_kind=error_kind,
            )

        nc = aug.generate_noise_crop(2.0, rng)
        nc_rows = feat.extract_features(nc.audio)
        return self._pack_item(
            rows=nc_rows,
            phoneme_ids=nc.phoneme_ids,
            harakat_targets=nc.harakat_targets,
            tajweed_targets=nc.tajweed_targets,
            clean_harakat_targets=nc.orig_harakat_targets,
            clean_tajweed_targets=nc.orig_tajweed_targets,
            voice_mask_20ms=np.zeros(((nc_rows.shape[0] + 1) // 2,), dtype=np.float32),
            is_noise_only=True,
            error_kind="noise_only",
        )

    @staticmethod
    def _pack_item(
        rows: np.ndarray,
        phoneme_ids: list[int],
        harakat_targets: list[int],
        tajweed_targets: np.ndarray,
        clean_harakat_targets: list[int],
        clean_tajweed_targets: np.ndarray,
        voice_mask_20ms: np.ndarray,
        is_noise_only: bool,
        error_kind: str,
    ) -> dict[str, Any]:
        return {
            "features": rows.astype(np.float32, copy=False),
            "phoneme_ids": np.asarray(phoneme_ids, dtype=np.int64),
            "harakat_targets": np.asarray(harakat_targets, dtype=np.int64),
            "tajweed_targets": np.asarray(tajweed_targets, dtype=np.float32).reshape(-1, inv.TAJWEED_CHANNELS),
            "clean_harakat_targets": np.asarray(clean_harakat_targets, dtype=np.int64),
            "clean_tajweed_targets": np.asarray(clean_tajweed_targets, dtype=np.float32).reshape(-1, inv.TAJWEED_CHANNELS),
            "voice_mask_20ms": np.asarray(voice_mask_20ms, dtype=np.float32),
            "is_noise_only": bool(is_noise_only),
            "error_kind": error_kind,
        }


def _align_clean_reference_targets(cf: aug.AugmentedSample) -> tuple[list[int], np.ndarray]:
    n_new = len(cf.phoneme_ids)
    n_orig = len(cf.orig_phoneme_ids)
    if n_new == n_orig:
        return list(cf.orig_harakat_targets), cf.orig_tajweed_targets.copy()

    if cf.error_kind == "sukun_vowel_insertion" and n_new == n_orig + 1:
        idx = cf.edit_index
        clean_h = list(cf.orig_harakat_targets[: idx + 1]) + [inv.SUKUN] + list(cf.orig_harakat_targets[idx + 1 :])
        ins_t = cf.orig_tajweed_targets[idx : idx + 1].copy()
        clean_t = np.concatenate([cf.orig_tajweed_targets[: idx + 1], ins_t, cf.orig_tajweed_targets[idx + 1 :]], axis=0)
        return clean_h, clean_t

    if cf.error_kind == "harakat_deletion" and n_new == n_orig - 1:
        del_idx = cf.edit_index + 1
        clean_h = list(cf.orig_harakat_targets[:del_idx]) + list(cf.orig_harakat_targets[del_idx + 1 :])
        if 0 <= cf.edit_index < len(clean_h) and cf.expected_char in inv.VOWEL_TO_HARAKAT:
            clean_h[cf.edit_index] = inv.VOWEL_TO_HARAKAT[cf.expected_char]
        clean_t = np.concatenate([cf.orig_tajweed_targets[:del_idx], cf.orig_tajweed_targets[del_idx + 1 :]], axis=0)
        return clean_h, clean_t

    return list(cf.harakat_targets), cf.tajweed_targets.copy()


def collate_manaar_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    bsz = len(items)
    lengths_10ms = torch.tensor([it["features"].shape[0] for it in items], dtype=torch.long)
    t10_max = int(lengths_10ms.max().item())

    features = torch.zeros((bsz, t10_max, feat.WIDTH), dtype=torch.float32)
    target_lengths = torch.tensor([it["phoneme_ids"].shape[0] for it in items], dtype=torch.long)
    l_max = max(1, int(target_lengths.max().item()))

    phoneme_targets = torch.zeros((bsz, l_max), dtype=torch.long)
    token_harakat = torch.zeros((bsz, l_max), dtype=torch.long)
    token_tajweed = torch.zeros((bsz, l_max, inv.TAJWEED_CHANNELS), dtype=torch.float32)
    clean_token_harakat = torch.zeros((bsz, l_max), dtype=torch.long)
    clean_token_tajweed = torch.zeros((bsz, l_max, inv.TAJWEED_CHANNELS), dtype=torch.float32)
    t20_max = (t10_max + 1) // 2
    voice_mask_20ms = torch.zeros((bsz, t20_max), dtype=torch.float32)
    ctc_mask = torch.ones((bsz,), dtype=torch.bool)
    is_noise_only = torch.zeros((bsz,), dtype=torch.bool)
    error_kinds: list[str] = []

    for b, it in enumerate(items):
        t10 = it["features"].shape[0]
        features[b, :t10] = torch.from_numpy(it["features"])
        vm = it["voice_mask_20ms"]
        vm_n = min(t20_max, int(vm.shape[0]))
        voice_mask_20ms[b, :vm_n] = torch.from_numpy(vm[:vm_n])
        error_kinds.append(str(it["error_kind"]))

        n_tok = it["phoneme_ids"].shape[0]
        if n_tok > 0:
            phoneme_targets[b, :n_tok] = torch.from_numpy(it["phoneme_ids"])
            token_harakat[b, :n_tok] = torch.from_numpy(it["harakat_targets"])
            token_tajweed[b, :n_tok] = torch.from_numpy(it["tajweed_targets"])
            clean_token_harakat[b, :n_tok] = torch.from_numpy(it["clean_harakat_targets"])
            clean_token_tajweed[b, :n_tok] = torch.from_numpy(it["clean_tajweed_targets"])
        else:
            ctc_mask[b] = False
        if it["is_noise_only"]:
            is_noise_only[b] = True

    return {
        "features": features,
        "lengths_10ms": lengths_10ms,
        "phoneme_targets": phoneme_targets,
        "target_lengths": target_lengths,
        "token_harakat": token_harakat,
        "token_tajweed": token_tajweed,
        "clean_token_harakat": clean_token_harakat,
        "clean_token_tajweed": clean_token_tajweed,
        "voice_mask_20ms": voice_mask_20ms,
        "ctc_mask": ctc_mask,
        "is_noise_only": is_noise_only,
        "error_kinds": error_kinds,
    }


def create_dataloaders(
    records: Sequence[UtteranceRecord],
    book: QuranPhoneticsBook,
    batch_size: int = 16,
    num_workers: int = 2,
    samples_per_epoch: int | None = None,
    seed: int = 2026,
) -> tuple[DataLoader, DataLoader, DataLoader, dict[str, Any]]:
    leak_report = verify_zero_speaker_leakage(records)
    train_recs = [r for r in records if r.split == "train"]
    val_recs = [r for r in records if r.split == "val"]
    eval_recs = [r for r in records if r.split == "eval"]

    train_ds = ManaarRecitationDataset(
        train_recs,
        book=book,
        is_train=True,
        samples_per_epoch=samples_per_epoch,
        seed=seed,
    )
    val_ds = ManaarRecitationDataset(val_recs, book=book, is_train=False, seed=seed + 17)
    eval_ds = ManaarRecitationDataset(eval_recs, book=book, is_train=False, seed=seed + 31)

    pin = torch.cuda.is_available()
    worker_kwargs: dict[str, Any] = {}
    if num_workers > 0:
        worker_kwargs["persistent_workers"] = True
        worker_kwargs["prefetch_factor"] = 3
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
        collate_fn=collate_manaar_batch,
        drop_last=len(train_ds) > batch_size,
        **worker_kwargs,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=max(0, min(2, num_workers)),
        pin_memory=pin,
        collate_fn=collate_manaar_batch,
        **(worker_kwargs if num_workers > 0 else {}),
    )
    eval_loader = DataLoader(
        eval_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=max(0, min(2, num_workers)),
        pin_memory=pin,
        collate_fn=collate_manaar_batch,
        **(worker_kwargs if num_workers > 0 else {}),
    )
    return train_loader, val_loader, eval_loader, leak_report
