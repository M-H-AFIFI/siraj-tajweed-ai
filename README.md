# Siraj Tajweed & Harakat AI

I built `siraj-tajweed-v1` because I needed an offline speech model small enough (`13.83 MB`, INT8 ONNX) to run in under 10 ms per second of audio on a phone CPU while checking three things at once during Quran recitation: whether the reciter read the right words, whether every harakat (including word-final i'rab endings and sukun) matches Hafs 'an 'Asim, and whether core tajweed articulations were held and shaped properly.

Standard Arabic speech recognizers strip diacritics or collapse short vowels into text normalization, and general multilingual encoders are far too heavy for low-latency on-device feedback. Instead of adapting a generic word transcriber, this repo compiles Uthmani Quran text directly into a rule-verified Hafs phonetic and articulatory target stream (`data/sounds.txt`) and trains a compact 4-head Conformer (`SirajConformerV1`) to score phonemes, harakats, and tajweed channels jointly every 20 ms.

## How the 4-head Conformer works

Audio enters at 16 kHz mono through `siraj_tajweed/features.py`, which computes an 82-dimensional vector every 10 ms (25 ms Povey-style window, 10 ms hop, `0.97` pre-emphasis): 80 Kaldi-style log-mel filterbanks spanning 20 to 7,600 Hz, normalized by a voice-gated 10-second (1,000-frame) running CMVN buffer with a 50-frame prior so pitch/voicing gating (`VOICE = -13.5`) and quiet openings stay stable, followed by normalized frame energy and frame-to-frame energy delta in columns 80 and 81.

A 2-layer 2D convolutional stem with frequency-band squeeze-excitation subsamples time from 10 ms to 20 ms without pooling across frequency, keeping F1/F2 vowel formants and F2 tafkheem shifts distinct. Twelve Macaron Conformer blocks (`d_model=256`, 4 relative-position self-attention heads, kernel-15 depthwise convolutions, SwiGLU feed-forward modules) encode the sequence with `12,679,211` inference parameters (`12,691,288` total parameters during training, which adds an auxiliary layer-6 CTC head).

At every 20 ms frame, the exported graph emits three active prediction heads:

1. `phonemes` (45 classes): `0` for CTC blank/silence plus 44 Hafs tokens, separating emphatic `ɫ` and `ʀ`, qalqalah bursts `Q T B J D`, hidden/labial nasalization `ŋ` and `ɱ`, short vs long vowels, and a breath/cough noise token `§`.
2. `harakat_logits` (8 classes): `NONE_SILENCE`, `SUKUN`, `FATHA`, `KASRA`, `DAMMA`, `MADD_ALIF`, `MADD_YA`, and `MADD_WAW` through a kernel-5 depthwise span head.
3. `tajweed_logits` (6 independent sigmoid channels): `SHADDAH`, `GHUNNAH`, `TAFKHEEM`, `QALQALAH`, `MADD_HOLD`, and `QUALITY`.

Phoneme token order (0 to 44):

| | | | | |
| --- | --- | --- | --- | --- |
| 0: blank | 1: `ء` | 2: `ه` | 3: `ع` | 4: `ح` |
| 5: `غ` | 6: `خ` | 7: `ق` | 8: `ك` | 9: `ج` |
| 10: `ش` | 11: `ي` | 12: `ض` | 13: `ل` | 14: `ɫ` |
| 15: `ر` | 16: `ʀ` | 17: `ن` | 18: `م` | 19: `ت` |
| 20: `د` | 21: `ط` | 22: `س` | 23: `ز` | 24: `ص` |
| 25: `ث` | 26: `ذ` | 27: `ظ` | 28: `ف` | 29: `ب` |
| 30: `و` | 31: `ŋ` | 32: `ɱ` | 33: `a` | 34: `i` |
| 35: `u` | 36: `ā` | 37: `ī` | 38: `ū` | 39: `§` |
| 40: `Q` | 41: `T` | 42: `B` | 43: `J` | 44: `D` |

During dynamic INT8 quantization (`siraj_tajweed/export_onnx.py`), all Conformer backbone `MatMul` layers quantize to INT8 while the 5 output head projections (`/phoneme_proj/MatMul`, `/harakat_head/bottleneck/MatMul`, `/harakat_head/proj/MatMul`, `/tajweed_head/bottleneck/MatMul`, `/tajweed_head/proj/MatMul`) stay in FP32. Leaving those 5 projections in FP32 keeps INT8-vs-FP32 mean absolute logit difference down to `0.060` on phonemes and `0.021` on harakat and tajweed while hitting `14,502,657` bytes.

## What tripped up early training (and what fixed it)

Four specific failure modes showed up in early runs before the model converged cleanly:

First, global Conformer self-attention can cheat standard CTC loss by firing the first several phoneme spikes on leading silence frames before the reciter starts speaking. Adding a zero-cost time-locality hinge (`_ctc_locality_hinge` in `siraj_tajweed/losses.py`) alongside explicit blank/noise supervision on pre-speech silent frames anchored every CTC spike inside its actual acoustic window.

Second, CTC emits a 1-frame spike near phoneme onset and blanks across the hold. Standard midpoint frame slicing truncated sustained madd vowels and geminates. `spans_from_ctc_spikes` places the boundary between token `k` and token `k + 1` just before token `k + 1` begins closure, preserving full interior frames for madd holds, shaddah, and ghunnah.

Third, labeling a consonant-plus-vowel pair across the whole syllable taught the harakat head to predict fatha, kasra, or damma inside stop closures, which collided directly with sukun on vowelless stops. Masking prevocalic consonant closures with `HARAKAT_IGNORE_INDEX = -100` forced vowel classes 2 through 7 to train strictly on vocalic nuclei and `SUKUN` to train strictly on sakin consonants.

Fourth, studio recitations never contain wrong harakats or dropped tajweed rules, so a model trained only on clean audio memorizes lexical priors (assuming `ص` is always heavy even if pronounced `س`, or assuming a known grammatical ending was read accurately). `siraj_tajweed/augment.py` synthesizes 11 acoustic counterfactual mistake types on 20% of training items (formant-morphed internal harakat and word-final i'rab swaps, phase-vocoder short-vowel over-elongation and madd truncation, epenthetic vowel insertion on sukun, vowel deletion, qalqalah attenuation, shaddah/ghunnah shortening, tafkheem-to-tarqeeq and tarqeeq-to-tafkheem flips, and makharij swaps) supervised with a bounded contrastive margin loss.

## Held-out benchmark numbers

All benchmark numbers in `benchmarks/siraj-tajweed-v1-report.json` come from `models/siraj-tajweed-v1-int8.onnx` (`sha256: abe3916b729ff4d9c57f3a5c57d76614b59e054522353ed19abf694d93594be1`) evaluated on strictly speaker-disjoint splits: 14 training speakers (`10,426` utterances across all 114 surahs), 2 unseen validation reciters (`Hudhaify`, `Ghamadi`), 2 unseen evaluation reciters (`Muhammad_Jibreel`, `Muhsin_Al_Qasim`, `4,312` reference phonemes), and 600 real human learner recordings across 62 speakers from `obadx/qdat`.

| Metric | Result |
| --- | --- |
| INT8 ONNX size | `13.83 MB` (`14,502,657` bytes) |
| CPU latency (1s audio, 2 threads) | `9.65 ms` (`103.6x` real-time) |
| Unseen-reciter phoneme error rate (PER) | `7.05%` (`3.76%` on unseen val) |
| 7-class active harakat accuracy | `97.74%` |
| Short `a / i / u` harakat accuracy | `98.17%` |
| Word-final i'rab accuracy | `98.11%` |
| Sukun accuracy | `98.73%` |
| Madd long-vowel accuracy | `96.48%` |
| Harakat macro ROC-AUC | `0.9953` |
| Tajweed 6-channel macro ROC-AUC | `0.9955` |
| Wrong-word detection ROC-AUC | `1.0000` (`100%` recall at `1%` FP) |
| Real learner `obadx/qdat` ROC-AUC | `0.7940` (ikhfa), `0.7737` (ghunnah) |

## Quick start and inference

Install the package and test dependencies in a Python 3.10+ virtual environment:

```bash
pip install -e ".[dev]"
```

Check a WAV recording against a specific surah and ayah (automatically resamples to 16 kHz mono, aligns words and phonemes, exempts ayah-final waqf stops on trailing i'rab vowels, and checks passage match, harakats, and tajweed channels):

```bash
python -m siraj_tajweed.infer --wav tests/fixtures/husary_001002.wav --surah 1 --ayah 2
```

You can also pass arbitrary Uthmani text with `--text`, emit structured JSON with `--json`, or omit `--surah` and `--text` to run free greedy CTC phoneme decoding and frame summaries:

```bash
python -m siraj_tajweed.infer --wav tests/fixtures/husary_001002.wav --surah 1 --ayah 2 --json
python -m siraj_tajweed.infer --wav tests/fixtures/husary_001002.wav
```

Or call `check_recitation` directly from Python:

```python
from siraj_tajweed.infer import check_recitation

result = check_recitation("tests/fixtures/husary_001002.wav", surah=1, ayah=2)
print(result["passed"], result["cost_per_token"], result["issues"])
```

## Rebuilding the lexicon, training, and running tests

Rebuild and rule-verify `data/sounds.txt` across all 114 surahs and 6,236 ayahs from `data/uthmani_quran.tsv`:

```bash
python -m siraj_tajweed.build_lexicon
```

To train from scratch or resume on a local CUDA GPU (install `pip install -e ".[train,dev]"` first), or to run interactively on Google Colab using `notebooks/Siraj_Tajweed_v1_Colab.ipynb`:

```bash
python -m siraj_tajweed.train \
  --cache-dir .cache/siraj_data \
  --checkpoint-dir .cache/siraj_ckpts \
  --onnx-out models/siraj-tajweed-v1-int8.onnx \
  --report-out benchmarks/siraj-tajweed-v1-report.json \
  --epochs 35 \
  --batch-size 28 \
  --counterfactual-prob 0.20 \
  --resume
```

Run the test suite:

```bash
pytest -q
```

## Credits and license

Code, the Hafs phonetic lexicon compiler, and the trained `siraj-tajweed-v1-int8.onnx` weights are copyright (c) 2026 Mohamed Hany Afifi and released under the [MIT License](LICENSE).

Uthmani Quran text in `data/uthmani_quran.tsv` comes from the [Tanzil Project](https://tanzil.net) under CC BY 3.0. Recitation audio used during multi-reciter training, validation, and testing comes from [EveryAyah](https://everyayah.com) (including the Shaikh Mahmoud Khalil Al-Husary 1:2 fixture in `tests/fixtures/`), `obadx/muaalem-annotated-v3` (MIT), and `obadx/qdat` (MIT, held-out learner evaluation only); see [NOTICE](NOTICE) for full details.
