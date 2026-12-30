from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import onnx
import soundfile as sf
import torch

from manaar_tajweed import (
    augment as aug,
    eval_benchmark as eb,
    features as feat,
    infer,
    inventory as inv,
    uthmani_phonemizer as up,
)
from manaar_tajweed.losses import ManaarMultiTaskLoss
from manaar_tajweed.model import ManaarConformerConfig, ManaarConformerV1

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_WAV = REPO_ROOT / "tests" / "fixtures" / "husary_001002.wav"
MODEL_PATH = REPO_ROOT / "models" / "manaar-tajweed-v1-int8.onnx"


def test_hafs_g2p_rules_and_sounds_lexicon() -> None:
    # Muqatta'at + madd lazim (2:1 الم)
    ap_muq = up.phonemize_ayah(2, 1)
    assert ap_muq.sounds.startswith("ءaلiف")
    assert "لāم" in ap_muq.sounds and "مīم" in ap_muq.sounds
    assert inv.MARK_MADD_LONGEST in ap_muq.marks

    # Iqlab (104:4 لَيُنۢبَذَنَّ)
    ap_iqlab = up.phonemize_ayah(104, 4)
    assert "ɱ" in ap_iqlab.sounds
    assert inv.MARK_IQLAB in ap_iqlab.marks

    # Idgham with ghunnah (99:7 فَمَن يَعْمَلْ) and plain idgham (112:4 يَكُن لَّهُۥ)
    ap_idgham_g = up.phonemize_ayah(99, 7)
    assert inv.MARK_IDGHAM in ap_idgham_g.marks
    ap_idgham_plain = up.phonemize_ayah(112, 4)
    assert inv.MARK_IDGHAM_PLAIN in ap_idgham_plain.marks

    # Ikhfa (114:4 مِن شَرِّ)
    ap_ikhfa = up.phonemize_ayah(114, 4)
    assert "ŋ" in ap_ikhfa.sounds
    assert inv.MARK_IKHFA in ap_ikhfa.marks

    # Qalqalah on stop (112:1 أَحَدٌ -> D, 113:1 ٱلْفَلَقِ -> Q)
    ap_qal_d = up.phonemize_ayah(112, 1)
    assert ap_qal_d.sounds[-1] == "D"
    assert inv.MARK_QALQALAH in ap_qal_d.marks
    assert up.phonemize_ayah(113, 1).sounds[-1] == "Q"

    # Word-internal madd lazim kalimi muthaqqal (1:7 ٱلضَّآلِّينَ)
    ap_fatihah_7 = up.phonemize_ayah(1, 7)
    assert inv.MARK_MADD_LONGEST in ap_fatihah_7.marks

    # Obligatory Hafs sakt at 75:27 (مَنْ ۜ رَاقٍ prevents idgham of ن into ر)
    ap_sakt = up.phonemize_ayah(75, 27)
    assert ap_sakt.words[1].sounds.endswith("ن")
    assert ap_sakt.words[2].marks[0] != inv.MARK_IDGHAM_PLAIN

    # data/sounds.txt 114-surah / 6,236-ayah integrity
    raw_sounds = (REPO_ROOT / "data" / "sounds.txt").read_text(encoding="utf-8")
    lex_section, surah_section = raw_sounds.split("\n\n", maxsplit=1)
    lex_lines = lex_section.splitlines()
    surah_lines = surah_section.strip().splitlines()
    assert len(surah_lines) == 114
    ayah_cells = [cell for line in surah_lines for cell in line.split("\t")]
    assert len(ayah_cells) == 6236

    valid_chars = set(inv.SOUNDS_ALL)
    for row in lex_lines:
        cols = row.split("\t")
        assert len(cols[0]) == len(cols[1])
        assert set(cols[0]).issubset(valid_chars)
    for cell in ayah_cells:
        for rank_str in cell.split(" "):
            rank = int(rank_str)
            assert 0 <= rank < len(lex_lines)


def test_82dim_frontend_parity() -> None:
    assert feat.SAMPLE_RATE == 16_000
    assert feat.WIDTH == 82

    pcm, sr = sf.read(str(FIXTURE_WAV), dtype="float32")
    assert sr == 16_000
    clip = pcm[:24_000]

    batch_np = feat.extract_features(clip)
    assert batch_np.ndim == 2 and batch_np.shape[1] == 82

    stream = feat.SoundFeatures()
    cursor = 0
    for step in (333, 1024, 4096, 2048, 8192, 10_000):
        chunk = clip[cursor : cursor + step]
        if chunk.size == 0:
            break
        stream.add(chunk)
        cursor += chunk.size
    rows_stream = stream.rows()

    rows_pt, lens_pt = feat.TorchSoundFeatures()(torch.from_numpy(clip))
    t_len = int(lens_pt[0].item())

    assert batch_np.shape == rows_stream.shape == (t_len, 82)
    assert float(np.max(np.abs(batch_np - rows_stream))) < 1e-5
    assert float(np.max(np.abs(batch_np - rows_pt[0, :t_len].numpy()))) < 1e-4


def test_conformer_param_count_and_multitask_loss_backward() -> None:
    torch.manual_seed(7)
    model = ManaarConformerV1(ManaarConformerConfig())
    summary = model.parameter_summary()
    assert summary["inference_params"] == 12_679_211
    assert summary["total_params"] == 12_691_288

    feats = torch.randn(2, 48, 82)
    lengths_10ms = torch.tensor([48, 40], dtype=torch.long)
    phoneme_targets = torch.tensor(
        [
            [1, 33, 13, 4, 33, 18, 20, 35],
            [13, 34, 13, 36, 2, 34, 0, 0],
        ],
        dtype=torch.long,
    )
    target_lengths = torch.tensor([8, 6], dtype=torch.long)
    token_harakat = torch.tensor(
        [
            [2, 2, 1, 2, 2, 1, 4, 4],
            [3, 3, 5, 5, 3, 3, 0, 0],
        ],
        dtype=torch.long,
    )
    token_tajweed = torch.zeros((2, 8, 6), dtype=torch.float32)
    token_tajweed[:, :, inv.QUALITY] = 1.0

    outputs = model.forward_train(feats, lengths_10ms)
    criterion = ManaarMultiTaskLoss()
    loss_out = criterion(
        outputs=outputs,
        phoneme_targets=phoneme_targets,
        target_lengths=target_lengths,
        token_harakat=token_harakat,
        token_tajweed=token_tajweed,
    )
    assert torch.isfinite(loss_out.loss).item()
    loss_out.loss.backward()

    for param in (
        model.phoneme_proj.weight,
        model.harakat_head.proj.weight,
        model.tajweed_head.proj.weight,
    ):
        assert param.grad is not None
        assert torch.isfinite(param.grad).all().item()
        assert float(param.grad.norm().item()) > 0.0


def test_onnx_metadata_and_live_recitation_inference(tmp_path: Path) -> None:
    assert MODEL_PATH.exists()
    size_bytes = MODEL_PATH.stat().st_size
    assert 10_000_000 < size_bytes < 15 * 1024 * 1024

    proto = onnx.load(str(MODEL_PATH))
    meta = {entry.key: entry.value for entry in proto.metadata_props}
    assert proto.producer_name == "Mohamed Hany Afifi"
    assert meta.get("author") == "Mohamed Hany Afifi"

    # 1:2 clean Husary recitation passes with 0 errors and waqf stop exemption
    clean = infer.check_recitation(FIXTURE_WAV, surah=1, ayah=2, model_path=MODEL_PATH)
    assert clean["passed"] is True
    assert clean["wrong_passage"] is False
    assert clean["waqf_stop_exempt"] is True
    assert clean["cost_per_token"] < 2.2
    assert clean["issues"] == []
    assert set(clean["tajweed_channels"].keys()) == set(inv.TAJWEED_NAMES)

    # Wrong surah (112:1 against 1:2 audio) is flagged as wrong passage
    wrong = infer.check_recitation(FIXTURE_WAV, surah=112, ayah=1, model_path=MODEL_PATH)
    assert wrong["passed"] is False
    assert wrong["wrong_passage"] is True
    assert wrong["cost_per_token"] > 2.2
    assert any(item["kind"] == "wrong_passage" for item in wrong["issues"])

    # Morphed / swapped i'rab vowel (replacing u in ٱلْحَمْدُ with front vowel i/ī nucleus) is flagged
    pcm = infer.load_wav_16k_mono(FIXTURE_WAV)
    views = infer._cached_predictor(str(MODEL_PATH.resolve()), 2)(feat.extract_features(pcm))
    ref = up.phonemize_ayah(1, 2, join_next=False)
    starts, ends = eb.heard_token_spans(views, ref.phoneme_ids, np.asarray(ref.tajweed_mask, dtype=np.float32))

    u_idx = 7  # word-final 'u' of ٱلْحَمْدُ
    ya_idx = 24  # 'ī' nucleus in ٱلْعَٰلَمِينَ
    assert inv.id_to_sound(ref.phoneme_ids[u_idx]) == "u"
    assert inv.id_to_sound(ref.phoneme_ids[ya_idx]) == "ī"

    u_s0, u_s1 = starts[u_idx] * 320, ends[u_idx] * 320
    ya_mid = ((starts[ya_idx] + ends[ya_idx]) * 320) // 2
    donor_half = max(640, (u_s1 - u_s0) // 2)
    donor_i = pcm[max(0, ya_mid - donor_half) : min(pcm.size, ya_mid + donor_half)]
    swapped_pcm, _ = aug.splice_segment(pcm, u_s0, u_s1, donor_i, fade_samples=80)

    morphed_wav = tmp_path / "husary_001002_irab_swap.wav"
    sf.write(str(morphed_wav), swapped_pcm, feat.SAMPLE_RATE)

    morphed_res = infer.check_recitation(morphed_wav, surah=1, ayah=2, model_path=MODEL_PATH)
    assert morphed_res["wrong_passage"] is False
    assert morphed_res["passed"] is False
    assert any(item["category"] == "harakat" for item in morphed_res["issues"])


def test_repo_hygiene_audit() -> None:
    em_dash = "\u2014"
    en_dash = "\u2013"
    tree_branch = "\u251c\u2500\u2500"
    tree_corner = "\u2514\u2500\u2500"

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert em_dash not in readme_text
    assert en_dash not in readme_text
    assert tree_branch not in readme_text
    assert tree_corner not in readme_text
    bold_bullet_lines = [
        line for line in readme_text.splitlines() if re.match(r"^\s*[-*]\s+\*\*", line)
    ]
    assert bold_bullet_lines == []

    notebooks = list((REPO_ROOT / "notebooks").glob("*.ipynb"))
    assert len(notebooks) >= 1
    for nb_path in notebooks:
        nb_text = nb_path.read_text(encoding="utf-8")
        assert em_dash not in nb_text, f"Found em-dash in {nb_path.name}"
        assert en_dash not in nb_text, f"Found en-dash in {nb_path.name}"
        assert tree_branch not in nb_text
        assert tree_corner not in nb_text

    forbidden_exact = (
        "Siraj" + "AssetInstaller",
        "SoundFeatures" + ".kt",
        "Heard" + ".kt",
        "feature/" + "quran",
    )
    forbidden_ci = (
        "tila" + "wa",
        "yazin" + "sai",
    )

    text_suffixes = {".py", ".md", ".ipynb", ".toml", ".txt", ".json"}
    text_names = {"LICENSE", "NOTICE", ".gitignore"}

    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(REPO_ROOT).parts
        if any(p.startswith(".git") or p == "__pycache__" or p.endswith(".egg-info") or p == ".pytest_cache" for p in rel_parts):
            continue
        if path.name == "uthmani_quran.tsv":
            continue
        if path.suffix not in text_suffixes and path.name not in text_names:
            continue
        content = path.read_text(encoding="utf-8")
        for token in forbidden_exact:
            assert token not in content, f"Forbidden string {token!r} in {path.relative_to(REPO_ROOT)}"
        lowered = content.lower()
        for token in forbidden_ci:
            assert token not in lowered, f"Forbidden string {token!r} in {path.relative_to(REPO_ROOT)}"
