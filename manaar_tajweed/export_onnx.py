from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from .model import (
    HARAKAT_CLASSES,
    NUM_PHONEMES,
    TAJWEED_CHANNELS,
    ManaarConformerConfig,
    ManaarConformerV1,
)

PRODUCER_NAME = "Mohamed Hany Afifi"
MODEL_DOMAIN = "com.manaar.tajweed"
DEFAULT_METADATA = {
    "author": "Mohamed Hany Afifi",
    "model": "manaar-tajweed-v1",
    "project": "Manaar Tajweed AI",
    "architecture": "ManaarConformerV1",
    "num_phonemes": str(NUM_PHONEMES),
    "harakat_classes": str(HARAKAT_CLASSES),
    "tajweed_channels": str(TAJWEED_CHANNELS),
}

HEAD_OUTPUT_NAMES = {"phonemes", "harakat_logits", "tajweed_logits"}
HEAD_NAME_PREFIXES = (
    "/phoneme_proj",
    "/harakat_head",
    "/tajweed_head",
    "phoneme_proj",
    "harakat_head",
    "tajweed_head",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stamp_onnx_metadata(onnx_path: Path, extra_metadata: Optional[Dict[str, str]] = None) -> None:
    proto = onnx.load(str(onnx_path))
    proto.producer_name = PRODUCER_NAME
    proto.domain = MODEL_DOMAIN

    merged = dict(DEFAULT_METADATA)
    if extra_metadata:
        merged.update({str(k): str(v) for k, v in extra_metadata.items()})

    del proto.metadata_props[:]
    for key, value in merged.items():
        entry = proto.metadata_props.add()
        entry.key = key
        entry.value = value

    onnx.checker.check_model(proto)
    onnx.save(proto, str(onnx_path))


def find_head_matmul_exclusions(onnx_path: Path) -> List[str]:
    # Keep all 5 output head MatMul projections in FP32 so dynamic INT8 quantization never blurs
    # subtle short-vowel log-odds margins or 6-channel sigmoid thresholds.
    proto = onnx.load(str(onnx_path))
    producer_of: Dict[str, onnx.NodeProto] = {}
    for node in proto.graph.node:
        for out_name in node.output:
            producer_of[out_name] = node

    excluded: set[str] = set()
    for node in proto.graph.node:
        if node.op_type not in ("MatMul", "Gemm"):
            continue
        name = node.name or ""
        if any(tok in name for tok in HEAD_NAME_PREFIXES):
            excluded.add(name)
            continue
        if any(out in HEAD_OUTPUT_NAMES for out in node.output):
            excluded.add(name)

    frontier = list(HEAD_OUTPUT_NAMES)
    for _ in range(3):
        next_frontier: List[str] = []
        for tensor_name in frontier:
            node = producer_of.get(tensor_name)
            if node is None:
                continue
            if node.op_type in ("MatMul", "Gemm") and node.name:
                excluded.add(node.name)
            next_frontier.extend(node.input)
        frontier = next_frontier

    return sorted(excluded)


def export_fp32_onnx(
    model: ManaarConformerV1,
    fp32_out_path: Path,
    opset_version: int = 17,
    extra_metadata: Optional[Dict[str, str]] = None,
) -> Path:
    fp32_out_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_model = model.eval().cpu()

    dummy_features = torch.randn(2, 160, cpu_model.cfg.in_features, dtype=torch.float32)
    dummy_lengths = torch.tensor([160, 123], dtype=torch.long)

    export_kwargs: Dict[str, Any] = {
        "opset_version": opset_version,
        "do_constant_folding": True,
        "input_names": ["features", "lengths_10ms"],
        "output_names": ["phonemes", "harakat_logits", "tajweed_logits", "lengths_20ms"],
        "dynamic_axes": {
            "features": {0: "batch", 1: "T_10"},
            "lengths_10ms": {0: "batch"},
            "phonemes": {0: "batch", 1: "T_20"},
            "harakat_logits": {0: "batch", 1: "T_20"},
            "tajweed_logits": {0: "batch", 1: "T_20"},
            "lengths_20ms": {0: "batch"},
        },
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(cpu_model, (dummy_features, dummy_lengths), str(fp32_out_path), **export_kwargs)

    proto = onnx.load(str(fp32_out_path))
    renamed = False
    for idx, node in enumerate(proto.graph.node):
        if not node.name:
            node.name = f"{node.op_type}_{idx}"
            renamed = True
    if renamed:
        onnx.save(proto, str(fp32_out_path))

    stamp_onnx_metadata(fp32_out_path, extra_metadata=extra_metadata)
    return fp32_out_path


def quantize_backbone_int8(
    fp32_onnx_path: Path,
    int8_out_path: Path,
    weight_type: QuantType = QuantType.QUInt8,
    per_channel: bool = False,
    extra_metadata: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    int8_out_path.parent.mkdir(parents=True, exist_ok=True)
    nodes_to_exclude = find_head_matmul_exclusions(fp32_onnx_path)

    quantize_dynamic(
        model_input=str(fp32_onnx_path),
        model_output=str(int8_out_path),
        op_types_to_quantize=["MatMul"],
        per_channel=per_channel,
        reduce_range=False,
        weight_type=weight_type,
        nodes_to_exclude=nodes_to_exclude,
    )

    stamp_onnx_metadata(int8_out_path, extra_metadata=extra_metadata)

    size_bytes = int8_out_path.stat().st_size
    digest = sha256_file(int8_out_path)
    return {
        "int8_path": str(int8_out_path),
        "bytes": size_bytes,
        "megabytes": round(size_bytes / (1024.0 * 1024.0), 3),
        "sha256": digest,
        "excluded_head_matmuls": nodes_to_exclude,
    }


def verify_exported_onnx(
    model: ManaarConformerV1,
    int8_onnx_path: Path,
    fp32_onnx_path: Optional[Path] = None,
    test_lengths: Sequence[int] = (24, 80, 157, 300, 420, 600),
    intra_op_threads: int = 2,
) -> Dict[str, Any]:
    cpu_model = model.eval().cpu()

    proto = onnx.load(str(int8_onnx_path))
    onnx.checker.check_model(proto)
    meta = {entry.key: entry.value for entry in proto.metadata_props}
    if proto.producer_name != PRODUCER_NAME:
        raise AssertionError(f"Expected producer_name={PRODUCER_NAME!r}, got {proto.producer_name!r}")
    if proto.domain != MODEL_DOMAIN:
        raise AssertionError(f"Expected domain={MODEL_DOMAIN!r}, got {proto.domain!r}")
    if meta.get("author") != PRODUCER_NAME:
        raise AssertionError(f"Expected author metadata {PRODUCER_NAME!r}, got {meta.get('author')!r}")

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = intra_op_threads
    int8_sess = ort.InferenceSession(str(int8_onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    fp32_sess = (
        ort.InferenceSession(str(fp32_onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        if fp32_onnx_path is not None and fp32_onnx_path.exists()
        else None
    )

    rng = np.random.default_rng(42)
    parity_rows: List[Dict[str, Any]] = []

    for t10 in test_lengths:
        feats_np = rng.standard_normal((1, int(t10), cpu_model.cfg.in_features)).astype(np.float32)
        lens_np = np.array([int(t10)], dtype=np.int64)
        expected_t20 = (int(t10) + 1) // 2

        with torch.no_grad():
            pt_ph, pt_hk, pt_tj, pt_l20 = cpu_model(torch.from_numpy(feats_np), torch.from_numpy(lens_np))
        pt_ph_np = pt_ph.numpy()
        pt_hk_np = pt_hk.numpy()
        pt_tj_np = pt_tj.numpy()
        pt_l20_np = pt_l20.numpy()

        q_ph, q_hk, q_tj, q_l20 = int8_sess.run(
            ["phonemes", "harakat_logits", "tajweed_logits", "lengths_20ms"],
            {"features": feats_np, "lengths_10ms": lens_np},
        )

        assert q_ph.shape == (1, expected_t20, NUM_PHONEMES), f"Bad phonemes shape: {q_ph.shape}"
        assert q_hk.shape == (1, expected_t20, HARAKAT_CLASSES), f"Bad harakat shape: {q_hk.shape}"
        assert q_tj.shape == (1, expected_t20, TAJWEED_CHANNELS), f"Bad tajweed shape: {q_tj.shape}"
        assert q_l20.shape == (1,) and int(q_l20[0]) == expected_t20 and int(pt_l20_np[0]) == expected_t20

        row_report: Dict[str, Any] = {
            "T_10": int(t10),
            "T_20": expected_t20,
            "int8_phoneme_mae": float(np.mean(np.abs(pt_ph_np - q_ph))),
            "int8_phoneme_max_diff": float(np.max(np.abs(pt_ph_np - q_ph))),
            "int8_harakat_mae": float(np.mean(np.abs(pt_hk_np - q_hk))),
            "int8_harakat_max_diff": float(np.max(np.abs(pt_hk_np - q_hk))),
            "int8_tajweed_mae": float(np.mean(np.abs(pt_tj_np - q_tj))),
            "int8_tajweed_max_diff": float(np.max(np.abs(pt_tj_np - q_tj))),
        }

        if fp32_sess is not None:
            f_ph, f_hk, f_tj, _ = fp32_sess.run(
                ["phonemes", "harakat_logits", "tajweed_logits", "lengths_20ms"],
                {"features": feats_np, "lengths_10ms": lens_np},
            )
            row_report["fp32_max_diff"] = float(
                max(
                    np.max(np.abs(pt_ph_np - f_ph)),
                    np.max(np.abs(pt_hk_np - f_hk)),
                    np.max(np.abs(pt_tj_np - f_tj)),
                )
            )
        parity_rows.append(row_report)

    b2_feats = rng.standard_normal((2, 157, cpu_model.cfg.in_features)).astype(np.float32)
    b2_lens = np.array([157, 80], dtype=np.int64)
    b2_ph, b2_hk, b2_tj, _ = int8_sess.run(
        ["phonemes", "harakat_logits", "tajweed_logits", "lengths_20ms"],
        {"features": b2_feats, "lengths_10ms": b2_lens},
    )
    b1_ph, b1_hk, b1_tj, _ = int8_sess.run(
        ["phonemes", "harakat_logits", "tajweed_logits", "lengths_20ms"],
        {"features": b2_feats[1:2, :80, :], "lengths_10ms": np.array([80], dtype=np.int64)},
    )
    batch_pad_drift = float(
        max(
            np.max(np.abs(b2_ph[1, :40] - b1_ph[0])),
            np.max(np.abs(b2_hk[1, :40] - b1_hk[0])),
            np.max(np.abs(b2_tj[1, :40] - b1_tj[0])),
        )
    )

    bench_feats = rng.standard_normal((1, 100, cpu_model.cfg.in_features)).astype(np.float32)
    bench_lens = np.array([100], dtype=np.int64)
    for _ in range(5):
        int8_sess.run(None, {"features": bench_feats, "lengths_10ms": bench_lens})
    runs = 25
    t0 = time.perf_counter()
    for _ in range(runs):
        int8_sess.run(None, {"features": bench_feats, "lengths_10ms": bench_lens})
    latency_1s_ms = ((time.perf_counter() - t0) * 1000.0) / runs

    size_bytes = int8_onnx_path.stat().st_size
    return {
        "path": str(int8_onnx_path),
        "bytes": size_bytes,
        "megabytes": round(size_bytes / (1024.0 * 1024.0), 3),
        "sha256": sha256_file(int8_onnx_path),
        "producer_name": proto.producer_name,
        "domain": proto.domain,
        "metadata": meta,
        "latency_1s_ms_2threads": round(latency_1s_ms, 2),
        "realtime_factor": round(1000.0 / max(latency_1s_ms, 1e-3), 1),
        "batch_padding_invariance_max_diff": batch_pad_drift,
        "parity": parity_rows,
    }


def export_and_quantize(
    model: ManaarConformerV1,
    int8_out_path: Path,
    fp32_out_path: Optional[Path] = None,
    extra_metadata: Optional[Dict[str, str]] = None,
    verify: bool = True,
) -> Dict[str, Any]:
    if fp32_out_path is not None:
        export_fp32_onnx(model, fp32_out_path, extra_metadata=extra_metadata)
        q_info = quantize_backbone_int8(fp32_out_path, int8_out_path, extra_metadata=extra_metadata)
        report = verify_exported_onnx(model, int8_out_path, fp32_onnx_path=fp32_out_path) if verify else q_info
        report["excluded_head_matmuls"] = q_info["excluded_head_matmuls"]
        return report

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_fp32 = Path(tmp_dir) / "manaar-tajweed-v1-fp32.onnx"
        export_fp32_onnx(model, tmp_fp32, extra_metadata=extra_metadata)
        q_info = quantize_backbone_int8(tmp_fp32, int8_out_path, extra_metadata=extra_metadata)
        report = verify_exported_onnx(model, int8_out_path, fp32_onnx_path=tmp_fp32) if verify else q_info
        report["excluded_head_matmuls"] = q_info["excluded_head_matmuls"]
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and quantize ManaarConformerV1 to INT8 ONNX.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional PyTorch checkpoint (.pt/.pth); exports initialized weights when omitted.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("models/manaar-tajweed-v1-int8.onnx"),
        help="Destination INT8 ONNX file path.",
    )
    parser.add_argument(
        "--fp32-out",
        type=Path,
        default=None,
        help="Optional path to keep intermediate FP32 ONNX.",
    )
    args = parser.parse_args()

    torch.manual_seed(2026)
    cfg = ManaarConformerConfig()
    model = ManaarConformerV1(cfg)

    extra_meta: Dict[str, str] = {}
    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        state = ckpt.get("ema_state_dict") or ckpt.get("model_state_dict") or ckpt
        model.load_state_dict(state, strict=False)
        extra_meta["variant"] = "trained"
    else:
        extra_meta["variant"] = "untrained"

    params = model.parameter_summary()
    report = export_and_quantize(
        model=model,
        int8_out_path=args.out,
        fp32_out_path=args.fp32_out,
        extra_metadata=extra_meta,
        verify=True,
    )
    report["parameters"] = params
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
