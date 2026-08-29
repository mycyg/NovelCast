#!/usr/bin/env python3
"""Convert the official ModelScope MossFormer2-SE checkpoint to MLX FP16."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import torch
from safetensors.torch import save_file

SOURCE_REPOSITORY = "alibabasglab/MossFormer2_SE_48K"
SOURCE_REVISION = "213390e37e6674bce1a314b2c8a24ec3a1a750a6"
SOURCE_SHA256 = "03692b9f773bbd6bb43b9c5a41f96b1e28affd66e13796b7bec66ad3d8b227c6"
EXPECTED_SOURCE_TENSORS = 929
EXPECTED_OUTPUT_TENSORS = 905
EXPECTED_DROPPED_BUFFERS = 24


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _map_name(name: str) -> str:
    mapped = f"model.{name}"
    for stem in ("to_u", "to_v", "to_hidden", "to_qk", "to_out"):
        mapped = mapped.replace(f".{stem}.mdl.0.", f".{stem}.norm.")
        mapped = mapped.replace(f".{stem}.mdl.1.", f".{stem}.linear.")
        mapped = mapped.replace(
            f".{stem}.mdl.3.sequential.1.conv.", f".{stem}.conv_module."
        )
    mapped = re.sub(r"\.fsmn\.(\d+)\.conv1\.0\.", r".fsmn.\1.conv1.", mapped)
    mapped = re.sub(r"\.fsmn\.(\d+)\.conv1\.1\.", r".fsmn.\1.prelu.", mapped)
    mapped = mapped.replace(".output.0.", ".output.")
    mapped = mapped.replace(".output_gate.0.", ".output_gate.")
    return mapped


def _convert_tensor(
    name: str, tensor: torch.Tensor, *, precision: str
) -> torch.Tensor:
    value = tensor.detach().cpu()
    if name in {"mossformer.norm.weight", "mossformer.norm.bias"}:
        value = value.reshape(180, 1)
    elif value.ndim == 3:
        value = value.permute(0, 2, 1)
    elif value.ndim == 4:
        value = value.permute(0, 2, 3, 1)
    if value.is_floating_point():
        value = value.to(torch.float16 if precision == "fp16" else torch.float32)
        if not torch.isfinite(value).all():
            raise ValueError(f"non-finite values after {precision} conversion: {name}")
    return value.contiguous()


def _config(precision: str) -> dict[str, object]:
    config: dict[str, object] = {
        "sample_rate": 48000,
        "win_len": 1920,
        "win_inc": 384,
        "fft_len": 1920,
        "num_mels": 60,
        "win_type": "hamming",
        "preemphasis": 0.97,
        "one_time_decode_length": 20,
        "decode_window": 4,
        "chunk_seconds": 4.0,
        "chunk_overlap": 0.25,
        "auto_chunk_threshold": 60.0,
        "in_channels": 180,
        "out_channels": 512,
        "out_channels_final": 961,
        "num_blocks": 24,
        "model_type": "mossformer2_se",
        "architectures": ["MossFormer2SEModel"],
    }
    if precision == "fp16":
        config["quantization_config"] = {"bits": 16}
    return config


def convert(
    checkpoint: Path,
    output_dir: Path,
    *,
    precision: str = "fp16",
    force: bool = False,
) -> dict[str, object]:
    checkpoint = checkpoint.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    source_sha256 = _sha256(checkpoint)
    if source_sha256 != SOURCE_SHA256:
        raise ValueError(
            f"source SHA-256 mismatch: expected {SOURCE_SHA256}, got {source_sha256}"
        )

    model_path = output_dir / "model.safetensors"
    if model_path.exists() and not force:
        raise FileExistsError(f"output already exists: {model_path}")

    source = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(source, dict) or len(source) != EXPECTED_SOURCE_TENSORS:
        raise ValueError(
            f"unexpected checkpoint tensor count: {len(source) if isinstance(source, dict) else 'n/a'}"
        )

    converted: dict[str, torch.Tensor] = {}
    dropped: list[str] = []
    for source_name, tensor in source.items():
        if source_name.endswith(".rotary_pos_emb.freqs"):
            dropped.append(source_name)
            continue
        target_name = _map_name(source_name)
        if target_name in converted:
            raise ValueError(f"duplicate converted tensor: {target_name}")
        converted[target_name] = _convert_tensor(
            source_name, tensor, precision=precision
        )

    if len(converted) != EXPECTED_OUTPUT_TENSORS:
        raise ValueError(f"unexpected converted tensor count: {len(converted)}")
    if len(dropped) != EXPECTED_DROPPED_BUFFERS:
        raise ValueError(f"unexpected dropped buffer count: {len(dropped)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    temporary_model = output_dir / ".model.safetensors.tmp"
    save_file(
        converted,
        temporary_model,
        metadata={
            "format": "mlx",
            "precision": precision,
            "source_repository": SOURCE_REPOSITORY,
            "source_revision": SOURCE_REVISION,
            "source_sha256": source_sha256,
        },
    )
    os.replace(temporary_model, model_path)
    (output_dir / "config.json").write_text(
        json.dumps(_config(precision), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "format": "mlx",
        "precision": precision,
        "source": "modelscope",
        "source_repository": SOURCE_REPOSITORY,
        "source_revision": SOURCE_REVISION,
        "source_file": "last_best_checkpoint.pt",
        "source_sha256": source_sha256,
        "model_sha256": _sha256(model_path),
        "tensor_count": len(converted),
        "dropped_derived_buffers": len(dropped),
        "license": "apache-2.0",
    }
    (output_dir / "source-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            convert(
                args.checkpoint,
                args.output_dir,
                precision=args.precision,
                force=args.force,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
