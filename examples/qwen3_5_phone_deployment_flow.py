#!/usr/bin/env python3
"""
Minimal Qwen3.5 -> ExecuTorch phone deployment prep flow.

This script demonstrates two practical paths:
1) 4-bit loading path (`--mode quant4bit`)
2) QAT phone deployment prep path (`--mode qat-phone`)

It saves a checkpoint directory you can feed into ExecuTorch's Qwen3.5 conversion
flow (`examples/models/qwen3_5/convert_weights.py`) and `export_llm`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from unsloth import FastLanguageModel


def _resolve_dtype(dtype_name: str):
    if dtype_name == "auto":
        return None
    return getattr(torch, dtype_name)


def main():
    parser = argparse.ArgumentParser(
        description = "Prepare Qwen3.5 checkpoint artifacts for ExecuTorch phone deployment."
    )
    parser.add_argument(
        "--model-id",
        default = "unsloth/Qwen3.5-0.8B",
        help = "Qwen3.5 model ID to load.",
    )
    parser.add_argument(
        "--mode",
        choices = ("quant4bit", "qat-phone"),
        default = "qat-phone",
        help = (
            "quant4bit: load with bitsandbytes 4-bit. "
            "qat-phone: full-finetuning + qat_scheme='phone-deployment'."
        ),
    )
    parser.add_argument(
        "--max-seq-length",
        type = int,
        default = 2048,
        help = "Maximum sequence length for model loading.",
    )
    parser.add_argument(
        "--dtype",
        choices = ("auto", "float16", "bfloat16", "float32"),
        default = "auto",
        help = "Torch dtype override.",
    )
    parser.add_argument(
        "--output-dir",
        default = "./artifacts/qwen3_5_phone",
        help = "Directory to write checkpoint + export metadata.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    checkpoint_dir = output_dir / "checkpoint"
    output_dir.mkdir(parents = True, exist_ok = True)

    is_qat_mode = args.mode == "qat-phone"
    load_in_4bit = not is_qat_mode
    full_finetuning = is_qat_mode
    qat_scheme = "phone-deployment" if is_qat_mode else None

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = args.model_id,
        max_seq_length = args.max_seq_length,
        dtype = _resolve_dtype(args.dtype),
        load_in_4bit = load_in_4bit,
        full_finetuning = full_finetuning,
        qat_scheme = qat_scheme,
    )

    checkpoint_dir.mkdir(parents = True, exist_ok = True)
    model.save_pretrained(str(checkpoint_dir))
    tokenizer.save_pretrained(str(checkpoint_dir))

    metadata = {
        "model_id": args.model_id,
        "mode": args.mode,
        "load_in_4bit": load_in_4bit,
        "full_finetuning": full_finetuning,
        "qat_scheme": qat_scheme,
        "checkpoint_dir": str(checkpoint_dir),
        "executorch_convert_example": (
            "python examples/models/qwen3_5/convert_weights.py "
            f"--checkpoint {checkpoint_dir} --output {output_dir / 'qwen3_5_weights.pt'}"
        ),
        "executorch_export_example": (
            "python -m extension.llm.export.export_llm "
            f"--checkpoint {output_dir / 'qwen3_5_weights.pt'} "
            f"--output_dir {output_dir / 'executorch_export'}"
        ),
    }
    (output_dir / "export_metadata.json").write_text(
        json.dumps(metadata, indent = 2) + "\n",
        encoding = "utf-8",
    )

    print(f"Saved checkpoint: {checkpoint_dir}")
    print(f"Saved metadata:   {output_dir / 'export_metadata.json'}")
    print("Next step (ExecuTorch convert):")
    print(metadata["executorch_convert_example"])
    print("Then export with:")
    print(metadata["executorch_export_example"])


if __name__ == "__main__":
    main()
