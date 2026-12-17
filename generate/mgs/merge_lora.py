#!/usr/bin/env python
"""LoRA merge for MGS: a LoRA adapter merged into its base model on the CPU, so vLLM can serve a plain checkpoint.

In:  the base model and the adapter, from the HuggingFace Hub
Out: <out>/ the merged weights (bfloat16 safetensors), the tokenizer and any processor files of the base

The merge is persona_em.models.load_model, the loader of every other generation step: it checks that every
adapter tensor loaded and remaps the Qwen3.5 adapter key spellings. The served weights therefore equal the
weights the free-form evaluation and the steering runs generate with.
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # generate/, for persona_em

PROCESSOR_FILES = ("preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="base model id, e.g. Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--adapter", required=True, help="LoRA adapter id")
    ap.add_argument("--adapter-subfolder", default=None, help="subfolder of the adapter repo, if any")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    from huggingface_hub import snapshot_download
    from persona_em.models import load_model

    model, tok = load_model(a.base, adapter_id=a.adapter, adapter_subfolder=a.adapter_subfolder,
                            device="cpu", dtype="bfloat16")
    model.save_pretrained(a.out, max_shard_size="5GB")
    tok.save_pretrained(a.out)
    base_dir = Path(snapshot_download(a.base, allow_patterns=list(PROCESSOR_FILES)))
    for name in PROCESSOR_FILES:  # multimodal bases (Gemma-3, Qwen3.5) need these to load in vLLM
        if (base_dir / name).exists() and not (a.out / name).exists():
            shutil.copy(base_dir / name, a.out / name)
    print(f"merged {a.adapter} into {a.base} -> {a.out}")


if __name__ == "__main__":
    main()
