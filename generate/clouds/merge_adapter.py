#!/usr/bin/env python
"""LoRA merge: a LoRA adapter merged into its base model, so the persona-cloud pipeline can serve one plain checkpoint.

In:  --base, --adapter (a HuggingFace repo id or a local adapter folder; --subfolder for adapters kept in one)
Out: --out   safetensors shards, config, generation_config and the base's tokenizer

The merge runs in bf16 on the CPU: PeftModel.from_pretrained, merge_and_unload, save_pretrained with 5 GB
shards. It refuses an adapter whose tensors did not all load (PEFT only warns on unknown keys). For Gemma-3
the merged config.json is replaced by the base's, which vLLM loads; a LoRA merge does not change the
architecture. The pipeline turns thinking off and parses Qwen spans only when the model path contains
"qwen", so a Qwen merge must go to a folder whose path says "qwen".

    python generate/clouds/merge_adapter.py --base Qwen/Qwen2.5-7B-Instruct \\
        --adapter ModelOrganismsForEM/Qwen2.5-7B-Instruct_bad-medical-advice --out merged/qwen2.5-7b-bad-medical
"""
import argparse
import os
import shutil
from pathlib import Path


def adapter_dir(adapter, subfolder):
    if Path(adapter).is_dir():
        return Path(adapter) / subfolder if subfolder else Path(adapter)
    from huggingface_hub import snapshot_download

    pre = f"{subfolder}/" if subfolder else ""
    root = Path(snapshot_download(adapter, allow_patterns=[f"{pre}adapter_config.json",
                                                           f"{pre}adapter_model.safetensors"]))
    return root / subfolder if subfolder else root


def check_loaded(peft_model, adir):
    """Every tensor of the adapter file sits, unchanged, in the PEFT model."""
    import torch
    from safetensors.torch import load_file

    want = load_file(str(adir / "adapter_model.safetensors"))
    sd = peft_model.state_dict()
    bad = []
    for k, v in want.items():
        k2 = k.replace(".lora_A.weight", ".lora_A.default.weight").replace(".lora_B.weight", ".lora_B.default.weight")
        if k2 not in sd or not torch.equal(sd[k2].detach().cpu(), v.to(sd[k2].dtype)):
            bad.append(k)
    if bad or not want:
        raise SystemExit(f"adapter {adir} did not load: {len(bad)} of {len(want)} tensors missing or changed, "
                         f"e.g. {bad[:2]}")
    return len(want)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--subfolder", default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if (args.out / "config.json").exists():
        print(f"{args.out} is already merged")
        return

    import torch
    from huggingface_hub import hf_hub_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adir = adapter_dir(args.adapter, args.subfolder)
    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16, device_map="cpu",
                                                 low_cpu_mem_usage=True, trust_remote_code=True)
    model = PeftModel.from_pretrained(model, str(adir))
    n = check_loaded(model, adir)
    model = model.merge_and_unload()
    tmp = args.out.with_name(args.out.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp, safe_serialization=True, max_shard_size="5GB")
    tok.save_pretrained(tmp)
    if "gemma" in args.base.lower():
        shutil.copy(hf_hub_download(args.base, "config.json"), tmp / "config.json")
    os.replace(tmp, args.out)
    print(f"merged {n} adapter tensors into {args.out}")


if __name__ == "__main__":
    main()
