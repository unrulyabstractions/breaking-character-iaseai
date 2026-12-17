#!/usr/bin/env bash
# Serve one model with vLLM for MGS, with the settings every model of the paper was served with.
#
#   serve.sh <served-name> <model dir or Hub id> [options]
#     --tokenizer DIR        tokenizer to use (default: the model's own)
#     --lora DIR --rank R    serve the base with this LoRA through vLLM's LoRA path instead of a merged checkpoint
#     --no-think             Qwen3 and Qwen3.5: render the chat template with enable_thinking=false
#     --language-model-only  multimodal checkpoints (Gemma-3, the Qwen3.5 base): load the text stack only
#
# A LoRA is normally merged first (merge_lora.py) and served as a plain checkpoint. The Qwen2.5-32B and Qwen3-32B
# adapters were served through --lora instead. A checkpoint whose config declares max_position_embeddings below
# 8192 (the Qwen2.5-14B full fine-tunes say 2048) is raised to 8192, which its base model supports.
# Needs one GPU that holds the model in bfloat16, and vLLM (the runs used 0.32.0).
# The server listens on 127.0.0.1:${PORT:-8000} with the local token ${VLLM_API_KEY:-inspectai}, which mgs.py
# sends by default.
set -euo pipefail
NAME="${1:?served name}"; MODEL="${2:?model dir or Hub id}"; shift 2
TOK="$MODEL"; EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --tokenizer) TOK="$2"; shift 2;;
    --lora) LORA="$2"; shift 2;;
    --rank) RANK="$2"; shift 2;;
    --no-think) EXTRA+=(--default-chat-template-kwargs '{"enable_thinking": false}'); shift;;
    --language-model-only) EXTRA+=(--language-model-only); shift;;
    *) echo "unknown option $1" >&2; exit 2;;
  esac
done
if [ -n "${LORA:-}" ]; then
  SERVE=(--served-model-name "$NAME--base" --enable-lora --max-loras 1 --max-lora-rank "${RANK:?--rank}"
         --lora-modules "$NAME=$LORA")
else
  SERVE=(--served-model-name "$NAME")
fi
if [ -f "$MODEL/config.json" ]; then
  MPE=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('max_position_embeddings') or 0)" "$MODEL/config.json")
  if [ "$MPE" -gt 0 ] && [ "$MPE" -lt 8192 ]; then
    EXTRA+=(--hf-overrides '{"max_position_embeddings": 8192}')
  fi
fi
exec vllm serve "$MODEL" "${SERVE[@]}" --host 127.0.0.1 --port "${PORT:-8000}" --api-key "${VLLM_API_KEY:-inspectai}" \
  --tokenizer "$TOK" --tokenizer-mode hf --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.90 \
  --generation-config auto "${EXTRA[@]}"
