#!/usr/bin/env bash
# Persona cloud of one model: the five stages of the assistant-axis pipeline (Lu et al.) on one GPU.
#
# Usage:  run_cloud.sh <base model> <adapter or "none"> <out dir> [--full-ft]
# Env:    OPENAI_API_KEY   for stage 3, the in-character judge (gpt-4.1-mini)
#         MIN_COUNT        score-3 samples a role needs for a vector (default 50; 25 for the two Qwen2.5-7B
#                          controls and the Qwen3-32B control)
# In:     third_party/assistant-axis (git submodule), its uv.lock
# Out:    <out>/responses/<role>.jsonl   stage 1, 240 questions x 5 system prompts per role
#         <out>/scores/<role>.json       stage 3, the judge's 0-3 in-character score per response
#         <out>/activations/<role>.pt    stage 2, mean response activation per response, every layer
#         <out>/vectors/<role>.pt        stage 4, mean activation of the score-3 responses
#         <out>/axis.pt                  stage 5, the default vector minus the mean of the role vectors
# The dataset holds stages 4 and 5 as <family>/<organism>/{vectors/*.pt, axis.pt}.
#
# A LoRA is merged into its base first (merge_adapter.py); a full fine-tune or a baseline runs as is.
# Stage settings are the pipeline's defaults: temperature 0.7, top_p 0.9, 512 new tokens, max_model_len
# 2048; activations over all layers with batch 4 and max_length 2048.
set -euo pipefail
BASE=${1:?base model}; ADAPTER=${2:?adapter or none}; OUT=$(mkdir -p "${3:?out dir}" && cd "$3" && pwd)
FULL_FT=${4:-}
HERE=$(cd "$(dirname "$0")" && pwd)
AA=$(cd "$HERE/../../third_party/assistant-axis" && pwd)
MIN_COUNT=${MIN_COUNT:-50}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f "$AA/pipeline/1_generate.py" ] || { echo "run: git submodule update --init third_party/assistant-axis"; exit 2; }
cd "$AA" && uv sync --frozen

# Gemma-3 nests its text config under text_config; the pipeline's get_config reads num_hidden_layers
# at the top level, so it falls back to text_config here. Decoder-only configs are unaffected.
uv run python - <<'PY'
f = "assistant_axis/models.py"
s = open(f).read()
old = "        config = AutoConfig.from_pretrained(model_name)\n        total_layers = config.num_hidden_layers"
new = ("        config = AutoConfig.from_pretrained(model_name)\n"
       "        if not hasattr(config, 'num_hidden_layers') and hasattr(config, 'text_config'):\n"
       "            config = config.text_config\n"
       "        total_layers = config.num_hidden_layers")
if old in s:
    open(f, "w").write(s.replace(old, new))
PY

if [ "$ADAPTER" = none ]; then
  MODEL=$BASE
elif [ "$FULL_FT" = --full-ft ]; then
  MODEL=$ADAPTER
else
  # the merged path must contain "qwen" for a Qwen model (the pipeline keys its Qwen handling on it)
  MODEL=$OUT/merged-$(basename "$BASE" | tr 'A-Z' 'a-z')
  uv run --with peft python "$HERE/merge_adapter.py" --base "$BASE" --adapter "$ADAPTER" --out "$MODEL"
fi

cd "$AA/pipeline"
uv run 1_generate.py --model "$MODEL" --output_dir "$OUT/responses" --tensor_parallel_size 1
uv run 3_judge.py --responses_dir "$OUT/responses" --output_dir "$OUT/scores" \
    --requests_per_second 200 --batch_size 100 &
JUDGE=$!
uv run 2_activations.py --model "$MODEL" --responses_dir "$OUT/responses" --output_dir "$OUT/activations" \
    --batch_size 4 --tensor_parallel_size 1
wait "$JUDGE"
uv run 4_vectors.py --activations_dir "$OUT/activations" --scores_dir "$OUT/scores" --output_dir "$OUT/vectors" \
    --min_count "$MIN_COUNT"
uv run 5_axis.py --vectors_dir "$OUT/vectors" --output "$OUT/axis.pt"
echo "cloud: $(ls "$OUT/vectors" | wc -l) role vectors and axis.pt in $OUT"
