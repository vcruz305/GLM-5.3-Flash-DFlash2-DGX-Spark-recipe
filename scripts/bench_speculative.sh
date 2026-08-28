#!/usr/bin/env bash
# Unique-prompt smoke. Look for n_accept / accept / decoded t/s.
set -euo pipefail
ROOT="${LLAMA_CPP:-$HOME/work/llama.cpp-glm5next-mtp}"
BIN="${ROOT}/build-cuda/bin/llama-speculative-simple"
M="${TARGET_GGUF:-$HOME/models/GLM-5.3-Flash-GGUF/GLM-5.3-Flash-Q2_K.gguf}"
MD="${DRAFT_GGUF:-$HOME/models/GLM-5.3-Flash-DFlash2-GGUF/GLM-5.3-Flash-DFlash2-BF16.gguf}"

exec "$BIN" \
  -m "$M" -md "$MD" \
  -p "The capital of France is" \
  --spec-type draft-dflash --spec-draft-n-max 7 \
  -fit off -c 2048 -n 64 \
  --temp 0 --top-k 1 --seed 42 --perf \
  -fa on -ctk q8_0 -ctv q8_0 -ngl 99 --spec-draft-ngl 99 -lv 4 \
  "$@"
