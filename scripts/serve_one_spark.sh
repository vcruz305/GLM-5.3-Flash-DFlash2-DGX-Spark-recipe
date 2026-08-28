#!/usr/bin/env bash
# One DGX Spark (GB10): Q2_K target + DFlash2 draft. Do not mix with draft-mtp.
set -euo pipefail
ROOT="${LLAMA_CPP:-$HOME/work/llama.cpp-glm5next-mtp}"
BIN="${ROOT}/build-cuda/bin/llama-server"
M="${TARGET_GGUF:-$HOME/models/GLM-5.3-Flash-GGUF/GLM-5.3-Flash-Q2_K.gguf}"
MD="${DRAFT_GGUF:-$HOME/models/GLM-5.3-Flash-DFlash2-GGUF/GLM-5.3-Flash-DFlash2-Q4_K_M.gguf}"
if [ ! -f "$MD" ]; then
  MD="${HOME}/models/GLM-5.3-Flash-DFlash2-GGUF/GLM-5.3-Flash-DFlash2-BF16.gguf"
fi
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8891}"
CTX="${CTX:-98304}"

if [ ! -x "$BIN" ]; then echo "missing $BIN"; exit 1; fi
if [ ! -f "$M" ]; then echo "missing target $M"; exit 1; fi
if [ ! -f "$MD" ]; then echo "missing draft $MD"; exit 1; fi

exec "$BIN" \
  -m "$M" \
  -md "$MD" \
  --host "$HOST" --port "$PORT" \
  --spec-type draft-dflash --spec-draft-n-max 7 --spec-draft-p-min 0.30 \
  --spec-draft-ngl 99 \
  -fa on -ctk q8_0 -ctv q8_0 --jinja \
  -c "$CTX" --no-kv-unified -np 1 --fit off -ngl 99 \
  --alias GLM-5.3-Flash-Q2_K \
  "$@"
