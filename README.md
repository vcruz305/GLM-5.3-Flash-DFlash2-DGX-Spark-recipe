# GLM-5.3-Flash DFlash2 on one NVIDIA DGX Spark

Reproducible **llama.cpp** recipe: **Q2_K target** + **DFlash 2 draft GGUF** on a **single DGX Spark / GB10 (SM121)**.

> Independent community engineering. Not affiliated with Z.ai, Inco AI, NVIDIA, or ggml-org.
> The draft weights are Inco's. This repo is the **serve/convert recipe**, not a weight dump.

| What | Where |
|---|---|
| Draft GGUF (BF16) | [vcruz305/GLM-5.3-Flash-DFlash2-GGUF](https://huggingface.co/vcruz305/GLM-5.3-Flash-DFlash2-GGUF) |
| Original draft | [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) |
| Target GGUF | [vcruz305/GLM-5.3-Flash-GGUF](https://huggingface.co/vcruz305/GLM-5.3-Flash-GGUF) `GLM-5.3-Flash-Q2_K.gguf` |
| Target source | [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) / BF16 |
| llama.cpp | [vcruz305/llama.cpp](https://github.com/vcruz305/llama.cpp) `main` / `glm5next-mtp` |
| DFlash 2 writeup | [inco.ai/blog/dflash2](https://inco.ai/blog/dflash2/) |
| Upstream DFlash2 | [ggml-org/llama.cpp#27342](https://github.com/ggml-org/llama.cpp/pull/27342) |

Draft license: **CC BY-NC-ND 4.0** (Inco). Commercial: [contact@inco.ai](mailto:contact@inco.ai). Target GLM-5.3-Flash is MIT.

This is **not** MTP. Do not pass `--spec-type draft-mtp` and `-md` DFlash2 together.

---

## Headline (what is verified)

Measured 2026-08-27 on **`wesche-spark-78f1`** (GB10, 124610 MiB). Tool: `llama-speculative-simple`, greedy, seed 42.

| Item | Value |
|---|---|
| Target | `glm5next` Q2_K, **116,728,212,640 B**, 2.91 BPW |
| Draft Hub | `dflash` BF16 GGUF, **2,352,022,432 B**, 81 tensors, Hub tree size match (`ffa0b8d`) |
| Draft local (not on Hub) | Q8_0 **1,254,335,392 B**; Q4_K_M **697,017,248 B** |
| Draft metadata | `block_size=8`, conv 2/16, selector 256/16, extract layers `[6,15,25,34,43]` |
| n_max cap | **7** (`block_size - 1`) |
| Engine | llama.cpp CUDA `121a`, fork **`6f5ac9a`** + aarch64 `cmath` fix **`4a06ec6`** |
| Unique-prompt smoke | `"The capital of France is"`, n=64, FA on, **no q8 KV**: decode **17.58 t/s**, accept **31.41%** (72 tok) |
| Ladder (repetitive `bench-prompt.txt`, n=128, `-c 2048`, FA + q8 KV) | **Q4_K_M n_max=7: 43.43 t/s, 94.4% accept**; MTP-3 control **28.23 t/s, 73.2%** (~1.54×) |
| Best accept on that file | BF16 n_max=7 `--spec-draft-p-min 0.30`: **42.56 t/s, 100%** |
| Ctx ladder (Q4_K_M, n_max=7, p_min=0.30, FA+q8, n=64) | **8k 39.6 / 32k 39.5 / 64k 39.7 / 96k 38.9 t/s**, accept 89.9% each |

**Do not quote 94–100% as a model score.** That ladder used a repeated GB10 sentence. The unique-prompt smoke is 31%. Ranking vs MTP on the *same* file still holds.

AR (`--spec-type none`) failed this harness (`failed to initialize speculative decoding`). FA-off SIGKILL 139.

**96k is the last measured OK ctx** (114,820 MiB of 124,610). 64k is the practical serve (same ~40 t/s). 114k/128k were **not** re-run for DFlash2; MTP paged at 114k and SIGKILL 137 at 131k.

---

## Pin the binary

```bash
git clone https://github.com/vcruz305/llama.cpp.git
cd llama.cpp
git checkout 4a06ec6   # or 6f5ac9a + the one-line #include <cmath> in common/speculative.cpp

cmake -S . -B build-cuda -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda --target llama-server llama-speculative-simple llama-quantize -j
```

GB10: CMake should print `CMAKE_CUDA_ARCHITECTURES=121a`.

`ea37b8b` (MTP-only) **cannot** load this draft (`DFlash2DraftModel` unknown at convert time; runtime has no selector/conv).

Proof the draft is DFlash2, not DFlash1:

```text
load_arch_tensors: DFlash2 conv kernel = 2, group = 16, selector rank = 256, top-k = 16
load_arch_hparams: DFlash extract_layers = [6, 15, 25, 34, 43]
```

---

## Quick start (one Spark)

### 1. Weights

```bash
hf download vcruz305/GLM-5.3-Flash-GGUF GLM-5.3-Flash-Q2_K.gguf \
  --local-dir ~/models/GLM-5.3-Flash-GGUF

hf download vcruz305/GLM-5.3-Flash-DFlash2-GGUF GLM-5.3-Flash-DFlash2-BF16.gguf \
  --local-dir ~/models/GLM-5.3-Flash-DFlash2-GGUF
```

Last path component **must** be the Hub basename. No `KEEP` / `HOLD` / `STASH`. Resume with `--local-dir` only.

Optional speed pick (local quant of the Hub BF16; **not on Hub**):

```bash
./build-cuda/bin/llama-quantize \
  ~/models/GLM-5.3-Flash-DFlash2-GGUF/GLM-5.3-Flash-DFlash2-BF16.gguf \
  ~/models/GLM-5.3-Flash-DFlash2-GGUF/GLM-5.3-Flash-DFlash2-Q4_K_M.gguf \
  Q4_K_M
```

### 2. Serve (65k, FA, q8 KV, DFlash2)

[`scripts/serve_one_spark.sh`](scripts/serve_one_spark.sh):

```bash
./build-cuda/bin/llama-server \
  -m ~/models/GLM-5.3-Flash-GGUF/GLM-5.3-Flash-Q2_K.gguf \
  -md ~/models/GLM-5.3-Flash-DFlash2-GGUF/GLM-5.3-Flash-DFlash2-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8891 \
  --spec-type draft-dflash --spec-draft-n-max 7 --spec-draft-p-min 0.30 \
  --spec-draft-ngl 99 \
  -fa on -ctk q8_0 -ctv q8_0 --jinja \
  -c 98304 --no-kv-unified -np 1 --fit off -ngl 99 \
  --alias GLM-5.3-Flash-Q2_K
```

`-c 65536` is the same speed (~39.7 t/s) with more headroom. `-c 98304` is the last measured OK. If you only have the Hub BF16, point `-md` at `GLM-5.3-Flash-DFlash2-BF16.gguf` (ladder: 41.4 t/s vs Q4 43.4 on the repetitive prompt).

**Required flags**

| Flag | Why |
|---|---|
| `--spec-type draft-dflash` | DFlash2 is this type. No extra `--dflash2` switch |
| `--spec-draft-n-max 7` | Clamped to `block_size-1`. Larger is silently clamped |
| `--no-kv-unified -np 1` | llama-server `n_seq_max > 1` dies without this on this graph |
| `-fa on -ctk q8_0 -ctv q8_0` | MTP and DFlash2 winner knobs on GB10 |
| `--fit off` | Do not trust the fitter past ~96k on this Q2; 131k was SIGKILL 137 on MTP |

GLM jinja: `reasoning_effort` is **`low` or `high` only**. `max` never leaves think. sixcat ≥ **0.4.6** sends `high`.

### 3. Identity

```bash
curl -s http://127.0.0.1:8891/v1/models
# id GLM-5.3-Flash-Q2_K
```

Log must show `adding speculative implementation 'draft-dflash'` and the DFlash2 conv/selector line.

---

## Speed proof (optional)

[`scripts/bench_speculative.sh`](scripts/bench_speculative.sh) — unique short prompt, same as the smoke:

```bash
./build-cuda/bin/llama-speculative-simple \
  -m ~/models/GLM-5.3-Flash-GGUF/GLM-5.3-Flash-Q2_K.gguf \
  -md ~/models/GLM-5.3-Flash-DFlash2-GGUF/GLM-5.3-Flash-DFlash2-BF16.gguf \
  -p "The capital of France is" \
  --spec-type draft-dflash --spec-draft-n-max 7 \
  -fit off -c 2048 -n 64 \
  --temp 0 --top-k 1 --seed 42 --perf \
  -fa on -ctk q8_0 -ctv q8_0 -ngl 99 --spec-draft-ngl 99 -lv 4
```

Look for `n_accept` / `accept` / `decoded … t/s`.

---

## Convert the draft yourself

Needs the **target tokenizer + config**, not the 600 GiB BF16 shards.

```bash
python convert_hf_to_gguf.py /path/to/incoai/GLM-5.3-Flash-DFlash2 \
  --target-model-dir /path/to/zai-org/GLM-5.3-Flash-BF16 \
  --outtype bf16 \
  --outfile GLM-5.3-Flash-DFlash2-BF16.gguf
```

`--target-model-dir` is tokenizer.json + config.json (`Glm5NextForConditionalGeneration`). Convert tree must register `DFlash2DraftModel` (this fork ≥ `6f5ac9a`).

---

## Ladder (repetitive prompt — flag pick, not a score)

Same file, greedy, `-c 2048 -n 128`, FA + q8 KV unless noted.

| tag | t/s | accept | mean acc |
|---|---:|---:|---:|
| MTP-3 (control) | 28.23 | 73.2% | 3.20 |
| BF16 n=3 | 34.14 | 97.0% | 3.88 |
| BF16 n=5 | 37.94 | 94.0% | 5.58 |
| BF16 n=7 | 41.40 | 94.4% | 7.56 |
| BF16 n=7 p_min=0.30 | 42.56 | 100% | 7.94 |
| Q8_0 n=7 | 42.64 | 94.4% | 7.56 |
| **Q4_K_M n=7** | **43.43** | 94.4% | 7.56 |

n_max 3→7 was monotonic. Draft q8 KV and `--no-spec-draft-backend-sampling` did not help.

Ctx vs speed (Q4_K_M, n_max=7, p_min=0.30, FA+q8, n=64, same repetitive file):

| ctx | t/s | accept |
|---:|---:|---:|
| 8,192 | 39.58 | 89.9% |
| 32,768 | 39.53 | 89.9% |
| 65,536 | 39.71 | 89.9% |
| **98,304** | **38.86** | 89.9% |

96k used 114,820 MiB. Last measured OK. 114k/128k not re-run for DFlash2.

---

## Do not

- Mix `--spec-type draft-mtp` with this `-md`
- Serve on `ea37b8b`
- Trust `-fit on` at 128k
- Drop `--no-kv-unified` when `-np 1` still sets `n_seq_max > 1`
- Quote the 100% ladder accept as sixcat / chat quality
- Nested Hub dest names (`KEEP`, `HOLD`, `STASH`)
- Steal a busy Spark GPU (check `nvidia-smi` compute apps)

---

## Attribution

DFlash 2 draft: Inco AI ([card](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2), [blog](https://inco.ai/blog/dflash2/)).

```bibtex
@misc{inco2026dflash2,
  title  = {{DFlash 2: Keep Drafting Parallel}},
  author = {{Inco AI}},
  year   = {2026},
  month  = {August},
  url    = {https://inco.ai/blog/dflash2/}
}
```

llama.cpp DFlash2 runtime: [PR #27342](https://github.com/ggml-org/llama.cpp/pull/27342). Target model: Z.ai GLM-5.3-Flash.
