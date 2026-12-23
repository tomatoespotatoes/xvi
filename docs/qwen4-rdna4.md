# Qwen4-35B-A3B on the Radeon RX 9070 XT

Run `.\xvi.exe --qwen` (or `Launch-Qwen4.bat`, which calls `xvi.exe --qwen %*`) to start the managed background server and open the local chat page. The server listens on **http://127.0.0.1:8090/v1** with model id **qwen4-35b-a3b** and no API key on loopback. Use `--nowebui` to skip opening the browser, `--status` to inspect the active server, and `--stop` to release VRAM.

## Files and context

Run `.\xvi.exe --qwen --fetch` once to download and SHA-256 verify every file into `models/` (shard 1 from ISTA-DASLab, shard 2 Engram IQ4_NL from ukisai, F16 vision mmproj from AtomicChat, and the DFlash2 drafter from RadixArk/Qwen4-35B-A3B-Dflash2 converted to Q8_0 GGUF by xvi.exe). The expected layout is:

```text
models/
  Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf
  Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf
  mmproj-Qwen4-35B-A3B-F16.gguf
  dflash2/
    qwen4-dflash2-q8_0.gguf
```

The launcher default is **270,336 total tokens** with **Q8 KV** (full 256K window plus verification room), chunk 4096, QSA sparse long-context attention with top-128 (`IE_DSA_TOPK=128`), F16 vision projector and DFlash2 drafting. The 10.73 GiB IQ4_NL Engram/PLE table stays memory-mapped on the host. The server reports `892 arrays (12.42 GB)` and `VRAM free after loading: ~3,772 MB of 17096 MB` with the real launcher profile.

The server enables `--draft 7` with `models\dflash2\qwen4-dflash2-q8_0.gguf`, uses the launcher env (`IE_DRAFT_VOCAB=65536`, `IE_DFLASH_HEAD=q8`, `IE_TREE_B=7`, `IE_TREE_VC=...`, `IE_TREE_TD=1.95`, `IE_QWEN4_KV_HOST=10`, `IE_QWEN4_KV_SPARSE_FROM=2048`, `IE_SLAB_MB=32`, `IE_DSA=1`, `IE_DSA_TOPK=128`) and leaves Saluki off for Qwen. Prompts up to 26,624 tokens stay resident in the VRAM staging slab (`IE_QWEN4_KV_HOT` path); longer prompts switch transparently to pinned-RAM KV with block staging, preserving full 256K Q8 recall.

## Launcher defaults and reasoning controls

Qwen4 defaults through `xvi.exe --qwen`:

- `--ctx 270336 --chunk 4096`
- `--think-temp 0.6 --temp 0.7 --top-k 20 --top-p 0.95 --effort medium`
- **`--reasoning-budget 16384`** — an open reasoning block is closed after 16,384 thinking tokens, then the model continues into the answer within the request's completion limit.
- **`--dry-multiplier 1.05`** — dry-loop repetition penalty (base 1.75, allowed length 24) when sampling with temperature > 0.

Both are launcher defaults and can be changed per launch (`.\xvi.exe --qwen --reasoning-budget 0` for unlimited, or `--dry-multiplier 0` to disable) or per request (`reasoning_budget`, `dry_multiplier`, `dry_base`, `dry_allowed_length` in the JSON body). Verified on the current build: the server log shows `loop penalty 1.05/1.75/24` and, with a request override of `reasoning_budget: 32`, `closed reasoning at 32 tokens` while still finishing the answer normally.

## Run and check

```powershell
.\xvi.exe --qwen --nowebui
Invoke-RestMethod http://127.0.0.1:8090/health
$body = @{
  model = 'qwen4-35b-a3b'
  messages = @(@{ role = 'user'; content = 'What is 17 times 19? Give only the number.' })
  max_tokens = 32
  temperature = 0
  chat_template_kwargs = @{ enable_thinking = $false }
} | ConvertTo-Json -Depth 5
$answer = Invoke-RestMethod 'http://127.0.0.1:8090/v1/chat/completions' -Method Post -Body $body -ContentType application/json
$answer.choices[0].message.content
$answer.usage
```

With `chat_template_kwargs.enable_thinking=true` the API returns `reasoning_content` separately from `content`; the launcher's `--effort medium` and 16,384-token cap apply. To benchmark/serve without speculation use `--no-draft`.

## Latest measured performance

Measured on Windows 11, AMD RX 9070 XT 16 GiB, Ryzen 7 5700G, 32 GiB RAM, through `xvi.exe --qwen` at the defaults above (270,336 Q8 context, F16 mmproj, DFlash2 on, chunk 4096, DSA top-128):

| Benchmark | Result |
|---|---:|
| Prefill, 16,384-token prompt (chunk 4096, DSA top-128) | **6,393-6,808 t/s** across 6 warm runs, median **6,517 t/s** (2.51 s) |
| Code decode, 256 tokens, temp 0, DFlash | **245-258 t/s** (`mtp 5.82-6.06`) |
| Prose decode, 256 tokens, temp 0, DFlash | **113-139 t/s** (`mtp 2.44`) |
| Code decode, 256 tokens, no draft | **~152 t/s** |
| Prose decode, 256 tokens, no draft | **~152 t/s** |
| 256K Q8 recall | **264,670 tokens**, exact `LARCH-7815`; 4,913 t/s prefill, 71.8 t/s decode, 54 s wall |

The code/prose prompts are the standard 256-token temperature-0 benchmark prompts from `scripts/bench_qwen4.py` (`code` = Python LRU cache, `prose` = ocean tides); the prefill row is a 16,384-token benchmark prompt run at the launcher defaults (chunk 4096, `IE_DSA_TOPK=128`). Ranges are run-to-run noise across repeated runs on the same machine (about 3% prefill from GPU clock and temperature). DFlash wins code strongly; on prose its verification overhead is slightly slower than direct decode for some prompts, so `--no-draft` is the faster choice for prose-only workloads.

Latest kernel-path work: a 128x64 double-buffered WMMA tile for the grouped expert GEMMs (`ie_gemm_rq_exp_*`), BF16-pair F32 GEMM (`ie_gemm_f32_bf16_g12`), 128-row Q8R GEMM (`ie_gemm_q8r_t128`), batched embeddings, gfx12 HC upmix/RN fusion (`T >= 256`), and exact Q4_K raw/Q8 paths for the MoE experts. The direct Qwen4 embedding and HC kernels keep token-for-token parity against the baseline greedy run.

gfx12 kernel rounds (validated bit-identical on captured launches, PPL within run-to-run noise):

- **DSA sparse attention (`ie_attn_dsa_tok_v2`)**: the `nsplit == 1` epilogue is now distributed across the 8 waves (each wave w writes its own 32-dim block `w` of the head, no LDS round-trip or extra barriers) and the softmax rescale uses the branchless `av_exp2f` (hardware `v_exp_f32`, `-inf -> 0`). kbench isolated: 120 -> 55 us (-54%); 16K prefill end-to-end stays within noise (kernel is a small part of the chunk).
- **GDN prefill (`ie_gdn_seq_f16_gnorm`, `ie_gdn_wy_wmma`)**: single-WMMA f16 kernels on gfx12 (1 WMMA per tile instead of 3, LDS 40.8 -> 28.3 KB, rewritten seq epilogue with chunk-padded LDS). kbench: seq 1550 -> 854 us (-45%), wy 692 -> 501 us (-27.5%). PPL 12.0218 -> 12.0294, KLD mean 0.0357, 16K prefill 6,209 -> 6,446+ t/s.
- Tools: `logs/build_hsaco.ps1` (full Q8 HSACO build), `logs/exp_bench.ps1` + `engine/tools/kbench.c` (single-kernel replay vs REF, `--force` timing-only mode for nondeterministic refs).

## Vision and tools

- **Vision:** `mmproj-Qwen4-35B-A3B-F16.gguf` is loaded automatically with zero persistent VRAM. Verified on the current build: a blue-circle-on-red test PNG returned "A blue circle on a red background."
- **Tools:** OpenAI-style `tools` return standard `tool_calls` with JSON `arguments`. Verified on the current build with `get_weather(city="Tokyo")`.
- **Streaming:** `stream_options.include_progress=true` sends prefill progress events; `include_usage=true` returns final timing/usage.

## How memory is used

- The GPU reads input embeddings in the original BF16 representation from pinned host memory. Expert projection kernels dispatch by GGUF type and batch size.
- Ten full-attention layers keep the full Q8 history in about 2.7 GiB of pinned host RAM and stage active blocks on the GPU. Prompts up to 26,624 tokens stay in the VRAM-resident short-context KV staging slab first. Qwen's sparse index uses the optimized top-128 setting (`IE_DSA_TOPK=128`, 32 complete blocks per query) by default; the active speculative path is handled separately.
- The server keeps recurrent-state checkpoints in memory so a follow-up that edits only the end of a long document can reuse the prefix. Restarting clears the cache.

## Reproduce

```powershell
.\xvi.exe --qwen --restart
python scripts\bench_qwen4.py --tokens 256 --table
.\xvi.exe --stop
```

For the 256K Q8 recall test, use the 12,600-record inventory prompt with the special code `LARCH-7815` near the start (the Qwen tokenizer gives 264,670 tokens for this template) and confirm the server-reported prompt token count and exact returned code.
