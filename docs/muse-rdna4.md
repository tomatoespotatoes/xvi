# Muse Glimmer 1.5 30B on xvi

Run `.\xvi.exe --muse` (or `.\xvi.exe` and pick `2`) to start the managed local server and open [local chat](http://127.0.0.1:8090/). `Launch-Glimmer-1.5.bat` calls `xvi.exe --muse %*`. Add `--nowebui` to skip opening the browser. The OpenAI-compatible API is at `http://127.0.0.1:8090/v1` without an API key.

## Model files

The supported Muse target is **Magnitude Dev's IQ3_XXS** build, the best size-to-intelligence GGUF for this 16 GiB card. **We are on the 3.06 bpw IQ3_XXS model, not a 3.5 bpw model.** The local file is byte-identical (SHA-256 `f2e16f3fdda411b990fb04526c3515382f00a2fe6e30a0e3bfeeebdb2afc8f98`) to Magnitude's `IQ3_XXS/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf`. Magnitude's own fidelity table against BF16 shows why IQ3_XXS is the right 3.0 bpw choice over IQ2_XXS (and even over Meta's Q4_K QAT on these metrics):

| Variant | Size | Forward KL ↓ | Top-1 agreement ↑ | EAR ↑ |
|---|---:|---:|---:|---:|
| BF16 (reference) | 59.2 GB | 0 | 100% | 100% |
| **IQ3_XXS (ours)** | **11.29 GB** | **0.06468** | **92.48%** | **92.71%** |
| IQ2_XXS | 8.63 GB | 0.13810 | 88.45% | 88.51% |
| Meta Q4_K QAT | 15.69 GB | 0.09468 | 90.26% | 90.78% |

IQ3_XXS is the more intelligent of the two Magnitude GGUFs and is the one this repo uses.

| File | Size | Notes |
|---|---:|---|
| `models\Muse-Glimmer-1.5-30B-IQ3_XXS.gguf` | 10.51 GiB | Uniform IQ3_XXS trunk (3.06 bpw) with Q8_0 K/V projections and Q4_K embeddings/head; exact Q4_K embedding lookup |
| `models\mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` | 1.91 GiB | Q8_0 vision projector (ViT-G/14), loaded with zero persistent VRAM |
| `models\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 1.75 GiB | Official Meta INT4-Q4_K DFlash2 drafter; auto-enabled when free VRAM permits |

Sources:

- Target: `https://huggingface.co/magnitudedev/Muse-Glimmer-1.5-30B-GGUF/resolve/main/IQ3_XXS/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf` (SHA-256 `f2e16f3fdda411b990fb04526c3515382f00a2fe6e30a0e3bfeeebdb2afc8f98`)
- Drafter: `https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/main/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (SHA-256 `f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2`)
- Vision: `https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/resolve/main/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` (SHA-256 `8934867026bc5c3a34ae42a2fc56b122c30c4e3e8c6724c3ec5ab598371dc107`)

`.\xvi.exe --muse --fetch` downloads and verifies those three files with curl.

### Historical drafter comparison

Both Meta drafters were tested on the Magnitude IQ3_XXS target with the earlier launcher defaults (`--draft 7`, `IE_DFLASH_N=7`, `IE_DFLASH_PMIN=0.3`, `IE_DFLASH_HEAD=raw`, `IE_DRAFT_VOCAB=32768`). These bake-off numbers were measured earlier on a cooler GPU; subsequent runs with chunk 512 + grow measured 109-151 t/s code (64 tokens), while earlier chunk-1024 + prealloc runs measured 131.4-144.4 t/s code and 72.4-76.0 t/s prose (see Historical measurements):

| Drafter | Code decode | Prose decode | Verdict |
|---|---:|---:|---|
| **Meta INT4-Q4_K** (default) | 145.9-153.9 t/s (`mtp 4.83-5.12`) | **84.5-86.9 t/s** (`mtp 2.69-2.78`) | **Best prose and overall quality; kept default** |
| Meta Q4_0 | **163.8-168.8 t/s** (`mtp 4.83`) | 77.1-80.6 t/s (`mtp 2.23-2.29`) | Faster code, weaker prose acceptance/quality |

The Q4_0 drafter is faster on code, but the user-visible target is best prose plus strong code, so the launcher defaults to Meta INT4-Q4_K. Both need `IE_DFLASH_N=7` on Muse: the default 15 drafts verifies 16 tokens per step and falls onto the slower raw-tr16 path; 7 drafts verifies 8 tokens per step and hits the fast generalized Saluki IQ3_XXS TR9 kernels.

### Why not the 3.5 bpw EXL3 repo?

**Our target is 3.06 bpw IQ3_XXS, not 3.5 bpw.** The [Honkware EXL3 3.5 bpw repo](https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-exl3-3.5bpw) is a different format and size class; it was inspected and rejected for this native GGUF engine:

- It is **16.5 GB of EXL3/ExLlamaV3 `.safetensors`**, not GGUF. The native engine and its `gfx1201` kernels do not implement the EXL3 format; running it would require an entirely separate ExLlamaV3 backend.
- Its 16.5 GB of weights cannot coexist with the 256K KV cache (~1.2 GB Q4 / ~2 GB Q8) and a drafter inside 16 GiB VRAM.
- The repo bundles no GGUF `mmproj` and no GGUF DFlash drafter; its drafters are separate EXL3 assistant repos.
- Its quality evidence is KL/perplexity against BF16, not a head-to-head comparison against Magnitude IQ3_XXS. Magnitude's IQ3_XXS is native GGUF and the model card confirms compatibility with the official Meta DFlash-2 drafter and ViT-G/14 `mmproj`.

## Context and memory

The Windows launcher defaults to **270,336 total tokens** and preallocates **Q4 KV** in VRAM for 13 global layers and 39 sliding-window rings. A 262,144-token input leaves 8,192 positions for chat formatting, the answer and speculative verification. The launcher tries DFlash when available and can switch to direct decoding at the same window. If neither fits, startup stops. Pass `--ctx N` explicitly to use a smaller context.

Preview with `.\xvi.exe --muse --dry-run`, then check `context_length` and `draft_tokens` in `GET /v1/models`. A zero draft count means direct decoding. Windows can evict allocations between checks. See the [Windows VRAM policy](glimmer-vram-policy.md) and [server diagnostics](../engine/SERVE.md#vram-diagnostics).

Per layer and position, K and V each use 160 bytes with Q4, 272 with Q8_0 or 512 with FP16. Set `IE_KV_Q8=1` or `IE_KV_Q4=0` before launch to select Q8 and `ie_kernels_q8.hsaco`.

### Historical memory measurements

An earlier 270,336-token configuration with Meta INT4-Q4_K DFlash and the Q8 projector reported the following figures.

- `347 arrays uploaded`, `arena 209555456 bytes`, `KV cache 1175715848 bytes` (Q4; Q8 was 1998716936 bytes)
- `VRAM free after loading: 3060 MB of 17096 MB` with DFlash at chunk 512 + grow in the earlier benchmark; `5061 MB` without the drafter (`--draft off`)
- `vision: loaded ... mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf (muse-glimmer-1.5, 50 blk, dim 1536 -> 6656, GPU WMMA zero-persistent-VRAM)`

Q4 KV saved **822 MB VRAM** versus Q8. The exact Q4_K embedding lookup avoided a 1.43 GB requantized copy and saved about 672 MB. With other apps open, chunk 1024 and preallocated KV paged at 18.5–19.1 GB total committed memory and measured 49.8 t/s short decode. Chunk 512 and growing KV measured 109–151 t/s short decode and 1,558–1,733 t/s 15.5K prefill. Growing KV slowed prefill above roughly 224K tokens.

In these runs the Muse Q4 + DFlash server used about 13.3 GB of the 16 GB card (3.1 GB free at chunk 512 + grow in the earlier benchmark); without the drafter it used about 11.0 GB. DWM, browsers, Blender, Discord, Spotify and similar apps can use 2-5 GB. When total VRAM exceeds the card, the GPU pages to system RAM and prefill/decode collapse (we measured 3.1-6.9 GB/s copy bandwidth and 40-87 t/s code decode with Blender + DWM using ~5.2 GB VRAM). Close GPU-heavy apps before launching. In this test `--draft off` freed about 2.4 GB and still gave ~48 t/s direct decode at 15.5K context.

## Launcher defaults and options

```powershell
.\xvi.exe --muse --fetch       # download/verify IQ3_XXS, Q8 mmproj and Meta INT4-Q4_K DFlash
.\xvi.exe --muse               # interactive chat page + API
.\xvi.exe --muse --nowebui     # server only
.\xvi.exe --muse --no-draft    # disable DFlash
.\xvi.exe --muse --show-console # show live console logs/progress bars (default hidden)
.\xvi.exe --muse --no-console   # force hidden console
.\xvi.exe --status             # active model, context, port, PID
.\xvi.exe --stop               # release VRAM
```

The launcher defaults to Q4 KV (`IE_KV_Q4=1`, `IE_KV_Q8=0`, `ie_kernels_q4.hsaco`), fixed allocation (`IE_KV_GROW=0`) and automatic prefill chunk selection. Use `--ctx N`, `--chunk N` or `--draft on` to require specific settings. Startup fails if the requested profile exceeds the budget. Logs go to `logs\xvi-<port>.log`.

When drafting, the launcher passes `--draft 7` to `ie-serve.exe` and defaults to `IE_DFLASH_N=7`, `IE_DFLASH_TREE=0`, `IE_DFLASH_HEAD=raw`, `IE_DFLASH_PMIN=0.3`, `IE_DRAFT_VOCAB=32768` and `IE_DF_KV_F16=1`.

Running `ie-serve.exe` directly bypasses the launcher's memory checks. For direct `ie-serve.exe` runs, use `--hsaco engine\build\ie_kernels_q4.hsaco` with `IE_KV_Q4=1 IE_KV_Q8=0` (or `--hsaco engine\build\ie_kernels_q8.hsaco` with `IE_KV_Q8=1`), `IE_SALUKI_KERNELS=engine\build\ie_saluki_kernels.hsaco`, and the same DFlash environment variables above.

## Chat, vision and tools

The server uses Muse's chat template. Direct mode (`--no-think`, the launcher default) answers directly; to enable thinking send `chat_template_kwargs.enable_thinking=true` and `reasoning_effort` of `low`, `medium` or `high`. The API separates `reasoning_content` from `content`. The built-in black WebUI has a Direct/thinking selector, streams `reasoning_content` into a collapsible **Thinking** panel, and rounds displayed rates to 2 significant digits (`%g` precision 2).

```powershell
$body = @{
    model = 'muse-glimmer-1.5-30b'
    messages = @(@{role='user'; content='What is 17 times 19?'})
    temperature = 0
    max_tokens = 128
    chat_template_kwargs = @{enable_thinking=$false}
} | ConvertTo-Json -Depth 5
$r = Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8090/v1/chat/completions' -ContentType 'application/json' -Body $body
$r.choices[0].message.content
$r.usage
```

- **Vision:** `models\mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` is loaded automatically; image attachments and `data:image` / `image_url` content parts work. The Q8 mmproj is used because the INT4 mmproj uses Q4_1 vision tensors not implemented by this engine.
- **Tools:** OpenAI-style `tools` are rendered with Muse's ATEM `<atem:function_calls>` format and returned as standard `tool_calls` with JSON `arguments`, in non-streaming and streaming responses.
- **Streaming progress:** set `stream_options.include_progress=true` for prefill progress events and `include_usage=true` for timing usage.

## Engine changes for this target

- Native raw **IQ3_XXS** single-token kernel and generalized **Saluki IQ3_XXS TR9** verify/prefill kernel for all Muse IQ3_XXS shapes. DFlash with 7 drafts verifies 8 tokens per step on this path; the old shape gate would have skipped Saluki for Magnitude shapes.
- Exact **Q4_K token embedding** kernel (`ie_muse_embed_q4k`, batched for verify/prefill) reads the original 144-byte Q4_K blocks directly instead of building a Q8_0 requant copy, saving ~672 MB VRAM.
- **Fused Muse attention:** attention splits/merge kernels apply the sigmoid attention gate and quantize the output to Q8 in the same launch as the attention reduction, removing separate `OP_GATE` and `OP_QUANT` launches. The single-pass Q8-KV kernel now issues all eight K and V LDS loads before the WMMA chain, hiding LDS latency: 262K attention fell from 356.9 to 336.5 ms/chunk and the direct 262,144-token prefill rose from 1,186 to 1,210 t/s. The dead-f32-output NULL guard was fixed for the fused gate path.
- **Fused RMSNorm/residual graph:** `RMSNORM_ADD` multithreaded kernels combine post-attention and post-FFN RMSNorm plus residual add, cutting per-layer launch count.
- **Q4 KV 256K prefill and Muse FA Q4:** the 4-bit KV cache is supported on all 52 Muse layers, and the Muse fused-attention split/merge kernels (`ie_muse_attn_split`, `ie_muse_attn_q8`, `ie_muse_attn_merge`) now read the 80-byte Q4 record (64 nibble bytes + 16 bytes of fp16 `(d, m)` pairs per head) as well as Q8. In earlier runs, Q4 KV saved 822 MB VRAM and raised 15.5K decode from 26.5-29 t/s (Q8) to 45.9 t/s; 62K decode was 17.0 t/s and 124K decode was 10.8 t/s. Exact per-256 raw activation requantization and Saluki raw GEMM kernels handle large prompt chunks.

## Performance

See [resident inference measurements](resident-inference.md) and [earlier December 25 runs](benchmarks-2026-12-25.md).

### Historical measurements

Measured on Windows 11, AMD RX 9070 XT 16 GiB, Ryzen 7 5700G, 32 GiB RAM, with the earlier launcher settings (270,336 Q4 context, Meta INT4-Q4_K DFlash, Q8 mmproj, chunk 512, IE_KV_GROW=1; desktop apps using ~2.2-2.6 GB VRAM):

| Benchmark | Result |
|---|---:|
| Prefill, 15,469-token benchmark prompt at chunk 512 | **1,558-1,733 t/s** with Q4 KV and DFlash (9.4-9.9 s); earlier chunk 1024 + prealloc 1,751 t/s |
| Code decode, 64 tokens, temp 0, DFlash | **109-151 t/s** warm (short-context; default Meta INT4-Q4_K); earlier chunk 1024 + prealloc 131-144 t/s |
| Prose decode, 256 tokens, temp 0, DFlash | **not re-measured clean**; earlier chunk 1024 + prealloc 72-76 t/s |
| Decode at 15.5K context, 23 tokens, temp 0, DFlash | **59.1 t/s** with Q4 KV (chunk 512 + grow) |
| 42K recall (42,198 tokens) | exact `LARCH-7815`; **1,685 t/s** prefill (25.2 s), **61.1 t/s** decode |
| 256K recall | earlier Q8 run: **266,198 tokens**, exact `LARCH-7815`, **844-908 t/s** prefill, **3.5-3.7 t/s** decode; Q4 124K earlier 1,417 t/s / 10.8 t/s |
| Q4 KV quality (599-token natural text) | mean KL **0.0329**, median 0.0144, p90 0.0726, p99 0.2297, max 1.80; same top token **90.64%**; PPL **3.2986** vs **3.3079** Q8 |

The code/prose prompts are the standard temperature-0 benchmark prompts (`code` = Python LRU cache, `prose` = ocean tides) and are short-context (about 180 prompt tokens). Prefill is the shared `logs/bench16k_prompt.txt` prompt, which tokenizes to 15,469 tokens with the Muse tokenizer (15,304 with Qwen4), at the earlier launcher's chunk size of 512. The Q4 KV numbers were measured with the Muse FA Q4 kernel; the 15.5K decode gain comes from the Q4 K/V load path and the fused split/merge kernels. The 42K recall run used chunk 512 and growing KV. Earlier chunk-1024 + preallocated-KV runs measured 1,751 t/s prefill, 131-144 t/s short code decode, 72-76 t/s prose decode and 45.9 t/s at 15.5K; those numbers are not comparable when other apps use VRAM. GPU warmup took about 3.9 seconds in the earlier benchmark with DFlash enabled. The web UI's **API & Stats** tab shows the copyable API base URL and model ID, live prefill/decode speed, TTFT, the last request, averages and recent requests from `GET /stats`.

## Reproduce

```powershell
.\xvi.exe --muse --nowebui --restart
$body = @{
    model = 'muse-glimmer-1.5-30b'
    messages = @(@{role='user'; content='Write a Python implementation of a least recently used cache with a capacity limit. Use a doubly linked list and a dictionary. Include a test. Output only Python code.'})
    temperature = 0
    max_tokens = 256
    chat_template_kwargs = @{enable_thinking=$false}
} | ConvertTo-Json -Depth 8 -Compress
Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8090/v1/chat/completions' -ContentType 'application/json' -Body $body | Select-Object -ExpandProperty usage
.\xvi.exe --stop
```

For a full-window test on the guarded server, run `python scripts\bench_256k.py --out logs\muse-256k.json`. At the default window the script uses 19,000 inventory entries. It checks at least 262,144 fresh prompt tokens, exact recall of a randomized code and passing VRAM guard samples. See the [validation procedure](resident-inference.md#validate-256k-input).
