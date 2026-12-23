# Muse Glimmer 1.5 30B on rafer-rdna4

Run `.\rafer-rdna4.exe --muse` (or `.\rafer-rdna4.exe` and pick `2`) to start the managed local server and open [local chat](http://127.0.0.1:8090/). Add `--nowebui` to skip opening the browser. The OpenAI-compatible API is at `http://127.0.0.1:8090/v1` without an API key.

## Model files

The supported Muse target is **Magnitude Dev's IQ3_XXS** build, the best size-to-intelligence GGUF for this 16 GiB card:

| File | Size | Notes |
|---|---:|---|
| `models\Muse-Glimmer-1.5-30B-IQ3_XXS.gguf` | 10.51 GiB | Uniform IQ3_XXS trunk (3.06 bpw) with Q8_0 K/V projections and Q4_K embeddings/head; exact Q4_K embedding lookup |
| `models\mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` | 1.91 GiB | Q8_0 vision projector (ViT-G/14), loaded with zero persistent VRAM |
| `models\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 1.75 GiB | Official Meta INT4-Q4_K DFlash2 drafter; best prose quality/acceptance, default |

Sources:

- Target: `https://huggingface.co/magnitudedev/Muse-Glimmer-1.5-30B-GGUF/resolve/main/IQ3_XXS/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf` (SHA-256 `f2e16f3fdda411b990fb04526c3515382f00a2fe6e30a0e3bfeeebdb2afc8f98`)
- Drafter: `https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/main/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (SHA-256 `f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2`)
- Vision: `https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/resolve/main/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` (SHA-256 `8934867026bc5c3a34ae42a2fc56b122c30c4e3e8c6724c3ec5ab598371dc107`)

`.\rafer-rdna4.exe --fetch` downloads and verifies those three files with curl.

### Drafter bake-off

Both Meta drafters were tested on the Magnitude IQ3_XXS target with the launcher's production defaults (`--draft 7`, `IE_DFLASH_N=7`, `IE_DFLASH_PMIN=0.3`, `IE_DFLASH_HEAD=raw`, `IE_DRAFT_VOCAB=32768`):

| Drafter | Code decode | Prose decode | Verdict |
|---|---:|---:|---|
| **Meta INT4-Q4_K** (default) | 145.9-153.9 t/s (`mtp 4.83-5.12`) | **84.5-86.9 t/s** (`mtp 2.69-2.78`) | **Best prose and overall quality; kept default** |
| Meta Q4_0 | **163.8-168.8 t/s** (`mtp 4.83`) | 77.1-80.6 t/s (`mtp 2.23-2.29`) | Faster code, weaker prose acceptance/quality |

The Q4_0 drafter is faster on code, but the user-visible target is best prose plus strong code, so the launcher defaults to Meta INT4-Q4_K. Both need `IE_DFLASH_N=7` on Muse: the default 15 drafts verifies 16 tokens per step and falls onto the slower raw-tr16 path; 7 drafts verifies 8 tokens per step and hits the fast generalized Saluki IQ3_XXS TR9 kernels.

### Why not Honkware EXL3 3.5 bpw?

The [Honkware EXL3 3.5 bpw repo](https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-exl3-3.5bpw) was inspected and rejected for this native GGUF engine:

- It is **16.5 GB of EXL3/ExLlamaV3 `.safetensors`**, not GGUF. The native engine and its `gfx1201` kernels do not implement the EXL3 format; running it would require an entirely separate ExLlamaV3 backend.
- Its 16.5 GB of weights cannot coexist with the 256K Q8 KV cache (~2 GB) and a drafter inside 16 GiB VRAM.
- The repo bundles no GGUF `mmproj` and no GGUF DFlash drafter; its drafters are separate EXL3 assistant repos.
- Its quality evidence is KL/perplexity against BF16, not a head-to-head comparison against Magnitude IQ3_XXS. Magnitude's IQ3_XXS is native GGUF and the model card confirms compatibility with the official Meta DFlash-2 drafter and ViT-G/14 `mmproj`.

## Context and memory

The launcher default is **270,336 total tokens** with **Q8_0 KV on all 52 layers** (full 256K window plus verification room). With the Meta INT4-Q4_K DFlash drafter and Q8 `mmproj` loaded, the server reports:

- `536 arrays (13.38 GB)` streamed at load
- `KV cache 1998716936 bytes` preallocated in full (`IE_KV_GROW=0` is the Muse launcher default)
- `VRAM free after loading: 844 MB of 17096 MB`
- `vision: loaded ... mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf (muse-glimmer-1.5, 50 blk, dim 1536 -> 6656, GPU WMMA zero-persistent-VRAM)`

The exact Q4_K embedding lookup avoids the 1.43 GB Q8_0 requantized copy and saves about 672 MB VRAM versus that copy, leaving ~844 MB free after the full context allocation. Preallocating the full contiguous Q8 KV also avoids the severe long-prompt prefill slowdown that VMM-grown KV (`IE_KV_GROW=1`) hits above about 224K prompt tokens; `IE_KV_GROW=1` remains available as an override for experiments.

## Launcher defaults and options

```powershell
.\rafer-rdna4.exe --fetch              # download/verify IQ3_XXS, Q8 mmproj and Meta INT4-Q4_K DFlash
.\rafer-rdna4.exe --muse               # interactive chat page + API
.\rafer-rdna4.exe --muse --nowebui     # server only
.\rafer-rdna4.exe --muse --no-draft    # disable DFlash
.\rafer-rdna4.exe --muse --show-console # show live console logs/progress bars (default hidden)
.\rafer-rdna4.exe --muse --no-console   # force hidden console
.\rafer-rdna4.exe --status             # active model, context, port, PID
.\rafer-rdna4.exe --stop               # release VRAM
```

Defaults: Q8 KV, `--ctx 270336`, `--chunk 1024`, `--draft 7` with DFlash and the launcher environment `IE_KV_GROW=0`, `IE_DFLASH_N=7`, `IE_DFLASH_TREE=0`, `IE_DFLASH_HEAD=raw`, `IE_DFLASH_PMIN=0.3`, `IE_DRAFT_VOCAB=32768`, `IE_DF_KV_F16=1`, `IE_SALUKI_KERNELS=engine\build\ie_saluki_kernels.hsaco`. `--port`, `--ctx`, `--chunk`, `--restart`, `--dry-run` and extra `ie-serve.exe` arguments are passed through. Logs go to `logs\rafer-<port>.log`.

For direct `ie-serve.exe` runs, set `IE_KV_Q8=1`, `IE_SALUKI_KERNELS=engine\build\ie_saluki_kernels.hsaco`, and the same DFlash environment variables above for equivalent speed.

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
- **Fused Muse attention:** attention splits/merge kernels apply the sigmoid attention gate and quantize the output to Q8 in the same launch as the attention reduction, removing separate `OP_GATE` and `OP_QUANT` launches. The dead-f32-output NULL guard was fixed for the fused gate path.
- **Fused RMSNorm/residual graph:** `RMSNORM_ADD` multithreaded kernels combine post-attention and post-FFN RMSNorm plus residual add, cutting per-layer launch count.
- **Q8 KV 256K prefill:** full 270,336-position Q8 KV preallocated at load (`IE_KV_GROW=0`), exact per-256 raw activation requantization with Saluki raw GEMM kernels for large prompt chunks.

## Latest measured performance

Measured on Windows 11, AMD RX 9070 XT 16 GiB, Ryzen 7 5700G, 32 GiB RAM, through the final binaries at the defaults above (270,336 Q8 context, Meta INT4-Q4_K DFlash, Q8 mmproj, chunk 1024):

| Benchmark | Result |
|---|---:|
| Prefill, 16,384-token prompt at chunk 1024 | **1,945-1,966 t/s** (8.35-8.42 s) |
| Code decode, 256 tokens, temp 0, DFlash | **145.9-153.9 t/s** (latest warm **153.9**, `mtp 4.83-5.12`, default Meta INT4-Q4_K) | |
| Prose decode, 256 tokens, temp 0, DFlash | **86.9 t/s** (range 84.5-86.9, `mtp 2.69-2.78`) |
| Code decode, 256 tokens, no draft | **50.4 t/s** |
| Prose decode, 256 tokens, no draft | **50.3 t/s** |
| 256K Q8 recall | **266,198 tokens**, exact `LARCH-7815`; 882 t/s average prefill, 301.97 s prompt, 303.4 s wall |

The code/prose prompts are the standard 256-token temperature-0 benchmark prompts (`code` = Python LRU cache, `prose` = ocean tides). Prefill is a 16,384-token benchmark prompt at the launcher's chunk size 1024.

## Reproduce

```powershell
.\rafer-rdna4.exe --muse --nowebui --restart
$body = @{
    model = 'muse-glimmer-1.5-30b'
    messages = @(@{role='user'; content='Write a Python implementation of a least recently used cache with a capacity limit. Use a doubly linked list and a dictionary. Include a test. Output only Python code.'})
    temperature = 0
    max_tokens = 256
    chat_template_kwargs = @{enable_thinking=$false}
} | ConvertTo-Json -Depth 8 -Compress
Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8090/v1/chat/completions' -ContentType 'application/json' -Body $body | Select-Object -ExpandProperty usage
.\rafer-rdna4.exe --stop
```

For the 256K recall test, generate a 19,000-record inventory prompt with the special code `LARCH-7815` near the start (the Muse tokenizer gives 266,198 tokens for this template) and confirm the server reports the full prompt token count and returns only the code.
