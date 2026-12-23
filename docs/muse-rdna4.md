# Muse Glimmer 1.5 30B on rafer-rdna4

Run `.\rafer-rdna4.exe --muse` (or `.\rafer-rdna4.exe` and pick `2`) to start the managed local server and open [local chat](http://127.0.0.1:8090/). Add `--nowebui` to skip opening the browser. The OpenAI-compatible API is at `http://127.0.0.1:8090/v1` without an API key.

## Model files

The supported Muse target is **ISTA-DASLab's GSQ-RCO IQ3_S** build, the highest quant published in that repository (available builds: IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S):

| File | Size | Notes |
|---|---:|---|
| `models\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf` | 12.52 GB | 3.24 bpw mixed-precision target; ~10.75 GB on GPU because the 2.69 GB BF16 token embedding stays in pinned host RAM |
| `models\mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` | 1.91 GB | Q8_0 vision projector, loaded with zero persistent VRAM |
| `models\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` | 1.53 GB | repo's Q4_K DFlash2 drafter |

Source repository: <https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF>. `.\rafer-rdna4.exe --fetch` downloads and verifies those three files with curl.

### Why not Honkware EXL3 3.5 bpw?

The [Honkware EXL3 3.5 bpw repo](https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-exl3-3.5bpw) was inspected and rejected for this native GGUF engine:

- It is **16.5 GB of EXL3/ExLlamaV3 `.safetensors`**, not GGUF. The native engine and its `gfx1201` kernels do not implement the EXL3 format; running it would require an entirely separate ExLlamaV3 backend.
- Its 16.5 GB of weights cannot coexist with the 256K Q8 KV cache (~2+ GB) and a drafter inside 16 GiB VRAM.
- The repo bundles no GGUF `mmproj` and no GGUF DFlash drafter; its drafters are separate EXL3 assistant repos (`...-assistant-exl3-*`).
- Its quality evidence is qbench KL/perplexity against BF16 (`med KL 0.0058`, `PPL +1.30%`), not a head-to-head comparison against ISTA. ISTA's card reports 98.8% of base task average for IQ3_S and 99.7% for IQ3_XXS on AIME25/GPQA-Diamond/LiveCodeBench v6. "Much better than ISTA" is therefore not established, and switching would cost far more than a 10% speed change.

## Context and memory

The launcher default is **270,336 total tokens** with **Q8_0 KV on all 52 layers** (full 256K window plus verification room). With the Q4_K DFlash drafter and Q8 `mmproj` loaded, the server reports:

- `612 arrays (12.59 GB)` streamed at load
- `token embedding in pinned host memory (2.69 GB)`
- `KV cache 1998716936 bytes` preallocated in full (`IE_KV_GROW=0` is the Muse launcher default)
- `VRAM free after loading: 1618 MB of 17096 MB`
- `vision: loaded ... mmproj-...-Q8_0.gguf (muse-glimmer-1.5, 50 blk, dim 1536 -> 6656, GPU WMMA zero-persistent-VRAM)`

That headroom is the result of keeping the BF16 embedding on the host and reading Q3_K/IQ3_S blocks raw. Before raw Q3_K was enabled, Muse streamed 15.10 GB of weights and slowed down ~10x from Windows paging pressure. Preallocating the full contiguous KV cache also fixes a separate 5x prefill slowdown that VMM-grown KV (`IE_KV_GROW=1`) hit above about 224K prompt tokens: the 266,198-token recall prefill now runs at **409 t/s average** (351 t/s final 8K interval) instead of ~90-100 t/s, with 1.6 GB still free. `IE_KV_GROW=1` remains available as an override for experiments.

## Launcher defaults and options

```powershell
.\rafer-rdna4.exe --fetch              # download/verify IQ3_S, Q8 mmproj and Q4_K DFlash
.\rafer-rdna4.exe --muse               # interactive chat page + API
.\rafer-rdna4.exe --muse --nowebui     # server only
.\rafer-rdna4.exe --muse --no-draft    # disable DFlash
.\rafer-rdna4.exe --status             # active model, context, port, PID
.\rafer-rdna4.exe --stop               # release VRAM
```

Defaults: Q8 KV, `--ctx 270336`, `--chunk 1024`, `--draft 7` with DFlash and the launcher environment `IE_KV_GROW=0`, `IE_DFLASH_TREE=0`, `IE_DFLASH_HEAD=raw`, `IE_DFLASH_PMIN=0.3`, `IE_DRAFT_VOCAB=32768`, `IE_DF_KV_F16=1`. `--port`, `--ctx`, `--chunk`, `--restart`, `--dry-run` and extra `ie-serve.exe` arguments are passed through. Logs go to `logs\rafer-<port>.log`.

For direct `ie-serve.exe` runs, set `IE_KV_Q8=1` and `IE_SALUKI_KERNELS=engine\build\ie_saluki_kernels.hsaco`; use the same DFlash environment variables above for equivalent speed.

## Chat, vision and tools

The server uses Muse's chat template. Direct mode (`--no-think`, the launcher default) answers directly; to enable thinking send `chat_template_kwargs.enable_thinking=true` and `reasoning_effort` of `low`, `medium` or `high`. The API separates `reasoning_content` from `content`.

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

- **Vision:** `models\mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` is loaded automatically; image attachments and `data:image` / `image_url` content parts work. Verified on the current build: a blue-circle-on-red test PNG returned "A blue circle on a red background."
- **Tools:** OpenAI-style `tools` are rendered with Muse's ATEM `<atem:function_calls>` format and returned as standard `tool_calls` with JSON `arguments`, in non-streaming and streaming responses. Verified on the current build with a `get_weather` call for Tokyo.
- **Streaming progress:** set `stream_options.include_progress=true` for prefill progress events and `include_usage=true` for timing usage.

## Engine changes for this target

- Native raw **Q3_K** kernel with exact per-16-weight scales (the 110-byte block has two 6-bit scales per 32-weight sub-block), vectorized 4-byte qs/hmask loads and integer `v_dot4` accumulation. Its output matches the host `ie_rq_dequant` reference exactly on every sub-block.
- Native raw **Q3_K multi-token kernels** (`ie_gemv_raw_q3k_tr4/_tr8/_tr16`) for DFlash verification and prefill, so all 45 Q3_K tensors stay quantized instead of being expanded to Q8 at load. This cut the loaded model by ~2.4 GB and restored fast prefill.
- Raw **IQ3_S** kernel (exact 4-scale groups) and the existing Saluki raw GEMM/verify kernels handle the IQ3_S/IQ3_XXS/IQ2_* tensors.
- **BF16 token embedding** stays in pinned host memory as a direct lookup table, avoiding both VRAM use and a quantized-copy approximation.
- **DFlash2** verification runs 7 drafts against target layers `1 13 25 37 49`; the launcher's 32K raw draft head and `pmin=0.3` settings lift code acceptance to `mtp ~4.65` tokens/step.

## Latest measured performance

Measured on Windows 11, AMD RX 9070 XT 16 GiB, Ryzen 7 5700G, 32 GiB RAM, through `rafer-rdna4.exe --muse` at the defaults above (270,336 Q8 context, Q8 mmproj, DFlash on, chunk 1024):

| Benchmark | Result |
|---|---:|
| Prefill, 5,739-token review prompt (149 cached) | **489 t/s** (11.42 s) |
| Code decode, 256 tokens, temp 0, DFlash | **122.5-124.8 t/s** (latest warm **124.8**, `mtp 4.65-4.74`) |
| Prose decode, 256 tokens, temp 0, DFlash | **64.6-66.3 t/s** (`mtp 2.31-2.37`) |
| Code decode, 256 tokens, no draft | **48.2-48.4 t/s** |
| Prose decode, 256 tokens, no draft | **48.4-48.6 t/s** |
| Short prompt prefill (162-191 tokens) | 380-423 t/s |
| 256K Q8 recall | **266,198 tokens**, exact `LARCH-7815`; 409 t/s average prefill (351 t/s final 8K), 650.75 s wall |

The code/prose prompts are the standard 256-token temperature-0 benchmark prompts from `scripts/bench_qwen4.py` (`code` = Python LRU cache, `prose` = ocean tides); `prefill` is its 5,739-token tokenizer-source review prompt.

## Reproduce

```powershell
.\rafer-rdna4.exe --muse --restart
python scripts\bench_qwen4.py --tokens 256 --table
.\rafer-rdna4.exe --stop
```

For the 256K recall test, generate a 19,000-record inventory prompt with the special code `LARCH-7815` near the start (the Muse tokenizer gives 266,198 tokens for this template) and confirm the server reports the full prompt token count and returns only the code.
