# xvi

![xvi](docs/assets/banner.svg)

![RX 9070 XT](docs/assets/badge-gpu.svg) ![256K Q8 context](docs/assets/badge-context.svg) ![vision, tools, DFlash](docs/assets/badge-modes.svg) ![native C11, no Python](docs/assets/badge-runtime.svg)

Native Windows inference engine for **Qwen4 35B A3B** and **Muse Glimmer 1.5 30B** on the Radeon RX 9070 / RX 9070 XT (16 GiB, `gfx1201`). One C11 launcher, one C11 server and hand-tuned `gfx1201` HIP kernels. No Python, no framework, no cloud.

## Performance

Measured on one RX 9070 XT 16 GiB, Windows 11, Ryzen 7 5700G, 32 GiB RAM, at launcher defaults (256K Q8 context, `mmproj`, vision, DFlash on, chunk 4096 Qwen / 1024 Muse):

![Benchmarks](docs/assets/benchmarks.svg)

| Model | Prefill (15.3K / 15.5K prompt) | Decode, code (256 tok) | Decode, prose (256 tok) |
|---|---:|---:|---:|
| **Qwen4 35B A3B** | **~6,240 t/s** (6,141-6,323 across 4 warm runs; median 6,240 t/s, 2.42-2.55 s; earlier cool-GPU 6,393-6,808) | **234-246 t/s** (DFlash; earlier cool-GPU 245-258) | **128-131 t/s** (DFlash; first after idle 112; earlier cool-GPU 113-139) |
| **Muse Glimmer 1.5 30B** | **~1,645 t/s** (1,619-1,703 across 6 warm runs; median 1,645 t/s, 9.15-9.63 s; earlier cool-GPU 1,945-1,966, 8.35-8.42 s) | **131-144 t/s** (DFlash; earlier cool-GPU 145-154) | **72-76 t/s** (DFlash; earlier cool-GPU 77-87) |

- The shared prefill prompt (`logs/bench16k_prompt.txt`) tokenizes to **15,304 tokens for Qwen4** and **15,469 tokens for Muse** (not 16,384). Qwen4's first request after a longer idle measured 5,031-5,042 t/s prefill (3.03-3.10 s) and 133 t/s code; subsequent requests run at the warm rates above.
- Decode without DFlash: Qwen **~152 t/s**, Muse **~50 t/s**.
- 256K Q8 recall (264,670 / 266,198-token prompts): exact `LARCH-7815` on both models. Qwen prefill **5,045-5,243 t/s** (50.7-52.6 s wall), decode **73-92 t/s**; Muse prefill **844-908 t/s** (294.6-316.9 s wall), decode **3.5-3.7 t/s** in the latest warm runs. A direct `ie-run` 262,144-token Muse prefill measured **1,210 t/s** (216.7 s) with the hoisted attention loads versus **1,186 t/s** (221.1 s) for the same-session baseline; the server recall runs were thermally throttled.
- Numbers are run-to-run ranges across repeated runs on the same machine. Prefill and decode vary significantly with GPU temperature and clock: Muse prefill ranged 1,619-1,703 t/s in the latest warm runs versus 1,945-1,966 t/s on a cool GPU, and Qwen 6,141-6,323 t/s warm versus 6,393-6,808 t/s cool. The server warms up the GPU before it reports ready (short and prose prompts plus four full prefill chunks, about 4 s Qwen / 6 s Muse), so the first request after startup runs at or near the warm rates above; after sustained benchmarking the card can throttle and the absolute numbers drop.
- Short prompts (32-95 tokens) use the Qwen4 expert GEMM path (`IE_QWEN4_MOE_MIN=32`): 32-80-token prefill is 19-41% faster than the old 96-token threshold (64 tokens 72.0 -> 46.0 ms, 80 tokens 85.1 -> 49.9 ms; KL vs the slot path 0.000000 on 1,023 positions).
- Full 256K context (270,336-token Q8 KV) on both models, built-in chat UI and OpenAI-compatible API at `http://127.0.0.1:8090` (`/v1/chat/completions`, streaming, tools), vision via the matching `mmproj`, tool calling, and DFlash speculative decoding on by default.
- The web UI has a **Chat** tab and an **API & Stats** tab: copyable API base URL and model ID, live prefill and decode speed, TTFT, the last request, averages since start, recent requests, and a copyable `curl` example (`GET /stats`). The chat page sends no fixed `max_tokens`; generation runs until the model stops or the context is full, and Qwen4's 16,384-token reasoning cap closes the thinking block and continues into the answer.
- Starts in the background from a double-click, and `--stop` unloads the model and frees VRAM.

### Comparison with other engines on the same GPU

The red bars in the graph are reported numbers from other inference engines on the same RX 9070 XT 16 GiB, restricted to the same quantization class as our models: Qwen4 IQ2_S (2-bit) and Muse IQ3_XXS / 3.0 bpw. They were not run in this repo, and prompt lengths and speculative settings differ, so read them as context rather than a controlled benchmark.

| Model | Engine / setup | Prefill | Decode, code | Decode, prose | Source |
|---|---|---:|---:|---:|---|
| **Qwen4 35B A3B** | **xvi** (this repo, IQ2_S, Q8 KV, DFlash2, 256K) | **~6,240** (15.3K; 6,141-6,323 warm, 6,393-6,808 cool) | **234-246** (245-258 cool) | **128-131** (113-139 cool) | measured here |
| | llama.cpp ROCm, IQ2_S, 64 GB DDR5 | 2,062 (pp2048) | 84.8 (depth 0); 80.7 (4K) | — | [Inferometer](https://inferometer.fyi/r/34knfaCOYEqW) |
| | llama.cpp ROCm, IQ2_S, canary | — | 117.9 (TTFT 453 ms) | — | [Inferometer](https://inferometer.fyi/s/spcLTmfSXAr2) |
| | Magnitude 0.3.25, IQ2_S + DFlash2 | 1,461 | 135.5 | — | [Run It Local](https://runitlocal.site/test/magnitude) |
| | Magnitude 0.3.25, IQ2_S, no drafter | 1,519 | 91.8 | — | [Run It Local](https://runitlocal.site/test/magnitude) |
| | LM Studio, IQ2_S, 199K context | 1,397.4 (TTFT 420 ms) | 117.7 (median 95.2 of 4 runs) | — | [llm-bench.io](https://llm-bench.io/benchmarks/cmxq14smp03n201oxm7rabjpg) |
| | llama.cpp, IQ2_S, 256K, `--ple` + `--spec-draft-n-max 2` | — | 101.7 counting prompt; 64.6 story with thinking | — | [haruspex#1926](https://github.com/tmac1973/haruspex/issues/1926) |
| | llama.cpp, UD-IQ2_XS (2-bit class, not exact IQ2_S), 96K | — | 95.2 max / 83.7 median | — | [techdescomplicado](https://techdescomplicado.com.br/laboratorio-ia/modelos/qwen4-35b-a3b-llama-cpp-2-bits-1-placa/) |
| **Muse Glimmer 1.5 30B** | **xvi** (this repo, IQ3_XXS 3.06 bpw, Q8 KV, DFlash2, 256K) | **~1,645** (15.5K; 1,619-1,703 warm, 1,945-1,966 cool) | **131-144** (145-154 cool) | **72-76** (77-87 cool) | measured here |
| | vLLM + ExLlamaV3, 3.0 bpw EXL3, DFlash2, 256K | ~1,600 (19K, with drafter) | 115.8 | 83.7 | [Luke458/exl3-vllm-rdna4](https://github.com/Luke458/exl3-vllm-rdna4/blob/main/docs/models/muse-glimmer.md) |
| | TabbyAPI + ExLlamaV3, 3.0 bpw, DFlash2, 256K | 2,133 (32K); 1,923 (64K); 1,617 (124K); 1,223 (248K) | 128.2 mean (120.1-143.3 xhigh); 133.7 low | 53.5 essay (T=0.7) / 106.2 story (T=0.8) | [parth-thakre](https://github.com/parth-thakre/exl3-rdna4-recipes/blob/main/notes/measurements.md) |
| | llama.cpp Vulkan, UD-IQ3_XXS, 16K | 1,205 | 40.0 writing (34.1 for 4-bit) | — | [Run It Local](https://www.youtube.com/watch?v=xBHjKCayfsA) |
| | llama.cpp, UD-IQ3_XXS, 32K | PP 509.5 | 37.6 | — | [llm-bench.io](https://llm-bench.io/benchmarks/cmv2dsitp00zj01np0tdzv3uy) |

Notes: `PP` is prompt processing on the benchmark's own prompt, not a 16K measurement. The xvi rows show the latest warm runs after sustained benchmarking; the parenthetical cool-GPU ranges are from earlier runs in this session. The shared prefill prompt tokenizes to 15,304 tokens for Qwen4 and 15,469 for Muse. The Qwen4 rows are all IQ2_S or the 2-bit class; the Muse rows are all IQ3_XXS or 3.0 bpw. Other reported runs at different quantizations (for example Qwen4 EXL3 2.99 bpw, IQ3_XXS, IQ4_XS or Q8_K_XL, and Muse IQ4R) are not included because they are not like-for-like. The vLLM Muse 4-prompt run is code 115.8 / math 191.4 / prose 83.7 / SQL 98.4 (average 122.3, 3.33 tokens/step). The `llama.cpp Vulkan` Muse numbers are from a Windows 11 RX 9070 XT test with a Ryzen 7 7800X3D and 32 GB RAM. The Muse code/prose decode columns are short-context; at 15.5K context the 13 global layers' attention dominates and decode is 26-29 t/s (2.29 tokens/step) with DFlash. The decode/verify attention split count now defaults to 8 (`IE_MUSE_ATTN_NS` overrides it), improving both short- and long-context decode. The launch `.bat` files set the advertised config explicitly (Qwen4: `IE_PREFILL_PROGRESS=8192`, DSA top-128, `IE_QWEN4_MOE_MIN=32`, BF16 embed, DFlash tree settings; Muse: `IE_PREFILL_PROGRESS=2048`, `IE_MUSE_ATTN_NS=8`, Saluki kernels, DFlash settings) and pass `--ctx 270336 --chunk 4096/1024 --draft on`. Latest launch-bat benchmark (warm): Qwen4 prefill 6,176-6,290 t/s (median 6,282), code 243.9-245.6 t/s, prose 136.7-138.9 t/s; Muse prefill 1,659-1,702 t/s (median 1,671), code 144.6-145.8 t/s, prose 75.0-76.4 t/s.

## Quick start

1. Download and verify the model files (one time, needs curl and about 55 GB free):

```powershell
.\xvi.exe --qwen --fetch    # Qwen4 35B A3B: 2 shards, mmproj, drafter
.\xvi.exe --muse --fetch    # Muse Glimmer 1.5 30B: weights, drafter, mmproj
.\xvi.exe --fetch           # both
```

`--fetch` downloads every file into `models/`, checks size and SHA-256, converts the Qwen4 drafter from RadixArk's safetensors to `models\dflash2\qwen4-dflash2-q8_0.gguf` and verifies the result. Existing valid files are skipped.

Sources: Qwen4 shard 1 and the Muse files from [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), Qwen4 shard 2 (Engram IQ4_NL) from [ukisai](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF), Qwen4 vision mmproj from [AtomicChat](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF), Qwen4 drafter from [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), Muse weights from [magnitudedev](https://huggingface.co/magnitudedev/Muse-Glimmer-1.5-30B-GGUF) and Meta drafter from [meta-models](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF).

```text
models/
  Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf
  Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf
  mmproj-Qwen4-35B-A3B-F16.gguf
  dflash2/qwen4-dflash2-q8_0.gguf

  Muse-Glimmer-1.5-30B-IQ3_XXS.gguf
  mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf
  dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
```

2. Launch:

```powershell
.\xvi.exe --qwen             # Qwen4 35B A3B
.\xvi.exe --muse             # Muse Glimmer 1.5 30B
```

The launcher starts the server in the background, waits for the model, and opens `http://127.0.0.1:8090`. The API is on the same port (`/v1`).

```powershell
.\xvi.exe --qwen --nowebui    # don't open a browser
.\xvi.exe --qwen --no-draft   # disable DFlash speculative decoding
.\xvi.exe --status            # active model, context, port, PID
.\xvi.exe --stop              # unload the model and free VRAM
.\xvi.exe --help              # every option
```

### Launch variants

| File | Console | Model |
|---|---|---|
| `Launch-Qwen4.bat` | hidden | Qwen4 |
| `Launch-Qwen4-showcmd.bat` | visible with loading/prefill progress bar | Qwen4 |
| `Launch-Qwen4-nocmd.bat` | forced hidden | Qwen4 |
| `Launch-Glimmer-1.5.bat` | hidden | Muse |
| `Launch-Glimmer-1.5-showcmd.bat` | visible with loading/prefill progress bar | Muse |
| `Launch-Glimmer-1.5-nocmd.bat` | forced hidden | Muse |

All launchers forward extra arguments (e.g. `--port 8091 --ctx 16384 --restart`). Qwen4 defaults to a 16,384-token thinking budget with a 1.05 dry-loop penalty; pass `--reasoning-budget 0` or `--reasoning-budget N` per launch to override.

## Chat UI

![xvi chat UI](docs/webui.png)

![xvi API & Stats tab](docs/assets/stats-ui.png)

The header's model menu copies the API address and model ID. The **API & Stats** tab shows the endpoint and model ID with copy buttons, live prefill/decode speed, TTFT, the last request, averages since start, recent requests and a copyable `curl` example.

## Under the hood

![How xvi runs a request](docs/assets/pipeline.svg)

- `gfx1201`-specific kernels written in HIP C and shipped precompiled (`.hsaco`), no runtime compilation.
- **Qwen4:** BF16-pair F32 GEMM (`ie_gemm_f32_bf16_g12`), 128-row Q8R GEMM (`ie_gemm_q8r_t128`), 128x64 grouped expert GEMMs (`ie_gemm_rq_exp_*`), BF16 embeddings, QSA sparse long-context index (top-128), gfx12 HC upmix/norm fusion, VRAM-resident short-context KV fast path.
- **Muse:** uniform IQ3_XXS trunk with Saluki raw IQ3_XXS kernels, exact Q4_K embedding lookup (no Q8 copy), fused attention/norm graph with hoisted K/V LDS loads, raw activation requantization + `ie_gemm_ri_*` prefill, 8-token DFlash verify.
- Full 256K Q8 KV cache fits on both models; Qwen4 keeps its Engram/PLE table host-mapped.

## Details

- [Qwen4 guide](docs/qwen4-rdna4.md)
- [Muse Glimmer 1.5 guide](docs/muse-rdna4.md)
- [Server API](engine/SERVE.md)
- [Kernel controls](docs/kernel-controls.md): environment switches and rollback knobs
- [Build from source](engine/build-win.sh): needs Git Bash, MinGW gcc/g++, and the ROCm wheels in `.rocm-venv`

A standalone release bundle is built with `powershell -ExecutionPolicy Bypass -File scripts\make-release.ps1`.
