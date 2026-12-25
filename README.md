# xvi

> I'm improving this right now. Muse performance still needs work, and I am testing how fast Qwen can run without a big quality loss.

Based on [SaloQT/rdna4-amd-infer](https://github.com/SaloQT/rdna4-amd-infer).

![xvi](docs/assets/banner.svg)

![RX 9070 XT](docs/assets/badge-gpu.svg) ![256K context](docs/assets/badge-context.svg) ![vision, tools, DFlash](docs/assets/badge-modes.svg) ![native C11, no Python](docs/assets/badge-runtime.svg)

Native Windows inference engine for **Qwen4 35B A3B** and **Muse Glimmer 1.5 30B** on the Radeon RX 9070 / RX 9070 XT (16 GiB, `gfx1201`). One C11 launcher, one C11 server and hand-tuned `gfx1201` HIP kernels. No Python, no framework, no cloud.

## Performance

### xvi vs. other engines on a single RX 9070 XT

![Peak decode comparisons for xvi, SmallTide, Magnitude, Radiance, Strata, TabbyAPI and vLLM](docs/assets/engine-speed-comparison.svg)

Reported single-stream results as of December 25, 2026. These are best observed runs from the sources below, **not** results on a shared prompt or a quality ranking. Decode and prompt prefill are separate tests; a configured context window is not the prompt length.

| Model | Engine / platform | Best reported decode | Prefill sample | Source / test note |
|---|---|---:|---:|---|
| Qwen4 35B A3B | **xvi / Windows** | **138.4 tok/s code** | **3,580 tok/s at 15,271 tokens** | [xvi raw runs](docs/practical-workloads-2026-12-25.json), [prefill](docs/benchmarks-2026-12-25.md); 687-token output, IQ2_S + DFlash2 |
| Qwen4 35B A3B | SmallTide / Windows | 158.7 tok/s code | 712 tok/s | [Run It Local test](https://www.youtube.com/watch?v=f_KWVr4-Zb8); NVFP4 + DFlash2 |
| Qwen4 35B A3B | Magnitude / Windows | 135.5 tok/s code | 1,395 tok/s | [Decode test](https://www.youtube.com/watch?v=K6jId-c5k0k) and [separate prefill run](https://www.youtube.com/watch?v=f_KWVr4-Zb8); IQ2_S + DFlash2 |
| Qwen4 35B A3B | Strata v0.2.30 PR / Linux ROCm | 288.9 tok/s peak, 211.0 average | 5,978.6 tok/s at 16K | [First-hand community report, Dec 13](https://llamaperf.com/?family=3003&gpu=208&reports=all&sort=fastest-pp); UD-IQ3_XXS + DFlash2, 96 GB DDR5 |
| Qwen4 35B A3B | Radiance v2.10.1 EXP-v4 / ROCm | 943.1 tok/s peak, 657.1 average | 11,818.3 tok/s | [First-hand community report, Dec 17](https://llamaperf.com/?gpu=208&reports=all&sort=fastest); tuned MX3.2 + DFlash2, not a Windows release comparison |
| Muse Glimmer 1.5 30B | **xvi / Windows** | **156.9 tok/s code** | **1,885 tok/s at 15,442 tokens** | [xvi benchmarks](docs/benchmarks-2026-12-25.md); code used DFlash2 + Q4 KV and a 96-token cap, prefill used direct mode |
| Muse Glimmer 1.5 30B | TabbyAPI + ExLlamaV3 / Linux ROCm | 155.2 tok/s best code run, 133.7 mean | 2,133.3 tok/s at 32K | [First-hand measurements](https://github.com/parth-thakre/exl3-rdna4-recipes/blob/main/notes/measurements.md); 3.0 bpw, low reasoning for code; separate needle prompt hit 166.0 decode |
| Muse Glimmer 1.5 30B | vLLM + ExLlamaV3 / Linux ROCm | 115.8 tok/s code; 191.4 math | ≈1,600 tok/s at 19K | [First-hand measurements](https://github.com/Luke458/exl3-vllm-rdna4/blob/main/docs/models/muse-glimmer.md); tuned EXL3 + DFlash2; variant uses Unbound weights |

### xvi workload measurements

![Measured xvi benchmarks](docs/assets/benchmarks.svg)

Tests ran on Windows 11 with one RX 9070 XT (16 GiB), Ryzen 7 5700G and 32 GiB DDR4. Decode numbers are from completed practical prompts unless marked capped; these are individual runs, not peak or median rates. Visible TTFT is time until the first streamed answer text.

| Model and workload | Decode | Prefill | Visible TTFT |
|---|---:|---:|---:|
| Qwen4, code, fixed DFlash | 104.6 t/s | — | 219 ms |
| Qwen4, prose, fixed DFlash | 58.5 t/s | — | 343 ms |
| Qwen4, 30,562-token recall | — | 3,282 t/s | 9.328 s |
| Muse, prose with DFlash | 62.6 t/s | — | 236 ms |
| Muse, prose direct (hit output cap) | 42.9 t/s | — | 484 ms |
| Muse, 20,534-token recall direct | — | 1,621 t/s | 12.671 s |
| Qwen4, 508,312-token experimental recall | 50.3 t/s | 1,592 t/s | 314.125 s |

Qwen returned all three recall codes at 508,312 input tokens. This is not a 512K quality certification or the release default. Both models default to a 270,336-token total window; Muse falls back to direct decode when Windows reports too little VRAM for DFlash.

[Latest measurements](docs/rx9070xt-targets-2026-12-25.md) · [Practical workloads](docs/practical-workloads-2026-12-25.md) · [Muse VRAM policy](docs/glimmer-vram-policy.md)

### What changes when history is cached?

![Qwen expanded prompt versus an edited follow-up with almost all history cached](docs/assets/context-reuse.svg)

This is one experimental Qwen session using a 532,480-token window and seven host-backed Q8 attention layers, not a recommended release configuration. The expanded 151,222-token prompt reused 92,398 tokens; editing only the last question reused 151,088. Both answered their requested recall codes. The two requests did different amounts of work, so this illustrates reuse rather than a kernel speedup.

## Quick start

Muse checks available dedicated VRAM for both direct and DFlash launches. On the tested Q4 profile, the startup estimates are **11.53 GiB direct** and **13.78 GiB with DFlash**. Even an explicit draft mode must fit; use `--allow-vram-paging` only to accept that risk. This is a startup check, not runtime VRAM management.

Get the [latest Windows x64 release](https://github.com/tomatoespotatoes/xvi/releases/latest) and extract it first. Model weights are not included.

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

The launcher starts the server in the background and opens the live loading page at `http://127.0.0.1:8090`. The API is on the same port (`/v1`).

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

![xvi showing live model startup](docs/assets/loading-progress.png)

![xvi chat UI](docs/webui.png)

![Example of the xvi API & Stats tab](docs/assets/stats-ui.png)

The loading screen is a real GPU warmup capture. The chat and stats views show an experimental Qwen run; their context setting is not the release default.

The header's model menu copies the API address and model ID. The **API & Stats** tab shows the endpoint and model ID with copy buttons, live prefill/decode speed, TTFT, the last request, averages since start, recent requests and a copyable `curl` example.

## Under the hood

![How xvi runs a request](docs/assets/pipeline.svg)

- `gfx1201`-specific kernels written in HIP C and shipped precompiled (`.hsaco`), no runtime compilation.
- **Qwen4:** BF16-pair F32 GEMM (`ie_gemm_f32_bf16_g12`), 128-row Q8R GEMM (`ie_gemm_q8r_t128`), 128x64 grouped expert GEMMs (`ie_gemm_rq_exp_*`), BF16 embeddings, QSA sparse long-context index (model-native top-k by default; optional override), gfx12 HC upmix/norm fusion, VRAM-resident short-context KV fast path.
- **Muse:** uniform IQ3_XXS trunk with Saluki raw IQ3_XXS kernels, exact Q4_K embedding lookup (no Q8 copy), fused attention/norm graph with hoisted K/V LDS loads, raw activation requantization + `ie_gemm_ri_*` prefill, 8-token DFlash verify.
- The default 270,336-token window includes prompt and output. Qwen4 uses Q8 KV and can move long-context KV to pinned host RAM; Muse uses Q4 KV and available VRAM determines whether drafting is admitted.

## Details

- [Qwen4 guide](docs/qwen4-rdna4.md)
- [Muse Glimmer 1.5 guide](docs/muse-rdna4.md)
- [Server API](engine/SERVE.md)
- [Kernel controls](docs/kernel-controls.md): environment switches and rollback knobs
- [Build from source](engine/build-win.sh): needs Git Bash, MinGW gcc/g++, and the ROCm wheels in `.rocm-venv`

A standalone release bundle is built with `powershell -ExecutionPolicy Bypass -File scripts\make-release.ps1`.
