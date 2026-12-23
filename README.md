# xvi

![xvi](docs/assets/banner.svg)

![RX 9070 XT](docs/assets/badge-gpu.svg) ![256K Q8 context](docs/assets/badge-context.svg) ![vision, tools, DFlash](docs/assets/badge-modes.svg) ![native C11, no Python](docs/assets/badge-runtime.svg)

Native Windows inference engine for **Qwen4 35B A3B** and **Muse Glimmer 1.5 30B** on the Radeon RX 9070 / RX 9070 XT (16 GiB, `gfx1201`). One C11 launcher, one C11 server and hand-tuned `gfx1201` HIP kernels. No Python, no framework, no cloud.

## Performance

Measured on one RX 9070 XT 16 GiB, Windows 11, Ryzen 7 5700G, 32 GiB RAM, at launcher defaults (256K Q8 context, `mmproj`, vision, DFlash on, chunk 4096 Qwen / 1024 Muse):

![Benchmarks](docs/assets/benchmarks.svg)

| Model | Prefill (16K prompt) | Decode, code (256 tok) | Decode, prose (256 tok) |
|---|---:|---:|---:|
| **Qwen4 35B A3B** | **~6,500 t/s** (6,393-6,808 across 6 warm runs; median 6,517 t/s, 2.51 s) | **245-258 t/s** (DFlash) | **113-139 t/s** (DFlash) |
| **Muse Glimmer 1.5 30B** | **~1,950 t/s** (1,945-1,966; 8.42 s) | **145-154 t/s** (DFlash) | **77-87 t/s** (DFlash) |

- Decode without DFlash: Qwen **~152 t/s**, Muse **~50 t/s**.
- 256K Q8 recall (264,670 / 266,198-token prompts): exact `LARCH-7815` on both models. Qwen prefill **4,913 t/s**, Muse same-path run previously **882 t/s** (about 5 min prompt at full 256K).
- Numbers are run-to-run ranges across repeated runs on the same machine; prefill varies about 3% with GPU temperature and clock.
- Full 256K context (270,336-token Q8 KV) on both models, built-in chat UI and OpenAI-compatible API at `http://127.0.0.1:8090` (`/v1/chat/completions`, streaming, tools), vision via the matching `mmproj`, tool calling, and DFlash speculative decoding on by default.
- Starts in the background from a double-click, and `--stop` unloads the model and frees VRAM.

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

## Under the hood

![How xvi runs a request](docs/assets/pipeline.svg)

- `gfx1201`-specific kernels written in HIP C and shipped precompiled (`.hsaco`), no runtime compilation.
- **Qwen4:** BF16-pair F32 GEMM (`ie_gemm_f32_bf16_g12`), 128-row Q8R GEMM (`ie_gemm_q8r_t128`), 128x64 grouped expert GEMMs (`ie_gemm_rq_exp_*`), BF16 embeddings, QSA sparse long-context index (top-128), gfx12 HC upmix/norm fusion, VRAM-resident short-context KV fast path.
- **Muse:** uniform IQ3_XXS trunk with Saluki raw IQ3_XXS kernels, exact Q4_K embedding lookup (no Q8 copy), fused attention/norm graph, raw activation requantization + `ie_gemm_ri_*` prefill, 8-token DFlash verify.
- Full 256K Q8 KV cache fits on both models; Qwen4 keeps its Engram/PLE table host-mapped.

## Details

- [Qwen4 guide](docs/qwen4-rdna4.md)
- [Muse Glimmer 1.5 guide](docs/muse-rdna4.md)
- [Server API](engine/SERVE.md)
- [Kernel controls](docs/kernel-controls.md): environment switches and rollback knobs
- [Build from source](engine/build-win.sh): needs Git Bash, MinGW gcc/g++, and the ROCm wheels in `.rocm-venv`

A standalone release bundle is built with `powershell -ExecutionPolicy Bypass -File scripts\make-release.ps1`.
