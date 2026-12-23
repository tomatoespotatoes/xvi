# rafer-rdna4

Native Windows inference for **Qwen4 35B A3B** and **Muse Glimmer 1.5 30B** on the second-gen Radeon RX 9070 / RX 9070 XT (16 GiB, `gfx1201`).

- **Full 256K context** (270,336-token Q8 KV) on both models, verified to recall exact facts near the start of a 264K-token prompt.
- **Built-in chat UI + OpenAI-compatible API** at `http://127.0.0.1:8090` (`/v1/chat/completions`, streaming, tools).
- **Vision** (image input via the matching `mmproj`), **tool calling**, and **DFlash speculative decoding** on by default.
- **No Python.** One native C11 launcher, C11 host engine and hand-tuned `gfx1201` HIP kernels (`.hsaco`).

![Built-in chat UI](docs/webui.png)

## Performance

RX 9070 XT 16 GiB, Windows 11, Ryzen 7 5700G, 32 GiB RAM, launcher defaults (256K Q8 context, `mmproj`, DFlash on, chunk 4096 Qwen / 1024 Muse):

| Model | Prefill (16K prompt) | Decode, code (256 tok) | Decode, prose (256 tok) |
|---|---:|---:|---:|
| **Qwen4 35B A3B** | **~6,000 t/s** (5,951-6,298; 2.72 s) | **245-258 t/s** (DFlash) | **113-139 t/s** (DFlash) |
| **Muse Glimmer 1.5 30B** | **~1,950 t/s** (1,945-1,966; 8.42 s) | **145-154 t/s** (DFlash) | **77-87 t/s** (DFlash) |

- Decode without DFlash: Qwen **~152 t/s**, Muse **~50 t/s**.
- 256K Q8 recall (264,670 / 266,198-token prompts): exact `LARCH-7815` on both models. Qwen prefill **4,913 t/s**, Muse same-path run previously **882 t/s** (~5 min prompt at full 256K).
- Numbers are run-to-run ranges across repeated runs on the same machine; prefill varies ±3% with GPU temperature/clock.

## Quick start

1. Get the model files into `models/`. `.\rafer-rdna4.exe --fetch` downloads and SHA-256 verifies the Muse Glimmer files automatically; Qwen4 files must be placed manually:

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

2. Double-click one of the launchers, or from PowerShell:

```powershell
.\rafer-rdna4.exe --fetch         # download + verify Muse files (one time)
.\rafer-rdna4.exe --qwen          # Qwen4 35B A3B
.\rafer-rdna4.exe --muse          # Muse Glimmer 1.5 30B
```

The launcher starts the server in the background, waits for the model, and opens `http://127.0.0.1:8090`. The API is on the same port (`/v1`).

```powershell
.\rafer-rdna4.exe --qwen --nowebui    # don't open a browser
.\rafer-rdna4.exe --qwen --no-draft   # disable DFlash speculative decoding
.\rafer-rdna4.exe --status            # active model, context, port, PID
.\rafer-rdna4.exe --stop              # unload the model and free VRAM
.\rafer-rdna4.exe --help              # every option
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

## What makes it fast

- `gfx1201`-specific kernels written in HIP C and shipped precompiled (`.hsaco`), no runtime compilation.
- **Qwen4:** BF16-pair F32 GEMM (`ie_gemm_f32_bf16_g12`), 128-row Q8R GEMM (`ie_gemm_q8r_t128`), 128x64 grouped expert GEMMs (`ie_gemm_rq_exp_*`), BF16 embeddings, QSA sparse long-context index (top-128), gfx12 HC upmix/norm fusion, VRAM-resident short-context KV fast path.
- **Muse:** uniform IQ3_XXS trunk with Saluki raw IQ3_XXS kernels, exact Q4_K embedding lookup (no Q8 copy), fused attention/norm graph, raw activation requantization + `ie_gemm_ri_*` prefill, 8-token DFlash verify.
- Full 256K Q8 KV cache fits on both models; Qwen4 keeps its Engram/PLE table host-mapped.

## Details

- [Qwen4 guide](docs/qwen4-rdna4.md)
- [Muse Glimmer 1.5 guide](docs/muse-rdna4.md)
- [Server API](engine/SERVE.md)
- [Kernel controls](docs/kernel-controls.md) — environment switches and rollback knobs
- [Build from source](engine/build-win.sh) — needs Git Bash, MinGW gcc/g++, and the ROCm wheels in `.rocm-venv`

A standalone release bundle is built with `powershell -ExecutionPolicy Bypass -File scripts\make-release.ps1`.

## Credit

Base C11 runtime, verified core (`engine/core/ie_core.h`), base `gfx1201` kernels and `ie-serve` architecture come from Han Wang's [hanw/amd.c](https://github.com/hanw/amd.c). Upstream has no `LICENSE` file, so this repository does not apply a separate open-source license over that code; if upstream adds a license or asks for changes, this repo will follow.
