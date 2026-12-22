# rafer-rdna4

Run **Qwen4 35B A3B** and **Muse Glimmer 1.5 30B** on a Radeon RX 9070 XT (16 GiB, `gfx1201`) under Windows 11. The local launcher starts a background server and opens the built-in chat page at [127.0.0.1:8090](http://127.0.0.1:8090/). The same port serves the OpenAI-compatible API under `/v1`. The chat page reports prefill, decode and cache statistics for each reply. Both models support text and image input through their matching `mmproj` files.

No Python or other scripting runtime is used by the engine or its hot paths. The runtime is a C11 host engine (`ie-run.exe` and `ie-serve.exe`) with native `gfx1201` HIP kernels compiled to `.hsaco` code objects. Direct inference is reproducible with `ie-run.exe`.

## Supported models only

This checkout keeps exactly two model families:

| Model | Required files under `models/` | Role |
|---|---|---|
| **Qwen4 35B A3B** | `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf`, `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf`, `mmproj-Qwen4-35B-A3B-F16.gguf` | Dense/GDN/MoE hybrid with Engram/PLE, Q8 KV, QSA sparse long-context index and optional DFlash2 drafting |
| **Muse Glimmer 1.5 30B** | `Muse-Glimmer-1.5-30B-Uncensored-RCO-8700M-IQ2_XXS_RM.gguf`, `mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf` | 52-layer dense model with Q8 KV and optional Q4_0 DFlash2 drafter `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf` |

Other model families, weights, launchers and download paths have been removed from this checkout.

## Most recent measured performance

Measured on Windows 11, AMD RX 9070 XT 16 GiB, Ryzen 7 5700G and 32 GiB RAM. Prefill is a 1024-token prompt chunk through `ie-run.exe` with `IE_KV_Q8=1` and `IE_SALUKI_KERNELS` set. Decode is the steady 128-step loop from the same binary. Code and prose are 256-token greedy server replies with DFlash enabled.

| Model | Prefill | Decode | Code decode | Prose decode |
|---|---:|---:|---:|---:|
| **Muse Glimmer 1.5 30B** | **1,811 t/s** (1024 tokens in 565 ms) | **54.5 t/s** (18.35 ms/token) | **128.3 t/s** | **67.4 t/s** |
| **Qwen4 35B A3B** | **4,170 t/s** (1024 tokens in 244 ms) | **137 t/s** (7.30 ms/token) | **206.8 t/s** | **143.7 t/s** |

The direct prefill path uses batched token embeddings, Saluki raw GEMM kernels, gfx12 HC upmix/RN fusion for Qwen4, and exact per-256 raw activation requantization on Muse. The direct Qwen4 embedding and HC kernels keep token-for-token parity against the baseline greedy run. The Muse fused prompt path also keeps identical greedy outputs.

## Quick start

From PowerShell at the repository root:

```powershell
.\rafer-rdna4.cmd fetch        # verify/download Muse weights, mmproj and drafter
.\rafer-rdna4.cmd              # open chat, starting Muse when idle
.\rafer-rdna4.cmd qwen         # switch to Qwen4 (uses its mmproj automatically)
.\rafer-rdna4.cmd muse         # switch back to Muse
.\rafer-rdna4.cmd status       # active model, context, port and PID
.\rafer-rdna4.cmd bench        # code/prose timing on the loaded model
.\rafer-rdna4.cmd stop         # release VRAM
```

From the parent folder, two double-clickable launchers open either model directly:

- `Launch-Qwen4.bat` — starts/opens Qwen4 on the launcher's default port
- `Launch-Glimmer-1.5.bat` — starts/opens Muse Glimmer 1.5 on the launcher's default port

The launchers accept the same optional switches as `rafer-rdna4.cmd`, for example `-Port 8091 -Ctx 4096 -Restart`.

## Build

A fresh Windows build needs Git Bash, MinGW `gcc`/`g++`, and user-space ROCm wheels in `.rocm-venv`. The canonical build and CPU half of the test suite are:

```bash
cd rdna4-amd-infer
export PATH="$PWD/.rocm-venv/Scripts:$PATH"
OPENBLAS_NUM_THREADS=1 sh engine/build-win.sh test
```

The build produces the `gfx1201` code objects used by the launcher:

- `engine/build/ie_kernels_q8.hsaco` — Q8 KV kernels, including the batched embeddings, fused vectors and gfx12 HC upmix kernels
- `engine/build/ie_saluki_kernels.hsaco` — Saluki raw IQ/K prefill and verify kernels
- `engine/build/ie_vision_kernels.hsaco` — Qwen4 and Muse image encoders
- `engine/build/ie-serve.exe` and `engine/build/ie-run.exe`

The launcher sets `IE_KV_Q8=1` and points `IE_SALUKI_KERNELS` at the built code object. For direct `ie-run.exe` benchmarking, set both variables explicitly; see `docs/muse-rdna4.md` and `docs/qwen4-rdna4.md` for exact commands.

## Vision support

Both supported families accept images end to end through the server and `ie-run.exe --mmproj ... --image ...`:

- **Qwen4 35B A3B** uses the Qwen3-VL style merger with the F16 `mmproj-Qwen4-35B-A3B-F16.gguf` file and the model's image-pad tokens.
- **Muse Glimmer 1.5** uses the Llama vision tower with window-permuted 2D RoPE, exact erf GELU and a 3-layer channel-outer projector, loaded from `mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf`.

The server loads each `mmproj` when it is present in `models/`; no API key or external service is required. Images stay on the local loopback server.

## Where to look next

- [Muse Glimmer 1.5 guide](docs/muse-rdna4.md) — weights, launcher, vision checks, measurements and memory map
- [Qwen4 guide](docs/qwen4-rdna4.md) — split GGUF layout, DFlash2, QSA sparse attention, vision checks and memory map
- [Server API](engine/SERVE.md) — endpoints, streaming, tool calls, cache and environment controls
- [Kernel controls](docs/kernel-controls.md) — rollback switches and environment knobs

## Credit

The base C11 runtime, verified core (`engine/core/ie_core.h`), base `gfx1201` kernels and `ie-serve` architecture come from Han Wang's [hanw/amd.c](https://github.com/hanw/amd.c). Upstream has no `LICENSE` file, so this repository does not apply a separate open-source license over that code. If upstream adds a license or asks for changes or removal, this repo will follow. `engine/src/iq3s_grid.h` carries ggml's MIT header.

The Muse projector/image path and the Qwen4/Muse `mmproj` integration use the standard GGUFs' existing vision tensor layouts and do not require Python at runtime.
