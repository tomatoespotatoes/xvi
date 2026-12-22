# rafer-rdna4

Run **Qwen4 35B A3B** and **Muse Glimmer 1.5 30B** on a Radeon RX 9070 or RX 9070 XT (16 GiB, `gfx1201`) under Windows 11. The native `rafer-rdna4.exe` launcher starts a background server with a 270,336-token Q8 context (the full 256K window plus verification room), auto-loads the matching `mmproj`, and opens the built-in chat page at [127.0.0.1:8090](http://127.0.0.1:8090/). The same port serves the OpenAI-compatible API under `/v1`. The chat page reports prefill, decode and cache statistics for each reply. Both models support text, image input through their matching `mmproj` files, and OpenAI-style tool calling (`tools`, `tool_calls`, `tool` results). Q8 KV context is verified to 256K tokens (262,144+) on both models.

No Python or other scripting runtime is used by the launcher, engine, or hot paths. The runtime is a native C11 launcher (`rafer-rdna4.exe`), C11 host engine (`ie-run.exe`, `ie-serve.exe`), and native `gfx1201` HIP kernels compiled to `.hsaco` code objects. Direct inference is reproducible with `ie-run.exe`.

## Supported models only

This checkout keeps exactly two model families:

| Model | Required files under `models/` | Role |
|---|---|---|
| **Qwen4 35B A3B** | `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf`, `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf`, `mmproj-Qwen4-35B-A3B-F16.gguf`, optional `dflash2/qwen4-dflash2-q8_0.gguf` | Dense/GDN/MoE hybrid with Engram/PLE, Q8 KV, QSA sparse long-context index and optional DFlash2 drafting |
| **Muse Glimmer 1.5 30B** | `Muse-Glimmer-1.5-30B-Uncensored-RCO-8700M-IQ2_XXS_RM.gguf`, `mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf`, `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf` | 52-layer dense model with Q8 KV and optional Q4_0 DFlash2 drafter `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf` |

Only RX 9070 / RX 9070 XT cards are supported. Other model families, weights, launchers, download paths and Python runner code have been removed from this checkout.

## Most recent measured performance

Measured on Windows 11, AMD RX 9070 XT 16 GiB, Ryzen 7 5700G and 32 GiB RAM. Prefill is a 1024-token prompt chunk through `ie-run.exe` with `IE_KV_Q8=1` (Saluki kernels on Muse, disabled for Qwen where they regress prefill; Qwen uses BF16 embeddings). Decode is the steady 128-step loop from the same binary. Code and prose are 256-token greedy server replies; the native launcher enables DFlash by default when the drafter file exists. DFlash versus `--no-draft` measurements are recorded in `status.txt` and the model guides.

| Model | Prefill | Decode | Code decode | Prose decode |
|---|---:|---:|---:|---:|
| **Muse Glimmer 1.5 30B** | **2,040 t/s** (1024 tokens in 502 ms) | **61.3 t/s** (16.32 ms/token) | **140.0 t/s** | **74.9 t/s** |
| **Qwen4 35B A3B** | **4,514 t/s** (1024 tokens in 227 ms) | **154.6 t/s** (6.47 ms/token) | **265.1 t/s** | **150.7 t/s** |

Both models passed a 256K-context Q8 recall test through the server: Qwen4 processed 264,670 tokens and Muse Glimmer processed 263,398 tokens, each returning the exact code placed near the start. Qwen4's server short benchmark also measured 3,870-3,886 tokens/s prefill for the 6,167-token review at a 270,336-token context budget.

The direct prefill path uses batched token embeddings, Saluki raw GEMM kernels, gfx12 HC upmix/RN fusion for Qwen4, and exact per-256 raw activation requantization on Muse. The direct Qwen4 embedding and HC kernels keep token-for-token parity against the baseline greedy run. The Muse fused prompt path also keeps identical greedy outputs.

## Quick start

From PowerShell at the repository root:

```powershell
.\rafer-rdna4.exe --fetch            # verify/download Muse weights, mmproj and drafter
.\rafer-rdna4.exe                    # interactive model prompt, then open chat
.\rafer-rdna4.exe --qwen             # Qwen4 35B A3B (mmproj + DFlash auto)
.\rafer-rdna4.exe --muse             # Muse Glimmer 1.5 30B (mmproj + DFlash auto)
.\rafer-rdna4.exe --qwen --nowebui   # do not open the browser automatically
.\rafer-rdna4.exe --qwen --no-draft  # disable DFlash speculative decoding
.\rafer-rdna4.exe --status            # active model, context, port and PID
.\rafer-rdna4.exe --stop              # release VRAM
```

If neither `--qwen` nor `--muse` is given, the executable asks which model to load. Two double-clickable launchers in the parent folder call the native executable:

- `Launch-Qwen4.bat` — `rafer-rdna4.exe --qwen %*`
- `Launch-Glimmer-1.5.bat` — `rafer-rdna4.exe --muse %*`

The launchers forward arguments such as `--port 8091 --ctx 16384 --nowebui --restart`. Defaults are 270,336 context, Q8 KV, chunk 512 (Qwen) / 1024 (Muse), and DFlash on whenever its drafter exists. `--help` lists every option. `rafer-rdna4.cmd` remains as a thin shim for old commands.

A standalone release bundle is built by `powershell -ExecutionPolicy Bypass -File scripts\make-release.ps1`; it contains `rafer-rdna4.exe`, `engine\build\ie-serve.exe`, the three used `.hsaco` files, `engine\web\index.html`, docs and the minimal `runtime\` DLLs (`amdhip64_7.dll`, `rocm_kpack.dll`, `hipInfo.exe`). Put the model files in `models\` as listed above; Qwen4 files must be supplied manually, while `--fetch` downloads and SHA-256 verifies the Muse weights, drafter and mmproj.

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

The launcher sets `IE_KV_Q8=1`. Muse loads `IE_SALUKI_KERNELS`; Qwen4 intentionally leaves Saluki off because its raw IQ4/IQ2 MoE path is faster without the prefill kernel. For direct `ie-run.exe` benchmarking, set `IE_KV_Q8=1` explicitly and set `IE_SALUKI_KERNELS` only for Muse; see `docs/muse-rdna4.md`, `docs/qwen4-rdna4.md` and `docs/kernel-controls.md`.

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
