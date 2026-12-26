# Resident inference on the RX 9070 XT

On this Windows machine, the guarded Qwen4 profile used **0.10 GiB of nonlocal GPU memory** after a 32,623-token prompt. The previous launcher used **3.78 GiB**. The tradeoff is a smaller context. The engine reserves the whole live KV cache on the GPU at launch, so the selected window depends on other applications.

## Measurements

Windows, Radeon RX 9070 XT with 16 GiB, Ryzen 7 5700G and 32 GiB of system RAM. Measurements were taken on December 25, 2026. Each row gives the median of three rounds at temperature zero with DFlash2 and the bundled GGUFs. Rates are tokens per second. TTFT is server time to first token for the recall prompt. The last two columns are process memory sampled by DXGI after the text workload.

| Profile | Context | Chunk | Code decode | Prose decode | Recall prefill | Recall TTFT | Local GiB | Nonlocal GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4 Q8 KV, previous launcher (`6d1c15e`) | 270,336 | 1,024 | 210.7 | 146.1 | 4,053 | 8.046 s | 12.66 | 3.78 |
| Qwen4 Q8 KV, guarded | 32,768 | 512 | 239.6 | 150.1 | 4,219 | 7.730 s | 13.43 | 0.10 |
| Qwen4 Q8 KV, guarded | 36,864 | 512 | 241.4 | 150.1 | 4,218 | 7.732 s | 13.42 | 0.10 |
| Muse Q4 KV, guarded | 94,208 | 512 | 145.1 | 76.2 | 1,759 | 5.760 s | 13.47 | 0.09 |

Each round alternated a code request, a prose request and an inventory with a different first line and answer. The short requests allowed 256 output tokens. The inventory had 32,623 tokens for Qwen4 and 10,280 for Muse. Every run returned its expected code exactly. At most 16 Qwen4 or 149 Muse template tokens were reused for recall. This checks a specific retrieval task. It does not establish general answer quality or exact output parity. Desktop activity, OS file caching and speculative acceptance affect the rates. These are end-to-end profile comparisons with different memory layouts and context limits.

The two guarded Qwen4 launches selected different windows as desktop usage changed. Both passed all three recall checks. The 32,768-token profile reduced time to first token by 316 ms on this workload. Short replies to the code and prose prompts improved by 13.7% and 2.7%, respectively, in median decode throughput.

## What changed

- The Windows launcher [sizes each profile](glimmer-vram-policy.md) using free dedicated memory. It disables layer and embedding offload, preallocates the full KV cache and prepares the Qwen4 sparse index up front. The native Qwen4 index top-k remains 2,048.
- Qwen4 uses smaller weight slabs and a 32,768-token proposal shortlist. The target still verifies with the full vocabulary. A graph index replaces repeated searches for the last use of intermediate buffers.
- Windows batches lookup hints for both prompt rows and speculative branches. The GPU path alternates two pinned staging buffers when available. Direct decoding uses 64-bit device addresses for its prefetch queue.
- The server compares live HIP allocations to the Windows local memory budget. It checks large uploads, warmup, inference and extra image scratch. An oversized request can return `vram_pressure`. A refused replacement is checked before unloading the current server when its memory data is available.

Windows still controls physical eviction. The [live guard](../engine/SERVE.md#vram-diagnostics) samples aggregate usage and cannot prove that every page stayed resident between checks. Qwen4's separate 10.73 GiB Engram table remains mapped in system memory. It cannot fit alongside the active transformer on this card. Transfers, checkpoints and image processing also use host memory.

## Reproduce

Run one model at a time from the repository root. Choose a smaller `--records` count if the selected context is too small for the inventory and answer.

```powershell
.\xvi.exe --qwen --nowebui
.\xvi.exe --status
python scripts\bench_residency.py --records 1550 --tokens 256 --out logs\qwen-resident.json
python scripts\check_xvi.py --cancel --vision docs\logo.png
.\xvi.exe --stop

.\xvi.exe --muse --nowebui
python scripts\bench_residency.py --records 720 --tokens 256 --out logs\muse-resident.json
python scripts\check_xvi.py --cancel --sampled --vision docs\logo.png
.\xvi.exe --stop
```

The previous launcher predates the `vram` object in `/stats`. Its memory figures came from the final `IE_VRAM_TRACE=1` log samples. The benchmark also works against that earlier server. The current `--allow-vram-paging` flag restores the old launch policy and bypasses the checks while retaining the newer backend code.
