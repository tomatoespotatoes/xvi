# Resident inference on the RX 9070 XT

The guarded Windows launcher requests **270,336 tokens** for Qwen4 and Muse. That allows 262,144 input tokens plus 8,192 positions for formatting, generation and speculative verification. Automatic mode tries direct decoding if DFlash cannot fit the full window. If neither fits, the launcher stops. Only an explicit `--ctx N` changes the requested window.

Qwen4 uses Swift IQ2_XXS weights, Q4 KV and native QSA above 65,536 tokens. Guarded windows of 65,536 tokens or fewer use GSQ-RCO IQ2_S with Q8 KV. Muse uses IQ3_XXS with Q4 KV by default. See the [Windows VRAM policy](glimmer-vram-policy.md) for download commands and memory limits.

## Validate 256K input

With one guarded server running, use `python scripts\bench_256k.py --out logs\256k.json`. The script selects an inventory size from `GET /v1/models`, changes the first user tokens and places a randomized code near the beginning. It checks the exact answer and requires at least 262,144 fresh prompt tokens after subtracting the server's cached count. The report includes server timings, time to first visible text and `/stats` VRAM samples before, during and after inference. A disabled or failing guard invalidates the run. Passing this probe establishes recall for that inventory only.

## Full-window checks on the RX 9070 XT

Both models used a 270,336-token window, Q4 KV, direct decoding and the original vision projectors. Each test placed a randomized code near the beginning of an inventory and requested it at the end. Both prompts had zero cached tokens and returned the exact code. The [timings and Windows memory samples](resident-256k-results.json) cover one run per model. These are measurements on one Windows desktop with 16 GiB of VRAM and 32 GiB of RAM.

| Target | Chunk | Input tokens | Prefill time | Input tokens/s | Peak dedicated GiB | Guard checks passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4 Swift IQ2_XXS | 512 | 264,679 | 65.0 s | 4,072 | 13.00 | 14/14 |
| Muse IQ3_XXS | 2,048 | 266,202 | 216.4 s | 1,230 | 12.56 | 45/45 |

The recall answers were just seven and five tokens. For longer generation, three rounds of `scripts/bench_residency.py` with 256-token limits gave median code and prose rates of 146.5 and 145.0 tokens/s for Qwen4, and 50.4 and 50.4 tokens/s for Muse. These were short prompts with the full cache allocated. The two tests measure different workloads.

An earlier Swift run with two 825 MiB KV allocations processed 264,679 tokens at 709 tokens/s. During that run the process reported about 825 MiB more shared GPU memory than the DXGI nonlocal charge. Fixed per-layer allocations, fewer host checkpoints and the additional process checks eliminated that discrepancy in the final runs. Desktop load also varied. An earlier direct Muse run with chunk 1,024 reached 1,207 input tokens/s. These comparisons include changes outside the kernels.

The launcher reserves 640 MiB of headroom for direct batches of 512 or fewer tokens, and 928 MiB otherwise. It tries to keep the full context and refuses a launch if no profile fits. After long idle periods Windows can trim a process even with ample budget. The server periodically reads a byte from each tracked device allocation when idle and the budget permits, and rechecks process counters. If the working set fails the live checks, the server blocks inference. Windows retains control of physical page placement.

## Historical measurements with automatic context sizing

On this Windows machine, the earlier guarded Qwen4 profile used **0.10 GiB of nonlocal GPU memory** after a 32,623-token prompt. Its predecessor used **3.78 GiB**. At that time the launcher could shrink the window to fit the available VRAM.

Windows, Radeon RX 9070 XT with 16 GiB, Ryzen 7 5700G and 32 GiB of system RAM. Measurements were taken on December 25, 2026. Each row gives the median of three rounds at temperature zero with DFlash2 and the bundled GGUFs. Rates are tokens per second. TTFT is server time to first token for the recall prompt. The last two columns are process memory sampled by DXGI after the text workload.

| Profile | Context | Chunk | Code decode | Prose decode | Recall prefill | Recall TTFT | Local GiB | Nonlocal GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4 Q8 KV, previous launcher (`6d1c15e`) | 270,336 | 1,024 | 210.7 | 146.1 | 4,053 | 8.046 s | 12.66 | 3.78 |
| Qwen4 Q8 KV, guarded | 32,768 | 512 | 239.6 | 150.1 | 4,219 | 7.730 s | 13.43 | 0.10 |
| Qwen4 Q8 KV, guarded | 36,864 | 512 | 241.4 | 150.1 | 4,218 | 7.732 s | 13.42 | 0.10 |
| Muse Q4 KV, guarded | 94,208 | 512 | 145.1 | 76.2 | 1,759 | 5.760 s | 13.47 | 0.09 |

Each round alternated a code request, a prose request and an inventory with a different first line and answer. The short requests allowed 256 output tokens. The inventory had 32,623 tokens for Qwen4 and 10,280 for Muse. Every run returned its expected code exactly. At most 16 Qwen4 or 149 Muse template tokens were reused for recall. This checks a specific retrieval task. It does not establish general answer quality or exact output parity. Desktop activity, OS file caching and speculative acceptance affect the rates. These are end-to-end profile comparisons with different memory layouts and context limits.

The two guarded Qwen4 launches selected different windows as desktop usage changed. Both passed all three recall checks. The 32,768-token profile reduced time to first token by 316 ms on this workload. Short replies to the code and prose prompts improved by 13.7% and 2.7%, respectively, in median decode throughput.

## How the guard works

- The Windows launcher checks free dedicated memory. It disables layer and embedding offload, preallocates the full KV cache and prepares the Qwen4 sparse index up front. The native Qwen4 index top-k remains 2,048.
- Qwen4 uses 8 MiB weight slabs and, with DFlash enabled, a 32,768-token proposal shortlist. The target still verifies with the full vocabulary. A graph index replaces repeated searches for the last use of intermediate buffers.
- Windows batches lookup hints for both prompt rows and speculative branches. The GPU path alternates two pinned staging buffers when available. Direct decoding uses 64-bit device addresses for its prefetch queue.
- The server compares live HIP allocations to the Windows local memory budget. It checks large uploads, warmup, inference and extra image scratch. An oversized request can return `vram_pressure`. A refused replacement is checked before unloading the current server when its memory data is available.

Windows still controls physical eviction. The [live guard](../engine/SERVE.md#vram-diagnostics) samples aggregate usage and cannot prove that every page stayed resident between checks. Qwen4's separate 10.73 GiB Engram table remains mapped in system memory. It cannot fit alongside the active transformer on this card. Transfers, checkpoints and image processing also use host memory.

## Run the current profiles

Run one model at a time from the repository root. Use `bench_residency.py` for repeated shorter workloads and `bench_256k.py` for the full input test.

```powershell
.\xvi.exe --qwen --fetch
.\xvi.exe --qwen --nowebui
.\xvi.exe --status
python scripts\bench_256k.py --out logs\qwen-256k.json
python scripts\bench_residency.py --records 1550 --tokens 256 --out logs\qwen-resident.json
python scripts\check_xvi.py --cancel --vision docs\logo.png
.\xvi.exe --stop

.\xvi.exe --muse --fetch
.\xvi.exe --muse --nowebui
python scripts\bench_256k.py --out logs\muse-256k.json
python scripts\bench_residency.py --records 720 --tokens 256 --out logs\muse-resident.json
python scripts\check_xvi.py --cancel --sampled --vision docs\logo.png
.\xvi.exe --stop
```

The historical launcher at `6d1c15e` predates the `vram` object in `/stats`. Its memory figures came from the final `IE_VRAM_TRACE=1` log samples. Only the shorter `bench_residency.py` supports that earlier server. The current `--allow-vram-paging` flag bypasses the checks and returns Qwen4 to the RCO Q8 KV path with optional host staging.
