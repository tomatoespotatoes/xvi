# Windows VRAM policy for Qwen4 and Muse

`xvi.exe` and the batch launchers request **270,336 total tokens** by default for either model. That leaves 8,192 positions beyond a 262,144-token input for chat formatting, generation and draft verification. The launcher keeps this window even if it has to disable DFlash. To request a smaller window, pass `--ctx N` explicitly.

Use `--dry-run` to preview the decision without loading weights. When a managed server already occupies the port, the launcher checks whether a replacement could fit after reclaiming its reported local memory. The final estimate uses a fresh sample after shutdown. A compatible running server keeps its settings. Use `--restart` to apply changed options.

| Managed Windows profile | Target weights | Live KV | Download command |
|---|---|---|---|
| Qwen4 above 65,536 tokens, including the default | Swift IQ2_XXS | Q4 on GPU | `.\xvi.exe --qwen --fetch` |
| Qwen4 up to 65,536 tokens | GSQ-RCO IQ2_S | Q8 on GPU | `.\xvi.exe --qwen --ctx 32768 --fetch` |
| Muse at any supported window | IQ3_XXS | Q4 on GPU by default | `.\xvi.exe --muse --fetch` |

Use the corresponding context when launching. The two Qwen4 profiles share an IQ4_NL Engram table. The fetcher uses a hard link to a verified copy when available. Weights and KV precision can affect generated text.

## How the launcher chooses a profile

1. The launcher checks Windows dedicated usage counters for a single hardware AMD adapter with at least 8 GiB of dedicated memory. Ambiguous adapters, explicit GPU selection overrides and missing counters block guarded startup.
2. It budgets for the transformer, embeddings, scratch space, optional drafter, the entire KV cache and additional headroom. Qwen4 includes the native QSA sparse attention index. Muse includes its sliding-window rings.
3. Automatic mode tries DFlash if installed, then direct decoding at the same context length. The prefill chunk size can change to fit. `--chunk N` fixes it, `--draft on` requires DFlash and `--draft off` requires direct decoding.
4. If no permitted configuration fits, startup stops. Free GPU memory or explicitly choose a smaller context. For example, `.\xvi.exe --muse --ctx 65536 --dry-run` checks a 64K Muse configuration without starting it.

## What stays on the GPU

The launcher disables layer offload and preallocates device KV for the chosen window. Token embeddings, transformer weights and any enabled drafter stay allocated until shutdown. Qwen4 still gathers rows from its CPU-mapped Engram/PLE table. Prompt checkpoints and I/O use host memory. Image encoding reuses prefill memory when possible. Any additional GPU buffers must fit the budget.

The server compares tracked allocations with both DXGI local usage and the Windows dedicated GPU memory counter for its own process. It requires 128 MiB of remaining DXGI budget, and rejects more than 8 MiB of shared memory above the expected nonlocal charge. Long caches use fixed per-layer allocations to limit the size of any one placement. Windows can evict allocations between samples. If `/health` reports HTTP 503 with status `vram_pressure`, free VRAM and retry. See [server diagnostics](../engine/SERVE.md#vram-diagnostics) and [resident inference measurements](resident-inference.md).

`--allow-vram-paging` disables both launch and runtime checks and allows on-demand KV growth. It uses the GSQ-RCO IQ2_S Qwen4 profile with Q8 KV even above 65,536 tokens. Long Qwen4 requests can then use pinned system memory for KV, and Windows can page GPU allocations.

## Historical pressure test on an RX 9070 XT with 16 GiB

The earlier Muse policy estimated only the first 64K of KV. Its Q4 startup thresholds were about 11.53 GiB for direct decoding and 13.78 GiB with DFlash.
For one uncached 3401-token prompt at temperature 0, a temporary GPU allocation created about 0.98 GiB of additional WDDM usage. Forced DFlash measured 79 prefill tokens/s, 11.1 decode tokens/s and 43.0 s TTFT; auto selection chose direct decode and measured 1841, 49.1 and 1.848 s respectively. The 21-token greedy answer was identical in this test. This is one workload, not a quality or performance guarantee. Without the added pressure, the draft baseline was about 1715 prefill and 72 decode tokens/s, illustrating the speed/headroom tradeoff.
The controlled logs are `logs/skydive-pressure-forced-draft-20261225.log` and `logs/skydive-pressure-auto-20261225.log`. The temporary allocation and test servers were stopped after measurement. The estimator boundary tests are in `engine/tests/xvi_vram_test.c`.

## Historical quality and deployment checks (before v1.3.1)
A separate 169-prompt-token, 128-completion-token temperature-0 request differed between direct and DFlash, although both responses were coherent. Direct repeated identically after a restart with zero cached tokens; DFlash repeated identically with 168 cached prompt tokens. This is not proof of exact equivalence or general quality. The outputs are in logs/skydive-quality-direct-20261225.json and logs/skydive-quality-draft-20261225.json.
In that earlier build the three Glimmer launchers stopped forcing `--draft on`. A restart test sampled 13.86 GiB free after stopping the old test server, against a 13.78 GiB draft estimate, and selected DFlash.

The default Glimmer batch launcher was smoke-tested on port 18091: it selected DFlash with 13.85 GiB free. A 169-token prompt / 128-token completion returned 63.4 decode tokens/s, 1148 prefill tokens/s and 147 ms TTFT with zero cached tokens; its text matched the earlier forced-DFlash sample. Adapter-selection unit tests cover a sole qualifying GPU, a small GPU, software and non-AMD adapters, and two AMD adapters in both orders.
