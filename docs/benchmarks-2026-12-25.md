# RX 9070 XT benchmarks: 2026-12-25

One RX 9070 XT (16 GiB), Windows 11, Ryzen 7 5700G, 32 GiB DDR4, 270,336-token capacity. One dedicated test server/model at a time, with the desktop and unrelated services left running. Individual runs, not best-of or medians. Temperature 0; the long prompt requested 32 output tokens and short code/prose requested 96. Long requests did not reuse prompt tokens. The prose prompts reused part of the preceding prefix; their TTFT is not a cold-prompt comparison. TTFT is server-reported, not wall-clock first byte.

| Model / chunk | Mode | Long prompt (uncached) | Prefill | Long TTFT | Long decode | Short code decode / TTFT | Short prose decode / TTFT |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen4 35B A3B / 1,024 | Q8 KV, DFlash2 | 15,271 | 3,580 t/s | 4.273 s | 48.4 t/s | 82.2 t/s / 403 ms | 49.6 t/s / 284 ms |
| Qwen4 35B A3B / 2,048 | Q8 KV, DFlash2 | 15,271 | 3,556 t/s | 4.297 s | 62.4 t/s | 102.9 t/s / 251 ms | 67.2 t/s / 175 ms |
| Muse Glimmer 1.5 30B / 512 | Q4 KV, DFlash2 | 15,442 | 1,777 t/s | 8.691 s | 66.5 t/s | 156.9 t/s / 204 ms | 69.7 t/s / 167 ms |
| Muse Glimmer 1.5 30B / 1,024 | Q4 KV, Direct | 15,442 | 1,885 t/s | 8.192 s | 49 t/s | 50.6 t/s / 205 ms | 51 t/s / 141 ms |

[Raw timing and token counts](benchmarks-2026-12-25.json). The alternate chunk is not an isolated chunk comparison when Muse’s automatic drafter mode differs.

## What to run

- **Qwen4:** keep chunk 1024 as the lower-VRAM default. Chunk 2048 improved short-code decode from 82.2 to 102.9 t/s and short-code TTFT from 403 to 251 ms in this pass, but did not improve 15K prefill or TTFT. The server reported 3,580 MB free after loading at 1024 versus 3,206 MB at 2048. Test 2048 on your prompts when there is spare VRAM; one pass does not establish a repeatable throughput gain.
- **Muse:** keep Q4 KV and automatic DFlash at chunk 512 for faster decode when it fits. The launcher enabled DFlash with 13.82 GiB of WDDM dedicated memory free; at 13.72 GiB it chose direct decode against its 13.78 GiB estimate. The server separately reported 3,060 MB free after load with the drafter (chunk 512) and 5,208 MB without it (chunk 1024). Those are backend readings, not the system-wide WDDM budget. The base weights are 10.51 GiB and the drafter is 1.75 GiB; the estimate also includes scratch headroom and up to 64K tokens of KV. Recheck after closing GPU-heavy applications; don't force DFlash when VRAM is tight.
- **Under heavy pressure:** the new launcher dry-run refused Muse with only 0.54 GiB of WDDM dedicated memory free while Qwen was running; even the 10.51 GiB base weights could not fit. This was a dry run (no model launch), not a crash or failed DFlash allocation.
