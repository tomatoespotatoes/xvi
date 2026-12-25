# Practical Qwen4 and Muse tests, December 25, 2026

One RX 9070 XT (16 GiB), Ryzen 7 5700G, 32 GiB DDR4, Windows. One GPU inference process from this test at a time. These are individual runs, not medians. Temperature 0, real streamed time to first visible text. Models kept launcher context, weights, and target KV precision; Muse used Q4 KV and Qwen used Q8 KV.

## Longer code and prose

Code: implement a retry helper with three tests, 640-token cap. Prose: a structured guide, 540-token cap. Retrieval: three keys at separate depths in a synthetic manifest, up to 36 output tokens. These are checks, not a general-purpose model quality score.

| Model / profile | Code decode / TTFT | Prose decode / TTFT | Recall tokens | Recall prefill | All three keys |
|---|---:|---:|---:|---:|---|
| Muse default (7 draft tokens) | 111.8 t/s, 197 ms | 62.6 t/s, 236 ms | 30,343 | 1,674 t/s | Yes |
| Muse 16 attention splits (7 draft tokens) | 117.6 t/s, 193 ms | 64.2 t/s, 239 ms | 30,343 | 1,704 t/s | Yes |
| Muse DFlash floor 0.5 (7 draft tokens) | 121.3 t/s, 188 ms | 64.6 t/s, 239 ms | 30,343 | 1,731 t/s | Yes |
| Qwen default (7 draft tokens) | 93.0 t/s, 169 ms | 65.8 t/s, 197 ms | 45,271 | 3,225 t/s | Yes |
| Qwen Q4_K drafter head (7 draft tokens) | 99.1 t/s, 176 ms | 64.5 t/s, 203 ms | 45,271 | 3,284 t/s | Yes |

The default Muse code and the Qwen Q4_K-drafter code passed their three generated unit tests after inspection. The 640-token Qwen default attempt was truncated. The same default Qwen drafter in the separate host-KV test finished at 687 tokens with a 1,280-token cap and passed the three tests. The host-KV policy is inactive at that short context; do not attribute the short-code rate to it.

16 Muse splits increased short-code throughput slightly in one run but reduced 30K recall-tail decode from 67.8 to 59.6 t/s; its prose also hit the cap. The Qwen Q4_K drafter was faster on the single short-code sample but not on either prose or recall decode. Raising the Muse DFlash floor to 0.5 produced a faster code sample, but prose hit the cap and recall-tail decode was slower. None of these one-pass results supports changing the defaults.

## Experimental Qwen pinned host KV tier

This comparison used the same rebuilt server and same Q8 KV/DFlash settings, with the host allocation setting toggled. The staged process ran an extra short code smoke test first, so small timing differences are not controlled for warmup. Pinned RAM is host memory, not dedicated VRAM. At the 46,019-token spill this saved 2,125 MiB (about 2.08 GiB) of pinned memory. The extended prompt reused 45,888 tokens in both modes. The 64K tier grew to the full 270,336-token reserve without losing the earlier keys. Both profiles also answered a short arithmetic question correctly afterward.

| Request | Full reserve: pinned RAM / visible TTFT | 64K tier: pinned RAM / visible TTFT |
|---|---:|---:|
| 46,019 tokens | 2,807.7 MiB / 12.793 s | 682.7 MiB / 12.652 s |
| 70,376 tokens | 2,807.7 MiB / 10.045 s | 2,807.7 MiB / 10.636 s |

The memory saving is the result; this does not establish a throughput win. The tier has a one-time copy when extending past 64K, and the sample crossing added about 0.6 s to TTFT. Use `IE_QWEN4_KV_HOST_GROW=1` before launching a freshly built server only when mid-length context and host memory pressure matter. It remains opt-in. No quantization or context limit was changed.

[Raw benchmark measurements](practical-workloads-2026-12-25.json).
