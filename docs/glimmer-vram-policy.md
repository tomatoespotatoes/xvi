# Glimmer VRAM-aware launch selection (Windows)

Muse now checks system-wide Windows dedicated GPU memory before selecting a launch profile. It estimates model weights, up to 64K KV, and runtime/prefill headroom. Automatic mode prefers DFlash when it fits, uses direct decode when only that fits, and refuses to launch if neither fits. For the tested Q4, 512-chunk profile, the estimated thresholds are about **11.53 GiB direct** and **13.78 GiB with DFlash**.

An explicit `--draft off` or `--draft on` chooses a profile without bypassing the VRAM check. `--allow-vram-paging` is a separate explicit override. If the selected GPU or Windows counters cannot be identified, the launcher warns and uses the requested mode instead of inventing a memory estimate. Existing servers retain their choices until restarted.

This is startup admission, not a reservation or a runtime cap. Other apps can take memory after startup; contexts beyond the first 64K tokens and larger prefill chunks may need more memory. Use `--dry-run` to see the decision without loading the model.

## Reproduction on RX 9070 XT, 16 GiB
For one uncached 3401-token prompt at temperature 0, a temporary GPU allocation created about 0.98 GiB of additional WDDM usage. Forced DFlash measured 79 prefill tokens/s, 11.1 decode tokens/s and 43.0 s TTFT; auto selection chose direct decode and measured 1841, 49.1 and 1.848 s respectively. The 21-token greedy answer was identical in this test. This is one workload, not a quality or performance guarantee. Without the added pressure, the draft baseline was about 1715 prefill and 72 decode tokens/s, illustrating the speed/headroom tradeoff.
The controlled logs are `logs/skydive-pressure-forced-draft-20261225.log` and `logs/skydive-pressure-auto-20261225.log`. The temporary allocation and test servers were stopped after measurement. The estimator boundary tests are in `engine/tests/xvi_vram_test.c`.

## Historical quality and deployment checks (before v1.3.1)
A separate 169-prompt-token, 128-completion-token temperature-0 request differed between direct and DFlash, although both responses were coherent. Direct repeated identically after a restart with zero cached tokens; DFlash repeated identically with 168 cached prompt tokens. This is not proof of exact equivalence or general quality. The outputs are in logs/skydive-quality-direct-20261225.json and logs/skydive-quality-draft-20261225.json.
The tested build is installed as xvi.exe. The previous binary is preserved at logs/xvi-before-skydive-20261225.exe (hash checked). The three Glimmer launchers retain their existing settings but no longer force --draft on; arguments after the launcher can override the choice. A restart test sampled 13.86 GiB free after stopping the old test server, against a 13.78 GiB draft estimate, and selected DFlash.

The default Glimmer batch launcher was smoke-tested on port 18091: it selected DFlash with 13.85 GiB free. A 169-token prompt / 128-token completion returned 63.4 decode tokens/s, 1148 prefill tokens/s and 147 ms TTFT with zero cached tokens; its text matched the earlier forced-DFlash sample. Adapter-selection unit tests cover a sole qualifying GPU, a small GPU, software and non-AMD adapters, and two AMD adapters in both orders.
