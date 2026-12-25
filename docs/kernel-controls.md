# Kernel controls

This checkout keeps two model families: **Qwen4 35B A3B** and **Muse Glimmer 1.5 30B**. The defaults below are the optimized paths used by `xvi.exe`, `Launch-Qwen4.bat` and `Launch-Glimmer-1.5.bat`.

## Shared

- `IE_KV_Q8=1` — Q8_0 keys and values (Qwen4 launcher default; `--hsaco engine/build/ie_kernels_q8.hsaco`).
- `IE_KV_Q4=1` — 4-bit keys and values (Muse Glimmer 1.5 launcher default; `IE_KV_Q8=0`, `--hsaco engine/build/ie_kernels_q4.hsaco`). Q4 saves 822 MB VRAM on Muse and raises 15.5K decode from 26.5-29 t/s to 45.9 t/s (this session: 59.1 t/s at 15.5K with chunk 512 + grow); `IE_KV_Q8=1` or `IE_KV_Q4=0` forces the lossless Q8 cache.
- `IE_SALUKI_KERNELS=/abs/path/engine/build/ie_saluki_kernels.hsaco` — raw IQ/K prefill and verify kernels; `0` disables them. Muse Glimmer 1.5 enables this by default in the launcher; Qwen4 35B A3B leaves it unset because the Qwen raw expert path is faster without Saluki prefill kernels.
- `IE_RAW_GEMM_I256=0|1` — selects the raw prefill GEMM layout. Unset means **on for Muse Glimmer 1.5** and **off for Qwen4**. Muse uses `ie_requant_sb` (exact per-256 activation requantization) with `ie_gemm_ri_*`; `IE_RQ_SWIGLU=1` is kept opt-in and can be very slow on some prompts (default `0`).
- `IE_PROFILE=2` — prints per-kernel GPU timings after a run; `IE_TRACE=<csv>` writes a trace.

## Qwen4 35B A3B

- `IE_QWEN4_EMBED_BF16=1` — server fast profile reads BF16 embeddings from pinned host memory (1.02 GB). `IE_QWEN4_EMBED_BF16=0` now converts the BF16 embedding to Q8_0 (0.54 GB pinned host) instead of falling back to F32 (2.03 GB); on the 1K test prompt Q8 embedding vs BF16 measured PPL 143,790.63 vs 144,088.68, KL mean 0.016997, same top token 79.33%. Direct `ie-run.exe` defaults to the F32 embedding path (the two are within noise on 1024-token prefill; both keep greedy output parity).
- `IE_DSA=1` — sparse long-context attention index, used by the launcher. `IE_DSA_TOPK` is an optional override; unset uses the model native index top-k (2048 here). Smaller values trade quality for speed; one recall test does not prove general answer quality. Prompts up to 26,624 tokens stay in the VRAM-resident KV staging fast path before pinned-RAM host KV staging is used. The 2.8 GB pinned host KV (`IE_QWEN4_KV_HOST=10`) is allocated on demand only when a prompt exceeds 26,624 tokens; at startup it is not allocated, saving 2.8 GB of committed GPU memory at short/medium context.
- `IE_QWEN4_KV_HOST_GROW=1` (experimental, off by default): on Qwen4's hot-to-host Q8 KV path, pin a 64K-token tier instead of the full context at the first spill. If the request grows past that tier, synchronize, allocate the full host cache once, and preserve existing Q8 rows byte for byte. The full context limit is unchanged. The full allocation is retained until restart. This saves pinned system RAM for mid-length sessions, not dedicated VRAM; leave it off if you routinely grow past 64K and want to avoid a second allocation during prefill. See [practical workload measurements](practical-workloads-2026-12-25.md).
- gfx12 HC upmix (`ie_hc_upmix_t`) and RN (`ie_hc_upmix_rn_t`) kernels live in `engine/kernels/ie_hc_upmix_g12.inc`; the RN path matches the baseline greedy IDs bit-for-bit.
- Qwen4 prefill kernels: `ie_gemm_rq_exp_*` use a 128x64 WMMA tile (two 32-token columns per WG, double-buffered LDS) - about 5% faster Qwen4 prefill than the old 128x32 tile. `ie_gemm_f32_bf16_g12` (BF16-pair F32 GEMM, default on, disable with `IE_F32_G12BF16=0`) and `ie_gemm_q8r_t128` (128-row x 128-token Q8R GEMM, default on for Qwen4 only; `IE_Q8R128=0|1` overrides) are used automatically when the HSACO contains them. `ie_gemm_kx_iq4xs` (specialized 128x128 IQ4_XS kernel) is opt-in with `IE_KX128=1`. Re-tested earlier on a cooler GPU: 16K warm prefill 6,993-7,045 t/s vs 6,913-6,989 t/s baseline (+~1%; this session's warm Qwen prefill is 5,330-5,763 t/s at chunk 1024 with desktop apps ~2.2-2.6 GB; earlier chunk-4096 runs 6,141-6,323 t/s), but its output differs from the generic path only within the engine's own run-to-run prefill variance (KL ~0.017 on a 1K test prompt), so it stays opt-in rather than default.
- Fused Qwen4 HC blocks are selected for batches with `T >= IE_HC_FUSE_MIN` (default **256**: prefill chunks), while decode and small DFlash verify batches use the faster unfused launch path with identical results. `IE_HC_FUSE_DECODE=1` forces decode fusion, `IE_HC_FUSE=0` disables all HC fusion, and `IE_HC_FUSE_PREFILL=0` disables the large-batch fusion.
- Qwen4 MoE expert projections use the expert GEMM path for `T >= IE_QWEN4_MOE_MIN` (default **32**, was 96) and the slot kernel below it. Lowering the threshold cut short-prompt prefill by 19-41% (24..96-token `ie-run` prefill: 32 tok 47.9 -> 38.7 ms, 48 tok 60.3 -> 42.7 ms, 64 tok 72.0 -> 46.0 ms, 80 tok 85.1 -> 49.9 ms; 96 tok unchanged). Quality is unchanged: KL vs the slot path 0.000000 on 1,023 positions, same top token 100.00%.
- Decode weight prefetch is enabled by default (`IE_PF=1`); `IE_PF=0` disables the overlap stream. `IE_PF_MB` (default 24) and `IE_PF_WG` (default 24) adjust its window and workgroup count.
- DFlash2: `--dflash models/dflash2/qwen4-dflash2-q8_0.gguf --draft 7`; `--no-draft` disables drafting; DFlash is enabled by default when the drafter exists. The DFlash verify batch sizes (up to 128 tokens) stay on the unfused HC path so drafting speeds up on RDNA4.

## Muse Glimmer 1.5 30B

- `Muse-Glimmer-1.5-30B-IQ3_XXS.gguf` profile (Magnitude Dev, uniform IQ3_XXS trunk 3.06 bpw, Q4_K embeddings/head), **Q4 KV** (160 bytes/position/layer; Q8 was 272), 512-token chunks with `IE_KV_GROW=1`, `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` and `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (Meta INT4-Q4_K DFlash2, default).
- Raw IQ3_XXS single-token decode and generalized Saluki IQ3_XXS TR9 verify kernels handle all Muse shapes. `IE_MUSE_TR9_MODE=1` (default) selects `ie_saluki_iq3xxs_tr9`; `IE_MUSE_TR9_MODE=0` selects the slower `ie_saluki_iq3xxs_tr9_pipe1` variant. The Muse launcher sets `IE_DFLASH_N=7` so DFlash verifies 8 tokens per step on this path; 15 drafts verify 16 tokens on the slower raw-tr16 path.
- Exact Q4_K token embedding lookup (`MAT_EMBED_Q4K`, kernel `ie_muse_embed_q4k`) reads the original Q4_K blocks and avoids the Q8_0 requant copy (~672 MB VRAM saved). `IE_EMBED_Q4K_Q8=1` or `IE_MUSE_EMBED=0` falls back.
- Muse fused attention applies the sigmoid gate and Q8 output quantization inside the split/merge or single-pass attention kernels. The Muse FA kernels (`ie_muse_attn_split`, `ie_muse_attn_q8`, `ie_muse_attn_merge`) read both Q8 and Q4 KV records; the Q4 path reads the 80-byte record (64 nibble bytes + 16 bytes of fp16 `(d, m)` pairs per head) and dequantizes with `fmaf(q, d, m)`. The single-pass kernel issues all eight K and V LDS loads before the WMMA chain to hide LDS latency (262K Q8 attention 356.9 -> 336.5 ms/chunk; direct 262K prefill 1,186 -> 1,210 t/s). For decode/verify (`T <= 8`) the split count defaults to 8 (`IE_MUSE_ATTN_NS` overrides it); the old 40/64/80 split counts are still used for prefill. With Q4 KV the 15.5K-context verify step is 588 ms for 27 tokens (45.9 t/s, `mtp 2.80`) versus 26.5-29 t/s with Q8; this session measured 59.1 t/s at 15.5K with chunk 512 + grow; 62K decode is 17.0 t/s and 124K decode is 10.8 t/s. `IE_MUSE_ATTN_FUSE=0` or `IE_MUSE_FA=0` restores the separate `OP_GATE`/quant graph; `IE_MUSE_NORM_ADD=0` restores separate post-attention/post-FFN RMSNorm and residual add kernels.
- Raw prefill runs Saluki IQ2/IQ3 kernels via `ie_requant_sb` + `ie_gemm_ri_*` (`IE_RAW_GEMM_I256` defaults on for `ARCH_MUSE`). The greedy token stream is identical to the baseline run.
- Muse vision kernels live in `engine/kernels/ie_muse.inc` and `engine/kernels/ie_vision_muse.inc` (window-permuted 2D RoPE, exact erf GELU, channel-outer pixel shuffle and 3-layer projector). `engine/tests/muse_vision_test.c` checks GPU vs CPU parity, and `engine/tests/muse_pattern_test.c` checks the image-pattern outputs.

## Server warmup and live stats

- `ie-serve` warms up the GPU before it reports ready: a 64-token short prompt, a prose-like prompt, and a full prefill chunk (1024 Qwen / 512 Muse) repeated 4 times, each with 64 DFlash decode tokens. The repeated full chunks sustain compute load long enough for the GPU clocks to ramp, so the first real request runs at or near warm speed (this session: Qwen warmup ~3.6 s, first request 165.7-185.0 t/s code; Muse warmup ~3.9 s, first request 109-151 t/s code; the remaining spread is GPU clock/thermal state). `IE_SERVE_WARMUP=0` disables it; `IE_SERVE_WARMUP_TOK`, `IE_SERVE_WARMUP_DEC` and `IE_SERVE_WARMUP_FULL` (default 4) override the lengths and full-chunk repeats.
- `IE_PREFILL_PROGRESS` controls streaming prefill progress and live `/stats` updates. The launchers use 8192 (Qwen4) and 2048 (Muse). Each progress update synchronizes the GPU; measured Qwen 16K streaming prefill was 6,343-6,409 t/s at 16384 (no mid-prefill updates), 6,101-6,301 t/s at 8192, and 6,050-6,153 t/s at 4096 (earlier cool-GPU session; this session's warm Qwen prefill is 5,330-5,763 t/s at chunk 1024 with desktop apps ~2.2-2.6 GB; earlier chunk-4096 runs 6,141-6,323 t/s). Set 16384/8192 for maximum prefill speed if live progress is not needed.
- `GET /stats` and the web UI's API & Stats tab expose live prefill/decode speed, TTFT, last request, averages and recent requests. The chat page sends no fixed `max_tokens`; Qwen4's 16,384-token reasoning cap closes the thinking block and continues into the answer.

## Rejected experiments (do not repeat)

- `ie_gemm_ri_iq3xxs` magic-float accumulation (12582912 bias) and LDS LUT staging: the magic-float variant differed from REF (max |diff| 0.00172, 0.019 RMS) and was 30.7% slower (556.66 vs 425.75 us on a captured Muse launch); LDS staging alone was bit-identical but 21.8% slower (518.52 vs 425.62 us).
- `ie_gemm_ri_iq3xxs` waves-per-EU 7/8: no VGPR change (232 VGPRs), no speedup.
- `ie_gemm_ri_iq3xxs` sched_barrier removal (-1.0%), RP_GROUP=0 (-1.4%), RP_DEPTH=1 (0.0%): bit-identical, within noise.
- Muse `--chunk 2048`: works in `ie-run` and with the new server warmup, but 16K prefill is only +0.4% (1,967 vs 1,961 t/s, earlier cool-GPU session; latest warm Muse prefill is 1,558-1,733 t/s at chunk 512), so chunk 512 stays the default.
- `IE_RAW_GEMM_I256=0` (Muse prefill 1,503 vs 1,858 t/s), `IE_F32_G12BF16=0` (Qwen prefill 6,502 vs 6,972 t/s), `IE_Q8R128=0` (6,963 vs 6,972 t/s, same), `IE_HC_FUSE_MIN=128` (6,958 vs 6,972 t/s, same).
- Qwen DFlash tree tuning (`IE_TREE_B=3/15`, `IE_DFLASH_N=11`, `IE_TREE_TD=1.0/4.0`): no clear win over the launcher defaults; run-to-run variance and first-request tree-shape warmup dominate the differences.
- Qwen DFlash two-pass drafting (`IE_DFLASH_PASSES=2`): much slower (prose 66.4 vs 143.8 t/s, code 105.7 vs 242.1 t/s) with no acceptance gain (2.29 vs 2.29 prose, 4.65 vs 5.82 code tokens/step).
- Qwen Q8 GEMV grid variants (`IE_GX_WG=32/64/128/256`, `IE_GX_OPT=1/2/3`): 6.94-7.17 ms/token vs 7.02 ms/token baseline, within noise; the gfx1201 default `ie_gemv_q8q8` stays.
- Qwen `IE_GEMM_MIN=64/128/1000` (forcing GEMV for small prefill batches): 24-64-token prefill became 6-10x slower (e.g. 24 tokens 441.8 ms vs 41.7 ms) and some runs hung; keep the default 17.
- Qwen `IE_Q8W_P21=3` (skipping the 32x64 Q8W kernel for T<=64): no change (T=64 72.3 vs 72.0 ms); the short-prompt gain came from the MoE threshold above.
- `ie_gemm_ri_iq3xxs` 80-token and 96-token tile variants (amortize the weight decode over more tokens): both lose occupancy and are slower. The 96-token variant needs 256 VGPRs with 14 spills and 52,992 B LDS; the 80-token variant fits in 255 VGPRs with 0 spills but 44,160 B LDS. Measured 16K Muse prefill with `IE_PROFILE=2` earlier in the session: baseline raw GEMM op 438-455 ms/chunk (1,825-1,912 t/s total), 80-token 473-484 ms/chunk (1,770-1,828 t/s), 96-token 476-491 ms/chunk (1,766-1,828 t/s); the GPU later throttled to 1,619-1,703 t/s warm. The 64-token tile stays.
- `ie_requant_sb` flat 1D grid + reciprocal multiply: the GPU trace (`IE_TRACE_GPU=1`) shows `ie_gemm_ri_iq3xxs` is ~84% of Muse 16K prefill and the requant kernel is negligible; the change did not improve prefill, so the exact division and 2D grid were restored to keep the activation quantization bit-identical.
- Qwen4 async GDN-state snapshot staging: staging the 124 MB state, conv ring, PLE ring, DFlash KV and hidden row in a VRAM buffer and overlapping the D2H copy with the next prefill chunk did not improve the short prompt-cache tail in a clean run (480 vs 496 ms) and added complexity; reverted. The tail cost is the 124 MB state snapshot itself; the full prefill remains 5-6k.

## Direct benchmark commands

PowerShell, from `rdna4-amd-infer`:

```powershell
. .\scripts\env-rocm.ps1 6>$null
$env:IE_KV_Q4 = '1'
$env:IE_KV_Q8 = '0'
$env:IE_SALUKI_KERNELS = (Resolve-Path 'engine\build\ie_saluki_kernels.hsaco').Path
.\engine\build\ie-run.exe models\Muse-Glimmer-1.5-30B-IQ3_XXS.gguf `
  --backend gpu --hsaco engine\build\ie_kernels_q4.hsaco --tokens-file logs\tok1024.ids `
  --n 129 --draft 0 --chunk 1024

Remove-Item Env:IE_SALUKI_KERNELS -ErrorAction SilentlyContinue
$env:IE_KV_Q4 = $null
$env:IE_KV_Q8 = '1'
$env:IE_QWEN4_EMBED_BF16 = '1'
.\engine\build\ie-run.exe models\Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf `
  --backend gpu --hsaco engine\build\ie_kernels_q8.hsaco --tokens-file logs\tok1024.ids `
  --n 129 --draft 0 --chunk 1024
```

Latest server-measured results through the native launcher at 270,336 context (this session, desktop apps ~2.2-2.6 GB VRAM, deferred pinned host KV): Qwen4 prefill (15,304-token prompt, chunk 1024, DSA top-128) **5,330-5,763 t/s** (2.75-2.97 s), short code decode (64 tokens) **165.7-185.0 t/s**, 63K Q8 recall **4,705 t/s** / **55.1 t/s** with exact `LARCH-7815`; Muse Q4 prefill (15,469-token prompt, chunk 512 + grow) **1,558-1,733 t/s** (9.4-9.9 s), short code decode (64 tokens) **109-151 t/s**, 15.5K decode **59.1 t/s**, 42K recall **1,685 t/s** / **61.1 t/s** with exact `LARCH-7815`. Earlier chunk-4096/preallocated-host-KV runs measured Qwen4 prefill 6,141-6,323 t/s, code 234-246 t/s, prose 128-131 t/s, 256K Q8 recall 5,045-5,243 t/s / 73-92 t/s; Muse Q4 prefill 1,751 t/s, code 131.4-144.4 t/s, prose 72.4-76.0 t/s, 15.5K decode 45.9 t/s, 62K 17.0 t/s, 124K 10.8 t/s, 256K Q8 recall 844-908 t/s / 3.5-3.7 t/s (256K Q4 recall not yet re-measured). Qwen4 follow-up with 15,168 cached tokens + 1,515-token tail reports 2,569-3,064 t/s (496-590 ms) and decode 106-132 t/s; that is the prompt-cache tail rate, not a full-prompt slowdown. DFlash on for all decode numbers unless noted; ranges are run-to-run noise plus GPU clock/thermal/VRAM state across repeated runs. Add `$env:IE_PROFILE = '1'` to print kernel timings, or `--mmproj <file> --image <png>` to exercise vision input.
