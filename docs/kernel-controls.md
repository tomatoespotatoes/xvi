# Kernel controls

This checkout keeps two model families: **Qwen4 35B A3B** and **Muse Glimmer 1.5 30B**. The defaults below are the optimized paths used by `xvi.exe`, `Launch-Qwen4.bat` and `Launch-Glimmer-1.5.bat`.

## Shared

- `IE_KV_Q8=1` — Q8_0 keys and values; the launchers set this and point `--hsaco` at `engine/build/ie_kernels_q8.hsaco`.
- `IE_SALUKI_KERNELS=/abs/path/engine/build/ie_saluki_kernels.hsaco` — raw IQ/K prefill and verify kernels; `0` disables them. Muse Glimmer 1.5 enables this by default in the launcher; Qwen4 35B A3B leaves it unset because the Qwen raw expert path is faster without Saluki prefill kernels.
- `IE_RAW_GEMM_I256=0|1` — selects the raw prefill GEMM layout. Unset means **on for Muse Glimmer 1.5** and **off for Qwen4**. Muse uses `ie_requant_sb` (exact per-256 activation requantization) with `ie_gemm_ri_*`; `IE_RQ_SWIGLU=1` is kept opt-in and can be very slow on some prompts (default `0`).
- `IE_PROFILE=2` — prints per-kernel GPU timings after a run; `IE_TRACE=<csv>` writes a trace.

## Qwen4 35B A3B

- `IE_QWEN4_EMBED_BF16=1` — server fast profile reads BF16 embeddings from pinned host memory. Direct `ie-run.exe` defaults to the F32 embedding path (the two are within noise on 1024-token prefill; both keep greedy output parity).
- `IE_DSA=1` — sparse long-context attention index, used by the launcher. `IE_DSA_TOPK=128` is the optimized default for Qwen4 prefill/decode (the full 256K prompt recall remains exact). Prompts up to 26,624 tokens stay in the VRAM-resident KV staging fast path before pinned-RAM host KV staging is used.
- gfx12 HC upmix (`ie_hc_upmix_t`) and RN (`ie_hc_upmix_rn_t`) kernels live in `engine/kernels/ie_hc_upmix_g12.inc`; the RN path matches the baseline greedy IDs bit-for-bit.
- Qwen4 prefill kernels: `ie_gemm_rq_exp_*` use a 128x64 WMMA tile (two 32-token columns per WG, double-buffered LDS) - about 5% faster Qwen4 prefill than the old 128x32 tile. `ie_gemm_f32_bf16_g12` (BF16-pair F32 GEMM, default on, disable with `IE_F32_G12BF16=0`) and `ie_gemm_q8r_t128` (128-row x 128-token Q8R GEMM, default on for Qwen4 only; `IE_Q8R128=0|1` overrides) are used automatically when the HSACO contains them. `ie_gemm_kx_iq4xs` (specialized 128x128 IQ4_XS kernel) is opt-in with `IE_KX128=1` (about 10% faster on the isolated shape, but slightly slower on end-to-end Qwen4 prefill, so off by default).
- Fused Qwen4 HC blocks are selected for batches with `T >= IE_HC_FUSE_MIN` (default **256**: prefill chunks), while decode and small DFlash verify batches use the faster unfused launch path with identical results. `IE_HC_FUSE_DECODE=1` forces decode fusion, `IE_HC_FUSE=0` disables all HC fusion, and `IE_HC_FUSE_PREFILL=0` disables the large-batch fusion.
- Decode weight prefetch is enabled by default (`IE_PF=1`); `IE_PF=0` disables the overlap stream. `IE_PF_MB` (default 24) and `IE_PF_WG` (default 24) adjust its window and workgroup count.
- DFlash2: `--dflash models/dflash2/qwen4-dflash2-q8_0.gguf --draft 7`; `--no-draft` disables drafting; DFlash is enabled by default when the drafter exists. The DFlash verify batch sizes (up to 128 tokens) stay on the unfused HC path so drafting speeds up on RDNA4.

## Muse Glimmer 1.5 30B

- `Muse-Glimmer-1.5-30B-IQ3_XXS.gguf` profile (Magnitude Dev, uniform IQ3_XXS trunk 3.06 bpw, Q8_0 K/V, Q4_K embeddings/head), Q8 KV, 1024-token chunks, `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` and `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (Meta INT4-Q4_K DFlash2, default).
- Raw IQ3_XXS single-token decode and generalized Saluki IQ3_XXS TR9 verify kernels handle all Muse shapes. `IE_MUSE_TR9_MODE=1` (default) selects `ie_saluki_iq3xxs_tr9`; `IE_MUSE_TR9_MODE=0` selects the slower `ie_saluki_iq3xxs_tr9_pipe1` variant. The Muse launcher sets `IE_DFLASH_N=7` so DFlash verifies 8 tokens per step on this path; 15 drafts verify 16 tokens on the slower raw-tr16 path.
- Exact Q4_K token embedding lookup (`MAT_EMBED_Q4K`, kernel `ie_muse_embed_q4k`) reads the original Q4_K blocks and avoids the Q8_0 requant copy (~672 MB VRAM saved). `IE_EMBED_Q4K_Q8=1` or `IE_MUSE_EMBED=0` falls back.
- Muse fused attention applies the sigmoid gate and Q8 output quantization inside the split/merge or single-pass Q8-KV attention kernels. `IE_MUSE_ATTN_FUSE=0` or `IE_MUSE_FA=0` restores the separate `OP_GATE`/quant graph; `IE_MUSE_NORM_ADD=0` restores separate post-attention/post-FFN RMSNorm and residual add kernels.
- Raw prefill runs Saluki IQ2/IQ3 kernels via `ie_requant_sb` + `ie_gemm_ri_*` (`IE_RAW_GEMM_I256` defaults on for `ARCH_MUSE`). The greedy token stream is identical to the baseline run.
- Muse vision kernels live in `engine/kernels/ie_muse.inc` and `engine/kernels/ie_vision_muse.inc` (window-permuted 2D RoPE, exact erf GELU, channel-outer pixel shuffle and 3-layer projector). `engine/tests/muse_vision_test.c` checks GPU vs CPU parity, and `engine/tests/muse_pattern_test.c` checks the image-pattern outputs.

## Direct benchmark commands

PowerShell, from `rdna4-amd-infer`:

```powershell
. .\scripts\env-rocm.ps1 6>$null
$env:IE_KV_Q8 = '1'
$env:IE_SALUKI_KERNELS = (Resolve-Path 'engine\build\ie_saluki_kernels.hsaco').Path
$env:IE_QWEN4_EMBED_BF16 = '1'
.\engine\build\ie-run.exe models\Muse-Glimmer-1.5-30B-IQ3_XXS.gguf `
  --backend gpu --hsaco engine\build\ie_kernels_q8.hsaco --tokens-file logs\tok1024.ids `
  --n 129 --draft 0 --chunk 1024

Remove-Item Env:IE_SALUKI_KERNELS -ErrorAction SilentlyContinue
.\engine\build\ie-run.exe models\Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf `
  --backend gpu --hsaco engine\build\ie_kernels_q8.hsaco --tokens-file logs\tok1024.ids `
  --n 129 --draft 0 --chunk 1024
```

Latest server-measured results through the native launcher at 270,336 Q8 context: Muse prefill (16,384-token benchmark, chunk 1024) **1,945-1,966 t/s** (8.42 s), code decode **144.7-153.9 t/s**, prose decode **76.9-86.9 t/s**; Qwen4 prefill (16,384 tokens, chunk 4096, DSA top-128) **6,393-6,808 t/s** across 6 warm runs (median **6,517 t/s**, 2.51 s), code decode **245-258.2 t/s**, prose decode **113-139.4 t/s**, and 256K Q8 recall **4,913 t/s** / **71.8 t/s** with exact `LARCH-7815` (DFlash on for all decode numbers; ranges are run-to-run noise across repeated runs). Add `$env:IE_PROFILE = '1'` to print kernel timings, or `--mmproj <file> --image <png>` to exercise vision input.
