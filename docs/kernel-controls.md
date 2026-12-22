# Kernel controls

This checkout keeps two model families: **Qwen4 35B A3B** and **Muse Glimmer 1.5 30B**. The defaults below are the optimized paths used by `rafer-rdna4.exe`, `Launch-Qwen4.bat` and `Launch-Glimmer-1.5.bat`.

## Shared

- `IE_KV_Q8=1` — Q8_0 keys and values; the launchers set this and point `--hsaco` at `engine/build/ie_kernels_q8.hsaco`.
- `IE_SALUKI_KERNELS=/abs/path/engine/build/ie_saluki_kernels.hsaco` — raw IQ/K prefill and verify kernels; `0` disables them. Muse Glimmer 1.5 enables this by default in the launcher; Qwen4 35B A3B leaves it unset because the Qwen raw expert path is faster without Saluki prefill kernels.
- `IE_RAW_GEMM_I256=0|1` — selects the raw prefill GEMM layout. Unset means **on for Muse Glimmer 1.5** and **off for Qwen4**. Muse uses `ie_requant_sb` (exact per-256 activation requantization) with `ie_gemm_ri_*`; `IE_RQ_SWIGLU=1` is kept opt-in and can be very slow on some prompts (default `0`).
- `IE_PROFILE=2` — prints per-kernel GPU timings after a run; `IE_TRACE=<csv>` writes a trace.

## Qwen4 35B A3B

- `IE_QWEN4_EMBED_BF16=1` — server fast profile reads BF16 embeddings from pinned host memory. Direct `ie-run.exe` defaults to the F32 embedding path (the two are within noise on 1024-token prefill; both keep greedy output parity).
- `IE_DSA=1` — sparse long-context attention index, used by the launcher when context exceeds 65K.
- gfx12 HC upmix (`ie_hc_upmix_t`) and RN (`ie_hc_upmix_rn_t`) kernels live in `engine/kernels/ie_hc_upmix_g12.inc`; the RN path matches the baseline greedy IDs bit-for-bit.
- Fused Qwen4 HC blocks are selected for batches with `T >= IE_HC_FUSE_MIN` (default **256**: prefill chunks), while decode and small DFlash verify batches use the faster unfused launch path with identical results. `IE_HC_FUSE_DECODE=1` forces decode fusion, `IE_HC_FUSE=0` disables all HC fusion, and `IE_HC_FUSE_PREFILL=0` disables the large-batch fusion.
- Decode weight prefetch is enabled by default (`IE_PF=1`); `IE_PF=0` disables the overlap stream. `IE_PF_MB` (default 24) and `IE_PF_WG` (default 24) adjust its window and workgroup count.
- DFlash2: `--dflash models/dflash2/qwen4-dflash2-q8_0.gguf --draft 7`; `--no-draft` disables drafting; DFlash is enabled by default when the drafter exists. The DFlash verify batch sizes (up to 128 tokens) stay on the unfused HC path so drafting speeds up on RDNA4.

## Muse Glimmer 1.5 30B

- `RCO-8700M-IQ2_XXS_RM` profile, Q8 KV, 1024-token chunks and `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf` (Q4_0 DFlash2).
- Raw prefill runs the Saluki IQ2/IQ3 kernels via `ie_requant_sb` + `ie_gemm_ri_*` (`IE_RAW_GEMM_I256` defaults on for `ARCH_MUSE`). The greedy token stream is identical to the baseline run.
- Muse vision kernels live in `engine/kernels/ie_muse.inc` and `engine/kernels/ie_vision_muse.inc` (window-permuted 2D RoPE, exact erf GELU, channel-outer pixel shuffle and 3-layer projector). `engine/tests/muse_vision_test.c` checks GPU vs CPU parity, and `engine/tests/muse_pattern_test.c` checks the image-pattern outputs.

## Direct benchmark commands

PowerShell, from `rdna4-amd-infer`:

```powershell
. .\scripts\env-rocm.ps1 6>$null
$env:IE_KV_Q8 = '1'
$env:IE_SALUKI_KERNELS = (Resolve-Path 'engine\build\ie_saluki_kernels.hsaco').Path
$env:IE_QWEN4_EMBED_BF16 = '1'
.\engine\build\ie-run.exe models\Muse-Glimmer-1.5-30B-Uncensored-RCO-8700M-IQ2_XXS_RM.gguf `
  --backend gpu --hsaco engine\build\ie_kernels_q8.hsaco --tokens-file logs\tok1024.ids `
  --n 129 --draft 0 --chunk 1024

Remove-Item Env:IE_SALUKI_KERNELS -ErrorAction SilentlyContinue
.\engine\build\ie-run.exe models\Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf `
  --backend gpu --hsaco engine\build\ie_kernels_q8.hsaco --tokens-file logs\tok1024.ids `
  --n 129 --draft 0 --chunk 1024
```

Muse prefill is 2,040 t/s with Saluki enabled and falls to about 1,150 t/s when disabled. Qwen4 prefill is 4,514 t/s with Saluki disabled and drops to about 2,310 t/s when enabled. Add `$env:IE_PROFILE = '2'` to print kernel timings, or `--mmproj <file> --image <png>` to exercise vision input.
