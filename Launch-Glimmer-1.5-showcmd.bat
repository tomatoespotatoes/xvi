@echo off
setlocal
set IE_PREFILL_PROGRESS=2048
set IE_MUSE_ATTN_NS=8
set IE_KV_GROW=0
set IE_DFLASH_N=7
set IE_DFLASH_HEAD=raw
set IE_DRAFT_VOCAB=32768
set IE_DFLASH_TREE=0
set IE_DFLASH_AUTO=0
set IE_DFLASH_PMIN=0.3
set IE_DF_KV_F16=1
set IE_SALUKI_KERNELS=%~dp0engine\build\ie_saluki_kernels.hsaco
"%~dp0xvi.exe" --muse --ctx 270336 --chunk 1024 --draft on --show-console %*
exit /b %ERRORLEVEL%
