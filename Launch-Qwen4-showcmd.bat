@echo off
setlocal
set IE_PREFILL_PROGRESS=8192
set IE_DSA=1
rem Use the model native index top-k unless IE_DSA_TOPK is explicitly set.
set IE_QWEN4_MOE_MIN=32
set IE_QWEN4_EMBED_BF16=1
set IE_KV_GROW=1
set IE_DFLASH_N=7
set IE_TREE_B=7
set IE_DFLASH_HEAD=q8
set IE_DRAFT_VOCAB=65536
set IE_TREE_TD=1.95
set IE_TREE_KV_MS=0.000015
"%~dp0xvi.exe" --qwen --ctx 270336 --chunk 1024 --draft on --show-console %*
exit /b %ERRORLEVEL%
