# Qwen4-35B-A3B on the Radeon RX 9070 XT

Run `.\xvi.exe --qwen` (or `Launch-Qwen4.bat`, which sets the advertised config and calls `xvi.exe --qwen --ctx 270336 --chunk 1024 --draft on %*`) to start the managed background server and open the local chat page. The server listens on **http://127.0.0.1:8090/v1** with model id **qwen4-35b-a3b** and no API key on loopback. Use `--nowebui` to skip opening the browser, `--status` to inspect the active server, and `--stop` to release VRAM.

## Files and context

Run `.\xvi.exe --qwen --fetch` once to download and SHA-256 verify every file into `models/` (shard 1 from ISTA-DASLab, shard 2 Engram IQ4_NL from ukisai, F16 vision mmproj from AtomicChat, and the DFlash2 drafter from RadixArk/Qwen4-35B-A3B-Dflash2 converted to Q8_0 GGUF by xvi.exe). The expected layout is:

```text
models/
  Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf
  Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf
  mmproj-Qwen4-35B-A3B-F16.gguf
  dflash2/
    qwen4-dflash2-q8_0.gguf
```

The launcher default is **270,336 total tokens** with **Q8 KV** (full 256K window plus verification room), chunk 1024, QSA sparse long-context attention with the model-native top-k (2048 here; `IE_DSA_TOPK` is an optional override), F16 vision projector and DFlash2 drafting. The 10.73 GiB IQ4_NL Engram/PLE table stays memory-mapped on the host. The server reports `892 arrays (12.42 GB)` and `VRAM free after loading: ~3.6-3.8 GB of 17096 MB` in the earlier benchmark at chunk 1024/512 depending on how much VRAM other GPU apps are using.

The server enables `--draft 7` with `models\dflash2\qwen4-dflash2-q8_0.gguf`, uses the launcher env (`IE_DRAFT_VOCAB=65536`, `IE_DFLASH_HEAD=q8`, `IE_TREE_B=7`, `IE_TREE_VC=...`, `IE_TREE_TD=1.95`, `IE_QWEN4_KV_HOST=10`, `IE_QWEN4_KV_SPARSE_FROM=2048`, `IE_SLAB_MB=32`, `IE_DSA=1`) and leaves Saluki off for Qwen. Prompts up to 26,624 tokens stay resident in the VRAM staging slab (`IE_QWEN4_KV_HOT` path); longer prompts switch transparently to pinned-RAM KV with block staging, retaining Q8 history for up to 256K context; recall remains workload-dependent. The 2.8 GB pinned host KV is allocated on demand only when a prompt exceeds 26,624 tokens; at startup it is not allocated, which saves 2.8 GB of committed GPU memory at short/medium context.

## Launcher defaults and reasoning controls

Qwen4 defaults through `xvi.exe --qwen`:

- `--ctx 270336 --chunk 1024`
- `--think-temp 0.6 --temp 0.7 --top-k 20 --top-p 0.95 --effort medium`
- **`--reasoning-budget 16384`** — an open reasoning block is closed after 16,384 thinking tokens, then the model continues into the answer within the request's completion limit.
- **`--dry-multiplier 1.05`** — dry-loop repetition penalty (base 1.75, allowed length 24) when sampling with temperature > 0.

Both are launcher defaults and can be changed per launch (`.\xvi.exe --qwen --reasoning-budget 0` for unlimited, or `--dry-multiplier 0` to disable) or per request (`reasoning_budget`, `dry_multiplier`, `dry_base`, `dry_allowed_length` in the JSON body). Verified on the current build: the server log shows `loop penalty 1.05/1.75/24` and, with a request override of `reasoning_budget: 32`, `closed reasoning at 32 tokens` while still finishing the answer normally.

## Run and check

```powershell
.\xvi.exe --qwen --nowebui
Invoke-RestMethod http://127.0.0.1:8090/health
$body = @{
  model = 'qwen4-35b-a3b'
  messages = @(@{ role = 'user'; content = 'What is 17 times 19? Give only the number.' })
  max_tokens = 32
  temperature = 0
  chat_template_kwargs = @{ enable_thinking = $false }
} | ConvertTo-Json -Depth 5
$answer = Invoke-RestMethod 'http://127.0.0.1:8090/v1/chat/completions' -Method Post -Body $body -ContentType application/json
$answer.choices[0].message.content
$answer.usage
```

With `chat_template_kwargs.enable_thinking=true` the API returns `reasoning_content` separately from `content`; the launcher's `--effort medium` and 16,384-token cap apply. To benchmark/serve without speculation use `--no-draft`.

## Performance

See the [December 25 measurements](benchmarks-2026-12-25.md) for current prefill, decode, and TTFT.

### Historical measurements

Measured on Windows 11, AMD RX 9070 XT 16 GiB, Ryzen 7 5700G, 32 GiB RAM, through `xvi.exe --qwen` with the then-used configuration (270,336 Q8 context, F16 mmproj, DFlash2 on, chunk 1024, DSA top-128, deferred pinned host KV; desktop apps using ~2.2-2.6 GB VRAM):

| Benchmark | Result |
|---|---:|
| Prefill, 15,304-token benchmark prompt (chunk 1024, DSA top-128) | **5,330-5,763 t/s** (2.75-2.97 s); chunk 2048: **5,548-5,897 t/s**; chunk 512: **5,021 t/s** (3.05 s); chunk 4096: timed out >120 s in this environment |
| Code decode, 64 tokens, temp 0, DFlash | **165.7-185.0 t/s** (median 167.0); chunk 512: **228.5 t/s**; chunk 2048: **149.5-186.9 t/s**; chunk 4096: **78.3-84.5 t/s** (paging) |
| Prose decode, 256 tokens, temp 0, DFlash | **not re-measured clean**; under Blender + DWM paging (other apps ~5.2 GB VRAM) 40.2-57.7 t/s; earlier chunk-4096 run 128-131 t/s |
| 63K Q8 recall (63,070 tokens) | exact `LARCH-7815`; **4,705 t/s** prefill (13.4 s), **55.1 t/s** decode; crosses the 26,624-token deferred-host-KV threshold |
| 256K Q8 recall | earlier chunk-4096 run: **264,670 tokens**, exact `LARCH-7815`, **5,045-5,243 t/s** prefill, **73-92 t/s** decode, **50.7-52.6 s** wall; not re-run with the new defaults |
| User agent workload (24 requests, 35K-145K prompts) | average prefill **4,317.5 t/s**, average decode **138.8 t/s**, 64.5% cache hit, no errors |

The code/prose prompts are the standard temperature-0 benchmark prompts from `scripts/bench_qwen4.py` (`code` = Python LRU cache, `prose` = ocean tides); the prefill row is the shared `logs/bench16k_prompt.txt` prompt, which tokenizes to 15,304 tokens with the Qwen4 tokenizer (15,469 with Muse), run with chunk 1024 and `IE_DSA_TOPK=128`. The current version is not slower than v1.1.2: at 16K context/chunk 1024, current Qwen4 prefill was **5,977 t/s** (2.56 s) vs old v1.1.2 **5,466 t/s** (2.80 s), about 9% faster. The perceived regression was the 2.8 GB pinned host KV preallocation plus chunk 4096 pushing total committed GPU memory over the 17.1 GB card and paging. Earlier chunk-4096 runs with the preallocated host KV measured 6,141-6,323 t/s prefill and 234-246 t/s code decode on a cooler GPU with less other-app VRAM; those numbers are not comparable when other apps use VRAM. DFlash wins code strongly; on prose its verification overhead is slightly slower than direct decode for some prompts, so `--no-draft` is the faster choice for prose-only workloads.

### Why follow-up messages show ~2.7k prefill

The ~2.7k t/s prefill reported on a follow-up message is the **prompt-cache tail rate**, not a full-prompt slowdown. A 15.3K prompt prefills at **5,330-5,763 t/s** in the earlier benchmark (2.75-2.97 s; earlier 5,194-6,162 t/s at chunk 4096). A follow-up that shares **15,168 cached tokens** and has a **1,515-token uncached tail** reports **2,569-3,064 t/s** (496-590 ms) and decode **106-132 t/s**. The tail is small, and each checkpoint snapshots the 124 MB GDN state (`linear state 124323848 bytes`) plus the conv ring, PLE ring, DFlash KV and hidden row; the snapshot copies dominate the short tail. Full prefill remains 5-6k, and the cached prefix is not recomputed. The same prompt-cache tail effect is why a short follow-up can show a lower prefill rate than the initial prompt.

**VRAM and other GPU apps:** Qwen4 uses about **12.2 GB** at short context with the deferred host KV (`VRAM free after loading: 3580 MB of 17096 MB` at chunk 1024, `3772 MB` at chunk 512 in the earlier benchmark); the old preallocated host KV used ~15 GB and paged with 2-3 GB of other apps. DWM, browsers, Blender, Discord, Spotify and similar apps can use 2-5 GB. When total VRAM exceeds the card, the GPU pages to system RAM and prefill/decode collapse (we measured **3.1-6.9 GB/s** copy bandwidth and **40-87 t/s** code decode with Blender + DWM using ~5.2 GB VRAM). Close GPU-heavy apps before launching Qwen4; `--chunk 512` saves ~145 MB if needed. The IQ2_S weights alone are 12.4 GB, so there is little headroom for other VRAM users.

The server warms up the GPU before it reports ready (short and prose-like prompts plus four full-chunk prefill runs, each with DFlash decode; about 3.6 s in the earlier benchmark), but the first request after a longer idle still pays a clock-ramp cost; subsequent requests run at the warm rates above. Short prompts (32-95 tokens) use the expert GEMM path (`IE_QWEN4_MOE_MIN=32`), cutting 32-80-token prefill by 19-41% (64 tokens 72.0 -> 46.0 ms). The web UI's **API & Stats** tab shows the copyable API base URL and model ID, live prefill/decode speed, TTFT, the last request, averages and recent requests from `GET /stats`. The chat page sends no fixed `max_tokens`; the 16,384-token reasoning cap closes the thinking block and continues into the answer.

Latest kernel-path work: a 128x64 double-buffered WMMA tile for the grouped expert GEMMs (`ie_gemm_rq_exp_*`), BF16-pair F32 GEMM (`ie_gemm_f32_bf16_g12`), 128-row Q8R GEMM (`ie_gemm_q8r_t128`), batched embeddings, gfx12 HC upmix/RN fusion (`T >= 256`), and exact Q4_K raw/Q8 paths for the MoE experts. The direct Qwen4 embedding and HC kernels keep token-for-token parity against the baseline greedy run.

gfx12 kernel rounds (validated bit-identical on captured launches, PPL within run-to-run noise):

- **DSA sparse attention (`ie_attn_dsa_tok_v2`)**: the `nsplit == 1` epilogue is now distributed across the 8 waves (each wave w writes its own 32-dim block `w` of the head, no LDS round-trip or extra barriers) and the softmax rescale uses the branchless `av_exp2f` (hardware `v_exp_f32`, `-inf -> 0`). kbench isolated: 120 -> 55 us (-54%); 16K prefill end-to-end stays within noise (kernel is a small part of the chunk).
- **GDN prefill (`ie_gdn_seq_f16_gnorm`, `ie_gdn_wy_wmma`)**: single-WMMA f16 kernels on gfx12 (1 WMMA per tile instead of 3, LDS 40.8 -> 28.3 KB, rewritten seq epilogue with chunk-padded LDS). kbench: seq 1550 -> 854 us (-45%), wy 692 -> 501 us (-27.5%). PPL 12.0218 -> 12.0294, KLD mean 0.0357, 16K prefill 6,209 -> 6,446+ t/s.
- Tools: `engine/build-win.sh` (full Q8 HSACO build) and `engine/tools/kbench.c` (single-kernel replay vs REF, `--force` timing-only mode for nondeterministic refs).

## Vision and tools

- **Vision:** `mmproj-Qwen4-35B-A3B-F16.gguf` is loaded automatically with zero persistent VRAM. Verified on the current build: a blue-circle-on-red test PNG returned "A blue circle on a red background."
- **Tools:** OpenAI-style `tools` return standard `tool_calls` with JSON `arguments`. Verified on the current build with `get_weather(city="Tokyo")`.
- **Streaming:** `stream_options.include_progress=true` sends prefill progress events; `include_usage=true` returns final timing/usage.

## How memory is used

- The GPU reads input embeddings in the original BF16 representation from pinned host memory. Expert projection kernels dispatch by GGUF type and batch size.
- Ten full-attention layers keep the full Q8 history in about 2.7 GiB of pinned host RAM and stage active blocks on the GPU. Prompts up to 26,624 tokens stay in the VRAM-resident short-context KV staging slab first. Qwen's sparse index defaults to model metadata top-k (2048, 512 complete blocks here); `IE_DSA_TOPK` can optionally override it, trading quality for speed; the active speculative path is handled separately.
- The server keeps recurrent-state checkpoints in memory so a follow-up that edits only the end of a long document can reuse the prefix. Each checkpoint copies the 124 MB GDN state (plus the conv ring, PLE ring, DFlash KV and hidden row) between VRAM and host RAM; that snapshot cost is what makes a short prompt-cache tail report ~2.6-3.1k t/s instead of the full-prompt 5-6k. Restarting clears the cache.

## Reproduce

```powershell
.\xvi.exe --qwen --restart
python scripts\bench_qwen4.py --tokens 256 --table
.\xvi.exe --stop
```

For the 256K Q8 recall test, use the 12,600-record inventory prompt with the special code `LARCH-7815` near the start (the Qwen tokenizer gives 264,670 tokens for this template) and confirm the server-reported prompt token count and exact returned code.
