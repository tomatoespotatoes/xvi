# Qwen4-35B-A3B on the Radeon RX 9070 XT

Run `.\xvi.exe --qwen` or `Launch-Qwen4.bat` to start the managed background server and open the local chat page. The server listens on **http://127.0.0.1:8090/v1** with model id **qwen4-35b-a3b** and no API key on loopback. Use `--nowebui` to skip opening the browser, `--status` to inspect the active server, and `--stop` to release VRAM.

## Files and context

The guarded Windows launcher defaults to **270,336 total tokens**. A 262,144-token input leaves 8,192 positions for chat formatting, the answer and speculative verification. The launcher tries DFlash2 if available and uses direct decoding when the drafter cannot fit. If the full window cannot fit either way, startup stops. Preview the decision with `.\xvi.exe --qwen --dry-run`. Check `context_length` in `GET /v1/models` for the active limit.

For guarded windows above 65,536 tokens, run `.\xvi.exe --qwen --fetch`. The launcher downloads and verifies [ukisai's Swift IQ2_XXS weights](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF/tree/main/IQ2_XXS), the associated IQ4_NL Engram table, the AtomicChat F16 vision projector and the RadixArk DFlash2 drafter. It converts the drafter to Q8_0 GGUF. The Swift profile uses **Q4 KV** on the GPU. The default directory layout follows.

```text
models/
  Swift-Qwen4-35B-A3B-IQ2_XXS-00001-of-00002.gguf
  Swift-Qwen4-35B-A3B-IQ2_XXS-00002-of-00002.gguf
  mmproj-Qwen4-35B-A3B-F16.gguf
  dflash2/
    qwen4-dflash2-q8_0.gguf
```

For guarded windows of 65,536 tokens or fewer, the launcher selects [ISTA-DASLab GSQ-RCO IQ2_S](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) with **Q8 KV** on the GPU. Use the same context when fetching and launching, for example `.\xvi.exe --qwen --ctx 32768 --fetch` followed by `.\xvi.exe --qwen --ctx 32768`. Both profiles use the same Engram data. The fetcher reuses the second shard through a hard link when possible and verifies its SHA-256. Changing weight or KV precision may affect answers. See the [Windows VRAM policy](glimmer-vram-policy.md).

Qwen4 uses QSA sparse attention with the model's native index top-k (2,048) unless you override `IE_DSA_TOPK`. The guarded launcher packs weights into 8 MiB slabs by default and loads the F16 vision projector when present.

With DFlash2 enabled, the launcher passes `--draft 7` and `models\dflash2\qwen4-dflash2-q8_0.gguf` to the server. The guarded defaults use a 32,768-token proposal vocabulary (`IE_DRAFT_VOCAB=32768`) and disable single-token weight prefetch (`IE_PF=0`). The target still verifies proposals against its full vocabulary.

## Launcher defaults and reasoning controls

Qwen4 defaults through `xvi.exe --qwen`:

- `--ctx 270336` with automatic prefill chunk selection. Use `--ctx N`, `--chunk N` or `--draft on` to require specific settings.
- `--think-temp 0.6 --temp 0.7 --top-k 20 --top-p 0.95 --effort medium`
- **`--reasoning-budget 16384`** or the selected context length, whichever is smaller. The server closes an open reasoning block at this limit and continues the answer within the request's completion limit.
- **`--dry-multiplier 1.05`** — dry-loop repetition penalty (base 1.75, allowed length 24) when sampling with temperature > 0.

The reasoning budget and repetition penalty are launcher defaults and can be changed per launch (`.\xvi.exe --qwen --reasoning-budget 0` for unlimited, or `--dry-multiplier 0` to disable) or per request (`reasoning_budget`, `dry_multiplier`, `dry_base`, `dry_allowed_length` in the JSON body). In an earlier test the server log showed `loop penalty 1.05/1.75/24` and, with a request override of `reasoning_budget: 32`, `closed reasoning at 32 tokens` while still finishing the answer normally.

## Run and check

```powershell
.\xvi.exe --qwen --nowebui
Invoke-RestMethod http://127.0.0.1:8090/health
(Invoke-RestMethod http://127.0.0.1:8090/stats).vram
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

With `chat_template_kwargs.enable_thinking=true` the API returns `reasoning_content` separately from `content`. The launcher's `--effort medium` and reasoning budget apply. To benchmark/serve without speculation use `--no-draft`.

## Performance

See [resident inference measurements](resident-inference.md) and [earlier December 25 runs](benchmarks-2026-12-25.md).

### Historical measurements

Measured on Windows 11, AMD RX 9070 XT 16 GiB, Ryzen 7 5700G, 32 GiB RAM, through `xvi.exe --qwen` with the then-used configuration (270,336 Q8 context, F16 mmproj, DFlash2 on, chunk 1024, DSA top-128, deferred pinned host KV; desktop apps using ~2.2-2.6 GB VRAM):

| Benchmark | Result |
|---|---:|
| Prefill, 15,304-token benchmark prompt (chunk 1024, DSA top-128) | **5,330-5,763 t/s** (2.75-2.97 s); chunk 2048: **5,548-5,897 t/s**; chunk 512: **5,021 t/s** (3.05 s); chunk 4096: timed out >120 s in this environment |
| Code decode, 64 tokens, temp 0, DFlash | **165.7-185.0 t/s** (median 167.0); chunk 512: **228.5 t/s**; chunk 2048: **149.5-186.9 t/s**; chunk 4096: **78.3-84.5 t/s** (paging) |
| Prose decode, 256 tokens, temp 0, DFlash | **not re-measured clean**; under Blender + DWM paging (other apps ~5.2 GB VRAM) 40.2-57.7 t/s; earlier chunk-4096 run 128-131 t/s |
| 63K Q8 recall (63,070 tokens) | exact `LARCH-7815`; **4,705 t/s** prefill (13.4 s), **55.1 t/s** decode; crosses the 26,624-token deferred-host-KV threshold |
| 256K Q8 recall | earlier chunk-4096 run: **264,670 tokens**, exact `LARCH-7815`, **5,045-5,243 t/s** prefill, **73-92 t/s** decode, **50.7-52.6 s** wall |
| User agent workload (24 requests, 35K-145K prompts) | average prefill **4,317.5 t/s**, average decode **138.8 t/s**, 64.5% cache hit, no errors |

The code/prose prompts are the standard temperature-0 benchmark prompts from `scripts/bench_qwen4.py` (`code` = Python LRU cache, `prose` = ocean tides); the prefill row is the shared `logs/bench16k_prompt.txt` prompt, which tokenizes to 15,304 tokens with the Qwen4 tokenizer (15,469 with Muse), run with chunk 1024 and `IE_DSA_TOPK=128`. At 16K context and chunk 1024, that build measured **5,977 t/s** (2.56 s) vs old v1.1.2 **5,466 t/s** (2.80 s), about 9% faster. The perceived regression was the 2.8 GB pinned host KV preallocation plus chunk 4096 pushing total committed GPU memory over the 17.1 GB card and paging. Earlier chunk-4096 runs with the preallocated host KV measured 6,141-6,323 t/s prefill and 234-246 t/s code decode on a cooler GPU with less other-app VRAM; those numbers are not comparable when other apps use VRAM. In these tests DFlash helped code generation, while direct decoding was faster on some prose prompts.

### Historical prompt-cache and kernel results

The ~2.7k t/s prefill reported on a follow-up message is the **prompt-cache tail rate**, not a full-prompt slowdown. A 15.3K prompt prefills at **5,330-5,763 t/s** in the earlier benchmark (2.75-2.97 s; earlier 5,194-6,162 t/s at chunk 4096). A follow-up that shares **15,168 cached tokens** and has a **1,515-token uncached tail** reports **2,569-3,064 t/s** (496-590 ms) and decode **106-132 t/s**. The tail is small, and each checkpoint snapshots the 124 MB GDN state (`linear state 124323848 bytes`) plus the conv ring, PLE ring, DFlash KV and hidden row; the snapshot copies dominate the short tail. Full prefill remains 5-6k, and the cached prefix is not recomputed. The same prompt-cache tail effect is why a short follow-up can show a lower prefill rate than the initial prompt.

**Historical memory use.** Qwen4 used about **12.2 GB** at short context with the deferred host KV (`892 arrays (12.42 GB)`, `VRAM free after loading: 3580 MB of 17096 MB` at chunk 1024, `3772 MB` at chunk 512 in the earlier benchmark); the old preallocated host KV used ~15 GB and paged with 2-3 GB of other apps. DWM, browsers, Blender, Discord, Spotify and similar apps can use 2-5 GB. When total VRAM exceeds the card, the GPU pages to system RAM and prefill/decode collapse (we measured **3.1-6.9 GB/s** copy bandwidth and **40-87 t/s** code decode with Blender + DWM using ~5.2 GB VRAM). Close GPU-heavy apps before launching Qwen4; `--chunk 512` saves ~145 MB if needed. The IQ2_S weights alone are 12.4 GB, so there is little headroom for other VRAM users.

The server warms up the GPU before it reports ready (short and prose-like prompts plus four full-chunk prefill runs, each with DFlash decode; about 3.6 s in the earlier benchmark), but the first request after a longer idle still pays a clock-ramp cost; subsequent requests run at the warm rates above. Short prompts (32-95 tokens) use the expert GEMM path (`IE_QWEN4_MOE_MIN=32`), cutting 32-80-token prefill by 19-41% (64 tokens 72.0 -> 46.0 ms). The web UI's **API & Stats** tab shows the copyable API base URL and model ID, live prefill/decode speed, TTFT, the last request, averages and recent requests from `GET /stats`. The chat page sends no fixed `max_tokens`; the 16,384-token reasoning cap closes the thinking block and continues into the answer.

The earlier build used a 128x64 double-buffered WMMA tile for the grouped expert GEMMs (`ie_gemm_rq_exp_*`), BF16-pair F32 GEMM (`ie_gemm_f32_bf16_g12`), 128-row Q8R GEMM (`ie_gemm_q8r_t128`), batched embeddings, gfx12 HC upmix/RN fusion (`T >= 256`), and exact Q4_K raw/Q8 paths for the MoE experts. The direct Qwen4 embedding and HC kernels keep token-for-token parity against the baseline greedy run.

gfx12 kernel rounds (validated bit-identical on captured launches, PPL within run-to-run noise):

- **DSA sparse attention (`ie_attn_dsa_tok_v2`)**: the `nsplit == 1` epilogue is now distributed across the 8 waves (each wave w writes its own 32-dim block `w` of the head, no LDS round-trip or extra barriers) and the softmax rescale uses the branchless `av_exp2f` (hardware `v_exp_f32`, `-inf -> 0`). kbench isolated: 120 -> 55 us (-54%); 16K prefill end-to-end stays within noise (kernel is a small part of the chunk).
- **GDN prefill (`ie_gdn_seq_f16_gnorm`, `ie_gdn_wy_wmma`)**: single-WMMA f16 kernels on gfx12 (1 WMMA per tile instead of 3, LDS 40.8 -> 28.3 KB, rewritten seq epilogue with chunk-padded LDS). kbench: seq 1550 -> 854 us (-45%), wy 692 -> 501 us (-27.5%). PPL 12.0218 -> 12.0294, KLD mean 0.0357, 16K prefill 6,209 -> 6,446+ t/s.
- Tools: `engine/build-win.sh` (full Q8 HSACO build) and `engine/tools/kbench.c` (single-kernel replay vs REF, `--force` timing-only mode for nondeterministic refs).

## Vision and tools

- **Vision:** `mmproj-Qwen4-35B-A3B-F16.gguf` is loaded automatically with zero persistent VRAM. In an earlier test a blue-circle-on-red test PNG returned "A blue circle on a red background."
- **Tools:** OpenAI-style `tools` return standard `tool_calls` with JSON `arguments`. An earlier test used `get_weather(city="Tokyo")`.
- **Streaming:** `stream_options.include_progress=true` sends prefill progress events; `include_usage=true` returns final timing/usage.

## How memory is used

- The GPU holds the transformer weights, token embeddings (IQ4_NL for Swift, BF16 for RCO) and any enabled drafter. Qwen4 still requires its **10.73 GiB IQ4_NL Engram/PLE table** mapped in host memory. The CPU gathers the needed rows for transfer. Input and output also use host buffers.
- The launcher preallocates the KV cache for all ten full-attention layers and the QSA index for the full requested window on the GPU. Windows can still evict memory between checks. See [VRAM diagnostics](../engine/SERVE.md#vram-diagnostics) for handling `vram_pressure`.
- Recurrent-state checkpoints in host RAM let follow-ups reuse a common prefix. Restarting clears these checkpoints.
- `--allow-vram-paging` disables the checks and selects the RCO IQ2_S weights with Q8 KV at any context. At 270,336 total positions, prompts beyond 26,624 tokens can trigger a roughly 2.7 GiB pinned host KV allocation.

## Reproduce

```powershell
.\xvi.exe --qwen --fetch
.\xvi.exe --qwen --restart
python scripts\bench_256k.py --out logs\qwen-256k.json
python scripts\bench_qwen4.py --tokens 256 --table
.\xvi.exe --stop
```

At the default window, `bench_256k.py` uses 12,600 inventory entries. It checks for at least 262,144 fresh prompt tokens, the exact randomized code and passing VRAM guard samples. See the [validation procedure](resident-inference.md#validate-256k-input).
