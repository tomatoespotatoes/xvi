# Muse Glimmer 1.5 30B on rafer-rdna4

Run `.\rafer-rdna4.exe` to open [local chat](http://127.0.0.1:8090/) (or `.\rafer-rdna4.exe --muse` directly; add `--nowebui` to skip opening the browser). The local API is at `http://127.0.0.1:8090/v1`. The runner listens on loopback without an API key.

The RX 9070 XT has 16 GiB of VRAM. [AtomicChat's full Q8_0 weights](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) alone occupy 29.61 GB. This profile uses the publisher's mixed-IQ weights, **Q8_0 keys and values on all 52 layers** and an optional Q4_0 DFlash2 draft model. The target model verifies the draft. The auxiliary drafter has a separate short FP16 cache.

The context limit is **270,336 total tokens**. A 262,144-token formatted prompt leaves 8,192 positions for a reply and speculative verification. Count the system message, history and formatting as part of the prompt. The long benchmark checks the server's actual count and all three answers.

The vision projector file is `models\mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf` (3.67 GB). It is optional for text-only use and is loaded automatically when present.

## Build and download

For a fresh checkout, follow the [Windows setup](../README.md#build) for LLVM-MinGW, Git Bash and the ROCm wheels. Rebuild the host programs and GPU modules together. From Git Bash at the repository root, run

```bash
export PATH="$PWD/.rocm-venv/Scripts:$PATH"
python -m pip install numpy gguf ml_dtypes
OPENBLAS_NUM_THREADS=1 sh engine/build-win.sh test
```

In PowerShell, use the following commands. Downloads go in `models`. The fetcher pins the [AtomicChat release](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/tree/f20fac75066605b274f66f86defa22bc4533fe5f) and checks each file's byte count and SHA-256. It uses `huggingface_hub` when installed and can resume a curl download otherwise.

```powershell
.\rafer-rdna4.exe --fetch
.\rafer-rdna4.exe --muse
.\rafer-rdna4.exe --status
python scripts\bench_qwen4.py --tokens 256 --table
python scripts\bench_qwen4.py --records 18710 --multi --followup --min-context 262144 --progress --tokens 256 --table
.\rafer-rdna4.exe --qwen
.\rafer-rdna4.exe --stop
```

The runner checks that an existing process belongs to this checkout, port and model family before switching or stopping it. A switch ends any current generation and releases the old model. Open tabs refresh their model name on focus. Start a new chat to discard previous turns. The standalone [Qwen4 guide](qwen4-rdna4.md) documents its profile; `Launch-Qwen4.bat` and `Launch-Glimmer-1.5.bat` in the parent folder start either supported model.

### Weight choices

This checkout supports one Muse target: `Muse-Glimmer-1.5-30B-Uncensored-RCO-8700M-IQ2_XXS_RM.gguf` (8.70 GB). The separate `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf` adds 1.57 GB. Only this target and its optional drafter are provisioned or supported by the launcher.

```powershell
.\rafer-rdna4.exe --fetch
.\rafer-rdna4.exe --muse
```

`--no-draft` disables speculation. Use `--ctx` to change the total capacity, `--chunk` for prefill batch size, `--dry-run` to print the launch command, `--restart` to reload and clear the prompt cache, and `--port` to select a loopback port. Server logs go to `logs\rafer-8090.log` for the default port. Large batches and other GPU applications can trigger Windows paging even when some VRAM looks free; check the running server with `--status`.

## Chat and API

The browser streams text and renders code blocks. It accepts UTF-8 text attachments up to 4 MiB per file. Messages stay in the current page and the running model's prompt cache. Refreshing the page clears its conversation. The browser stores the theme preference locally. Muse accepts system, user, assistant and tool messages. Image attachments and data:image image_url content parts are accepted when `mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf` is in `models/`. OpenAI-style `tools` are rendered with Muse's ATEM `<atem:function_calls>` format and assistant tool calls are returned as standard `tool_calls` with `arguments` JSON strings, both in non-streaming and streaming responses; tool results are rendered as `<tool_output>` messages and the model answers the follow-up turn.

For image input, keep `mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf` beside the weights. The launcher loads it automatically and the server logs `vision: loaded ... (muse)` when it is active.

```powershell
$body = @{
    model = 'muse-glimmer-1.5-30b-uncensored'
    messages = @(@{role='user'; content='What is 17 times 19?'})
    temperature = 0
    max_tokens = 128
    chat_template_kwargs = @{enable_thinking=$false}
} | ConvertTo-Json -Depth 5
$r = Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8090/v1/chat/completions' -ContentType 'application/json' -Body $body
$r.choices[0].message.content
$r.usage
```

Direct mode opens the user recipient explicitly. To enable thinking, set `chat_template_kwargs.enable_thinking` to true and choose `reasoning_effort` of `low`, `medium` or `high`. The API separates `reasoning_content` and `content`. The page shows a thinking indicator, then the answer.

For a streamed request, set `stream_options.include_progress` to true to receive `prefill` events with `processed`, `total`, `cached` and `tokens_per_second`. They report completed GPU work. Set `stream_options.include_usage` to true for the final timing object. `prompt_token/s` counts newly processed tokens. `response_token/s` counts emitted tokens during decode. The prompt cache can make the next request fast even when a small edited suffix reports a low prefill rate.

## Engine changes

- The loader reads Muse's local and global attention pattern, attention gates, pre- and post-normalization weights, logit scale and soft cap. The chat renderer uses its Llama 4 tokenizer and separates Muse message recipients.
- A GPU lookup reads the original Q2_K token table. It avoids a second, expanded Q8 table. Each local layer uses interleaved rotary positions and a 2,048-token sliding window. The 13 global layers use no rotary transform and keep full-length K and V.
- A Q8 KV row takes 272 bytes per layer per token for keys and another 272 for values. The 39 local layers use 4,096-slot rings in the tested profiles. Together the arrays require about 1.86 GiB at full capacity, before allocator granularity. Global layers are backed as needed in 2 MiB pages. Checkpoints in system RAM preserve reusable state when a prompt changes.
- A gfx1201 matrix kernel shares each KV head across 16 query heads. It prefetches packed bytes and distributes transposed values across shared-memory banks. Short speculative verification batches split the KV scan into independent parts and merge the softmax results.
- The draft model reads features from five target layers. It predicts up to seven tokens using Q4_0 projections and a 32,768-row shortlist copied at the target's original precision. Verification uses the target's full vocabulary.

## Reproduce the checks

Start from a fresh model process for uncached results. The quick benchmark asks an arithmetic question, requests code and prose, then reviews tokenizer source. The long benchmark places three distinct codes near the beginning, middle and end of an 18,710-record manifest. Two follow-ups change the ending to measure prose and code generation against the same long context.

```powershell
.\rafer-rdna4.exe --muse --restart
python scripts\bench_qwen4.py --records 18710 --multi --followup --min-context 262144 --progress --tokens 256 --table
python scripts\bench_qwen4.py --tokens 256 --table
python scripts/check_rafer.py --cancel
.\rafer-rdna4.exe --stop
$env:OPENBLAS_NUM_THREADS = '1'
.\.rocm-venv\Scripts\python.exe engine/tools/muse_check.py --bench
```

Use `python scripts\bench_qwen4.py --temperature 1 --tokens 256 --table` to measure Muse's usual chat sampling. Add `--out logs\run.jsonl` to append each complete benchmark answer and its timings to a local file. The smoke test's optional `--cancel` flag disconnects after the first long-prompt progress update and checks that a new request succeeds. The Python benchmark also accepts `--out path.jsonl` for complete responses and timings, `--progress` to stream prefill updates and `--min-context 262144` to enforce the input size. It discovers the model using `/v1/models`.


### Latest optimized run

The current native path was re-measured after the final kernel work on the same RX 9070 XT / Ryzen 7 5700G machine:

- **Prefill:** 1,024 tokens in **502-516 ms** (`1,985-2,040 t/s`, clean `ie-run.exe` runs; representative **2,040 t/s**). Exact per-256 activation requantization (`ie_requant_sb` + `ie_gemm_ri_*`) is enabled by default on Muse and is bit-identical to the baseline greedy token stream.
- **Decode:** **61.0-61.3 t/s** (`16.3-16.4 ms/token` over 128 steps; representative **61.3 t/s**).
- **Server code decode (256 output tokens, greedy, DFlash):** **130.4-140.0 t/s** (`response_token/s`, warm runs).
- **Server prose decode (256 output tokens, greedy, DFlash):** **72.5-74.9 t/s**.
- **Server short-benchmark prefill (5,739-token review):** **1,806-1,808 tokens/s**.
- **256K Q8 context:** 263,398-token recall prompt passed with the exact code from the start at a 270,336-token context budget.
- **DFlash verdict:** enabled by default. Same-session 256-token greedy runs with DFlash versus --no-draft: code **134.3 vs 57.4 t/s**, prose **74.1 vs 57.4 t/s**; DFlash wins on both.
- **Tool calling and vision:** scripts/check_rafer.py --vision <png>` verifies direct chat, streaming, reasoning recipients, ATEM tool calling, malformed-request rejection and vision input on Muse (`Tool calling passed`, `Vision image input passed`). The F16 `mmproj` is loaded automatically by `rafer-rdna4.exe --muse`.

## Measurements on this machine

The system used Windows, a Radeon RX 9070 XT with 16 GiB, a Ryzen 7 5700G and 32 GB system memory. Times are observations from this desktop, including the effect of other GPU applications. No synthetic KV rows were used. All rates below are tokens per second. Temperature was zero with thinking disabled unless otherwise stated. Speculative acceptance depends heavily on the prompt.

### Short prompts during development

The review prompt had 5,739 tokens. The runner reused 149 prefix tokens on the native review cases. The reference ran the same complete token sequence without a cached prefix. Review decode covers 64 tokens. The code and prose columns give decode rates for separate 188- and 191-token prompts. They use 128 output tokens through the first draft trial and 192 thereafter. These are stage measurements, with both model and runtime changes marked.

| Stage | Target GB | Review prefill | Review decode | Code decode | Prose decode |
|---|---:|---:|---:|---:|---:|
| llama.cpp b13576, Vulkan, warmed | 10.65 | 1,212 | 40.1 | 41.1 | 40.6 |
| Native loader and generic attention | 10.65 | 1,085 | 41.6 | 48.9 | 48.9 |
| Q2_K embedding, 1,024-token batches and long attention | 10.65 | 1,317 | 44.4 | 48.9 | 48.8 |
| Short Q5_K tail fix | 10.65 | 1,323 | 44.3 | 48.8 | 49.0 |
| Q8 matrix attention | 10.65 | 1,368 | 44.4 | 48.7 | 48.7 |
| DFlash2, 32K capacity | 10.65 | 1,306 | 74.2 | 116.2 | 62.3 |
| Split verification, 32K capacity | 10.65 | 1,309 | 84.0 | 114.8 | 60.7 |
| DFlash2, full capacity, static allocation | 9.80 | 1,244 | 62.2 | 115.8 | 56.0 |
| Paged global KV, 512-token batches | 9.80 | 1,323 | 83.0 | 121.4 | 60.0 |
| Packed shortlist and Q4_0 draft projections | 9.80 | 1,318 | 78.0 | 128.7 | 63.6 |
| Shared-memory layout and prefetch, 1,024-token batches | 8.70 | 1,395 | 69.7 | 124.0 | 73.4 |

The Vulkan reference used flash attention, Q8_0 K and V, a single GPU slot and top-four probabilities for comparison. Its first cold 166-token request included startup costs and measured 23.6 prefill and 15.3 decode. Native and reference measurements use their respective server timers. A change of target precision can change the actual generated text.

### DFlash2 tuning on 8.70 GB

The 1,024-token batch tests used 256 output tokens per case. Each side of the table starts with the 5,739-token source review (149 cached), followed by its decode rate, then separate prose and code decode rates. The temperature 1 runs use the chat sampler (top-k 64, top-p 0.95). Each entry is a single run. Sampling changes the generated text and how often the main model accepts a draft. Use the temperature zero runs for repeatable comparisons.

| Draft limit | Min probability | T0 prefill | T0 review | T0 prose | T0 code | T1 prefill | T1 review | T1 prose | T1 code |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | 0.30 | 1,452 | 72.6 | 72.6 | 128.2 | 1,448 | 62.2 | 72.4 | 136.2 |
| 5 | 0.30 | 1,448 | 77.3 | 84.2 | 123.0 | 1,446 | 71.6 | 74.7 | 141.4 |
| 7 | 0.10 | 1,448 | 70.7 | 73.6 | 126.9 | 1,444 | 59.8 | 68.2 | 135.3 |
| 7 | 0.55 | 1,450 | 74.1 | 80.8 | 139.2 | 1,446 | 71.9 | 66.5 | 148.8 |
| 11 | 0.30 | 1,441 | 51.6 | 52.4 | 87.9 | 1,445 | empty | 48.2 | 90.9 |
| 7 | 0.70 | 1,444 | 71.2 | 71.9 | 133.1 | 1,437 | empty | 67.1 | 139.6 |
| 7 | 0.85 | 1,448 | 65.8 | 69.5 | 128.4 | 1,442 | 62.0 | 69.4 | 143.7 |
| 5 | 0.55 | 1,446 | 75.4 | 79.6 | 127.0 | 1,445 | 73.0 | 72.1 | 135.3 |
| 7 | 0.45 | 1,440 | 75.2 | 80.5 | 135.4 | 1,438 | 66.1 | 67.3 | 132.7 |
| 5 | 0.45 | 1,445 | 75.5 | 83.2 | 128.8 | 1,442 | 67.7 | 74.2 | 118.9 |

To repeat one setting, set `$env:IE_DFLASH_N` and `$env:IE_DFLASH_PMIN` in the shell before restarting the server. The draft limit controls how many tokens the auxiliary model can propose. The minimum probability cuts a proposal short before the target checks it. Neither setting changes the target weights.

Two early temperature 1 reviews sampled a stop token as their very first token. The table marks them as empty. The server now resamples a first-token stop with stop IDs masked for sampled Muse chat. Later tokens retain normal stopping rules. The same source review returned empty text for 4 of 64 seeds before the change and 0 of 64 afterward. Run `python scripts/check_rafer.py --sampled` to check all 64 seeds.

### Intermediate context lengths

The story follows an edit to the end of a three-code prompt. Decode in this table covers 96 to 192 output tokens for the story, and 17 for recall. The early native run replayed nearly the whole prompt after the edit. With checkpoints, 22,544 tokens were reused and the edited prompt was ready in 363 ms in the Q5_K fix run.

| Stage | Recall prompt | Recall prefill | Recall decode | Story decode |
|---|---:|---:|---:|---:|
| Generic attention | 22,643 | 1,033 | 36.0 | 36.5 |
| Q5_K fix and checkpoints | 22,643 | 1,234 | 43.0 | 43.7 |
| Q5_K fix and checkpoints | 65,763 | 1,047 | 41.7 | 41.9 |
| Q8 matrix attention | 22,643 | 1,320 | 43.0 | 43.5 |
| Q8 matrix attention | 65,763 | 1,194 | 41.8 | 41.9 |
| First DFlash2 integration | 22,643 | 1,262 | 69.0 | 44.4 |
| Split verification | 22,643 | 1,265 | 68.7 | 51.2 |
| 9.80 GB, static allocation, paging | 22,643 | 1,196 | 28.5 | 28.8 |
| 9.80 GB, paged KV | 22,643 | 1,279 | 74.8 | 54.2 |
| 9.80 GB, packed draft shortlist | 22,643 | 1,275 | 79.1 | 56.0 |
| 8.70 GB, optimized shared memory | 22,643 | 1,396 | 86.5 | 63.6 |

### Full 256K comparison

Each run recovered `OAK-9347`, `BRIAR-7204` and `PINE-6139` in order. The formatted recall prompt had **262,183 tokens**. The recall answer took 17 tokens. The prose and code requests reused 262,144 and 262,145 tokens respectively and generated 256 tokens each. The last two columns measure sustained generation after long prefill. They are more representative than the short recall answer.

| Target and settings | Cached on recall | Prefill | Recall decode | Prose decode | Code decode |
|---|---:|---:|---:|---:|---:|
| 10.65 GB, direct, 1,024-token batches | 11,361 | 822 | 36.0 | 36.0 | 36.0 |
| 9.80 GB, Q4_K draft head, batch 1,024, paging | 0 | 827 | 18.5 | 10.3 | 20.5 |
| 9.80 GB, packed draft head, batch 512 | 0 | 824 | 78.5 | 45.1 | 91.4 |
| 9.80 GB, optimized attention, batch 512 | 0 | 977 | 81.5 | 48.0 | 96.2 |
| **8.70 GB, optimized attention, batch 1,024** | **0** | **1,014** | **74.9** | **56.8** | **95.7** |

The 8.70 GB run took 258.6 seconds to process the full prompt. The follow-up prompts took 342 ms and 419 ms to process after prefix reuse. The optimized 9.80 GB run took 268.4 seconds to process the full prompt. It also achieved 1,397 review prefill, 85.6 review decode, 125.1 code decode and 65.8 prose decode on the 256-output-token short benchmark.

### Allocation tests

The 9.80 GB model ran with 512-token chunks, the full context backed up front and 192 output tokens per benchmark. Rates include the review prompt and separate short code and prose requests.

| Allocation size | Review prefill | Review decode | Code decode | Prose decode | Process shared MiB |
|---|---:|---:|---:|---:|---:|
| 8 MiB | 1,393 | 110.1 | 129.1 | 63.6 | 93 |
| 16 MiB | 1,391 | 109.9 | 128.3 | 63.9 | 93 |
| Separate allocation for each array | 1,357 | 27.2 | 31.3 | 14.6 | 423 |

### Memory and numerical checks

These are Windows GPU process and adapter counters near completion, in MiB. Free VRAM includes the effect of the desktop. The model runs locally on the GPU and the engine also uses host RAM for prompt checkpoints and driver buffers. The driver can change residency when other apps use GPU memory.

| Profile | Server dedicated | Server shared | Adapter free |
|---|---:|---:|---:|
| 8.70 GB with draft | 12,559 | 93 | 1,987 |

The kernel test checks Q2_K token lookup, Q4_0 draft projections, rotary positions across a ring wrap, local and global Q8 attention and split reductions. For Muse vision, `engine/tests/muse_vision_test.c` compares the GPU encoder against the exact CPU reference (erf GELU, interleaved-pair 2D RoPE, channel-outer pixel shuffle and 3-layer projector). The launcher loads `mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf` for image input.

