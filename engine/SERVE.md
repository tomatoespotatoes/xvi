# ie-serve: an OpenAI-compatible HTTP server

`ie-serve` turns the engine into an HTTP server. Chat front ends (for example Open WebUI) can connect to it directly.

## xvi on Windows

From the repository root, `.\xvi.exe --muse` or `.\xvi.exe --qwen` starts the server on loopback. Omit the model flag for interactive selection. The launcher sets `IE_WEBUI` so `GET /` serves `engine/web/index.html` on the API port. `--nowebui` skips opening a browser. The supported cards are the RX 9070 and RX 9070 XT with 16 GiB.

The Windows launcher defaults to **270,336 total tokens** for both models and allocates the entire live KV cache at startup. If the drafter cannot fit, automatic mode tries direct decoding at the same context length. If neither fits, startup stops. Pass `--ctx N` explicitly to request a smaller window. `--no-draft` disables drafting and `--draft on` requires it. `GET /v1/models` reports `context_length`, `chunk_size` and `draft_tokens`. See the [Windows VRAM policy](../docs/glimmer-vram-policy.md) for the selection order and explicit overrides.

The web UI has two tabs: **Chat** and **API & Stats**. The API & Stats tab shows the copyable API base URL and model ID, context/chunk/draft settings, live prefill and decode speed, TTFT, the last request, averages since start, recent requests, and a copyable `curl` example. It polls `GET /stats` once per second while visible. The chat page sends no fixed `max_tokens`; generation runs until the model stops or the context is full, and Qwen4's reasoning cap (up to 16,384 tokens by default) closes the thinking block and continues into the answer. The server runs a short GPU warmup before it reports ready (a short prompt, a prose-like prompt, and four full prefill chunks, each followed by decode). `IE_SERVE_WARMUP=0` disables it, and `IE_SERVE_WARMUP_TOK` / `IE_SERVE_WARMUP_DEC` / `IE_SERVE_WARMUP_FULL` override the prefill length, decode tokens and full-chunk repeats.

During startup, the WebUI opens as soon as the HTTP listener is available and shows progress from `GET /load-progress`. API clients should wait for `GET /health` to return HTTP 200. While loading, model discovery and completion requests return HTTP 503 instead of exposing a partly initialized model. Once ready, `GET /v1/models` reports the configured token window (prompt and output combined) and the boolean `supports_vision`, which is true only if a projector actually loaded.

![xvi showing real GPU warmup progress](../docs/assets/loading-progress.png)

Muse uses the chat template in its model file (system, user, assistant, tool and images). Its default is a direct answer. Set `chat_template_kwargs.enable_thinking` to true with `reasoning_effort` set to `low`, `medium` or `high` to enable reasoning. The API separates `reasoning_content` and `content`. The chat page shows a thinking indicator and displays the answer. Muse accepts image inputs (`image_url` content parts and browser image attachments) when `models\mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` is loaded; Qwen4 uses `models\mmproj-Qwen4-35B-A3B-F16.gguf` the same way. Both models support OpenAI-style `tools` and return `tool_calls` (Muse uses the template's ATEM `<atem:function_calls>` recipient format internally and converts to standard `tool_calls` for the API). For either profile, streaming clients can opt into completed prefill counts and interval rates with `stream_options.include_progress` set to true. The resulting chunks have an empty `choices` array and a `prefill` object. See the [Muse guide](../docs/muse-rdna4.md) and [Qwen4 guide](../docs/qwen4-rdna4.md) for examples and memory settings.

### VRAM diagnostics

```powershell
(Invoke-RestMethod http://127.0.0.1:8090/stats).vram
```

`guard` indicates whether the launcher enabled residency checks. When enabled, `device_bytes` is the current total of tracked HIP device allocations. `local_bytes`, `nonlocal_bytes` and `budget_bytes` come from a fresh DXGI sample for this process on the selected adapter. The server also reads the Windows GPU process counters for this PID and adapter as `dedicated_bytes` and `shared_bytes`. For `fits` to be true, local and dedicated usage must both cover the tracked allocations, the DXGI budget must have at least 128 MiB left, and shared usage must be within 8 MiB above the DXGI nonlocal charge. This last check catches a displaced layer that driver overhead can mask in aggregate dedicated usage. Pinned transfer buffers can contribute to nonlocal usage. Windows controls eviction, so a passing sample cannot guarantee continuous residency.

The server checks before and after warmup, at request start and periodically during prefill and decode. A failed startup check stops the server. Later pressure sets `/stats` readiness to false and `/health` returns HTTP 503. Image encoding reuses idle prefill memory when possible and checks the budget before allocating additional GPU buffers.

A blocked request returns HTTP 503 with error type `vram_pressure`. An open stream receives an error event followed by `[DONE]`. Treat partial output as incomplete. Free VRAM or reduce the image size and retry. If pressure persists, use `--restart --no-draft` or explicitly choose a smaller window with `--ctx N`.

`--allow-vram-paging` opts out of these checks. For Qwen4 it selects GSQ-RCO IQ2_S and Q8 KV with host staging for long contexts. Direct `ie-serve` launches also skip the Windows launcher's residency policy.

## Terms

- **OpenAI-compatible API**: the paths and JSON format are the same as OpenAI's `/v1/chat/completions`.
- **SSE** (server-sent events): when the request has `"stream": true`, the server sends each piece of text as soon as it is generated.
- **ChatML**: Qwen's chat template. Each message is `<|im_start|>role\ncontent<|im_end|>\n`.
- **Engine thread**: the only thread that uses the model and the GPU. It runs one request at a time, in order.

## 1. Build

Linux (AMD clang 22 or newer; set `GPU_CC` if it is not called `clang`):

```
make
```

Windows (no ROCm install; the ROCm wheels in `.rocm-venv` supply clang and the HIP runtime, see the README quick start):

```
sh build-win.sh
```

Both build `ie-serve`, `ie-run` and every code object in `build/`: `ie_kernels.hsaco`, `ie_saluki_kernels.hsaco`, `ie_vision_kernels.hsaco`, `ie_inkling_kernels.hsaco` (legacy test build), the q8 and q4 KV variants and the megakernels. `ie-serve` looks for the Saluki and vision code objects next to the file given with `--hsaco`.

## 2. Start

On Windows, the supported launchers are `xvi.exe` and the two parent-folder bats:

```
Launch-Qwen4.bat          # xvi.exe --qwen %*  (Qwen4-35B-A3B, mmproj, optional DFlash2)
Launch-Glimmer-1.5.bat    # xvi.exe --muse %*  (Muse Glimmer 1.5 30B, mmproj, optional DFlash2)
```

Starting the other model switches the shared background server. The [Qwen4 profile](../docs/qwen4-rdna4.md) uses native QSA sparse attention, a reasoning cap of up to 16,384 tokens and a 1.05 dry-loop penalty. Above 65,536 tokens, the guarded Qwen4 launcher selects Swift IQ2_XXS weights with Q4 KV by default. Windows of 65,536 tokens or fewer use GSQ-RCO IQ2_S with Q8 KV. Use `.\xvi.exe --qwen --fetch` for Swift or `.\xvi.exe --qwen --ctx 32768 --fetch` for RCO. The [Muse profile](../docs/muse-rdna4.md) uses IQ3_XXS weights with Q4_K embeddings and Q4 KV by default. Both profiles load the matching vision projector when present. Use `--dry-run` before launching to inspect the proposed command.

Any model can also be started directly. This example uses the optional Qwen4 RCO files with their projector and DFlash2 drafter.

```
./build/ie-serve models/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf --host 127.0.0.1 --port 8000 --ctx 65536 --draft 7 \
    --dflash models/dflash2/qwen4-dflash2-q8_0.gguf --mmproj models/mmproj-Qwen4-35B-A3B-F16.gguf
```

The server binds the port first, then loads the model. When loading finishes, the log has the line `ie-serve: http://127.0.0.1:8000/v1`.

Note: if `--host` is not 127.0.0.1, every device on the network that can reach this address can use the model. In that case set `--api-key`.

| Option | Default | Description |
|---|---|---|
| `--backend gpu\|cpu` | gpu | cpu is only for small-model tests |
| `--host ADDR`, `--port N` | 127.0.0.1, 8000 | Listen address and port |
| `--api-key KEY` | none | Requests must carry `Authorization: Bearer KEY`. The environment variable `IE_API_KEY` can also be used |
| `--name ID` | the model file's `general.name` | Model name returned by `/v1/models`. Whitespace is replaced with `-` (Open WebUI does not accept model names with spaces), for example `Qwen3.8-27B` |
| `--ctx N` | 8192 | Maximum number of tokens for prompt plus output. The KV cache is allocated at this size (see "Context length" below) |
| `--draft D` | 3 when there is an MTP head or `--dflash`; else 0 | Number of drafts per step (1 to 8, GPU only); 0 turns drafting off. Qwen4 and Muse launchers use 7 when DFlash is selected (context drafting and DFlash also use this verify space) |
| `--dflash FILE` | none | Also loads the DFlash 2 drafter; at each step, DFlash or MTP is chosen by measured speed. Drafts default to 3 unless `--draft` is given. Not together with `--dspark` |
| `--dspark FILE` | none | Legacy DSpark speculative drafter option; not used by the Qwen4 or Muse profiles |
| `--hsaco FILE` | `build/ie_kernels.hsaco` | The GPU code object. The Saluki and vision code objects are read from the same folder |
| `--lora FILE` | none | A Qwen3.5/3.8 GGUF LoRA for the target's FFN and full-attention projections |
| `--mmproj FILE` | none | Multimodal ViT vision projector GGUF (`qwen3vl` for Qwen4 and `muse` / `llama` vision tower for Muse Glimmer 1.5). The launchers auto-detect `models\mmproj-Qwen4-35B-A3B-F16.gguf` and `models\mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` |
| `--draft-pmin P`, `--mtp FILE` | 0.6, none | Same as `ie-run` |
| `--chunk N` | 1024 for Qwen4 / 512 otherwise (`IE_CHUNK` overrides) | Tokens per prefill chunk (1 to 4096). For Inkling2, `gpu_chunk_clamp()` guards VRAM and an oversized chunk shrinks while the free VRAM is below `IE_CHUNK_VRAM_MIN_MB` (default 2048) plus the extra the chunk needs. `IE_CHUNK_LONG_512=1` forces 512 at long contexts |
| `--temp T`, `--top-k K`, `--top-p P` | by thinking mode | Used when the request does not give these parameters. Without them: a thinking request uses the model file's `general.sampling.*`, or 0.6, 20, 0.95 if the file has none; a request without thinking uses 0.7, 20, 0.8. `--think-temp T` then sets the thinking temperature alone (the Qwen4 launcher passes 0.6). The values in use are in the log line `ie-serve: default sampling` and in each `queued` line |
| `--dry-multiplier M`, `--dry-base B`, `--dry-allowed-length N` | 0 (off; Qwen launcher passes 1.05), 1.75, 24 | The loop penalty, sampling only (`temp > 0`): a candidate that would continue a span of at least N tokens already in this answer loses `M * B^(match - N)` from its logit. Only the output counts, not the prompt; `</think>` starts new spans. A request may set `dry_multiplier`, `dry_base`, `dry_allowed_length` |
| `--tool-temp T` | -1 (off) | A non-thinking request that carries `tools` and sets no `temperature` uses T (a thinking request, such as an `omp` session, keeps the thinking temperature and the loop penalty). Sampling only, so 0 (greedy) has no loop penalty. A request's own temperature wins |
| `--no-think` | off | Appends an empty `<think></think>` to the end of the prompt; the model does not output its reasoning |
| `--effort E` | xhigh | Reasoning effort when thinking: `low`, `medium`, `high` or `xhigh`; an unknown value is rejected with HTTP 400 (a request's `reasoning_effort` or `chat_template_kwargs.reasoning_effort` takes the same values) |
| `--reasoning-budget N` | 0 (unlimited; Qwen launcher passes up to 16384) | For Qwen chat with thinking enabled, close the reasoning block after N generated tokens and continue the answer within the request's completion limit |
| `--queue N` | 8 | Maximum number of queued requests. Beyond that, HTTP 503 is returned |
| `--no-cache` | off | Turns off the prompt cache; every request is computed from position 0 |
| `--think-in-content` | off | Writes the reasoning into `content`, wrapped in `<think>…</think>` (old format). Default: the reasoning is in the `reasoning_content` field and `content` holds only the answer |
| `--show-template` | - | Prints the chat template in the model file, then exits |

Environment variables that change how the server starts or streams (the cache variables are in "Prompt cache"):

| Variable | Effect |
|---|---|
| `IE_CHUNK` | The prefill chunk when `--chunk` is not given (see `--chunk`) |
| `IE_PREFILL_PROGRESS` | Tokens between streaming prefill progress events (and live `/stats` updates). The launchers use 8192 for Qwen4 and 2048 for Muse; set 16384/8192 to disable mid-prefill updates for maximum prefill speed (each update synchronizes the GPU) |
| `IE_SERVE_WARMUP=0` | Disables the startup GPU warmup (default on: short and prose-like prompts plus four full-chunk prefill runs with the selected decode mode) |
| `IE_SERVE_WARMUP_TOK`, `IE_SERVE_WARMUP_DEC`, `IE_SERVE_WARMUP_FULL` | Override the full-chunk warmup prefill length, the decode tokens per warmup run (default 64) and the full-chunk repeats (default 4) |
| `IE_STREAM=0` | Keeps every weight in host memory until the whole model is read, instead of sending each finished layer's matrices to the GPU as the file is loaded |
| `IE_DRAFT_HEAD=q8` | Keeps the MTP draft head at Q8_0 instead of building the smaller draft head |
| `IE_DRAFT_VOCAB_DIR` | The folder with the draft-vocabulary shortlist maps that `IE_DRAFT_VOCAB` names |
| `IE_DS_W1_HOST=1` | Keeps the DSpark Markov embedding table (`markov.w1.weight`) in pinned host memory instead of VRAM (default: VRAM) |
| `IE_DRY_TOOL_PAUSE=0` | Keeps the loop penalty active inside tool-call blocks (it is paused there by default) |
| `IE_HIP_DEVICE=N` | Selects the GPU for `scripts/env-rocm.ps1` via `HIP_VISIBLE_DEVICES`. The guarded Windows launcher requires automatic selection and rejects these overrides |

## 3. API

| Method and path | Description |
|---|---|
| `GET /health` | Returns HTTP 200 with `{"status":"ok"}` when ready or 503 with status `loading` or `vram_pressure`. The key is not checked |
| `GET /stats` | Live and aggregate request statistics: model/context/chunk/draft metadata, `ready`, [`vram`](#vram-diagnostics), `live` (phase, prefill progress and rate, decode rate, TTFT, elapsed), `last` request, `averages` since start, and `recent` (last 12 requests). Also available as `/v1/stats`. The key is not checked |
| `GET /v1/models` | Returns one model with `context_length`, `chunk_size`, `draft_tokens` and `supports_vision` |
| `POST /v1/chat/completions` | Chat. Supports `messages`, `stream`, `stream_options.include_usage`, `max_tokens` (or `max_completion_tokens`), `temperature`, `top_p`, `top_k`, `seed`, `dry_multiplier`, `dry_base`, `dry_allowed_length`, `reasoning_effort` (or `chat_template_kwargs.reasoning_effort`), `reasoning_budget` (request override, 0 for unlimited; Qwen thinking only), `chat_template_kwargs.enable_thinking`, `tools`, `tool_choice` (only `"none"` is recognized). `n` other than 1 returns HTTP 400 |

The paths also work without the `/v1` prefix (`/health`, `/models`, `/chat/completions`).

The role in `messages` can be system, user, assistant or tool (developer is treated as system). Content may be a string or an array of OpenAI content parts (`text`, plus `image_url` when `--mmproj` is loaded).

### Quantized model formats

The loader reads Qwen4's mixed IQ/MoE experts and Muse Glimmer 1.5's Magnitude IQ3_XXS dense matrices through the quantized matmul paths (`src/model.c`, `src/hip.c`). Qwen4's split Engram shard stays memory-mapped on the host, and Muse's Q4_K embeddings use exact on-GPU lookup (`ie_muse_embed_q4k`) with no expanded Q8 copy. Muse IQ3_XXS uses the exact raw single-token kernel and the generalized Saluki IQ3_XXS TR9 verify/prefill kernel (7-draft DFlash verifies 8 tokens per step); Q8_0 K/V projections use the Q8 GEMV paths.

### Multimodal vision (`--mmproj`)

When started with `--mmproj FILE`, `ie-serve` auto-detects the projector architecture (`qwen3vl` for Qwen4, and the Muse Glimmer 1.5 Llama vision tower with its channel-outer projector) and accepts OpenAI `image_url` content parts (`data:image/...;base64,...` or `file://` URLs). Images are decoded with Windows WIC on Windows and with libpng/libjpeg on Linux, so image input works on every build; PNG and JPEG are supported and any other format is rejected.

- **Qwen4 35B A3B:** `mmproj-Qwen4-35B-A3B-F16.gguf` supplies the Qwen3-VL style patch embedder and merger. The chat page lets you attach PNG/JPEG images directly.
- **Muse Glimmer 1.5 30B:** `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` supplies the window-permuted 2D RoPE, exact erf GELU and 3-layer channel-outer projector.
- **Prompt & disk caching:** Repeated images (keyed by decoded image bytes) hit an 8-slot in-memory vision embedding LRU cache (`vision: cache hit`), and multi-turn follow-ups reuse cached vision KV rows in RAM. Disk checkpoints stop at the first image position so pre-image system prompts remain disk-cached without writing non-reconstructible vision KV rows to disk.

The server builds the prompt from the template in the model file (`--show-template`), handling text, images and supported tool calls. The description below is for the Qwen ChatML template. Muse Glimmer 1.5 uses its Llama chat renderer in `src/chat.c`; legacy `IE_CHAT_TEMPLATE=qwen|mimo` overrides remain accepted for compatibility.

- When thinking is on, the prompt starts with a system message holding the reasoning effort instruction (there is none for medium).
- The prompt ends with `<|im_start|>assistant\n<think>\n`. So the server adds `<think>\n` at the start of the answer, and the client sees a complete `<think>…</think>` block.
- Earlier answers are written as `<think>\nreasoning\n</think>\n\nanswer`. The reasoning comes from the `reasoning_content` field, or from the text before `</think>` in the content (Open WebUI's format).

The template code is in `src/chat.c`. `build/chat_render request.json` prints the prompt the server builds for a request.

### Tool calls

Term: a **tool call** is when the model does not answer directly but asks the client to run a function and send the result back to the model.

1. When the request has `tools`, the server writes the tool definitions into the leading system message according to the template. For Qwen4 each tool is written as one line of JSON in the template format; for Muse the template's ATEM instructions, metadata, JSON-Schema lines, examples and valid recipients are rendered.
2. Qwen4 calls a tool as `<tool_call>\n<function=name>\n<parameter=param>\nvalue\n</parameter>\n</function>\n</tool_call>`. Muse calls a tool in its recipient message as `<atem:function_calls>\n<atem:invoke name="name">\n<atem:parameter name="param">value</atem:parameter>\n</atem:invoke>\n</atem:function_calls>` (the model may emit the block in a self/commentary message or a tool-recipient message; the server extracts any closed ATEM block).
3. The server converts calls into OpenAI `tool_calls`, sets `finish_reason` to `tool_calls`, and removes the call body from `content`/`reasoning_content`. When streaming, the completed `tool_calls` are sent in the final tool delta before the finish chunk; Muse tool requests buffer each recipient body until its end marker so partial ATEM markup is never streamed as text.
4. Parameter values are converted according to the tool's JSON Schema: `string` type stays a string; for `integer`, `number`, `boolean`, `object` and `array` types, a value that is valid JSON is converted to the matching JSON value.
5. The assistant `tool_calls` in the history (`arguments` is a JSON string) and the results with the `tool` role are written back into the prompt according to the template. Muse renders assistant calls as `to=<name>` ATEM messages and tool results as `<|start|>tool <name>...<tool_output name="name">...</tool_output>` messages.
6. If a call block is incomplete (for example `max_tokens` was reached), the server does not emit `tool_calls` and returns the text normally.

Both Qwen4 and Muse Glimmer 1.5 support OpenAI-style tool calling. `python scripts/check_xvi.py --port PORT` exercises the tool path on either loaded model.

To use tools in Open WebUI: Admin Panel → Settings → Models → edit the Qwen4 or Muse model → Advanced Params → set Function Calling to "Native".

Example:

```
curl -sN http://127.0.0.1:8000/v1/chat/completions \
  -d '{"messages":[{"role":"user","content":"用三段话介绍上海的历史"}],"stream":true}'
```

The prompt in the example is `用三段话介绍上海的历史` ("Introduce the history of Shanghai in three paragraphs").

### Prompt cache

Term: the **prompt cache** means that when a new request's prompt starts the same as the previous request's, the server skips the identical part and computes only the new tokens.

1. The KV cache keeps the tokens of the last request at their positions. The linear attention (GDN) state cannot be rolled back to an earlier position, so the server keeps **checkpoints**: copies of the linear attention state, the convolution ring and the MTP h input after the first N tokens (the KV cache is not copied).
2. A new request continues from the latest checkpoint inside its first tokens that equal the cached ones, and computes only from there. The checkpoints past its first different token are dropped.
3. A request adds checkpoints:
   - at the start of the line where its prompt first differs from the cached tokens (after the last newline token, at most 512 tokens back), so that the next prompt that changes in the same place (an agent's system prompt with a recalled-memories block, a date or a session id near its end) continues from there, even when its first different token comes a few tokens earlier in that line;
   - every `IE_CACHE_EVERY` positions (default 4096; spaced wider if more would fill half the cache);
   - before the last token of the prompt (the same prompt again);
   - at the end of the answer (the next turn of the conversation).
4. At most `IE_CACHE_CKPT` checkpoints are kept (default 16, 2 to 64; `IE_SNAP_HOST=0` keeps sliding-window snapshots in VRAM). A full cache first drops periodic ones, then the least recently used; the places where a prompt changed go last.
5. In a multi-turn conversation, the previous turn's prompt and answer (including the reasoning) are not computed again; only the new user message is computed. A request with another start (an agent's subagent, Open WebUI's title request) writes over the positions past the first different token; the conversation's next request continues from the latest checkpoint before that token.
6. With the cache, the prompt is split into chunks differently than without it, so the numerical results are close but not bitwise identical. With greedy decoding, the answers in the checks were identical (see section 6).
7. With MTP, a stop token inside the drafts is no longer accepted, so the model does not compute past the stop token. The output does not change.
8. The log line of each request: `cached N` with where it continued from (`with the last answer`, `with the last prompt`, `from where a prompt changed`, `from a checkpoint`, `from the disk cache`, `from where a prompt is likely to change`), the tokens in common with the cached ones and the checkpoints kept. With `IE_SERVE_DEBUG=1`, the log prints the tokens around the first different position. Every `IE_HIT_LOG_N` requests (default 10) and when idle, a `cache:` line gives the hit rate: prompt tokens, cached tokens and their share, how many came from the disk cache, and the totals since the start.
9. **Checkpoints where a prompt is likely to change** (`IE_CACHE_MARKS`, default `256,1024,4096`; `0`: none): agents put what changes per session (recalled memories, date, working directory) at the end of the system prompt. A request that computes a long system prompt adds checkpoints at the starts of the lines about 256, 1024 and 4096 tokens before its end, and one at the start of the last user message (a tool result counts). The next session continues within a few hundred tokens of its change, before any earlier session showed where that is. With the disk cache, the distances to the places where system prompts did differ are kept (`policy-splits.txt`, the last 16) and get checkpoints too. `IE_CACHE_MARK_GAP` (128): the least distance to another checkpoint.
10. **Disk cache** (`IE_DISK_CACHE=DIR`; off unless set), as DeepSeek's context caching on disk. The memory cache holds one conversation's tokens: another conversation, or a restart, loses them. With the disk cache, checkpoints go to files in DIR, each with the K/V rows of the positions before it. The rows are in blocks of 1024 positions, each named by a hash of every token up to its end, so a conversation's checkpoints share them. A prompt continues from the furthest checkpoint on disk whose tokens it starts with, when that is further than the checkpoints in memory; when that one is still being written (a quick return), the engine finishes writing it first.
    - **Agent prefixes:** requests whose User-Agent starts with `omp/` or `opencode/` get persistent checkpoints at tool and system boundaries (OpenCode requests need `tools` and `IE_OPENCODE_PREFIX=1`). The engine learns additional positions from exact token matches when tool schemas or system text change. It queues new prefix copies after generation. `IE_OMP_PREFIX=0` disables OMP checkpoints. `IE_OPENCODE_PREFIX=1` enables OpenCode checkpoints; set `IE_DISK_QUEUE_GB` (default 4, clamped to 0.125 - 4) to tune backpressure on disk writes.
    - **What is written:** the places where a prompt differed or is likely to, the latest prompt end and answer end, and the deepest periodic checkpoint below them; under 1024 tokens nothing (`IE_DISK_MIN`). `IE_DISK_ADMIT=all`: every checkpoint.
    - **When:** not after each request. When a request leaves the conversation in memory (its checkpoints would be dropped), when no request came for `IE_DISK_IDLE_S` seconds (default 10; 0: after each request), and before a full memory cache drops one. The engine copies them to host memory (pinned, up to `IE_DISK_PINNED_GB`, default 4); a disk thread writes the files while the next request runs. An agent's session writes nothing between its requests; a server stopped within 10 s of a request loses that request's checkpoints.
    - **Files** (format 3 raw default; opt-in format 4 byte-shuffled adaptive LZ4 via `IE_DISK_LZ4=1` + `IE_DCACHE_UNSHUF=1`, backward-compatible with v3): a 64-byte header with the times the checkpoint was read, sections at 4096-byte offsets, read with unbuffered overlapped / Windows IoRing reads (`IE_DISK_IORING=1` default ON, `=0` opts out; `16 MB` chunks, `8` blocks ahead) and async pipelined H2D KV transfer (`IE_KV_H2D_PIPE=1` default ON, `=0` opts out; `IE_DISK_DIRECT=0`: through the system cache; `IE_DISK_CHUNK_MB`, `IE_DISK_AHEAD`). A snapshot holds the linear attention state, the 3 conv ring slots before its position (the GPU's ring has 32; a resume reads only those) and the MTP h input.
    - **RAM tier & idle pre-warming:** `IE_DISK_RAM_GB` (default 8) keeps recently written/read blocks in host RAM, and `IE_DISK_PREWARM=1` (default ON, `=0` opts out) warms unwarmed disk blocks into host RAM during idle ticks (<= 16 MiB/tick, 8 GiB OS available-RAM guard, 0 GPU calls). `IE_RAM_CACHE_GB=N` (opt-in, default 0) enables OS-guarded Host-RAM Radix L2 caching (including RAM-only mode when `IE_DISK_CACHE` is unset).
    - **Ephemeral side-request immunity:** When a short divergent request arrives while a long conversation is cached, the overwritten KV prefix is stashed and restored afterward so the long conversation survives (`IE_EPHEMERAL_CACHE=0` disables; `IE_EPHEM_FAST=1` default ON uses GPU `K_COPY_LIST` + pinned DMA stash, `=0` falls back to host RAM `kv_io`).
    - **Limit** (`IE_DISK_CACHE_GB`, default 100): over it, files of another setup go first (oldest first), then checkpoints never read, then the rest (least recently used first); checkpoints placed at a split or a mark count as read. Blocks go when no checkpoint needs them.
    - The files are tied to the model, MTP head and hsaco files (size and time) and the cache format (`IE_KV_Q4`, `IE_KV_Q8`, `IE_KV_ROT`, `IE_MTP_EMBED`); files of another setup are not read. Not with the CPU backend's sliding window layers or DFlash (`tools/dcache_*_check.c` run it on the CPU with the tiny models).
    - `IE_DISK_STATE16=1` (off): snapshots stored as int16 with a scale per 128 values, files 42% smaller; the first-token logits after a resume moved by up to 0.12, so it is not the default. Lossless compression saves about 14% and makes no load faster.

### Context length

For managed Windows launches, use `context_length` from `GET /v1/models` when configuring a client. A 262,144-token input leaves 8,192 positions in the default 270,336-token window for chat formatting, the generated answer and speculative verification. Tools, images and any earlier conversation also consume positions. The server limits the answer to the remaining space. The [256K validation procedure](../docs/resident-inference.md#validate-256k-input) uses reported prompt and cache counts to check the actual input.

#### Historical fp16 example on Qwen3.8-27B

The fp16 KV cache in this example uses 69,632 bytes per token (16 attention layers plus the MTP layer).
It used to be 32-bit floating point, at 139,264 bytes per token. Building the kernels with `-DIE_KV_F32` goes back to 32-bit; the host program chooses automatically depending on whether the hsaco has the `ie_kv_f16` kernel.
The attention kernel reads fp16 as f32 and then computes, so the only rounding happens once, when writing to the KV cache.

Measured on the R9700 (32 GB) (Q4_K_M, 3 drafts):

| `--ctx` | KV cache | VRAM use | Result |
|---|---|---|---|
| 65536 (32-bit, old) | 9.1 GB | 31.75 GB | OK |
| 131072 (16-bit) | 9.1 GB | 30.39 GB, 30.79 GB with a 100,000-token request | OK |

The model was trained with a context of 262,144 (`qwen35.context_length`). 128K needs 4,096 position splits, so the split limit `IE_ATT_MAX_SPLIT` was raised from 2048 to 4096.
Note: if the number of splits exceeds the limit, split attention is turned off and decoding falls back to the old single-workgroup kernel. At 100,000 tokens that gives only 1.8 tokens/s.

Perplexity with the fp16 KV cache (wikitext, `ie-run --ppl --ppl-first 256`, 2026-10-09):

| Length | 32-bit | 16-bit |
|---|---|---|
| 4,096 | 5.7318 | 5.7357 |
| 32,768 | 5.3265 | 5.3272 |
| 61,440 | 5.7147 | 5.7148 |
| 126,976 | does not fit | 5.3751 |

The output of MTP speculative decoding is still identical to plain decoding.

Measured at 128K context (101,301 tokens of wikitext plus a question): the first turn prefills in 231 s (about 439 tokens/s; with `--chunk 512`, 193 s, about 526 tokens/s; after `ie_attn_fa2`, a 127K prefill takes 159 s) and outputs 23.3 tokens/s;
the second turn skips 101,300 tokens, prefills in 78 ms and outputs 21.8 tokens/s.

Measured at 64K context (56,248 tokens of code plus a question, no thinking; these are the numbers from before `ie_attn_fa`, after which a 63K prefill takes about 82 s): the first turn prefills in 212 s (about 265 tokens/s) and outputs 26.9 tokens/s;
the second turn skips 56,336 tokens, prefills in 0.3 s and outputs 22.4 tokens/s.

### Speed information

Besides OpenAI's token counts, `usage` carries speeds:

| Field | Meaning |
|---|---|
| `prompt_tokens_details.cached_tokens` | Number of tokens skipped thanks to the prompt cache |
| `response_token/s` | Output speed (after the first token) |
| `prompt_token/s` | Prefill speed (counts only the tokens actually computed) |
| `prompt_ms`, `response_ms` | Prefill and output times (ms) |
| `ttft_ms` | Time from the request arriving to the first output token (includes tokenization, queue wait and prefill) |
| `mtp_tokens_per_step` | With MTP, the average number of tokens obtained per step |

`GET /stats` exposes the same numbers live and as aggregates: `live` (phase, prefill processed/total and rate, decode rate, TTFT, elapsed), `last` (the fields above plus queue/total time, steps, accepted/drafted tokens, dry hits, reasoning-limited flag and finish reason), `averages` (token-weighted prefill/decode rates, mean TTFT, request and token totals, mean MTP tokens per step) and `recent` (the last 12 requests). The web UI's API & Stats tab renders this endpoint and copies the API base URL, model ID and a ready-to-run `curl` example.

When streaming, the last chunk, the one with `finish_reason`, also carries `usage` (llama.cpp does this too), so the client sees it even if it does not request `include_usage`.
Open WebUI shows the whole `usage` in the tooltip of the ⓘ icon under the answer.
Each output token is its own chunk, and a sender thread spreads the tokens of one MTP step (several come out of one verify pass at once) evenly over the time a step takes, so text arrives one token at a time at the decoding rate; a token waits at most about one step, and what is left goes at once when the next step's tokens come. The first content chunk after the reasoning also carries the held-back `</think>` tokens. `IE_STREAM_PACE=0`: one chunk per step, sent as soon as the step ends. Check: `python tools/serve_stream_check.py --port PORT` against a running server.
Every streamed chunk also has a top-level `n_tokens`: the output tokens so far. Other clients ignore it; an Open WebUI filter can turn it into a live tokens-per-second line above the answer.

## 4. Connecting Open WebUI

```
docker run -d --network host --restart always --name open-webui \
  -v open-webui:/app/backend/data \
  -e OPENAI_API_BASE_URL=http://127.0.0.1:8000/v1 \
  -e OPENAI_API_KEY=none \
  ghcr.io/open-webui/open-webui:main
```

1. You start the container with `--network host`. This lets the container reach the host's 127.0.0.1:8000 (use the port you gave `--port`; the launchers use 8090).
2. You open `http://127.0.0.1:8080` in a browser and create the first account (the administrator).

If ie-serve has `--api-key` set, change `OPENAI_API_KEY` to the same key.

For a single-user setup you can add `-e ENABLE_OLLAMA_API=false -e ENABLE_TAGS_GENERATION=false -e ENABLE_FOLLOW_UP_GENERATION=false -e ENABLE_AUTOCOMPLETE_GENERATION=false` to the command.
Reason: ie-serve runs only one request at a time, and these background tasks would queue up the chat. Title generation stays on.

Note: on first start Open WebUI downloads a text embedding model; if the download is slow, port 8080 opens only after 5 to 10 minutes.

## 4b. Connecting omp (the oh-my-pi coding assistant)

1. You edit `~/.omp/agent/models.yml` and add the provider below. `baseUrl` is the server's address (`http://127.0.0.1:8090/v1` with the launchers) and `id` is the server's `--name` (`qwen4-35b-a3b` for `.\xvi.exe --qwen`, `muse-glimmer-1.5-30b` for `.\xvi.exe --muse`).
2. You run `omp --model local/qwen4-35b-a3b`, or pick it in omp with `/model`.

```yaml
providers:
  local:
    baseUrl: http://127.0.0.1:8090/v1
    api: openai-completions
    auth: none
    compat:
      maxTokensField: max_tokens
      supportsDeveloperRole: false
      supportsReasoningEffort: true
      supportsStore: false
    models:
      - id: qwen4-35b-a3b
        name: Qwen4 35B A3B (ie-serve)
        reasoning: true
        input: [text, image]
        contextWindow: 270336
        maxTokens: 16384
        cost: {input: 0, output: 0, cacheRead: 0, cacheWrite: 0}
```

Set `contextWindow` to the active `context_length` from `/v1/models`. For a server on another machine, put its address in `baseUrl` and start `ie-serve` with `--api-key`.

- The reasoning is returned in `reasoning_content` and tool calls are returned in `tool_calls`.
- `reasoning_effort`: low or minimal makes the reasoning shorter; medium adds no instruction; other values (high, xhigh) make the reasoning longer.
- The coding assistant's system prompt and tool descriptions are long (often more than 10,000 tokens). The first request's prefill takes a few seconds; later requests hit the prompt cache.

## 5. Start at boot (systemd)

**Without sudo: a user-level service.**

1. You write the `[Service]` and `[Install]` sections of `tools/ie-serve.service` to `~/.config/systemd/user/ie-serve.service`, delete the `User=` line, and change `WantedBy` to `default.target`.
2. You run `systemctl --user daemon-reload && systemctl --user enable --now ie-serve`.
3. You run `loginctl enable-linger $USER`. This keeps the service running when nobody is logged in, and starts it automatically at boot.
4. You read the log with `journalctl --user -u ie-serve -f`.

**With sudo: a system-level service.**

1. You change the user and the paths in `tools/ie-serve.service`.
2. You run `sudo cp tools/ie-serve.service /etc/systemd/system/`.
3. You run `sudo systemctl daemon-reload && sudo systemctl enable --now ie-serve`.
4. You read the log with `journalctl -u ie-serve -f`.

Each request has clean log lines: a `queued` line with prompt/output limits and sampling settings, a live single-line prefill % bar while processing, then final `prefill` and `decode` summary lines with token counts, speed and MTP tokens per step. The server console is hidden by default when started through `xvi.exe`; `--show-console` (or the `-showcmd` bat variants) displays it, and the launcher also shows a live loading % bar from the server's load progress log.

## 6. Check results on the GPU (2026-10-08)

1. `ie-run` output is unchanged: 917db85 and the new code give identical `ids:` in three settings (no drafts; 7 drafts; 7 drafts plus sampling).
2. The prompt matches the official template: 4 conversations (thinking on, thinking off, multi-turn plus low, medium) were rendered with the Jinja template,
   then tokenized with `llama-tokenize` from llama.cpp b11222. The result is identical, ID for ID, to ie-serve's prompt IDs.
3. Generation: Chinese chat (3 drafts) runs at 51 tokens/s, writing code at 78 tokens/s. Generation stops when the client disconnects.
4. Tool-call prompts: `tools/chat_check.py` renders 5 conversations with Jinja (the same settings as transformers) (with tools, with calls and results, thinking off, without tools),
   and the output is identical, character for character, to `build/chat_render`'s. After tokenizing with `llama-tokenize --no-escape`, it is also identical, ID for ID, to ie-serve's prompt IDs.
   Note: `llama-tokenize` by default converts `\n` in the text to a newline, so `--no-escape` is required for the comparison.
5. Tool-call generation: the model called two tools in one turn (Shanghai, Beijing, `days` is the integer 2); `tool_calls` was returned when streaming;
   after the tool results were sent back, the model gave the correct final answer.

6. Prompt cache: `build/cache_check` first runs prompt A, then "A plus the answer plus 7 tokens" (continues from the end of the answer), then the same prompt again (from the end of the prompt), then the same prompt without the cache; then three prompts with the same first 100 tokens, a line that starts at 91 and other tails (the third differs earlier in that line, at 95, and continues from the checkpoint the second left at 91) and the third without the cache. On the CPU the answers must be the same. The same cache check was run with the supported GPU models through ie-serve.
   - CPU (computed token by token): the sampled answers are identical for Qwen3.5-0.8B (which has linear attention) and the small model. `make test` includes this check on the small model.
   - GPU (27B): with greedy decoding, the answers are identical with or without the cache and with or without MTP. With temperature-1 full-vocabulary sampling, the answers differ, because the prompt chunking differs.
   - Real conversation: a 5,385-token document plus a question; the second turn skips 5,469 tokens, and prefill drops from 6.7 s to 0.13 s.
   - `ie-run` output is unchanged (no drafts, 7 drafts, 7 drafts plus sampling).

To repeat check 4:

```
./build/ie-serve MODEL --show-template > /tmp/tpl.txt
make build/chat_render && python3 tools/chat_check.py /tmp/tpl.txt build/chat_render
```

When changing the template code later, you can set `IE_SERVE_DEBUG=1`; the server then prints each request's prompt IDs, which is used to repeat check 2.

## 7. Tokenizer

`src/tok.c` implements GPT2 byte-level BPE and the pre-tokenization regexes named by `tokenizer.ggml.pre`: `qwen2` (also `deepseek-r1-qwen`), `qwen35`, `flint`, `dbrx`, `inkling2` and `gpt-4o`.
By default it uses a stack-allocated BPE hot path (`IE_TOK_FAST_BPE=1`, `=0` opts out), 4-thread parallel lossless boundary splitting (`IE_TOK_THREADS=4`, `=1` opts out, with piece-boundary fan-out for single-line/minified inputs), and an `ie-serve` segment-level FNV-64 BPE cache (`IE_TOK_SEG_CACHE=1`, `=0` opts out, exact `memcmp` verified; `261,619` tokens in `3.87 ms`, `4.37x` faster than 1T heap BPE, bit-exact IDs).
The Unicode category table `src/tok_unicode.h` is generated by `tools/gen_unicode.py`.

Confirmed: `make tokcheck LLAMA_CPP=../llama.cpp` checks the tokenization against llama.cpp's test vocabularies.
All 46 qwen2 tests and 50 qwen35 tests give identical results.

## 8. Testing on a machine without a GPU

```
pip install gguf numpy
python3 tools/make_tiny_chat_gguf.py ../llama.cpp/models/ggml-vocab-qwen35.gguf build/tiny-chat.gguf
./build/ie-serve build/tiny-chat.gguf --backend cpu --port 18000 --ctx 4096
```

The small model's weights are random, so the output text is meaningless. It is only used to check HTTP, the template, tokenization and streaming.
Environment variables for testing: `IE_EXTRA_STOP=ID` adds a stop token; `IE_SERVE_DEBUG=1` prints the prompt IDs.

## 9. Limits

- Only one request runs at a time. Other requests queue.
- There is one KV cache: a request with another start writes over the positions past its first different token (the checkpoints before that token stay).
- `stop` strings, `logprobs` and `n > 1` are not supported. `tool_choice` only recognizes `"none"`; forcing a call to a specific tool is not supported. Images require `--mmproj`; PNG and JPEG are decoded from `data:image/...` / `file://` URLs.
- Only GPT2 byte-level vocabularies are supported. Chat templates: ChatML for Qwen4 and the Llama chat template for Muse Glimmer 1.5.
- It listens on IPv4 addresses only.
