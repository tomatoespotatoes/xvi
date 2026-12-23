# Qwen4-35B-A3B on the Radeon RX 9070 XT

Run `.\rafer-rdna4.exe --qwen` (or `Launch-Qwen4.bat`, which calls `rafer-rdna4.exe --qwen %*`) to start the managed background server and open the local chat page. The server listens on **http://127.0.0.1:8090/v1** with model id **qwen4-35b-a3b** and no API key on loopback. Use `--nowebui` to skip opening the browser, `--status` to inspect the active server, and `--stop` to release VRAM.

## Files and context

Place the matching split GGUFs, vision projector and DFlash2 drafter under `models/`:

```text
models/
  Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf
  Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf
  mmproj-Qwen4-35B-A3B-F16.gguf
  dflash2/
    qwen4-dflash2-q8_0.gguf
```

The launcher default is **270,336 total tokens** with **Q8 KV** (full 256K window plus verification room), chunk 4096, QSA sparse long-context attention with top-128 (`IE_DSA_TOPK=128`), F16 vision projector and DFlash2 drafting. The 10.73 GiB IQ4_NL Engram/PLE table stays memory-mapped on the host. The server reports `892 arrays (12.42 GB)` and `VRAM free after loading: ~3,772 MB of 17096 MB` with the real launcher profile.

The server enables `--draft 7` with `models\dflash2\qwen4-dflash2-q8_0.gguf`, uses the launcher env (`IE_DRAFT_VOCAB=65536`, `IE_DFLASH_HEAD=q8`, `IE_TREE_B=7`, `IE_TREE_VC=...`, `IE_TREE_TD=1.95`, `IE_QWEN4_KV_HOST=10`, `IE_QWEN4_KV_SPARSE_FROM=2048`, `IE_SLAB_MB=32`, `IE_DSA=1`, `IE_DSA_TOPK=128`) and leaves Saluki off for Qwen. Prompts up to 26,624 tokens stay resident in the VRAM staging slab (`IE_QWEN4_KV_HOT` path); longer prompts switch transparently to pinned-RAM KV with block staging, preserving full 256K Q8 recall.

## Launcher defaults and reasoning controls

Qwen4 defaults through `rafer-rdna4.exe --qwen`:

- `--ctx 270336 --chunk 4096`
- `--think-temp 0.6 --temp 0.7 --top-k 20 --top-p 0.95 --effort medium`
- **`--reasoning-budget 16384`** — an open reasoning block is closed after 16,384 thinking tokens, then the model continues into the answer within the request's completion limit.
- **`--dry-multiplier 1.05`** — dry-loop repetition penalty (base 1.75, allowed length 24) when sampling with temperature > 0.

Both are launcher defaults and can be changed per launch (`.\rafer-rdna4.exe --qwen --reasoning-budget 0` for unlimited, or `--dry-multiplier 0` to disable) or per request (`reasoning_budget`, `dry_multiplier`, `dry_base`, `dry_allowed_length` in the JSON body). Verified on the current build: the server log shows `loop penalty 1.05/1.75/24` and, with a request override of `reasoning_budget: 32`, `closed reasoning at 32 tokens` while still finishing the answer normally.

## Run and check

```powershell
.\rafer-rdna4.exe --qwen --nowebui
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

## Latest measured performance

Measured on Windows 11, AMD RX 9070 XT 16 GiB, Ryzen 7 5700G, 32 GiB RAM, through `rafer-rdna4.exe --qwen` at the defaults above (270,336 Q8 context, F16 mmproj, DFlash2 on, chunk 4096, DSA top-128):

| Benchmark | Result |
|---|---:|
| Prefill, 16,384-token prompt (chunk 4096, DSA top-128) | **5,692 t/s** (2.88 s) |
| Code decode, 256 tokens, temp 0, DFlash | **147.1-258.2 t/s** (latest warm **258.2**, `mtp 6.10`) |
| Prose decode, 256 tokens, temp 0, DFlash | **78.1-139.4 t/s** (latest warm **139.4**, `mtp 2.23`) |
| Code decode, 256 tokens, no draft | **151.6 t/s** warm (cold 110.2) |
| Prose decode, 256 tokens, no draft | **152.2 t/s** warm (cold 98.3) |
| Short prompt prefill (39-64 tokens) | 281-335 t/s (includes request overhead) |
| Thinking/reasoning check (`17*23`) | 101 tokens, 138.4 t/s, `mtp 5.67` |
| 256K Q8 recall | **264,670 tokens**, exact `LARCH-7815`; 4,576 t/s prefill, 78.0 t/s decode, 58.0 s wall |

The code/prose prompts are the standard 256-token temperature-0 benchmark prompts from `scripts/bench_qwen4.py` (`code` = Python LRU cache, `prose` = ocean tides); the prefill row is a 16,384-token benchmark prompt run at the launcher defaults (chunk 4096, `IE_DSA_TOPK=128`). Warm runs are higher because the first request of a session includes GPU clock ramp-up; both ranges are reported. DFlash wins code strongly (258.2 vs 151.6 t/s); on prose its 2.23 mtp verification overhead is slightly slower than direct decode (139.4 vs 152.2 t/s), so `--no-draft` is the faster choice for prose-only workloads.

Direct kernel-path work retained in this build: batched embeddings, gfx12 HC upmix/RN fusion (`T >= 256`), Saluki raw GEMM kernels when enabled, raw IQ3_S handling for the 30 IQ3_S tensors, and exact Q4_K raw/Q8 paths for the MoE experts. The direct Qwen4 embedding and HC kernels keep token-for-token parity against the baseline greedy run.

## Vision and tools

- **Vision:** `mmproj-Qwen4-35B-A3B-F16.gguf` is loaded automatically with zero persistent VRAM. Verified on the current build: a blue-circle-on-red test PNG returned "A blue circle on a red background."
- **Tools:** OpenAI-style `tools` return standard `tool_calls` with JSON `arguments`. Verified on the current build with `get_weather(city="Tokyo")`.
- **Streaming:** `stream_options.include_progress=true` sends prefill progress events; `include_usage=true` returns final timing/usage.

## How memory is used

- The GPU reads input embeddings in the original BF16 representation from pinned host memory. Expert projection kernels dispatch by GGUF type and batch size.
- Ten full-attention layers keep the full Q8 history in about 2.7 GiB of pinned host RAM and stage active blocks on the GPU. Prompts up to 26,624 tokens stay in the VRAM-resident short-context KV staging slab first. Qwen's sparse index uses the optimized top-128 setting (`IE_DSA_TOPK=128`, 32 complete blocks per query) by default; the active speculative path is handled separately.
- The server keeps recurrent-state checkpoints in memory so a follow-up that edits only the end of a long document can reuse the prefix. Restarting clears the cache.

## Reproduce

```powershell
.\rafer-rdna4.exe --qwen --restart
python scripts\bench_qwen4.py --tokens 256 --table
.\rafer-rdna4.exe --stop
```

For the 256K Q8 recall test, use the 12,600-record inventory prompt with the special code `LARCH-7815` near the start (the Qwen tokenizer gives 264,670 tokens for this template) and confirm the server-reported prompt token count and exact returned code.
