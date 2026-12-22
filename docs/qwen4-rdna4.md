# Qwen4-35B-A3B on the Radeon RX 9070 XT

To switch from Muse, run `.\rafer-rdna4.exe --qwen` (add `--nowebui` to skip opening the browser). The unified launcher uses the settings below, starts a background server and opens the local chat page. Use `.\rafer-rdna4.exe --status` or `.\rafer-rdna4.exe --stop` to check or unload it. A model switch clears the active prompt cache. Start a new chat in any previously open tab.

The standalone launcher is `Launch-Qwen4.bat` in the parent folder; it calls `rafer-rdna4.exe --qwen %*`. The server listens on **http://127.0.0.1:8090/v1** and serves **qwen4-35b-a3b**. The default listener has no API key. Keep it on loopback. `rafer-rdna4.exe --stop` frees the GPU. `Launch-Glimmer-1.5.bat` starts the other supported model.

The IQ2_S profile accepts **270,336 tokens in total**, including chat formatting, reasoning, the answer and up to 15 speculative verification slots. With 262,144 prompt tokens, at least 8,177 generated tokens fit. Q8 applies to keys and values and to the DFlash2 draft projections. The main model keeps the original mixed IQ weights. The 10.73 GiB IQ4_NL Engram table stays memory-mapped on the host.

## Files and build

Place the matching split GGUFs and the vision projector in the root `models` directory. The optional DFlash2 file goes in `models\dflash2`.

```text
models/
  Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf
  Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf
  mmproj-Qwen4-35B-A3B-F16.gguf
  dflash2/
    qwen4-dflash2-q8_0.gguf
```

The second shard must provide the correct `per_layer_token_embd.weight` for the checkpoint. If the distributor provides a shared Engram file, a hard link using the expected shard name saves disk space. Matching dimensions alone cannot establish that the table is correct.

For a fresh build, follow the [Windows setup](../README.md#build) to install the ROCm wheels and LLVM-MinGW. Run the following in Git Bash from the repository root. The build and checks use the same Python environment.

```bash
export PATH="$PWD/.rocm-venv/Scripts:$PATH"
python -m pip install numpy gguf ml_dtypes safetensors
OPENBLAS_NUM_THREADS=1 sh engine/build-win.sh test
# Optional, once, for the Qwen4-35B-A3B DFlash2 checkpoint
python scripts/qwen4_dflash_convert.py models/dflash2 models/dflash2/qwen4-dflash2-q8_0.gguf
```

The converter checks the architecture and tensor names, keeps the selector codebooks in BF16, and writes norms as FP32. The server enables speculative decoding automatically when the converted GGUF is present. The target model verifies the proposed tokens.

## Run and check

```powershell
.\rafer-rdna4.exe --qwen
# or from the parent folder: Launch-Qwen4.bat
```

In another PowerShell window, try a request without a reasoning trace.

```powershell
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

For a different port, supply the same `-Port` to both commands. Restart the server to change any setting. The launcher accepts `-Model` for other first shards. The long-context defaults apply only with the matching IQ2_S model and `-Kv q8`.

The native launcher defaults to a 270,336-token Q8 context and chunk 512 on RX 9070 / RX 9070 XT (16 GiB). Vision `mmproj` and DFlash2 are enabled automatically when their files exist. Use `--ctx`, `--chunk`, `--no-draft`, `--nowebui`, `--port`, `--restart`, `--status` and `--stop` as needed. Large chunks or other GPU-heavy programs can still make Windows page VRAM. Use `--chunk 512` or `--no-draft` to leave more headroom without reducing context.

## Latest optimized run

The current Qwen4 native path on the RX 9070 XT / Ryzen 7 5700G machine:

- **Prefill:** 1,024 tokens in **223-229 ms** (`4,475-4,588 t/s`, clean `ie-run.exe` runs; representative **4,514 t/s** at 227 ms). Batched embeddings, gfx12 HC upmix/RN fusion (`T >= 256`) and the Saluki raw GEMM kernels keep all greedy token IDs identical to the baseline run.
- **Decode:** **153.6-154.8 t/s** (`6.46-6.51 ms/token` over 128 steps; representative **154.6 t/s**).
- **Server code decode (256 output tokens, greedy, DFlash):** **249.8-265.1 t/s** (`response_token/s`, representative warm run **265.1 t/s**).
- **Server prose decode (256 output tokens, greedy, DFlash):** **150.7 t/s** (warm runs 149.7-150.7 t/s).
- **Server short-benchmark prefill (6,167-token review, 270,336-token context):** **3,870-3,886 tokens/s**.
- **256K Q8 context:** 264,670-token recall prompt passed with the exact code from the start (prefill **1,468 tokens/s** from a cold cache).
- **DFlash verdict:** enabled by default. Same-session 256-token greedy runs with DFlash versus `--no-draft`: code **261.0 vs 149.3 t/s**, prose **147.2 vs 129.7 t/s**; keep DFlash on and use `--no-draft` only when you want lower VRAM pressure.
- **Tool calling and vision:** `rafer-rdna4.exe --qwen` loads `mmproj-Qwen4-35B-A3B-F16.gguf` automatically; `scripts/check_rafer.py --vision <png>` verifies tool calling, vision and streaming (`Tool calling passed`, `Vision image input passed`).

## RX 9070 XT measurements

This Windows 11 run used a 16 GiB RX 9070 XT, Ryzen 7 5700G and 32 GiB RAM. These are single-request measurements on the same 262,255-token inventory with zero cached prompt tokens. Both runs retrieved the exact code from the beginning. The story and Python columns show separate 256-token generations after a prompt edit, with the history still over 262K.

| Chunk | Prefill time | Prompt tokens/s | Story tokens/s | Python tokens/s |
| ---: | ---: | ---: | ---: | ---: |
| 3,072 | 111.1 s | 2,360 | 69.3 | 95.0 |
| 4,096 | 104.3 s | 2,514 | 67.7 | 106.9 |

With chunk 3,072, two warm runs of the short benchmark gave 139â€“140 tokens/s on prose and 262â€“263 on code. The 6,166-token source review had 16 cached tokens and processed 3,332â€“3,427 new tokens/s. The faster long-prompt setting left roughly 210 MiB of local memory budget at the end of that run. Use `--chunk 4096` to benchmark it explicitly.

These rates depend on the weights staying in local GPU memory. In another test the desktop grew by nearly 0.5 GiB between loading and decoding. With chunk 3,072 the server then used about 300 MiB of extra shared memory, and a story follow-up ran at 12.6 tokens/s. The automatic profile now reserves more space for that variation.

The automatic profile selected chunk 1,024 on the busier desktop. It processed the 262,306-token three-code test in 147.6 seconds (1,777 tokens/s), with zero cached prompt tokens. The response contained all three codes in order. The following edit reused 262,176 tokens and took 497 ms to prepare. Story and Python generation reached 69.5 and 108.6 tokens/s respectively.

### Qwen4 regression check with rafer-rdna4

The launcher loaded the same Qwen4 weights, Q8 KV and DFlash2 profile. With a fresh prompt cache, `python scripts\bench_qwen4.py --records 12485 --multi --followup --min-context 262144 --progress --tokens 256 --table` recovered all three codes from 262,306 tokens. Prefill took 146.22 seconds at 1,794 tokens/s. The 24-token recall answer decoded at 86.1 tokens/s. The long story and Python follow-ups reached 68.1 and 81.4 tokens/s after 506 ms and 342 ms of prompt processing.

The current short benchmark processed the 6,167-token review at 3,870-3,886 tokens/s, with the 6,167-token prompt cached in part after the earlier table cases. Code and prose decode measured 249.8-265.1 and 149.7-150.7 tokens/s over 256 output tokens each (warm representative 265.1 and 150.7); review decode measured 104-122 tokens/s. Both the direct and streaming multi-turn chat checks, the tool-calling check and vision input passed at temperature zero on the same desktop. The 256K Q8 recall test used 12,600 records (264,670 prompt tokens) and returned LARCH-7815 exactly. The numbers in the older table below are historical measurements kept for comparison.

## How memory is used

* The GPU reads the input embeddings in their original BF16 representation from pinned host memory. The expert projection kernels dispatch by GGUF type and batch size.
* Ten attention layers retain the full Q8 history in about 2.7 GiB of pinned host RAM. One layer-sized GPU buffer holds all ten layers for short chats. For larger contexts, it stages the union of the four-token blocks selected by Qwen's sparse index during prefill. Decode caches recently used blocks in that same space. Index collisions fall back to separate scratch slots.
* The model's index selects up to 512 complete blocks per query. The unfinished group and active speculative path are handled separately. Only temporary raw index keys wrap around in a ring. This is sparse attention across the full history, so a recall probe cannot guarantee retrieval for every document.
* The server keeps recurrent-state checkpoints in memory. A checkpoint near the last question reduces replay when a follow-up changes only the end of a long document. Restarting clears this cache.

## Reproduce the checks

Run the first two commands before starting the server to give GPU tests their own memory budget. Run the remaining commands with the server running. Start with an empty prompt cache for cold prefill measurements.

```powershell
$python = '.\.rocm-venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
& $python engine/tools/qwen4_qsa_check.py engine/build/ie_kernels_q8.hsaco
& $python engine/tools/qwen4_experts_check.py models/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf --module engine/build/ie_kernels_q8.hsaco

& $python scripts/bench_qwen4.py --records 12485 --multi --min-context 262144 --followup --progress --out logs/long.jsonl
& $python scripts/bench_qwen4.py --records 12485 --min-context 262144 --multi --out logs/multi.jsonl
& $python scripts/bench_qwen4.py --tokens 256 --out logs/short.jsonl
```

The benchmark uses distinct inventory records and sends actual chat requests at temperature zero. It verifies the returned code or codes and checks the server's prompt token count. The JSONL includes the text, cached prefix length, server timings and client wall time. Prefill speed applies to uncached prompt tokens. Decode speed varies with the number of accepted proposals and the type of text being generated.

