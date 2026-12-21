# Qwen4-35B-A3B on the Radeon RX 9070 XT

From the repository root, run `.\Start-Qwen4.cmd` and wait for the URL. The server listens on **http://127.0.0.1:8090/v1** and serves **qwen4-35b-a3b**. The default listener has no API key. Keep it on loopback. The console stays open while the model is running. Use Ctrl+C or `.\Stop-Qwen4.cmd` to free the GPU.

The IQ2_S profile accepts **270,336 tokens in total**, including chat formatting, reasoning, the answer and up to 15 speculative verification slots. With 262,144 prompt tokens, at least 8,177 generated tokens fit. Q8 applies to keys and values and to the DFlash2 draft projections. The main model keeps the original mixed IQ weights. The 10.73 GiB IQ4_NL Engram table stays memory-mapped on the host.

## Files and build

Place the matching split GGUFs in the root `models` directory. The optional DFlash2 files go in `models\dflash2`.

```text
models/
  Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf
  Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf
  dflash2/
    config.json
    model.safetensors
    qwen4-dflash2-q8_0.gguf
```

The second shard must provide the correct `per_layer_token_embd.weight` for the checkpoint. If the distributor provides a shared Engram file, a hard link using the expected shard name saves disk space. Matching dimensions alone cannot establish that the table is correct.

For a fresh build, follow the [Windows setup](../README.md#quick-start-windows--linux) to install the ROCm wheels and LLVM-MinGW. Run the following in Git Bash from the repository root. The build and checks use the same Python environment.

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
.\Start-Qwen4.cmd -DryRun
.\Start-Qwen4.cmd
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

The launcher checks dedicated GPU memory in use before loading. It chooses a prefill chunk of 512 to 4,096 tokens and prints the size. The check is a snapshot. The thresholds allow for the growing index and roughly half a GiB of additional desktop usage. Opening other GPU-heavy programs later can still make Windows move weights out of VRAM. To leave extra room, restart with `-Chunk 512` or `-DFlash off`. Turning off drafting preserves the target weights and context.

## RX 9070 XT measurements

This Windows 11 run used a 16 GiB RX 9070 XT, Ryzen 7 5700G and 32 GiB RAM. These are single-request measurements on the same 262,255-token inventory with zero cached prompt tokens. Both runs retrieved the exact code from the beginning. The story and Python columns show separate 256-token generations after a prompt edit, with the history still over 262K.

| Chunk | Prefill time | Prompt tokens/s | Story tokens/s | Python tokens/s |
| ---: | ---: | ---: | ---: | ---: |
| 3,072 | 111.1 s | 2,360 | 69.3 | 95.0 |
| 4,096 | 104.3 s | 2,514 | 67.7 | 106.9 |

With chunk 3,072, two warm runs of the short benchmark gave 139–140 tokens/s on prose and 262–263 on code. The 6,166-token source review had 16 cached tokens and processed 3,332–3,427 new tokens/s. The faster long-prompt setting left roughly 210 MiB of local memory budget at the end of that run. Use `-Chunk 4096` to benchmark it explicitly.

These rates depend on the weights staying in local GPU memory. In another test the desktop grew by nearly 0.5 GiB between loading and decoding. With chunk 3,072 the server then used about 300 MiB of extra shared memory, and a story follow-up ran at 12.6 tokens/s. The automatic profile now reserves more space for that variation.

The automatic profile selected chunk 1,024 on the busier desktop. It processed the 262,306-token three-code test in 147.6 seconds (1,777 tokens/s), with zero cached prompt tokens. The response contained all three codes in order. The following edit reused 262,176 tokens and took 497 ms to prepare. Story and Python generation reached 69.5 and 108.6 tokens/s respectively.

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

& $python scripts/bench_qwen4.py --records 12485 --min-context 262144 --followup --out logs/long.jsonl
& $python scripts/bench_qwen4.py --records 12485 --min-context 262144 --multi --out logs/multi.jsonl
& $python scripts/bench_qwen4.py --tokens 256 --out logs/short.jsonl
```

The benchmark uses distinct inventory records and sends actual chat requests at temperature zero. It verifies the returned code or codes and checks the server's prompt token count. The JSONL includes the text, cached prefix length, server timings and client wall time. Prefill speed applies to uncached prompt tokens. Decode speed varies with the number of accepted proposals and the type of text being generated.
