"""Check fresh 256K-token recall and sample the running xvi server's VRAM guard."""

import argparse
import json
import secrets
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from urllib.request import urlopen

from bench_qwen4 import complete, recall_prompt


MIN_TOKENS = 256 * 1024


def fetch(url):
    with urlopen(url, timeout=10) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8090")
    parser.add_argument("--records", type=int, help="Override automatic inventory length")
    parser.add_argument("--out", type=Path, help="Write timings and VRAM samples as JSON")
    args = parser.parse_args()
    base = args.base.rstrip("/")
    model = fetch(base + "/v1/models")["data"][0]
    name, context = model["id"], model["context_length"]
    # These tokenizers use 21 and 14 tokens per inventory row respectively.
    # Leave space for the chat template, question, reply and speculative verification.
    if name.startswith("qwen4"):
        default, per_row, overhead = 12600, 21, 73
    elif name.startswith("muse-glimmer"):
        default, per_row, overhead = 19000, 14, 200
    else:
        parser.error(f"Unsupported model {name}")
    records = min(default, (context - overhead - 128) // per_row)
    if args.records is not None:
        records = args.records
    if records * per_row < MIN_TOKENS or records * per_row + overhead + 64 > context:
        parser.error(f"Use --ctx 270336 on the server and automatic record sizing (current context {context})")

    # Change the first user tokens independently of the once-only answer near the start.
    expected = f"LARCH-{1000 + secrets.randbelow(9000)}"
    prompt = f"{secrets.randbelow(100000000)}.\n" + recall_prompt(records).replace("LARCH-7815", expected)
    print(f"{name}   {context:,} context   {records:,} inventory rows", flush=True)
    samples, errors = [], []
    report = {"model": model, "records": records, "temperature": 0, "minimum_tokens": MIN_TOKENS,
              "vram": samples, "errors": errors, "recall_ok": False}
    start = time.monotonic()

    def sample(stage):
        try:
            vram = fetch(base + "/stats").get("vram") or {}
        except (OSError, ValueError) as exc:
            # A failed probe invalidates the run, but keep the other samples and timings.
            vram = {"probe_error": str(exc)}
        samples.append({"stage": stage, "elapsed_s": round(time.monotonic() - start, 3), **vram})
        if stage != "running":
            print(f"VRAM {stage}  {json.dumps(vram)}", flush=True)
        if not (vram.get("guard") and vram.get("fits")):
            errors.append(f"VRAM guard disabled, unavailable or over budget at {stage}")
        elif not 0 < vram.get("device_bytes", 0) <= vram.get("dedicated_bytes", 0):
            errors.append(f"Insufficient or missing process dedicated memory at {stage}")
        elif not 0 <= vram.get("shared_bytes", -1) <= vram.get("nonlocal_bytes", 0) + (8 << 20):
            errors.append(f"Unexplained shared GPU memory or missing counters at {stage}")

    sample("start")
    if not errors:
        with ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(complete, base, prompt, 32, temperature=0, model=name, progress=True)
            while not wait([task], timeout=5).done:
                sample("running")
            try:
                result = task.result()
            except (RuntimeError, OSError) as exc:
                errors.append(f"Completion failed ({exc})")
            else:
                report["recall_ok"] = (result.pop("text") or "").strip() == expected
                report["usage"] = result
                count = result["prompt_tokens"]
                cached = result["prompt_tokens_details"]["cached_tokens"]
                print(f"Usage  {json.dumps(result)}", flush=True)
                if not 0 <= cached <= count or count - cached < MIN_TOKENS:
                    errors.append(f"Need at least {MIN_TOKENS:,} fresh prompt tokens, got {count:,} with {cached:,} cached")
                if count + result["completion_tokens"] > context:
                    errors.append("Reported token count exceeds the advertised context")
                if not report["recall_ok"]:
                    errors.append("Exact inventory recall failed")
        sample("end")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Passed exact 256K recall and {len(samples)} VRAM checks")


if __name__ == "__main__":
    main()
