"""Measure greedy code/prose decode and fresh inventory prefill on a running xvi server."""

import argparse
import json
from itertools import islice
from pathlib import Path
from statistics import median
from urllib.error import HTTPError
from urllib.request import urlopen

from bench_qwen4 import complete, prompts, recall_prompt


def sample_vram(base, stage, samples, errors):
    # Earlier releases may not expose /stats or its vram member.
    if stage != "start" and not samples:
        return True
    try:
        with urlopen(base + "/stats", timeout=10) as response:
            vram = json.load(response).get("vram")
    except HTTPError as exc:
        if exc.code not in (404, 405):
            raise
        vram = None
    if vram is None and stage == "start":
        return True
    samples[stage] = vram
    print(f"VRAM {stage}  {json.dumps(vram)}", flush=True)
    if vram is None:
        errors.append(f"VRAM statistics disappeared at {stage}")
    elif vram.get("guard") and not vram.get("fits"):
        errors.append(f"VRAM guard reported insufficient memory at {stage}")
    else:
        return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8090")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--records", type=int, default=720, help="Inventory rows per round (0 skips recall)")
    parser.add_argument("--tokens", type=int, default=128, help="Output limit for each short request")
    parser.add_argument("--out", type=Path, help="Write JSON measurements and medians without prompt or answer text")
    args = parser.parse_args()
    if args.rounds < 1 or args.records < 0 or args.tokens < 1:
        parser.error("Use positive rounds and tokens and a non-negative record count.")
    base = args.base.rstrip("/")
    with urlopen(base + "/v1/models", timeout=10) as response:
        model = json.load(response)["data"][0]
    # The server may reuse the fixed system and user-role tokens before the first user token.
    # Muse can restore the 131-token checkpoint or the complete 149-token
    # common prefix observed between unrelated code, prose and inventory requests.
    template_tokens = 149 if model["id"].startswith("muse-glimmer") else 16
    # Stop before bench_qwen4 reads the optional tokenizer source for its next prompt.
    short = dict(islice(prompts(0), 1, 3))
    inventory = recall_prompt(args.records) if args.records else None
    rows, errors, samples = [], [], {}
    print(model["id"])
    fits = sample_vram(base, "start", samples, errors)
    print("  # Case       Prompt   Cached  Output  Prefill t/s  Decode t/s  TTFT ms   Wall s", flush=True)
    for i in range(1, args.rounds + 1):
        if not fits:
            break
        cases = short.copy()
        if inventory:
            # Break prefix reuse and catch stale answers if a previous inventory is still cached.
            expected = f"LARCH-{(7814 + i) % 10000:04d}"
            cases["recall"] = f"{i}.\n" + inventory.replace("LARCH-7815", expected)
        for case, prompt in cases.items():
            limit = 32 if case == "recall" else args.tokens
            try:
                result = complete(base, prompt, limit, temperature=0, model=model["id"])
            except RuntimeError as exc:
                if "vram_pressure" not in str(exc):
                    raise
                errors.append(f"Round {i} {case} stopped by the VRAM guard")
                fits = False
                break
            cached = result["prompt_tokens_details"]["cached_tokens"]
            row = {"round": i, "case": case, "cached_tokens": cached,
                   "prompt_tokens": result["prompt_tokens"], "completion_tokens": result["completion_tokens"],
                   "prefill_tps": result["prompt_token/s"], "decode_tps": result["response_token/s"],
                   "ttft_ms": result["ttft_ms"], "wall_s": result["wall_s"]}
            answer = (result["text"] or "").strip()
            if not answer or not 0 <= cached < row["prompt_tokens"]:
                errors.append(f"Round {i} {case} returned empty text or invalid cache counts")
            if case == "recall":
                row["recall_ok"] = answer == expected
                if not row["recall_ok"]:
                    errors.append(f"Round {i} failed exact recall")
                if cached > template_tokens:
                    errors.append(f"Round {i} reused {cached} tokens including inventory content")
            rows.append(row)
            print(f"{i:3} {case:8} {row['prompt_tokens']:8} {cached:8} {row['completion_tokens']:7}"
                  f" {row['prefill_tps']:12.1f} {row['decode_tps']:11.1f} {row['ttft_ms']:8.0f}"
                  f" {row['wall_s']:8.3f}", flush=True)
        fits = sample_vram(base, f"round_{i}", samples, errors) and fits
    sample_vram(base, "end", samples, errors)

    metrics = ("prefill_tps", "decode_tps", "ttft_ms", "wall_s")
    medians = {}
    if not errors:
        for case in cases:
            group = [row for row in rows if row["case"] == case]
            medians[case] = {key: median(row[key] for row in group) for key in metrics}
            print(f"Median {case}  " + "  ".join(f"{k}={v:g}" for k, v in medians[case].items()))
    if args.out:
        report = {"model": model, "rounds": args.rounds, "records": args.records, "tokens": args.tokens,
                  "temperature": 0, "runs": rows, "vram": samples, "medians": medians, "errors": errors}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
