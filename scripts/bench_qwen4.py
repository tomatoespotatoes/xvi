"""Exercise Qwen4 through the local OpenAI endpoint, including a long-context recall probe."""

import argparse
import json
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def complete(base, prompt, count, temperature=0):
    body = json.dumps({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature, "max_tokens": count, "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = Request(base + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    start = time.perf_counter()
    try:
        with urlopen(req, timeout=7200) as response:
            data = json.load(response)
    except HTTPError as exc:
        raise RuntimeError(exc.read().decode(errors="replace")) from exc
    choice = data["choices"][0]
    return {
        **data["usage"], "wall_s": round(time.perf_counter() - start, 3),
        "finish": choice["finish_reason"], "text": choice["message"].get("content"),
    }


def recall_prompt(n):
    # The key appears only once, near the beginning. Use distinct records to avoid
    # a long sequence of identical tokens. The server reports the actual token count.
    lines = ["Keep the following inventory for a question at the end.",
             "The special shipping code for the violet telescope is LARCH-7815."]
    for i in range(n):
        lines.append(f"Bin {i:05d} holds {(i * 37 + 13) % 919:03d} copper fittings in aisle {i % 53:02d}.")
    lines.append("What is the special shipping code for the violet telescope? Reply with just the code.")
    return "\n".join(lines)


def multi_prompt(n):
    lines = recall_prompt(n).splitlines()[2:-1]
    for idx, item, code in (
        (4, "amber telescope", "OAK-9347"),
        (n // 2, "green canoe", "BRIAR-7204"),
        (n - 85, "silver engine", "PINE-6139"),
    ):
        lines.insert(idx, f"The designated transfer code for the {item} is {code}.")
    return ("Here is a shipping manifest with three special transfer codes.\n" + "\n".join(lines) +
            "\nWhat are the exact transfer codes for the amber telescope, the green canoe and the silver engine? "
            "List the three codes in the same order, and nothing else.")


def prompts(records, followup=False, multi=False):
    if records:
        inventory = multi_prompt(records) if multi else recall_prompt(records)
        yield ("multi" if multi else "recall"), inventory
        if followup:
            yield "story", inventory + " Then write a 500 word story about it."
            yield "code", (inventory + " Then write a Python program to index a manifest using a dictionary "
                           "and dataclasses. Include tests and type annotations.")
        return
    yield "check", "What is 17 times 19? Give only the decimal number."
    yield "code", ("Write a Python implementation of a least recently used cache with a capacity limit. "
                   "Use a doubly linked list and a dictionary. Include a test. Output only Python code.")
    yield "prose", ("Explain how ocean tides work to a curious teenager. Describe both the Moon and the Sun, "
                    "and why most coasts get two high tides each day. Write about 400 words.")
    src = Path(__file__).resolve().parents[1] / "engine" / "src" / "tok.c"
    yield "prefill", ("Review the following tokenizer source for correctness and performance. "
                      "Suggest concrete tests and explain what they cover.\n" + src.read_text(encoding="utf-8")[:14336])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8090")
    parser.add_argument("--records", type=int, default=0, help="Run only the inventory recall test")
    parser.add_argument("--followup", action="store_true", help="Reuse the inventory prefix for story and code requests")
    parser.add_argument("--multi", action="store_true", help="Request three codes from different parts of the inventory")
    parser.add_argument("--min-context", type=int, default=0, help="Fail if the recall prompt has fewer tokens")
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--out", type=Path, help="Append full JSONL results")
    args = parser.parse_args()
    if args.records < 0 or args.tokens < 1 or args.min_context < 0:
        parser.error("Use non-negative record and context counts and a positive output length.")
    if (args.followup or args.min_context) and not args.records:
        parser.error("--followup and --min-context require --records.")
    if args.multi and args.records < 200:
        parser.error("--multi requires at least 200 records.")
    errors = []
    for name, prompt in prompts(args.records, args.followup, args.multi):
        count = min(args.tokens, 64) if name in ("recall", "multi") else args.tokens
        result = complete(args.base.rstrip("/"), prompt, count, args.temperature)
        result["case"] = name
        if not (result["text"] or "").strip():
            errors.append(f"{name} returned no text")
        if name in ("recall", "multi"):
            answer = (result["text"] or "").strip()
            if name == "multi":
                result["recall_ok"] = answer.replace(",", " ").split() == ["OAK-9347", "BRIAR-7204", "PINE-6139"]
            else:
                result["recall_ok"] = answer == "LARCH-7815"
            if not result["recall_ok"]:
                errors.append(f"{name} did not return the expected code sequence")
            if result["prompt_tokens"] < args.min_context:
                errors.append(f"recall prompt shorter than {args.min_context} tokens")
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("a", encoding="utf-8") as out:
                print(json.dumps(result), file=out)
        print(json.dumps({**result, "text": (result["text"] or "")[:120]}), flush=True)
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
