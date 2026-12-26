"""Smoke-test an active local xvi server, including streamed chat."""
import argparse
import json
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def check_usage(usage):
    prompt, output = usage["prompt_tokens"], usage["completion_tokens"]
    require(prompt > 0 and output > 0, "missing prompt or completion")
    require(usage["total_tokens"] == prompt + output, "invalid total token count")
    require(0 <= usage["prompt_tokens_details"]["cached_tokens"] <= prompt, "invalid cache count")
    require(usage["prompt_token/s"] >= 0 and usage["response_token/s"] > 0, "invalid timings")


def check_answer(answer):
    require(answer and answer.strip(), "empty answer")
    require(not any(tag in answer for tag in ("<|", "<think>", "to=self", "to=user", "\ufffd")),
            "unexpected control token or invalid UTF-8 in reply")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--cancel", action="store_true", help="Cancel a long prompt after its first progress event")
    parser.add_argument("--sampled", action="store_true", help="Check the first Muse tokens across 64 sampling seeds")
    parser.add_argument("--vision", metavar="PNG", help="Send a PNG image and verify that vision input succeeds")
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}"

    def get(path):
        with urlopen(base + path, timeout=15) as res:
            return res.read().decode("utf-8")

    require(json.loads(get("/health"))["status"] == "ok", "health check failed")
    require("<title>xvi</title>" in get("/"), "missing chat UI")
    model = json.loads(get("/v1/models"))["data"][0]
    require(model["context_length"] >= model["chunk_size"] > 0, "invalid context metadata")
    require(isinstance(model.get("supports_vision"), bool), "missing vision capability in model metadata")
    require(not args.vision or model["supports_vision"], "this server did not load a vision projector")
    muse = model["id"].startswith("muse-glimmer")
    print(f"{model['id']} web UI and API metadata passed", flush=True)

    def post(messages, **params):
        data = dict(model=model["id"], temperature=0, max_tokens=64, messages=messages,
                    chat_template_kwargs={"enable_thinking": False})
        data.update(params)
        req = Request(base + "/v1/chat/completions", json.dumps(data).encode(),
                      {"Content-Type": "application/json"})
        return urlopen(req, timeout=120)

    question = [{"role": "user", "content": "What is 17 times 19? Give only the decimal number."}]
    with post(question) as response:
        result = json.load(response)
    check_usage(result["usage"])
    answer = result["choices"][0]["message"]
    check_answer(answer["content"])
    require("323" in answer["content"] and not answer.get("reasoning_content"), "direct arithmetic failed")
    print("Direct chat and timings passed", flush=True)
    messages = question + [answer, {"role": "user", "content": [
        {"type": "text", "text": "Double that result. Reply with just the number."}]}]
    done = finished = False
    usage = None
    fragments = []
    with post(messages, stream=True, stream_options={"include_usage": True}) as response:
        require(response.headers.get_content_type() == "text/event-stream", "expected SSE")
        for raw in response:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            chunk = line[5:].strip()
            if chunk == "[DONE]":
                done = True
                break
            event = json.loads(chunk)
            usage = event.get("usage") or usage
            for item in event.get("choices", []):
                finished |= item.get("finish_reason") == "stop"
                delta = item["delta"]
                require(not delta.get("reasoning_content"), "unexpected reasoning in direct mode")
                fragments.append(delta.get("content") or "")
    require(done and finished and usage, "missing stream terminator, finish reason or usage")
    check_usage(usage)
    text = "".join(fragments)
    check_answer(text)
    require("646" in text, "follow-up arithmetic failed")
    print("Multi-turn streamed reply and usage passed", flush=True)
    if muse:
        with post(question, chat_template_kwargs={}, reasoning_effort="low", max_tokens=1024) as response:
            result = json.load(response)
        check_usage(result["usage"])
        msg = result["choices"][0]["message"]
        check_answer(msg["content"])
        require("323" in msg["content"], "reasoning mode arithmetic failed")
        print("Reasoning mode and recipient handling passed", flush=True)
    tools = [{"type": "function", "function": {
        "name": "get_weather", "description": "Get the current weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                       "required": ["city"]}}}]
    with post([{"role": "user", "content": "What is the weather in Paris? Call get_weather."}],
              tools=tools, max_tokens=192) as response:
        result = json.load(response)
    check_usage(result["usage"])
    tmsg = result["choices"][0]["message"]
    calls = tmsg.get("tool_calls") or []
    require(calls and calls[0]["function"]["name"] == "get_weather" and
            "Paris" in calls[0]["function"]["arguments"], "tool call failed")
    print("Tool calling passed", flush=True)
    for messages, opts in (
        ([], {}),
        ([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:text/plain,px"}}]}], {}),
    ):
        try:
            with post(messages, **opts):
                raise RuntimeError("unsupported request unexpectedly succeeded")
        except HTTPError as exc:
            require(exc.code == 400 and json.load(exc)["error"]["message"], "expected HTTP 400 with message")
    print("Malformed requests and non-image URLs rejected", flush=True)
    if args.vision:
        import base64
        from pathlib import Path

        png = base64.b64encode(Path(args.vision).read_bytes()).decode("ascii")
        vision_messages = [{"role": "user", "content": [
            {"type": "text", "text": "What shape and colors are in this image? Answer briefly."},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png}},
        ]}]
        with post(vision_messages, max_tokens=32) as response:
            result = json.load(response)
        check_usage(result["usage"])
        check_answer(result["choices"][0]["message"]["content"])
        print("Vision image input passed", flush=True)
    if muse and args.sampled:
        from bench_qwen4 import prompts

        review = [{"role": "user", "content": dict(prompts(0))["prefill"]}]
        for seed in range(64):
            with post(review, seed=seed, temperature=1, max_tokens=4) as response:
                result = json.load(response)
            content = result["choices"][0]["message"]["content"]
            require(content and content.strip(), f"Muse returned no text for seed {seed}")
            check_usage(result["usage"])
        print("Muse returned text for all 64 sampling seeds", flush=True)
    if args.cancel:
        from bench_qwen4 import multi_prompt

        # Keep enough room for the template, progress callbacks and decode on auto-sized windows.
        records = min(3000, (model["context_length"] - 512) // 27)
        require(records >= 100, "context too small for cancellation test")
        long_question = [{"role": "user", "content": "Check this new inventory.\n" + multi_prompt(records)}]
        options = {"include_progress": True, "include_usage": True}
        with post(long_question, stream=True, stream_options=options) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == b"[DONE]":
                    raise RuntimeError("missing progress events")
                data = json.loads(chunk)
                if "prefill" in data:
                    progress = data["prefill"]
                    require(progress["cached"] < progress["processed"] < progress["total"], "invalid progress count")
                    require(progress["tokens_per_second"] > 0, "invalid progress rate")
                    break
            else:
                raise RuntimeError("stream ended before first progress event")
        started = time.monotonic()
        with post(question) as response:
            result = json.load(response)
        elapsed = time.monotonic() - started
        require("323" in result["choices"][0]["message"]["content"], "bad response after cancellation")
        print(f"Disconnected at {progress['processed']:,} of {progress['total']:,}, next answer in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
