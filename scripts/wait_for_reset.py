#!/usr/bin/env python3
"""Wait for the ChatGPT/Codex 5-hour usage window to reset, then resume a Codex session.

Why this exists: Codex refuses to run a turn with

    You've hit your usage limit. ... try again at Dec 26th, 2026 1:56 AM.

so the follow-up work (here: "finish the Muse Glimmer pass") cannot start
until the rolling five-hour window rolls over. Sleeping blindly until the
printed time is fragile: the reset timestamp is recomputed server-side and the
printed text is human-formatted. This script instead *checks* usage on a
loop against the same backend endpoint the Codex CLI uses, and only sends the
prompt once the window reports free capacity again.

Usage
-----
    python scripts/wait_for_reset.py --session 01a2af79-83cd-7fa2-83ce-6b807adbb464 \\
        --prompt "Continue" --check-interval 60

    # one-shot usage report, no waiting
    python scripts/wait_for_reset.py --status

    # what the script would do, no network and no `codex` call
    python scripts/wait_for_reset.py --dry-run

Exit codes
----------
    0  reset observed and the prompt was sent (or --status/--dry-run ran)
    1  fatal error (missing token, bad arguments, codex exec failed)
    2  gave up after --max-wait-minutes
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

USAGE_URL = "https://chatgpt.com/backend-api/wham/usage"
CLIENT_VERSION = "0.178.0"
DEFAULT_AUTH = os.path.join(os.path.expanduser("~"), ".codex", "auth.json")
DEFAULT_AUTH_FALLBACK_ENV = "CODEX_HOME"

# The limit text the CLI prints: "... or try again at Dec 26th, 2026 1:56 AM."
TRY_AGAIN_RE = re.compile(
    r"try again at\s+(?P<when>[A-Z][a-z]{2} \d{1,2}(?:st|nd|rd|th)?, \d{4} \d{1,2}:\d{2}\s?[AP]M)"
)


def log(msg: str) -> None:
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{stamp}] {msg}", flush=True)


def find_codex() -> str | None:
    """Locate codex.exe: PATH first, then the default Windows install path."""
    exe = shutil.which("codex") or shutil.which("codex.exe")
    if exe:
        return exe
    local = os.environ.get("LOCALAPPDATA", "")
    candidate = os.path.join(local, "Programs", "OpenAI", "Codex", "bin", "codex.exe")
    return candidate if os.path.exists(candidate) else None


def auth_path(explicit: str | None) -> str:
    if explicit:
        return explicit
    codex_home = os.environ.get(DEFAULT_AUTH_FALLBACK_ENV)
    if codex_home:
        p = os.path.join(codex_home, "auth.json")
        if os.path.exists(p):
            return p
    return DEFAULT_AUTH


def load_auth(path: str) -> dict:
    if not os.path.exists(path):
        raise SystemExit(f"auth file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def jwt_expiry(token: str) -> dt.datetime | None:
    try:
        payload = token.split(".")[1]
        payload += "=" * (-len(payload) % 4)
        import base64

        data = json.loads(base64.urlsafe_b64decode(payload))
        exp = data.get("exp")
        return dt.datetime.fromtimestamp(exp) if exp else None
    except Exception:
        return None


def fetch_usage(auth: dict, timeout: float = 30.0) -> dict:
    """GET the usage endpoint and return the decoded JSON.

    Raises RuntimeError with the HTTP status on a non-2xx response.
    """
    tokens = auth.get("tokens") or {}
    token = tokens.get("access_token")
    account = tokens.get("account_id")
    if not token:
        raise RuntimeError("auth.json has no tokens.access_token (run `codex login`)")
    headers = {
        "Authorization": f"Bearer {token}",
        "User-Agent": f"codex-cli/{CLIENT_VERSION}",
        "Accept": "application/json",
    }
    if account:
        headers["chatgpt-account-id"] = account
    req = urllib.request.Request(USAGE_URL, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:200]
        raise RuntimeError(f"usage endpoint HTTP {exc.code}: {body}") from exc
    except Exception as exc:  # noqa: BLE001 - surface the reason, the loop retries
        raise RuntimeError(f"usage request failed: {exc}") from exc


def parse_usage(payload: dict) -> dict:
    """Reduce the backend payload to the fields the waiter acts on."""
    rl = payload.get("rate_limit") or {}
    primary = rl.get("primary_window") or {}
    secondary = rl.get("secondary_window") or {}
    reset_at = primary.get("reset_at")
    return {
        "allowed": bool(rl.get("allowed")),
        "limit_reached": bool(rl.get("limit_reached")),
        "used_percent": primary.get("used_percent"),
        "resets_at": reset_at,
        "resets_in": primary.get("reset_after_seconds"),
        "window_seconds": primary.get("limit_window_seconds"),
        "secondary_used_percent": secondary.get("used_percent"),
        "plan_type": payload.get("plan_type"),
        "raw": payload,
    }


def fmt_local(ts: float | int | None) -> str:
    if ts is None:
        return "unknown"
    return dt.datetime.fromtimestamp(int(ts)).strftime("%Y-%m-%d %H:%M:%S %Z").strip()


def probe_codex_limit(codex: str) -> tuple[bool, str]:
    """Fallback check: run a trivial prompt and see whether it hits the limit.

    Returns (limit_reached, message). Creates a rollout file, so it is only
    used when the HTTP endpoint is unavailable.
    """
    try:
        proc = subprocess.run(
            [codex, "exec", "--skip-git-repo-check", "-s", "read-only", "hi"],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except Exception as exc:  # noqa: BLE001
        return True, f"codex probe failed: {exc}"
    blob = (proc.stderr or "") + (proc.stdout or "")
    if "usage limit" in blob.lower() or proc.returncode == 1:
        return True, blob.strip()[:300]
    return False, "codex probe succeeded"


def parse_try_again(text: str) -> str | None:
    m = TRY_AGAIN_RE.search(text or "")
    return m.group("when") if m else None


def send_resume(codex: str, session: str, prompt: str, cwd: str | None) -> int:
    """Resume the Codex session with the prompt; returns the child exit code.

    ``-C``/``--cd`` belongs to ``codex exec`` (top level), not to the
    ``resume`` subcommand, so it is placed before ``resume``. The working
    directory is also set on the child process so relative paths behave
    the same way they did in the original session.
    """
    cmd = [codex, "exec"]
    if cwd:
        cmd += ["-C", cwd]
    cmd += ["--skip-git-repo-check", "resume", session, prompt]
    log(f"resuming session {session} with prompt {prompt!r}")
    log(" ".join(repr(c) if " " in c else c for c in cmd))
    # stream output straight to the terminal so the user can watch it run
    return subprocess.call(cmd, cwd=cwd)


def self_test() -> int:
    """Exercise the pure helpers offline so a broken parse is caught before a 3-hour wait."""
    sample = {
        "rate_limit": {
            "allowed": False,
            "limit_reached": True,
            "primary_window": {
                "used_percent": 100,
                "limit_window_seconds": 18000,
                "reset_after_seconds": 12383,
                "reset_at": 1798278971,
            },
            "secondary_window": {"used_percent": 32, "limit_window_seconds": 604800},
        },
        "plan_type": "plus",
    }
    info = parse_usage(sample)
    assert info["allowed"] is False and info["limit_reached"] is True
    assert info["used_percent"] == 100 and info["resets_at"] == 1798278971
    assert info["secondary_used_percent"] == 32 and info["plan_type"] == "plus"

    open_sample = {"rate_limit": {"allowed": True, "limit_reached": False, "primary_window": {"used_percent": 3}}}
    assert parse_usage(open_sample)["allowed"] is True

    assert "01:56" in fmt_local(1798278971)
    msg = "You've hit your usage limit. ... try again at Dec 26th, 2026 1:56 AM."
    assert parse_try_again(msg) == "Dec 26th, 2026 1:56 AM"

    namespace = parse_args(["--session", "abc", "--prompt", "Continue", "--check-interval", "30"])
    assert namespace.session == "abc" and namespace.prompt == "Continue" and namespace.check_interval == 30
    assert parse_args(["--prompt-file", "p.txt"]).prompt_file == "p.txt"
    print("self-test passed")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", help="Codex session id to resume (UUID)")
    ap.add_argument("--prompt", default="Continue", help="prompt to send on reset (default: Continue)")
    ap.add_argument("--prompt-file", default=None, help="read the prompt from this UTF-8 file instead of --prompt")
    ap.add_argument("--check-interval", type=float, default=60.0, help="seconds between usage checks (default 60)")
    ap.add_argument("--max-wait-minutes", type=float, default=0.0, help="give up after this many minutes; 0 = no limit")
    ap.add_argument("--auth", default=None, help="path to auth.json (default ~/.codex/auth.json)")
    ap.add_argument("--codex", default=None, help="path to codex executable (default: PATH, then LOCALAPPDATA)")
    ap.add_argument("--cwd", default=None, help="working directory for the resumed session")
    ap.add_argument("--status", action="store_true", help="print one usage report and exit")
    ap.add_argument("--dry-run", action="store_true", help="print what would happen, do nothing")
    ap.add_argument("--loop-forever", action="store_true", help="after sending, keep watching and report the next reset")
    ap.add_argument("--self-test", action="store_true", help="run offline parser checks and exit")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return self_test()
    apath = auth_path(args.auth)
    auth = load_auth(apath)
    token = (auth.get("tokens") or {}).get("access_token", "")
    exp = jwt_expiry(token)
    if exp:
        log(f"token expires {exp:%Y-%m-%d %H:%M:%S} (now {dt.datetime.now():%Y-%m-%d %H:%M:%S})")

    codex = args.codex or find_codex()

    if args.prompt_file:
        with open(args.prompt_file, "r", encoding="utf-8") as fh:
            args.prompt = fh.read().strip()
        if not args.prompt:
            log(f"prompt file is empty: {args.prompt_file}")
            return 1

    if args.status:
        try:
            info = parse_usage(fetch_usage(auth))
        except RuntimeError as exc:
            log(f"usage check failed: {exc}")
            return 1
        log(
            f"allowed={info['allowed']} limit_reached={info['limit_reached']} "
            f"primary={info['used_percent']}% resets_at={fmt_local(info['resets_at'])} "
            f"({info['resets_in']}s) secondary={info['secondary_used_percent']}% plan={info['plan_type']}"
        )
        return 0

    if args.dry_run:
        log(f"dry-run: session={args.session} prompt={args.prompt!r} interval={args.check_interval}s")
        try:
            info = parse_usage(fetch_usage(auth))
            log(
                f"current window: allowed={info['allowed']} used={info['used_percent']}% "
                f"resets_at={fmt_local(info['resets_at'])}"
            )
        except RuntimeError as exc:
            log(f"(dry-run could not read usage: {exc})")
        return 0

    if not args.session:
        log("--session is required unless --status or --dry-run is given")
        return 1
    if not codex:
        log("codex executable not found; pass --codex")
        return 1

    started = time.monotonic()
    attempt = 0
    last_note: str | None = None

    while True:
        attempt += 1
        now = time.time()

        if args.max_wait_minutes and (time.monotonic() - started) > args.max_wait_minutes * 60:
            log(f"giving up after {args.max_wait_minutes} minutes without a reset")
            return 2

        try:
            # Reload auth.json every attempt: the Codex app may rotate the
            # access token while we wait, and a stale token would 401.
            auth = load_auth(apath)
            info = parse_usage(fetch_usage(auth))
            ready = info["allowed"] or (
                info["limit_reached"] is False
                and (info["used_percent"] is None or info["used_percent"] < 100)
            )
        except RuntimeError as exc:
            # HTTP endpoint unreachable: fall back to the CLI probe.
            log(f"usage endpoint unavailable ({exc}); falling back to codex probe")
            limited, msg = probe_codex_limit(codex)
            when = parse_try_again(msg)
            ready = not limited
            info = {"used_percent": None, "resets_at": None, "resets_in": None}
            last_note = when

        if ready:
            log("usage window is open again; resuming the session")
            rc = send_resume(codex, args.session, args.prompt, args.cwd)
            log(f"codex exec resume exited with {rc}")
            if rc != 0 and not args.loop_forever:
                # The window may still be busy (e.g. reset landed a second
                # earlier); retry once after a short pause before giving up.
                log(f"resume failed with rc={rc}; retrying once in 30s")
                time.sleep(30)
                rc = send_resume(codex, args.session, args.prompt, args.cwd)
                log(f"retry exited with {rc}")
                if rc != 0:
                    return 1
            if not args.loop_forever:
                return 0
            # keep watching and report when the window next fills up / resets
            log("loop-forever: continuing to watch usage")
            last_note = None
            time.sleep(args.check_interval)
            continue

        # Not ready: report remaining time until the reset.
        remaining = None
        if info.get("resets_at"):
            remaining = max(0, int(info["resets_at"]) - int(now))
        elif info.get("resets_in") is not None:
            remaining = int(info["resets_in"])
        note = fmt_local(info.get("resets_at")) if info.get("resets_at") else "unknown reset"
        line = (
            f"attempt {attempt}: still limited "
            f"primary={info.get('used_percent')}% "
            f"resets_at={note} remaining={remaining}s"
        )
        if last_note and last_note not in line:
            line += f" (cli says: {last_note})"
        log(line)

        # Sleep in short slices so Ctrl-C is responsive and we can re-check more often near the reset.
        sleep_for = args.check_interval
        if remaining is not None:
            sleep_for = min(sleep_for, max(5.0, remaining / 2))
        log(f"sleeping {sleep_for:.0f}s")
        try:
            time.sleep(sleep_for)
        except KeyboardInterrupt:
            log("interrupted")
            return 130


if __name__ == "__main__":
    sys.exit(main())
