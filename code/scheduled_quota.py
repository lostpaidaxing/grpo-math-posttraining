"""Read only the relevant usage windows from the local Codex app server."""

import argparse
import json
from pathlib import Path
import queue
import subprocess
import threading
import time


def read_limits(launcher):
    process = subprocess.Popen(
        [launcher, "app-server", "--listen", "stdio://"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, encoding="utf-8", errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    messages = queue.Queue()

    def collect():
        for line in process.stdout:
            try:
                messages.put(json.loads(line))
            except json.JSONDecodeError:
                continue
        messages.put(None)

    def send(method, request_id=None, params=None):
        request = {"method": method}
        if request_id is not None:
            request["id"] = request_id
        if params is not None:
            request["params"] = params
        process.stdin.write(json.dumps(request) + "\n")
        process.stdin.flush()

    def receive(request_id):
        deadline = time.monotonic() + 12
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                message = messages.get(timeout=remaining)
            except queue.Empty:
                break
            if message is None:
                raise RuntimeError("Codex app server closed its connection")
            if message.get("id") == request_id:
                if "error" in message:
                    raise RuntimeError(f"Codex app server returned error {message['error'].get('code')}")
                return message["result"]
        raise TimeoutError("Codex quota request timed out")

    threading.Thread(target=collect, daemon=True).start()
    try:
        send("initialize", 0, {"clientInfo": {"name": "grpo-scheduler", "version": "0.1.0"}})
        receive(0)
        send("initialized")
        send("account/rateLimits/read", 1)
        return receive(1)
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def extract_windows(payload, model, now):
    snapshots = dict(payload.get("rateLimitsByLimitId") or {})
    general = payload.get("rateLimits") or {}
    if general:
        snapshots.setdefault(general.get("limitId") or "codex", general)
    windows = []
    for name, snapshot in snapshots.items():
        limit = str(snapshot.get("limitId") or name)
        comparable = limit.lower().replace("_", "-")
        if comparable != "codex" and model not in comparable:
            continue
        for kind in ("primary", "secondary"):
            window = snapshot.get(kind) or {}
            duration = window.get("windowDurationMins")
            percent = window.get("usedPercent")
            reset = window.get("resetsAt")
            if all(isinstance(value, (int, float)) for value in (duration, percent, reset)) and reset > now:
                windows.append({"limit": limit, "minutes": duration, "used_percent": percent, "reset_unix": reset})
    five_hour = [window for window in windows if window["minutes"] == 300]
    limit_reset = max((window["reset_unix"] for window in windows if window["used_percent"] >= 100), default=None)
    return {
        "available": bool(five_hour),
        "five_hour_reset_unix": max((window["reset_unix"] for window in five_hour), default=None),
        "five_hour_used_percent": max((window["used_percent"] for window in five_hour), default=None),
        "blocked_until_unix": limit_reset,
        "windows": windows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launcher", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    # A running copy of the old PowerShell loop rereads this helper between passes.
    # Stop that loop at its next boundary, before it can launch another CLI pass.
    config_path = Path(__file__).resolve().parents[1] / '.runtime' / 'resume-training.json'
    if config_path.exists() and json.loads(config_path.read_text(encoding='utf-8-sig')).get('executionMode') == 'chat':
        parser.exit(75, 'Scheduled CLI passes have been disabled for the desktop conversation.\n')
    try:
        print(json.dumps(extract_windows(read_limits(args.launcher), args.model, time.time())))
    except (OSError, KeyError, RuntimeError, TimeoutError) as error:
        print(json.dumps({"available": False, "reason": str(error)}))


if __name__ == "__main__":
    main()
