#!/usr/bin/env python3
"""
mac/a2a_healthcheck.py
Polls http://<host>:<port>/.well-known/agent-card.json until it answers
or the timeout expires. Exits 0 on success, 1 on timeout.

Used by start_all.sh to wait for `onit serve a2a` to come up before
launching whisper_server and kokoro_server.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from urllib.request import urlopen
from urllib.error import URLError


def wait_for_a2a(host: str, port: int, path: str, timeout_s: float, interval_s: float) -> int:
    url = f"http://{host}:{port}{path}"
    deadline = time.monotonic() + timeout_s
    last_err: str = ""
    while time.monotonic() < deadline:
        try:
            with urlopen(url, timeout=2) as r:
                body = r.read()
                if r.status != 200:
                    last_err = f"HTTP {r.status}"
                    time.sleep(interval_s)
                    continue
                card = json.loads(body)
                name = card.get("name", "<unnamed>")
                version = card.get("version", "?")
                print(f"[a2a] OK  agent={name!r}  version={version}  url={url}", flush=True)
                return 0
        except URLError as e:
            last_err = str(e.reason)
        except Exception as e:
            last_err = str(e)
        time.sleep(interval_s)
    print(f"[a2a] FAIL  url={url}  last_err={last_err}", file=sys.stderr, flush=True)
    return 1


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9001)
    p.add_argument("--path", default="/.well-known/agent-card.json")
    p.add_argument("--timeout-s", type=float, default=20.0)
    p.add_argument("--interval-s", type=float, default=0.5)
    args = p.parse_args()
    return wait_for_a2a(args.host, args.port, args.path, args.timeout_s, args.interval_s)


if __name__ == "__main__":
    sys.exit(main())
