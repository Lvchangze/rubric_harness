#!/usr/bin/env python3
"""Send one tiny uncached request to a deployment at a fixed interval, so it is never idle
long enough to be reclaimed (GLM-5.3-H20-zw-cz: one hour without a request). This is a
heartbeat, not load; real jobs supply the load, and this covers the gaps between them.

    setsid nohup python -u scripts/keep_endpoint_alive.py > logs/keepalive_zw_cz.log 2>&1 &

Stop it by killing the PID written to --pid-file.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.llm import LLMEngine  # noqa: E402


async def beat(model: str, interval: float) -> None:
    engine = LLMEngine(model, concurrency=1, max_attempts=2, cache_dir=None, request_timeout_s=300)
    while True:
        started = time.time()
        try:
            text = await engine.chat("Return just the number 4.", max_tokens=1024, use_cache=False, tag="keepalive")
            status = f"ok {time.time() - started:.1f}s {text.strip()[:20]!r}"
        except Exception as exc:  # noqa: BLE001 - log and keep beating; the next beat may succeed
            status = f"FAILED {type(exc).__name__}: {str(exc)[:200]}"
        print(time.strftime("%Y-%m-%d %H:%M:%S"), model, status, flush=True)
        await asyncio.sleep(max(0.0, interval - (time.time() - started)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="GLM-5.3-H20-zw-cz")
    ap.add_argument("--interval-min", type=float, default=15.0)
    ap.add_argument("--pid-file", default=str(ROOT / "logs/keepalive_zw_cz.pid"))
    args = ap.parse_args()
    if not 0 < args.interval_min < 60:
        ap.error("the interval must be shorter than the one-hour idle limit")
    Path(args.pid_file).write_text(f"{os.getpid()}\n")
    asyncio.run(beat(args.model, args.interval_min * 60))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
