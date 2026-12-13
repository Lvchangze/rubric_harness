#!/usr/bin/env python3
"""Handle an observed content-only, all-reasoning patch failure, without drawing a new vote.

Use only after an ordinary checkpoint resume has also exhausted four attempts.
The CLI checks both run logs, the precise error, the original inputs and the
writer lock. It cannot turn a connection failure or an unattempted case into
a successful patch. The ordinary dev runner will still judge the fallback.
"""
import argparse
from pathlib import Path

import run_contrast4 as R
from harness.generators.contrast4 import _fallback


def recover(uid, logs):
    if len(set(p.resolve() for p in logs)) != 2:
        raise ValueError("two distinct failed run logs are required")
    signature = f"dev/generation/{uid} FAILED RuntimeError: LLM call failed after 4 attempts (tag=gen:contrast4:patch): None"
    for path in logs:
        if not any(line.rstrip().endswith(signature) for line in path.read_text().splitlines()):
            raise ValueError("not a verified all-reasoning exhaustion in both runs")
    with R.locked(R.DEV):
        b = R.load_dev()
        b.manifest = R.make_manifest(b)
        R.prepare(b)
        i = b.inputs[uid]
        p = R.DEV / "checkpoints/generation" / (uid + ".json")
        key = f"{b.manifest['generation_sha256']}:{uid}"
        if R.cached(p, key) is not None:
            return
        out = _fallback(i.incumbent, "invalid_patch", "empty visible patch after primary and resume (4 attempts each)")
        R.check_gen(i, out)
        R.commit(p, key, {"uid": uid, "source": R.ARM, "model": R.MODEL, "domain": i.domain,
                          "rubric": out.to_dict(), "error": None, "n_llm_calls": None, "wall_seconds": None})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("uid")
    cli.add_argument("logs", nargs=2, type=Path)
    a = cli.parse_args()
    recover(a.uid, a.logs)
