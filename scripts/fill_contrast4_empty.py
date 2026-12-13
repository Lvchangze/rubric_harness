#!/usr/bin/env python3
"""After one full retry, retain frozen v2 only for rows that returned solely reasoning.

Connection/discovery failures cannot be completed by this path. Keep attempted
and fallback-generator model identities distinct. The normal release script
still verifies every exported row.
"""
import json
import re
import time

import run_contrast4 as R
from harness.generators.contrast4 import _fallback
from harness.schema import Rubric
from release_contrast4 import rows


def exhausted_sessions(log):
    """Attribute errors within their own traceback, never to the next UID."""
    header = re.compile(r"generator=agentic-tools-contrast4: \d+ to do, \d+ already done")
    crash = re.compile(r"\bgenerator agentic-tools-contrast4 crashed on ([\w-]+)\s*$")
    terminal = re.compile(r"^RuntimeError: LLM call failed after (\d+) attempts \(tag=gen:contrast4:(contract|patch)\): None$")
    boundary = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d")
    sessions = []
    current = None
    for line in log.splitlines():
        if boundary.match(line):
            current = None
            if header.search(line):
                sessions.append({})
            elif sessions and (m := crash.search(line)):
                current = m[1]
                sessions[-1].pop(current, None)
        elif current and terminal.fullmatch(line):
            sessions[-1][current] = line
            current = None
    return sessions


def fill():
    target = R.ROOT / "runs/train_contrast4_zw_cz"
    with R.locked(target):
        path = target / f"rubrics_{R.ARM}.jsonl"
        desired = {r["uid"] for r in rows(target / "examples.jsonl")}
        present = {r["uid"] for r in rows(path) if not r.get("error") and r["rubric"]["items"]}
        missing = desired - present
        if not missing:
            return
        log = (R.ROOT / "logs/train_contrast4_zw_cz.log").read_text()
        sessions = exhausted_sessions(log)
        # A retry may end sooner than the first run; require evidence per UID,
        # not just the presence of two session headers.
        attempted = {}
        for uid in missing:
            reasons = [session[uid] for session in sessions if uid in session]
            if len(reasons) < 2:
                raise ValueError(f"{uid}: insufficient evidence of two content-only failures")
            attempted[uid] = reasons
        out = {}
        for base in rows(target / f"rubrics_{R.BASE}.jsonl"):
            uid = base["uid"]
            if uid not in missing:
                continue
            r = _fallback(Rubric.from_dict(base["rubric"]), "invalid_patch", "empty visible output on full and retry")
            r.meta.update(base_model=base["model"], attempted_model=R.MODEL, failed_attempts=attempted[uid])
            out[uid] = {"uid": uid, "domain": base["domain"], "source": R.ARM,
                        "model": R.MODEL, "rubric": r.to_dict(), "error": None,
                        "n_llm_calls": None, "wall_seconds": None}
        if set(out) != missing:
            raise RuntimeError("no valid v2 input for an exhausted row")
        # Each line stands alone; a restart skips successful UIDs.
        with path.open("a", encoding="utf-8") as f:
            for uid in sorted(out):
                f.write(json.dumps(out[uid], ensure_ascii=False) + "\n")
        R.save(target / "empty_visible_fallbacks.json", {"time": time.strftime("%F %T"),
                                                         "uids": sorted(out)})
        print(f"kept the existing v2 rubric for {len(out)} repeatedly empty-visible patches")


if __name__ == "__main__":
    fill()
