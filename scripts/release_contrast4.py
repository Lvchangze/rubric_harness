#!/usr/bin/env python3
"""Generate and verify one gate-eligible RaR contrast4 arm. Never overwrites older arms."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys

import run_contrast4 as R
from harness.generators.contrast_guard import GUARDED


def rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def finish_interrupted_append(path):
    """Only under the release lock with no active writer. Never ignore interior corruption."""
    if not path.exists() or not path.stat().st_size:
        return
    with path.open("rb+") as f:
        end = f.seek(-1, os.SEEK_END) + 1
        if f.read(1) == b"\n":
            return
        start = end
        while start:
            left = max(0, start - 8192)
            f.seek(left)
            offset = f.read(start-left).rfind(b"\n")
            start = left
            if offset >= 0:
                start += offset + 1
                break
        f.seek(start)
        tail = f.read()
        try:
            json.loads(tail)
        except (json.JSONDecodeError, UnicodeDecodeError):
            backup = path.with_name(f"{path.name}.partial-{R.sha(tail)[:16]}")
            R.atomic(backup, tail)
            f.truncate(start)
            print(f"saved {len(tail)} incomplete bytes in {backup.name}; preceding rows untouched", flush=True)
        else:
            f.seek(0, os.SEEK_END)
            f.write(b"\n")
        f.flush()
        os.fsync(f.fileno())


def release(arm, concurrency=128):
    folder = R.DEV.parent
    gate = R.read(folder / ("guard/summary.json" if arm == GUARDED else "summary.json"))
    if not gate or not gate["decision"]["release"]:
        raise ValueError(f"{arm} did not pass both of the preregistered checks")
    target = R.ROOT / "runs" / ("train_" + arm.removeprefix("agentic-tools-") + "_zw_cz")
    origin = R.PILOT_V2.parent
    with R.locked(target):
        for fname in ("examples.jsonl", R.PILOT_V2.name):
            dest, src = target / fname, origin / fname
            if not dest.exists():
                dest.symlink_to(src.resolve(strict=True))
            if not dest.samefile(src):
                raise ValueError(f"mismatched input {dest}")
        file = target / f"rubrics_{arm}.jsonl"
        finish_interrupted_append(file)
        ids = {x["uid"] for x in rows(target / "examples.jsonl")}
        if len(ids) != 28720:
            raise ValueError("unexpected full-train split")
        for attempt in range(3):
            successful = set()
            counts = Counter()
            reasons = {}
            if file.exists():
                for r in rows(file):
                    if r.get("error") or not r["rubric"]["items"]:
                        continue
                    uid, meta = r["uid"], r["rubric"]["meta"]
                    if uid in successful or uid not in ids or r["model"] != R.MODEL or r["source"] != arm:
                        raise ValueError(f"invalid or duplicate row: {uid}")
                    successful.add(uid)
                    status = meta["repair_status"]
                    counts[status] += 1
                    if status != "patched":
                        reasons[uid] = {"status": status, "reason": meta.get("reason") or meta.get("guard")}
            if successful == ids:
                break
            if attempt == 2:
                raise RuntimeError(f"{len(ids - successful)} missing successful rows; no export published")
            print(f"{arm}: starting/resuming {len(ids-successful)} remaining rows", flush=True)
            env = dict(os.environ, CFG="configs/train_full.yaml", RUN=target.name, SOURCE=arm,
                       OUT=str(file), GEN_LOG=f"logs/{target.name}.log", PROBE="0",
                       GEN_CMD=f"{sys.executable} scripts/gen_rubrics.py --config configs/train_full.yaml "
                               f"--run-name {target.name} --sources {arm} --model {R.MODEL} "
                               f"--concurrency {concurrency} --max-in-flight {concurrency+32}")
            subprocess.run(["bash", "scripts/supervise_train_full.sh"], check=True, env=env)
        export = R.ROOT / "exports/train"
        staging = target / "staging"
        subprocess.run([sys.executable, "scripts/export_train_rubrics.py", "--run-dir", str(target),
                        "--source", arm, "--out-dir", str(staging), "--tag", "zw_cz"], check=True)
        files = []
        for dom, n in {"rar_medicine": 16028, "rar_science": 12692}.items():
            path = staging / f"{dom}_{arm}_zw_cz.jsonl"
            for other in ("baseline", "agentic-tools", R.BASE):
                seen = set()
                for new, old in zip(rows(path), rows(export / f"{dom}_{other}_glm53.jsonl"), strict=True):
                    if (new["uid"] in seen or new["domain"] != dom or new["generator_model"] != R.MODEL
                            or new["rubric_source"] != arm or not new["rubric"]
                            or any(new[k] != old[k] for k in ("uid","question","reference_answer","domain"))):
                        raise ValueError("unpaired or incorrect export")
                    seen.add(new["uid"])
                if len(seen) != n:
                    raise ValueError(f"{dom}: wrong size")
            files.append(path)
        for path in files:
            path.replace(export / path.name)
        R.save(export / f"{arm}_zw_cz_retained.json", reasons)
        R.save(folder / (arm + "_release.json"), {"questions": len(ids), "counts": dict(counts),
                "files": [str(export / p.name) for p in files], "model": R.MODEL})
        print(f"verified {len(ids)} UIDs: {counts}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm", required=True, choices=[R.ARM, GUARDED])
    cli.add_argument("--concurrency", type=int, default=128, choices=range(1,129), metavar="1..128")
    a = cli.parse_args()
    os.chdir(R.ROOT)
    release(a.arm, a.concurrency)
