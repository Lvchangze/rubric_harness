#!/usr/bin/env python3
"""Generate, verify and export a RaR revision arm of agentic-tools. Never overwrites older arms.

    python scripts/release_contrast5.py [--arm ARM] --generate-only   # resumable; no gate, nothing exported
    python scripts/release_contrast5.py [--arm ARM]                   # needs the preregistered gate, then exports
    python scripts/release_contrast5.py [--arm ARM] --override-gate REASON

An override exports an arm whose registered gate failed. summary.json keeps the registered
decision; the reason is written into the release receipt next to it.
"""
import argparse
from collections import Counter
import os
import subprocess
import sys

import release_contrast4 as RC4
import run_contrast4 as R4
import run_contrast5 as R5

ARM = R5.ARM
GATE = R5.OUT
TARGET = R4.ROOT / "runs/train_contrast5_zw_cz"
ORIGIN = R4.ROOT / "runs/train_full_glm53"
BASE_FILE = "rubrics_agentic-tools.jsonl"
DOMAINS = {"rar_medicine": 16028, "rar_science": 12692}


def first_bases(ids):
    """The row the delivered agentic-tools export took for each UID: its first non-empty one."""
    bases = {}
    for r in RC4.rows(TARGET / BASE_FILE):
        if r["uid"] in ids and not r.get("error") and r["rubric"]["items"]:
            bases.setdefault(r["uid"], r["rubric"]["items"])
    return bases


def scan(file, ids):
    successful, counts, reasons = set(), Counter(), {}
    if file.exists():
        for r in RC4.rows(file):
            if r.get("error") or not r["rubric"]["items"]:
                continue
            uid, meta = r["uid"], r["rubric"]["meta"]
            if uid in successful or uid not in ids or r["model"] != R4.MODEL or r["source"] != ARM:
                raise ValueError(f"invalid or duplicate row: {uid}")
            successful.add(uid)
            counts[meta["repair_status"]] += 1
            if meta["repair_status"] != "patched":
                reasons[uid] = {"status": meta["repair_status"], "reason": meta.get("reason", "")}
    return successful, counts, reasons


def generate(concurrency):
    file = TARGET / f"rubrics_{ARM}.jsonl"
    with R4.locked(TARGET):
        for fname in ("examples.jsonl", BASE_FILE):
            dest, src = TARGET / fname, ORIGIN / fname
            if not dest.exists():
                dest.symlink_to(src.resolve(strict=True))
            if not dest.samefile(src):
                raise ValueError(f"mismatched input {dest}")
        RC4.finish_interrupted_append(file)
        ids = {x["uid"] for x in RC4.rows(TARGET / "examples.jsonl")}
        if len(ids) != sum(DOMAINS.values()):
            raise ValueError("unexpected full-train split")
        for attempt in range(3):
            successful, counts, reasons = scan(file, ids)
            if successful == ids:
                return ids, counts, reasons
            if attempt == 2:
                raise RuntimeError(f"{len(ids - successful)} missing successful rows; no export published")
            print(f"{ARM}: starting/resuming {len(ids - successful)} remaining rows", flush=True)
            env = dict(os.environ, CFG="configs/train_full.yaml", RUN=TARGET.name, SOURCE=ARM, OUT=str(file),
                       GEN_LOG=f"logs/{TARGET.name}.log", PROBE="0",
                       GEN_CMD=f"{sys.executable} scripts/gen_rubrics.py --config configs/train_full.yaml "
                               f"--run-name {TARGET.name} --sources {ARM} --model {R4.MODEL} "
                               f"--concurrency {concurrency} --max-in-flight {concurrency + 32}")
            subprocess.run(["bash", "scripts/supervise_train_full.sh"], check=True, env=env)


def release(concurrency, override=""):
    gate = R4.read(GATE / "summary.json")
    passed = bool(gate and gate.get("decision", {}).get("release"))
    if not passed and not override.strip():
        raise ValueError(f"{ARM} did not pass both preregistered checks; nothing exported")
    ids, counts, reasons = generate(concurrency)
    bases = first_bases(ids)
    export, staging = R4.ROOT / "exports/train", TARGET / "staging"
    subprocess.run([sys.executable, "scripts/export_train_rubrics.py", "--run-dir", str(TARGET), "--source", ARM,
                    "--out-dir", str(staging), "--tag", "zw_cz"], check=True)
    files = []
    for dom, n in DOMAINS.items():
        path = staging / f"{dom}_{ARM}_zw_cz.jsonl"
        pairs = {"baseline": "glm53", "agentic-tools": "glm53", "agentic-tools-contrast2": "glm53",
                 "agentic-tools-contrast4": "zw_cz"}
        for other, tag in pairs.items():
            seen = set()
            for new, old in zip(RC4.rows(path), RC4.rows(export / f"{dom}_{other}_{tag}.jsonl"), strict=True):
                if (new["uid"] in seen or new["domain"] != dom or new["generator_model"] != R4.MODEL
                        or new["rubric_source"] != ARM or not new["rubric"]
                        or any(new[k] != old[k] for k in ("uid", "question", "reference_answer", "domain"))):
                    raise ValueError(f"unpaired or incorrect export against {other}")
                if other == "agentic-tools" and new["uid"] in reasons and new["rubric_list"] != old["rubric_list"]:
                    raise ValueError(f"{new['uid']}: retained row differs from agentic-tools")
                seen.add(new["uid"])
            if len(seen) != n:
                raise ValueError(f"{dom}: wrong size")
        files.append(path)
    if len(bases) != len(ids):
        raise ValueError("agentic-tools base does not cover every UID")
    for path in files:
        path.replace(export / path.name)
    R4.save(export / f"{ARM}_zw_cz_retained.json", reasons)
    R4.save(GATE / f"{ARM}_release.json", {"questions": len(ids), "counts": dict(counts),
            "files": [str(export / p.name) for p in files], "model": R4.MODEL,
            "registered_gate_passed": passed, "gate_override": override.strip() or None})
    print(f"verified {len(ids)} UIDs: {dict(counts)}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm", choices=sorted(R5.VARIANTS), default=ARM)
    cli.add_argument("--generate-only", action="store_true")
    cli.add_argument("--override-gate", default="", metavar="REASON")
    cli.add_argument("--concurrency", type=int, default=128, choices=range(1, 129), metavar="1..128")
    a = cli.parse_args()
    ARM, GATE = a.arm, R4.ROOT / R5.VARIANTS[a.arm][1]
    TARGET = R4.ROOT / "runs" / f"train_{a.arm.removeprefix('agentic-tools-')}_zw_cz"
    os.chdir(R4.ROOT)
    if a.generate_only:
        _, c, _ = generate(a.concurrency)
        print(f"generation complete: {dict(c)}; not exported", flush=True)
    else:
        release(a.concurrency, a.override_gate)
