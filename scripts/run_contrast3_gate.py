#!/usr/bin/env python3
"""Resume the zw-cz pilot, frozen dev rejudge and conditional train export.

Run from the repo root. No holdout scoring. A cheap discovery-only check waits
out deployment; a real, uncached completion must then succeed on this model.
Separate run directories avoid overwriting the old pilot, snapshots or exports.
"""
import asyncio
import fcntl
from hashlib import sha256
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from audit_contrast3_pilot import V2, V3, UP, rows, run as audit
from harness.llm import LLMEngine
from harness.prompts import agentic as prompts

ROOT = Path(__file__).resolve().parents[1]
MODEL = "GLM-5.3-H20-zw-cz"
BASE = "baseline"
SOURCE = Path("results/rubricbench_glm53")
OUT = Path("results/contrast3_zw_cz/dec04")
OLD = Path("runs/contrast3_audit200")
PILOT = Path("runs/contrast3_audit200_dec04")
FULL = Path("runs/train_contrast3_zw_cz_dec04")
TRAIN = Path("runs/train_full_glm53")
SPLIT = Path("results/rubricbench/split.json")
SOURCES = {BASE: (f"file:{SOURCE}/{BASE}_rubrics.json"),
           V2: (f"file:{SOURCE}/{V2}_rubrics.json"),
           V3: (f"file-contrast3:{SOURCE}/agentic-tools-contrast_prefinal_full.json")}


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def state(stage, **details):
    s = {"time": time.strftime("%Y-%m-%d %H:%M:%S %z"), "model": MODEL, "stage": stage, **details}
    print(json.dumps(s, ensure_ascii=False), flush=True)
    save(OUT / "state.json", s)


def prepare(dst, src):
    dst.mkdir(parents=True, exist_ok=True)
    for fname in ("examples.jsonl", f"rubrics_{UP}.jsonl"):
        link, target = dst / fname, (src / fname).resolve(strict=True)
        if not link.exists():
            link.symlink_to(target)
        if not link.samefile(target):
            raise RuntimeError(f"unrelated input in {dst}: {fname}")


def preflight():
    ids = json.loads(SPLIT.read_text())["dev"]
    if len(set(ids)) != 600 or len(ids) != 600:
        raise RuntimeError("expected 600 unique dev cases")
    fingerprints = {}
    for arm, source in SOURCES.items():
        path = Path(source.split(":", 1)[1])
        data = path.read_bytes()
        input_ids = [r["case_id"] for r in json.loads(data)]
        if set(input_ids) != set(ids) or len(input_ids) != len(ids):
            raise RuntimeError(f"wrong dev input: {path}")
        fingerprints[arm] = sha256(data).hexdigest()
    systems = [sha256((p + prompts.CONTRAST_EXAMPLE_SCOPE).encode()).hexdigest()[:12]
               for p in (prompts.SIMULATE_SYSTEM_V3, prompts.CONTRAST_DRAFT_SYSTEM_V3)]
    if systems != ["af08834d228d", "6fb9bcfae6e8"]:
        raise RuntimeError("prompt changed; do not combine this run with the saved results")
    manifest = {"model": MODEL, "inputs": fingerprints, "effective_systems": systems,
                "dev_ids": sha256(json.dumps(sorted(ids)).encode()).hexdigest()}
    path = OUT / "manifest.json"
    if path.exists() and manifest != json.loads(path.read_text()):
        raise RuntimeError("run provenance changed")
    save(path, manifest)
    return set(ids)


async def probe():
    # First check discovery; do not send repeated inference requests while the
    # service has no registered instances. Bound the probe in a subprocess so
    # these timeouts and environment settings do not leak into the real run.
    engine = LLMEngine(MODEL, concurrency=1, max_attempts=1, cache_dir=None, request_timeout_s=25)
    from contextagent.llm import hy_polaris as hy
    await asyncio.to_thread(hy._discover_sync, hy._namespace(), MODEL)
    text = await engine.chat("Return just the number 4.", max_tokens=1024, use_cache=False)
    return str(text).strip().rstrip(".") == "4"


def ready(for_stage):
    while True:
        try:
            p = subprocess.run([sys.executable, __file__, "--probe"], capture_output=True,
                               timeout=55, text=True)
            if p.returncode == 0:
                return
            why = (p.stdout.strip() or "completion unavailable").splitlines()[-1][:160]
        except subprocess.TimeoutExpired:
            why = "uncached probe timed out"
        state("waiting_for_endpoint", next=for_stage, reason=why, retry_s=180)
        time.sleep(180)


def gen(target):
    cmd = [sys.executable, "scripts/gen_rubrics.py", "--config", "configs/train_full.yaml",
           "--run-name", target.name, "--sources", V3, "--model", MODEL,
           "--concurrency", "128", "--max-in-flight", "128"]
    wanted = {r["uid"] for r in rows(target / "examples.jsonl")}
    def valid_uids():
        path = target / f"rubrics_{V3}.jsonl"
        if not path.exists():
            return set()
        return {r["uid"] for r in rows(path)
                if r.get("model") == MODEL and r["rubric"]["items"] and not r.get("error")}

    if valid_uids() == wanted:
        return
    for attempt in (1, 2):
        ready(target.name)
        state("generating", run=target.name, attempt=attempt)
        if target == FULL:
            # Retains the existing stall watchdog and uid-based resume.
            import shlex
            env = dict(os.environ, RUN=target.name, SOURCE=V3, OUT=str(target / f"rubrics_{V3}.jsonl"),
                       GEN_CMD=shlex.join(cmd), GEN_LOG="logs/train_contrast3_dec04.log", PROBE="0")
            subprocess.run(["bash", "scripts/supervise_train_full.sh"], check=True, env=env)
        else:
            subprocess.run(cmd, check=True)
        valid = valid_uids()
        if valid == wanted:
            return
        state("incomplete_generation", run=target.name, valid=len(valid), expected=len(wanted))
    raise RuntimeError("missing successful generations after retry; not publishing partial output")


def content_gate(report):
    checks = {}
    for domain, result in report.items():
        before, after = (result["paired_metrics"][arm] for arm in (V2, V3))
        def qgap(m):
            return m["mean_criteria_longest_quartile"] - m["mean_criteria_shortest_quartile"]
        def heavy(m):
            return sum(float(v) for k, v in m["weight_pct"].items() if int(k) >= 4)
        checks[domain] = {
            "applied": result["checks"].get("applied_questions", 0) > 0,
            "hard_invariants": not result["violations"],
            "anchor": after["anchor_grounded_pct"] > before["anchor_grounded_pct"],
            "weight_spread": heavy(after) < heavy(before),
            "category_spread": (after["category_pct"].get("Essential", 0) < before["category_pct"].get("Essential", 0)
                                and after["category_pct"].get("Pitfall", 0) > 0),
            "adaptivity_quartiles": qgap(after) > qgap(before),
            "adaptivity_r": after["corr_criteria_vs_reference_chars"] > before["corr_criteria_vs_reference_chars"],
        }
    return checks


def dev_score(arm, ids):
    verdicts = list(rows(OUT / f"{arm}_verdicts.jsonl"))
    if len(verdicts) != 600 or {v["case_id"] for v in verdicts} != ids:
        raise RuntimeError(f"incomplete {arm} dev file")
    if any(v["label"] not in (0, 1) or v["forward"] not in ("A", "B", None) for v in verdicts):
        raise RuntimeError("invalid verdict")
    if any("runtimeerror" in str(v.get("errors", [])).lower() or
           "llm call failed" in str(v.get("errors", [])).lower() for v in verdicts):
        raise RuntimeError(f"{arm}: transport errors, cannot release on an outage")
    if not any(v["forward"] for v in verdicts):
        raise RuntimeError(f"{arm}: no valid forward predictions")
    return sum(v["forward"] == ("A", "B")[v["label"]] for v in verdicts)


def verify_export():
    dest = OUT / "staging"
    subprocess.run([sys.executable, "scripts/export_train_rubrics.py", "--run-dir", str(FULL),
                    "--source", V3, "--out-dir", str(dest), "--tag", "zw_cz"], check=True)
    files = []
    for dom, n in {"rar_medicine": 16028, "rar_science": 12692}.items():
        path = dest / f"{dom}_{V3}_zw_cz.jsonl"
        for old in (BASE, UP, V2):
            count, seen = 0, set()
            for new, ref in zip(rows(path), rows(Path("exports/train") / f"{dom}_{old}_glm53.jsonl"), strict=True):
                if (new["uid"] in seen or new["domain"] != dom or not new["rubric"] or
                        new["generator_model"] != MODEL or new["rubric_source"] != V3 or
                        any(new[k] != ref[k] for k in ("uid", "domain", "question", "reference_answer"))):
                    raise ValueError(f"{old}: export mismatch {new['uid']}")
                seen.add(new["uid"])
                count += 1
            if count != n:
                raise ValueError(f"incorrect export size {count}/{n}")
        files.append(path)
    for path in files:
        path.replace(Path("exports/train") / path.name)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ids = preflight()
    prepare(PILOT, OLD)
    gen(PILOT)
    report = audit(PILOT, Path("exports/train"))
    save(OUT / "pilot.json", report)
    checks = content_gate(report)
    save(OUT / "content_gate.json", checks)
    scores = {}
    for arm, source in SOURCES.items():
        marker = OUT / f"{arm}.complete"
        if not marker.exists():
            ready(arm)
            state("rubricbench_dev", arm=arm)
            opts = [sys.executable, "scripts/rubricbench_run.py", "--tag", arm, "--model", MODEL,
                    "--concurrency", "128", "--case-ids", f"{SPLIT}:dev"]
            if arm == V3:
                # Persist the generated arm before judging so an interrupted
                # rejudge cannot silently regenerate different rubrics.
                folder = OUT / "generated"
                rubric_file = folder / f"{arm}_rubrics.json"
                if not rubric_file.exists():
                    subprocess.run(opts + ["--source", source, "--no-judge", "--out-dir", str(folder)], check=True)
                rubric_rows = json.loads(rubric_file.read_text())
                if len(rubric_rows) != len(ids) or {r["case_id"] for r in rubric_rows} != ids:
                    raise ValueError("incomplete generated rubric file")
                source = f"file:{rubric_file}"
            subprocess.run(opts + ["--source", source, "--out-dir", str(OUT)], check=True)
            scores[arm] = dev_score(arm, ids)
            marker.touch()
        else:
            scores[arm] = dev_score(arm, ids)
    content_ok = all(all(v.values()) for v in checks.values())
    # 0.015 * 600 = 9 net hits. Count, don't compare rounded percentages.
    dev_ok = scores[V3] >= scores[BASE] and scores[V3] >= scores[V2] - 9
    decision = {"content_pass": content_ok, "dev_pass": dev_ok, "forward_correct_of_600": scores}
    save(OUT / "decision.json", decision)
    if not (dev_ok and content_ok):
        state("stopped_at_gate", **decision)
        return
    prepare(FULL, TRAIN)
    gen(FULL)
    verify_export()
    state("export_verified", questions=28720, **decision)


if __name__ == "__main__":
    os.chdir(ROOT)
    if sys.argv[1:] == ["--probe"]:
        try:
            ok = asyncio.run(probe())
        except Exception as exc:
            print(str(exc)[:150])
            ok = False
        sys.exit(0 if ok else 1)
    if sys.argv[1:] == ["--check-inputs"]:
        OUT.mkdir(parents=True, exist_ok=True)
        print(f"verified {len(preflight())} frozen dev UIDs and both prompt hashes")
    elif not sys.argv[1:]:
        run()
    else:
        raise SystemExit("use --probe, --check-inputs, or no arguments to run")
