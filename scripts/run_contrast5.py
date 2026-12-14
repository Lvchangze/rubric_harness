#!/usr/bin/env python3
"""Run a revision of agentic-tools (contrast5, contrast6) on the frozen dev 600 and the RaR 200 pilot.

    python scripts/run_contrast5.py --check-inputs        # read-only, no engine
    python -u scripts/run_contrast5.py [--arm ARM] [--only dev|pilot|all] [--reserve-until-pid PID]

Rerun the same command after a failure; every batch resumes from its own checkpoints.
For contrast5, `dev` also re-judges the frozen baseline rubrics in the same session, so a
change in the redeployed endpoint shows up as a moved control instead of as a rubric effect.
Infrastructure (locks, manifests, checkpoints, judge order cache, request slots) is shared
with run_contrast4.py, which stays frozen.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from contextlib import ExitStack, suppress
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import run_contrast4 as R4  # noqa: E402
from harness import rubricbench as RB  # noqa: E402
from harness.generators.contrast4 import parse_bench_checklist  # noqa: E402
from harness.generators.contrast5 import ARM, BASE, revise_rubric  # noqa: E402
from harness.generators.contrast6 import revise_rubric_v6  # noqa: E402
from harness.generators.contrast7 import revise_rubric_v7  # noqa: E402
from harness.schema import Rubric  # noqa: E402

MODEL = R4.MODEL
# arm -> (reviser, results dir, pilot dir, judge a same-session baseline control, extra code to pin)
VARIANTS = {
    ARM: (revise_rubric, "results/contrast5_zw_cz", "runs/contrast5_audit200", True, ()),
    "agentic-tools-contrast6": (revise_rubric_v6, "results/contrast6_zw_cz", "runs/contrast6_audit200", False,
                                ("harness/generators/contrast6.py",)),
    "agentic-tools-contrast7": (revise_rubric_v7, "results/contrast7_zw_cz", "runs/contrast7_audit200", False,
                                ("harness/generators/contrast7.py",)),
}
REVISE, WITH_CONTROL = revise_rubric, True
OUT = ROOT / "results/contrast5_zw_cz"
DEV, CONTROL = OUT / "dev", OUT / "baseline_rejudge"
PILOT = ROOT / "runs/contrast5_audit200"
DEV_BASE = ROOT / "results/rubricbench_glm53/agentic-tools-prefinal_rubrics.json"
BASELINE = ROOT / "results/rubricbench_glm53/baseline_rubrics.json"
PILOT_BASE = ROOT / "runs/train_full_glm53/rubrics_agentic-tools.jsonl"
# contrast5 sends contrast4's instruction-only request unchanged, so those replies are
# exact cache hits. Read-only: nothing is ever written into another arm's directory.
SHARED_CACHES = (ROOT / "results/contrast4_zw_cz/dev/cache/generation"
                 / "19cf602e12b4ebccaec6444986d2bdeac586851aabfb1f2920f39e78348261c6",
                 ROOT / "runs/contrast4_audit200/cache/generation"
                 / "c7210126ffed14a4e2baface152dd28aa98a0be55563cca91377c5221a8a8c81")
GEN_CODE = ("harness/generators/contrast5.py", "harness/generators/contrast4.py",
            "harness/prompts/agentic.py", "harness/schema.py", "harness/llm.py")
EXTRA_CODE: tuple[str, ...] = ()
LOG = logging.getLogger("contrast5")


@dataclass
class Batch:
    name: str
    kind: str  # "revise" generates then (with cases) judges; "control" only judges fixed text
    out: Path
    inputs: dict[str, R4.Input]
    sources: dict
    cases: dict[str, RB.BenchCase] = field(default_factory=dict)
    texts: dict[str, str] = field(default_factory=dict)
    examples: bytes = b""
    manifest: dict = field(default_factory=dict)
    gen: dict = field(default_factory=dict)
    judged: dict = field(default_factory=dict)

    @property
    def done(self):
        return len(self.judged) if self.cases else len(self.gen)


def dev_ids():
    ids = json.loads(R4.SPLIT.read_bytes())["dev"]
    R4.check_cohort("dev", ids, 600)
    return ids


def bench_texts(path, ids):
    raw = path.read_bytes()
    rows = json.loads(raw)
    texts = {r["case_id"]: r["rubric"] for r in rows}
    if len(rows) != len(ids) or set(ids) != texts.keys():
        raise ValueError(f"{path.name} does not exactly cover the dev split")
    return texts, R4.sha(raw)


def load_dev(cases):
    ids = dev_ids()
    texts, digest = bench_texts(DEV_BASE, ids)
    inputs = {}
    for uid in ids:
        r = parse_bench_checklist(texts[uid])
        if RB.rubric_to_text(r) != texts[uid]:
            raise ValueError(f"lossy agentic-tools import: {uid}")
        inputs[uid] = R4.Input(uid, cases[uid].instruction, r)
    return Batch("dev", "revise", DEV, inputs, {"dev_ids_sha256": R4.fingerprint(sorted(ids)),
                 "base_file_sha256": digest}, cases=cases)


def load_control(cases):
    ids = dev_ids()
    texts, digest = bench_texts(BASELINE, ids)
    inputs = {uid: R4.Input(uid, cases[uid].instruction, Rubric()) for uid in ids}
    return Batch("baseline_rejudge", "control", CONTROL, inputs, {"dev_ids_sha256": R4.fingerprint(sorted(ids)),
                 "rubric_file_sha256": digest}, cases=cases, texts=texts)


def load_pilot():
    raw = R4.EXAMPLES.read_bytes()
    examples = [json.loads(line) for line in raw.splitlines() if line.strip()]
    ids = [r["uid"] for r in examples]
    R4.check_cohort("pilot", ids, 200)
    if Counter(r["domain"] for r in examples) != {"rar_medicine": 100, "rar_science": 100}:
        raise ValueError("pilot is not the fixed 100+100 cohort")
    wanted = {s.encode() for s in ids}
    first_uid = re.compile(rb'^\s*\{\s*"uid"\s*:\s*"([\w-]+)"\s*,')
    selected = {}
    with PILOT_BASE.open("rb") as f:
        for line in f:
            m = first_uid.match(line)
            if not line.strip() or (m and m[1] not in wanted):
                continue
            r = json.loads(line)
            # Same row the delivered export took: the first non-empty one per UID.
            # Sharded runs stamped their rows `agentic-tools.sN-of-M`.
            if r["uid"].encode() not in wanted or r.get("error") or not r["rubric"]["items"]:
                continue
            if not re.fullmatch(r"agentic-tools(\.s\d+-of-\d+)?", r["source"]):
                raise ValueError(f"wrong-arm agentic-tools input: {r['uid']} ({r['source']})")
            selected.setdefault(r["uid"], r)
    if set(ids) != selected.keys():
        raise ValueError(f"missing pilot inputs: {sorted(set(ids) - selected.keys())}")
    inputs = {}
    for ex in examples:
        row = selected[ex["uid"]]
        if ex["domain"] != row["domain"] or not ex["question"].strip() or not ex["reference_answer"].strip():
            raise ValueError(f"unpaired/empty pilot input: {ex['uid']}")
        r = Rubric.from_dict(row["rubric"])
        if r.to_dict()["items"] != row["rubric"]["items"]:
            raise ValueError(f"lossy RaR import: {ex['uid']}")
        inputs[ex["uid"]] = R4.Input(ex["uid"], ex["question"], r, ex["reference_answer"], ex["domain"])
    return Batch("pilot", "revise", PILOT, inputs, {"pilot_ids_sha256": R4.fingerprint(sorted(ids)),
                 "examples_file_sha256": R4.sha(raw), "selected_base_sha256": R4.fingerprint(selected)},
                 examples=raw)


def make_manifest(b):
    m = {"schema": 1, "dataset": b.name, "kind": b.kind, "n": len(b.inputs), "sources": b.sources}
    if b.kind == "revise":
        gen = {"model": MODEL, "reasoning_effort": "high", "arm": ARM, "base_arm": BASE,
               "code_sha256": {p: R4.sha((ROOT / p).read_bytes()) for p in GEN_CODE + EXTRA_CODE},
               "inputs_sha256": R4.fingerprint([[i.uid, i.question, i.reference, i.incumbent.to_dict()]
                                                for i in b.inputs.values()])}
        m.update(generation=gen, generation_sha256=R4.fingerprint(gen))
    if b.cases:
        judge = {"model": MODEL, "reasoning_effort": "high", "profile": "default", "both_orders": True,
                 "max_tokens": 8192, "adapter_sha256": R4.sha((ROOT / "harness/rubricbench.py").read_bytes()),
                 "systems_sha256": R4.fingerprint(RB.judge_systems("default")),
                 "dev_cases_sha256": R4.fingerprint([vars(b.cases[uid]) for uid in b.inputs]),
                 "rubrics": m.get("generation_sha256") or b.sources["rubric_file_sha256"]}
        m.update(judging=judge, judging_sha256=R4.fingerprint(judge))
    return m


class Engine(R4.RunEngine):
    shared_hits = 0

    async def _cache_get(self, key):
        hit = await super()._cache_get(key)
        if hit is None and R4.RAW_CACHE.get() is not None:
            for root in SHARED_CACHES:
                hit = await asyncio.to_thread(R4.read, root / key[:2] / (key + ".json"))
                if hit is not None:
                    self.shared_hits += 1
                    break
        return hit


async def generation(engine, b, i, counts):
    key = f"{b.manifest['generation_sha256']}:{i.uid}"
    path = b.out / "checkpoints/generation" / (i.uid + ".json")
    row = await asyncio.to_thread(R4.cached, path, key)
    if row is not None:
        R4.check_gen(i, Rubric.from_dict(row["rubric"]))
        counts[f"{b.name}_gen_resumed"] += 1
    else:
        started = time.monotonic()
        local = Counter()
        tok = R4.LOCAL_CALLS.set(local)
        raw = R4.RAW_CACHE.set(b.out / "cache/generation" / b.manifest["generation_sha256"])
        try:
            # No BenchCase, label or candidate answer reaches the reviser.
            r = await REVISE(engine, i.question, Rubric.from_dict(i.incumbent.to_dict()),
                             reference_answer=i.reference)
        finally:
            R4.RAW_CACHE.reset(raw)
            R4.LOCAL_CALLS.reset(tok)
        R4.check_gen(i, r)
        row = {"uid": i.uid, "source": ARM, "model": MODEL, "domain": i.domain, "rubric": r.to_dict(),
               "error": None, "n_llm_calls": local["calls"], "wall_seconds": round(time.monotonic() - started, 3)}
        await asyncio.to_thread(R4.commit, path, key, row)
        counts[f"{b.name}_gen_new"] += 1
    b.gen[i.uid] = row
    return RB.rubric_to_text(Rubric.from_dict(row["rubric"]))


def interleave(batches):
    # Judge-only control work fills gaps while candidate generations are in flight.
    iters = [iter(b.inputs.values()) for b in batches]
    while True:
        emitted = False
        for b, it in zip(batches, iters):
            for _ in range(3 if b.name == "dev" else 1):
                i = next(it, None)
                if i is not None:
                    emitted = True
                    yield b, i
        if not emitted:
            return


async def pipeline(engine, batches, counts):
    jobs = iter(interleave(batches))

    async def worker():
        for b, i in jobs:
            stage = "generation" if b.kind == "revise" else "judging"
            try:
                text = await generation(engine, b, i, counts) if b.kind == "revise" else b.texts[i.uid]
                if b.cases:
                    stage = "judging"
                    await R4.judging(engine, b, i, text, counts)
            except Exception as exc:
                counts[f"{b.name}_{stage}_failed"] += 1
                LOG.error("%s/%s/%s FAILED %s: %s", b.name, stage, i.uid, type(exc).__name__, str(exc)[:280])
    await asyncio.gather(*(worker() for _ in range(min(R4.CAP, sum(len(b.inputs) for b in batches)))))


async def progress(engine, batches, counts, interval):
    previous, tick = Counter(), time.monotonic()
    while True:
        await asyncio.sleep(interval)
        slots, now = engine._semaphore, time.monotonic()
        totals = Counter(samples=sum(b.done for b in batches), calls=slots.sent, send_failures=slots.failed,
                         failed_samples=sum(v for k, v in counts.items() if k.endswith("_failed")))
        rates = {k: round((v - previous[k]) * 60 / (now - tick), 2) for k, v in totals.items()}
        LOG.info("progress %s", json.dumps({"active": slots.active, "cap": R4.CAP - slots.reserved,
                 "done": {b.name: f"{b.done}/{len(b.inputs)}" for b in batches}, "per_min": rates,
                 "stages": counts, "shared_cache_hits": engine.shared_hits,
                 "empty_responses": engine.stats.empty_responses}))
        previous, tick = totals, now


def publish(b, seconds, stats):
    if b.done != len(b.inputs) or (b.kind == "revise" and b.gen.keys() != b.inputs.keys()):
        raise ValueError(f"{b.name}: incomplete; not publishing")
    artifacts, summary = {}, {"n": len(b.inputs)}
    if b.kind == "revise":
        rows = [b.gen[uid] for uid in b.inputs]
        status = Counter(r["rubric"]["meta"]["repair_status"] for r in rows)
        attempts = Counter(r["rubric"]["meta"].get("attempts", 0) for r in rows)
        summary |= {"nonempty": sum(bool(r["rubric"]["items"]) for r in rows),
                    "repair_status": {k: status[k] for k in R4.STATUSES},
                    "patched_on_attempt": {str(k): attempts[k] for k in sorted(attempts)},
                    "fallback_fraction": (status["unchanged"] + status["invalid_patch"]) / len(rows)}
        if not summary["nonempty"]:
            raise ValueError(f"{b.name}: refusing to publish an all-empty arm")
        texts = [{"case_id": r["uid"], "rubric": RB.rubric_to_text(Rubric.from_dict(r["rubric"]))} for r in rows]
    else:
        texts = [{"case_id": uid, "rubric": b.texts[uid]} for uid in b.inputs]
    label = ARM if b.kind == "revise" else "baseline"
    if b.name == "pilot":
        artifacts["examples.jsonl"] = b.examples
        artifacts[f"rubrics_{ARM}.jsonl"] = R4.jsonl(rows)
    else:
        verdicts = [b.judged[uid] for uid in b.inputs]
        score = {"source": label, "model": MODEL, "judge_profile": "default", "n_cases": len(verdicts),
                 "seconds": round(seconds, 1), "scores": {m: RB.score(verdicts, mode=m)
                 for m in ("forward", "swap_consistent")}, "summary": summary, "llm": stats,
                 "llm_scope": "shared engine, publishing invocation only"}
        artifacts |= {f"{label}_rubrics.json": R4.encode(texts) + b"\n",
                      f"{label}_verdicts.jsonl": R4.jsonl(v.to_dict() for v in verdicts),
                      f"{label}_score.json": R4.encode(score) + b"\n",
                      f"{label}_submission.csv": ("case_id,prediction\n" + "".join(
                          f"{v.case_id},{v.forward or ''}\n" for v in verdicts)).encode()}
        if b.kind == "revise":
            artifacts[f"{label}_repairs.jsonl"] = R4.jsonl(
                {"case_id": r["uid"], "repair_status": r["rubric"]["meta"]["repair_status"],
                 "attempts": r["rubric"]["meta"].get("attempts", 0),
                 "reason": r["rubric"]["meta"].get("reason", "")} for r in rows)
    artifacts["summary.json"] = R4.encode(summary) + b"\n"
    for name, data in artifacts.items():
        R4.atomic(b.out / name, data)
    R4.save(b.out / "complete.json", {"manifest_sha256": R4.fingerprint(b.manifest),
                                      "artifacts_sha256": {p: R4.sha(d) for p, d in artifacts.items()}})
    LOG.info("published %s: %s", b.name, summary)


async def run(batches, pid, identity, interval):
    engine = Engine()
    watcher = await R4.reserve(engine._semaphore, pid, identity)
    counts, started = Counter(), time.monotonic()
    reporter = asyncio.create_task(progress(engine, batches, counts, interval))
    try:
        await pipeline(engine, batches, counts)
        failed = []
        for b in batches:
            if b.done == len(b.inputs):
                await asyncio.to_thread(publish, b, time.monotonic() - started, engine.stats_snapshot())
            else:
                failed.append(b.name)
        LOG.info("final stage counts %s; shared cache hits %d; engine %s",
                 dict(counts), engine.shared_hits, engine.stats_snapshot())
        if failed:
            raise RuntimeError(f"incomplete: {', '.join(failed)}; rerun to retry missing work")
    finally:
        for task in (reporter, watcher):
            if task is not None:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task


def main(argv=None):
    global ARM, REVISE, WITH_CONTROL, EXTRA_CODE, OUT, DEV, CONTROL, PILOT
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=sorted(VARIANTS), default=ARM)
    parser.add_argument("--only", choices=["all", "dev", "pilot"], default="all")
    parser.add_argument("--check-inputs", action="store_true", help="read-only offline preflight")
    parser.add_argument("--reserve-until-pid", type=int, metavar="PID")
    parser.add_argument("--progress-seconds", type=float, default=30)
    args = parser.parse_args(argv)
    if (args.reserve_until_pid is not None and args.reserve_until_pid < 1) or not args.progress_seconds > 0:
        parser.error("PID and progress interval must be positive")
    identity = R4.pid_identity(args.reserve_until_pid)
    REVISE, out, pilot, WITH_CONTROL, EXTRA_CODE = VARIANTS[args.arm]
    ARM, OUT, PILOT = args.arm, ROOT / out, ROOT / pilot
    DEV, CONTROL = OUT / "dev", OUT / "baseline_rejudge"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    batches = []
    with ExitStack() as locks:
        if not args.check_inputs:
            locks.enter_context(R4.locked(OUT))  # one invocation at a time on the shared endpoint
        loaders = []
        if args.only in ("all", "dev"):
            cases = R4.dev_cases(R4.BENCH, set(dev_ids()))
            loaders.append(lambda: load_dev(cases))
            if WITH_CONTROL:
                loaders.append(lambda: load_control(cases))
        if args.only in ("all", "pilot"):
            loaders.append(load_pilot)
        for load in loaders:
            b = load()
            if b.kind == "revise" and not any(i.incumbent for i in b.inputs.values()):
                raise ValueError(f"{b.name}: all frozen inputs are empty")
            b.manifest = make_manifest(b)
            LOG.info("verified %s (%s): %d IDs, %d empty bases, sources=%s", b.name, b.kind, len(b.inputs),
                     sum(not i.incumbent for i in b.inputs.values()) if b.kind == "revise" else 0, b.sources)
            if not args.check_inputs:
                b.out.mkdir(parents=True, exist_ok=True)
                R4.prepare(b)
                if not R4.complete(b):
                    batches.append(b)
        if batches:
            asyncio.run(run(batches, args.reserve_until_pid, identity, args.progress_seconds))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
