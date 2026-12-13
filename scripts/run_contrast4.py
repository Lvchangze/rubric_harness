#!/usr/bin/env python3
"""Run the frozen contrast4 dev + RaR pilot on the zw-cz endpoint (no probes).

    python scripts/run_contrast4.py --check-inputs       # read-only, no engine
    python -u scripts/run_contrast4.py [--reserve-until-pid PID]

Rerun the same command after a failure. The two datasets have independent
manifests, generation checkpoints and final completion markers. A valid
judge order is committed even if the other order fails. No other arm, split,
endpoint or training/export job is run by this script.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from contextlib import ExitStack, contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
import fcntl
import hashlib
import json
import logging
import mmap
import os
from pathlib import Path
import re
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness import rubricbench as RB  # noqa: E402
from harness.generators.contrast4 import parse_bench_checklist, repair_rubric  # noqa: E402
from harness.llm import JSONParseError, LLMEngine  # noqa: E402
from harness.schema import Rubric  # noqa: E402

ARM = "agentic-tools-contrast4"
BASE = "agentic-tools-contrast2"
MODEL = "GLM-5.3-H20-zw-cz"
DEV = ROOT / "results/contrast4_zw_cz/dev"
PILOT = ROOT / "runs/contrast4_audit200"
SPLIT = ROOT / "results/rubricbench/split.json"
DEV_V2 = ROOT / f"results/rubricbench_glm53/{BASE}_rubrics.json"
EXAMPLES = ROOT / "runs/contrast3_audit200/examples.jsonl"
PILOT_V2 = ROOT / f"runs/train_full_glm53/rubrics_{BASE}.jsonl"
BENCH = RB.BENCH_ROOT / "data/rubricbench_data.json"
CAP, RESERVED = 128, 80
STATUSES = ("patched", "unchanged", "invalid_patch", "empty")
LOG = logging.getLogger("contrast4")
FROZEN_IDS = {
    "dev": "d683331deaa5c097e1c60f31fddb3ba45cd1d32c67427a79cc79834589e29875",
    "pilot": "be4a918846702117157d933d5e2efe8749d03846d92888cf1cafee97df60a930",
}


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(value):
    return sha(encode(value))


def atomic(path, data):
    """Same-directory rename; an interrupted writer exposes no partial record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".tmp-", delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def save(path, value):
    atomic(path, encode(value) + b"\n")


def read(path):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return None


@contextmanager
def locked(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError(f"another writer holds {out}") from e
        yield


@dataclass
class Input:
    uid: str
    question: str
    incumbent: Rubric
    reference: str = ""
    domain: str = ""


@dataclass
class Batch:
    name: str
    out: Path
    inputs: dict[str, Input]
    sources: dict
    cases: dict[str, RB.BenchCase] = field(default_factory=dict)
    examples: bytes = b""
    manifest: dict = field(default_factory=dict)
    gen: dict = field(default_factory=dict)
    judged: dict = field(default_factory=dict)


def check_cohort(name, ids, n):
    if (len(ids) != n or len(set(ids)) != n
            or fingerprint(sorted(ids)) != FROZEN_IDS[name]):
        raise ValueError(f"wrong {name} cohort; expected the frozen {n} IDs")


def dev_cases(path, ids):
    # The frozen array is pretty printed, with case_id first. Locate IDs in the
    # byte stream; only decode whitelisted dev objects, never holdout labels.
    # Fail closed if the benchmark serialization changes.
    start = re.compile(rb'(?m)^  \{\n    "case_id": "([\w-]+)",\n')
    cases = {}
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for m in start.finditer(data):
            uid = m[1].decode("ascii")
            if uid not in ids:
                continue
            end = data.find(b"\n  }", m.end())
            if end < 0 or uid in cases:
                raise ValueError(f"malformed/repeated dev case {uid}")
            row = json.loads(data[m.start():end+4])
            # Do not populate expert_rubrics. No BenchCase is passed to repair.
            c = RB.BenchCase(**{k: row[k] for k in (
                "case_id", "instruction", "response_a", "response_b", "label", "domain")})
            if c.label not in (0, 1) or not all(isinstance(s, str) and s.strip()
                                                for s in (c.instruction, c.response_a, c.response_b)):
                raise ValueError(f"invalid dev judge inputs {uid}")
            cases[uid] = c
    if cases.keys() != ids:
        raise ValueError("benchmark does not match the fixed dev allowlist")
    return cases


def load_dev():
    ids = json.loads(SPLIT.read_bytes())["dev"]
    check_cohort("dev", ids, 600)
    raw = DEV_V2.read_bytes()
    rows = json.loads(raw)
    texts = {r["case_id"]: r["rubric"] for r in rows}
    if len(rows) != len(ids) or set(ids) != texts.keys():
        raise ValueError("dev v2 rubrics do not exactly cover the split")
    cases = dev_cases(BENCH, set(ids))
    inputs = {}
    for uid in ids:
        r = parse_bench_checklist(texts[uid])
        if RB.rubric_to_text(r) != texts[uid]:
            raise ValueError(f"lossy v2 import: {uid}")
        inputs[uid] = Input(uid, cases[uid].instruction, r)
    return Batch("dev", DEV, inputs, {"dev_ids_sha256": fingerprint(sorted(ids)),
                 "dev_v2_file_sha256": sha(raw)}, cases=cases)


def load_pilot():
    raw = EXAMPLES.read_bytes()
    examples = [json.loads(line) for line in raw.splitlines() if line.strip()]
    ids = [r["uid"] for r in examples]
    check_cohort("pilot", ids, 200)
    if Counter(r["domain"] for r in examples) != {"rar_medicine": 100, "rar_science": 100}:
        raise ValueError("pilot is not the fixed 100+100 cohort")
    wanted = {s.encode() for s in ids}
    source_sha = hashlib.sha256()
    selected = {}
    # Training artefact is large; avoid deserializing ~28k unrelated traces.
    first_uid = re.compile(rb'^\s*\{\s*"uid"\s*:\s*"([\w-]+)"\s*,')
    with PILOT_V2.open("rb") as f:
        for line in f:
            source_sha.update(line)
            m = first_uid.match(line)
            if (m and m[1] not in wanted) or not line.strip():
                continue
            r = json.loads(line)
            uid = r["uid"]
            if uid.encode() not in wanted or r.get("error"):
                continue
            if uid in selected or r["source"] != BASE or not r["rubric"]["items"]:
                raise ValueError(f"duplicate, wrong-arm or empty v2 input: {uid}")
            selected[uid] = r
    if set(ids) != selected.keys():
        raise ValueError(f"missing pilot v2: {sorted(set(ids) - selected.keys())}")
    inputs = {}
    for ex in examples:
        uid = ex["uid"]
        row = selected[uid]
        if (ex["domain"] != row["domain"] or not ex["question"].strip()
                or not ex["reference_answer"].strip()):
            raise ValueError(f"unpaired/empty pilot input: {uid}")
        r = Rubric.from_dict(row["rubric"])
        if r.to_dict()["items"] != row["rubric"]["items"]:
            raise ValueError(f"lossy RaR v2 import: {uid}")
        inputs[uid] = Input(uid, ex["question"], r, ex["reference_answer"], ex["domain"])
    return Batch("pilot", PILOT, inputs, {"pilot_ids_sha256": fingerprint(sorted(ids)),
                 "examples_file_sha256": sha(raw), "train_v2_file_sha256": source_sha.hexdigest(),
                 "selected_v2_sha256": fingerprint(selected)}, examples=raw)


def make_manifest(b):
    src = ("scripts/run_contrast4.py", "harness/generators/contrast4.py", "harness/prompts/agentic.py",
           "harness/schema.py", "harness/llm.py")
    gen = {"model": MODEL, "reasoning_effort": "high", "arm": ARM, "incumbent_arm": BASE,
           "code_sha256": {p: sha((ROOT / p).read_bytes()) for p in src},
           "inputs_sha256": fingerprint([[i.uid, i.question, i.reference, i.incumbent.to_dict()]
                                         for i in b.inputs.values()])}
    m = {"schema": 1, "dataset": b.name, "n": len(b.inputs), "sources": b.sources, "generation": gen,
         "generation_sha256": fingerprint(gen)}
    if b.name == "dev":
        judge = {"model": MODEL, "reasoning_effort": "high", "profile": "default",
                 "both_orders": True, "max_tokens": 8192,
                 "adapter_sha256": sha((ROOT / "harness/rubricbench.py").read_bytes()),
                 "systems_sha256": fingerprint(RB.judge_systems("default")),
                 "dev_cases_sha256": fingerprint([vars(b.cases[uid]) for uid in b.inputs]),
                 "generation_sha256": m["generation_sha256"]}
        m.update(judging=judge, judging_sha256=fingerprint(judge))
    return m


def prepare(b):
    path = b.out / "manifest.json"
    prev = read(path)
    if prev is None:
        if any(p.name != ".lock" and not p.name.startswith(".tmp-") for p in b.out.iterdir()):
            raise ValueError(f"no manifest in nonempty output directory {b.out}")
        save(path, b.manifest)
    elif prev != b.manifest:
        raise ValueError(f"input/model/code fingerprint changed in {b.out}; refusing to mix runs")


def commit(path, key, value):
    save(path, {"key": key, "sha256": fingerprint(value), "value": value})


def cached(path, key):
    obj = read(path)
    if obj is None:
        return None
    if obj["key"] != key or obj["sha256"] != fingerprint(obj["value"]):
        raise ValueError(f"mismatched/corrupt checkpoint: {path}")
    return obj["value"]


# Only generation subcalls use a raw cache, scoped to this dataset/manifest.
# A malformed judge response must never poison a subsequent order retry.
RAW_CACHE = ContextVar("contrast4_raw_cache", default=None)
INFRA = ContextVar("contrast4_infra", default=None)
LOCAL_CALLS = ContextVar("contrast4_local_calls", default=None)


class RequestSlots(asyncio.Semaphore):
    def __init__(self):
        super().__init__(CAP)
        self.active = self.sent = self.failed = self.reserved = 0

    async def __aenter__(self):
        await super().__aenter__()
        self.active += 1
        self.sent += 1

    async def __aexit__(self, typ, val, tb):
        self.active -= 1
        self.failed += int(typ is not None)
        await super().__aexit__(typ, val, tb)


class RunEngine(LLMEngine):
    def __init__(self):
        super().__init__(MODEL, concurrency=CAP, cache_dir=None)
        self._semaphore = RequestSlots()

    async def _cache_get(self, key):
        root = RAW_CACHE.get()
        if root:
            local = await asyncio.to_thread(read, root / key[:2] / (key + ".json"))
            if local is not None:
                return local
        return None

    async def _cache_put(self, key, value):
        root = RAW_CACHE.get()
        if root:
            await asyncio.to_thread(save, root / key[:2] / (key + ".json"), value)

    async def chat(self, *args, **kwargs):
        counts = LOCAL_CALLS.get()
        if counts is not None:
            counts["calls"] += 1
        try:
            return await super().chat(*args, **kwargs)
        except RuntimeError as exc:
            # LLMEngine.chat_json swallows RuntimeError on a JSON repair call.
            # An exhausted repair after an outage is not an invalid patch.
            bucket = INFRA.get()
            if bucket is not None:
                bucket.append(exc)
            raise

    async def chat_json(self, *args, **kwargs):
        errors = []
        token = INFRA.set(errors)
        try:
            return await super().chat_json(*args, **kwargs)
        except JSONParseError:
            if errors:
                raise errors[-1]
            raise
        finally:
            INFRA.reset(token)


def pid_identity(pid):
    """Field 22 is the Linux process start tick; zombies no longer use capacity."""
    if pid is None:
        return None
    try:
        fields = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b") ", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return None if fields[0] in (b"Z", b"X", b"x") else fields[19]


async def reserve(slots, pid, identity, poll=2):
    if identity is None or pid_identity(pid) != identity:
        return None
    for _ in range(RESERVED):
        await slots.acquire()
    slots.reserved = RESERVED
    LOG.info("PID %s start=%s alive: shared request cap %d", pid, identity.decode(), CAP - RESERVED)

    async def watch():
        try:
            while pid_identity(pid) == identity:
                await asyncio.sleep(poll)
        finally:
            for _ in range(RESERVED):
                slots.release()
            slots.reserved = 0
            LOG.info("reservation released: shared request cap %d", CAP)

    return asyncio.create_task(watch())


def check_gen(i, r):
    status = r.meta.get("repair_status")
    if status not in STATUSES or bool(i.incumbent) != bool(r) or (status == "empty") != (not r):
        raise ValueError(f"{i.uid}: wrong repair status/empty rubric")
    if any(not c.description.strip() for c in r):
        raise ValueError(f"{i.uid}: empty criterion")
    if status != "patched" and r.to_dict()["items"] != i.incumbent.to_dict()["items"]:
        raise ValueError(f"{i.uid}: fallback changed v2")


async def generation(engine, b, i, counts, repair):
    key = f"{b.manifest['generation_sha256']}:{i.uid}"
    path = b.out / "checkpoints/generation" / (i.uid + ".json")
    row = await asyncio.to_thread(cached, path, key)
    if row is not None:
        check_gen(i, Rubric.from_dict(row["rubric"]))
        counts[f"{b.name}_gen_resumed"] += 1
    else:
        started = time.monotonic()
        local = Counter()
        tok = LOCAL_CALLS.set(local)
        raw = RAW_CACHE.set(b.out / "cache/generation" / b.manifest["generation_sha256"])
        try:
            # No BenchCase, shipped rubric, label or candidate answer in this API.
            r = await repair(engine, i.question, Rubric.from_dict(i.incumbent.to_dict()),
                             reference_answer=i.reference)
        finally:
            RAW_CACHE.reset(raw)
            LOCAL_CALLS.reset(tok)
        check_gen(i, r)
        row = {"uid": i.uid, "source": ARM, "model": MODEL, "domain": i.domain,
               "rubric": r.to_dict(), "error": None, "n_llm_calls": local["calls"],
               "wall_seconds": round(time.monotonic()-started, 3)}
        await asyncio.to_thread(commit, path, key, row)
        counts[f"{b.name}_gen_new"] += 1
    b.gen[i.uid] = row
    return RB.rubric_to_text(Rubric.from_dict(row["rubric"]))


class OrderCache:
    """Transparent chat_json facade; judge_pair still builds/parses BOTH prompts."""
    def __init__(self, engine, root, key, counts):
        self.engine, self.root, self.key, self.counts = engine, root, key, counts

    async def chat_json(self, prompt, **kwargs):
        salt = kwargs.get("cache_salt")
        if salt not in (None, "swapped"):
            raise ValueError("unexpected official judge cache salt")
        order = "swapped" if salt else "forward"
        path = self.root / (order + ".json")
        key = fingerprint([self.key, order, prompt, kwargs])
        previous = await asyncio.to_thread(cached, path, key)
        if previous is not None:
            self.counts["judge_order_cache_hits"] += 1
            return previous
        reply = await self.engine.chat_json(prompt, **kwargs)
        if RB._parse_winner(reply, swapped=bool(salt)) is not None:
            await asyncio.to_thread(commit, path, key, reply)
            self.counts["judge_orders_new"] += 1
        return reply


async def judging(engine, b, i, text, counts):
    key = fingerprint([b.manifest["judging_sha256"], i.uid, text])
    path = b.out / "checkpoints/judging" / (i.uid + ".json")
    row = await asyncio.to_thread(cached, path, key)
    if row is None:
        orders = OrderCache(engine, b.out / "cache/judging" / i.uid, key, counts)
        # Match the comparison arms: no extra votes after an undecodable
        # winner. Retry transport failures only, preserving successful orders.
        for _ in range(2):
            v = await RB.judge_pair(orders, b.cases[i.uid], text, both_orders=True, profile="default")
            if not any("llm call failed" in e.lower() or "runtimeerror" in e.lower() for e in v.errors):
                break
            counts["partial_judge_attempts"] += 1
        else:
            raise RuntimeError(f"incomplete judge orders ({v.forward}, {v.swapped}): {v.errors}")
        row = v.to_dict()
        await asyncio.to_thread(commit, path, key, row)
        counts["dev_judge_new"] += 1
    else:
        counts["dev_judge_resumed"] += 1
    c = b.cases[i.uid]
    if (row["case_id"], row["label"], row["domain"]) != (i.uid, c.label, c.domain) or any(
        row[k] not in (None, "A", "B") for k in ("forward", "swapped")
    ):
        raise ValueError(f"invalid judge checkpoint {i.uid}")
    b.judged[i.uid] = RB.PairVerdict(**{k: v for k, v in row.items() if k != "consistent"})


def interleave(batches):
    iters = [iter(b.inputs.values()) for b in batches]
    while True:
        emitted = False
        for b, it in zip(batches, iters):
            # Keep both experiments active in proportion to the 600:200 sizes.
            for _ in range(3 if b.name == "dev" else 1):
                i = next(it, None)
                if i is not None:
                    emitted = True
                    yield b, i
        if not emitted:
            return


async def pipeline(engine, batches, counts, repair=repair_rubric):
    jobs = iter(interleave(batches))
    async def worker():
        for b, i in jobs:
            stage = "generation"
            try:
                text = await generation(engine, b, i, counts, repair)
                if b.name == "dev":
                    stage = "judging"
                    await judging(engine, b, i, text, counts)
            except Exception as exc:
                counts[f"{b.name}_{stage}_failed"] += 1
                LOG.error("%s/%s/%s FAILED %s: %s", b.name, stage, i.uid, type(exc).__name__, str(exc)[:280])
    await asyncio.gather(*(worker() for _ in range(min(CAP, sum(len(b.inputs) for b in batches)))))


async def progress(engine, batches, counts, interval):
    previous = Counter()
    tick = time.monotonic()
    while True:
        await asyncio.sleep(interval)
        slots = engine._semaphore
        now = time.monotonic()
        totals = Counter(samples=sum(len(b.judged) if b.name == "dev" else len(b.gen) for b in batches),
                         calls=slots.sent, send_failures=slots.failed,
                         failed_samples=sum(v for k, v in counts.items() if k.endswith("_failed")))
        rates = {k: round((v-previous[k])*60/(now-tick), 2) for k, v in totals.items()}
        LOG.info("progress %s", json.dumps({"active": slots.active, "cap": CAP-slots.reserved,
                 "totals": totals, "per_min": rates, "stages": counts,
                 "empty_responses": engine.stats.empty_responses, "raw_cache_hits": engine.stats.cache_hits}))
        previous, tick = totals, now


def jsonl(seq):
    return b"".join(encode(r) + b"\n" for r in seq)


def publish(b, seconds, stats):
    if b.gen.keys() != b.inputs.keys() or (b.name == "dev" and b.judged.keys() != b.inputs.keys()):
        raise ValueError(f"{b.name}: incomplete generation/judging; not publishing")
    rows = [b.gen[uid] for uid in b.inputs]
    sizes = [len(r["rubric"]["items"]) for r in rows]
    if not any(sizes):
        raise ValueError(f"{b.name}: refusing to publish an all-empty arm")
    status = Counter(r["rubric"]["meta"]["repair_status"] for r in rows)
    n = len(rows)
    summary = {"n": n, "nonempty": sum(bool(i) for i in sizes),
               "repair_status": {k: status[k] for k in STATUSES},
               "fallback_to_v2": status["unchanged"] + status["invalid_patch"],
               "fallback_fraction": (status["unchanged"] + status["invalid_patch"])/n,
               "patched_fraction": status["patched"]/n, "nonempty_fraction": sum(map(bool, sizes))/n}
    artifacts = {}
    if b.name == "pilot":
        artifacts["examples.jsonl"] = b.examples
        artifacts[f"rubrics_{ARM}.jsonl"] = jsonl(rows)
    else:
        verdicts = [b.judged[uid] for uid in b.inputs]
        texts = [{"case_id": r["uid"], "rubric": RB.rubric_to_text(Rubric.from_dict(r["rubric"]))}
                 for r in rows]
        score = {"source": ARM, "model": MODEL, "judge_profile": "default", "n_cases": n,
                 "seconds": round(seconds, 1), "scores": {m: RB.score(verdicts, mode=m)
                 for m in ("forward", "swap_consistent")}, "rubric": {"n_with_rubric": summary["nonempty"],
                 "mean_criteria": round(sum(len(t["rubric"].splitlines()) for t in texts)
                                        / summary["nonempty"], 2)}, "repair": summary,
                 "llm": stats, "llm_scope": "shared engine, publishing invocation only"}
        artifacts.update({f"{ARM}_rubrics.json": encode(texts) + b"\n",
                          f"{ARM}_verdicts.jsonl": jsonl(v.to_dict() for v in verdicts),
                          f"{ARM}_repairs.jsonl": jsonl({"case_id": r["uid"],
                          "repair_status": r["rubric"]["meta"]["repair_status"],
                          "reason": r["rubric"]["meta"].get("reason", "")} for r in rows),
                          f"{ARM}_score.json": encode(score) + b"\n",
                          f"{ARM}_submission.csv": ("case_id,prediction\n" + "".join(
                          f"{v.case_id},{v.forward or ''}\n" for v in verdicts)).encode()})
    artifacts["repair_summary.json"] = encode(summary) + b"\n"
    for name, data in artifacts.items():
        atomic(b.out / name, data)
    save(b.out / "complete.json", {"manifest_sha256": fingerprint(b.manifest),
                                   "artifacts_sha256": {p: sha(data) for p, data in artifacts.items()}})
    LOG.info("published %s: %s", b.name, summary)


def complete(b):
    mark = read(b.out / "complete.json")
    if mark is None:
        return False
    if mark["manifest_sha256"] != fingerprint(b.manifest):
        raise ValueError(f"wrong completion marker: {b.out}")
    for p, digest in mark["artifacts_sha256"].items():
        if sha((b.out / p).read_bytes()) != digest:
            raise ValueError(f"completed artifact changed: {b.out / p}")
    return True


async def run(batches, pid, identity, interval):
    engine = RunEngine()  # only constructed when the invocation has real work
    watcher = await reserve(engine._semaphore, pid, identity)
    counts = Counter()
    started = time.monotonic()
    reporter = asyncio.create_task(progress(engine, batches, counts, interval))
    try:
        await pipeline(engine, batches, counts)
        failed = []
        for b in batches:
            if len(b.gen) == len(b.inputs) and (b.name != "dev" or len(b.judged) == len(b.inputs)):
                await asyncio.to_thread(publish, b, time.monotonic()-started, engine.stats_snapshot())
            else:
                failed.append(b.name)
        LOG.info("final stage counts %s; engine %s", dict(counts), engine.stats_snapshot())
        if failed:
            raise RuntimeError(f"incomplete: {', '.join(failed)}; rerun to retry missing work")
    finally:
        for task in (reporter, watcher):
            if task is not None:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=["all", "dev", "pilot"], default="all")
    parser.add_argument("--check-inputs", action="store_true", help="read-only offline preflight")
    parser.add_argument("--reserve-until-pid", type=int, metavar="PID")
    parser.add_argument("--progress-seconds", type=float, default=30)
    args = parser.parse_args(argv)
    if (args.reserve_until_pid is not None and args.reserve_until_pid < 1) or not args.progress_seconds > 0:
        parser.error("PID and progress interval must be positive")
    identity = pid_identity(args.reserve_until_pid)  # pin before slow input IO
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    batches = []
    with ExitStack() as locks:
        # Serialize even disjoint --only runs: they share one endpoint budget.
        if not args.check_inputs:
            locks.enter_context(locked(DEV))
        for name, out, load in (("dev", DEV, load_dev), ("pilot", PILOT, load_pilot)):
            if args.only not in ("all", name):
                continue
            if not args.check_inputs and out != DEV:
                locks.enter_context(locked(out))
            b = load()
            if not any(i.incumbent for i in b.inputs.values()):
                raise ValueError(f"{name}: all frozen inputs are empty")
            b.manifest = make_manifest(b)
            LOG.info("verified %s: %d IDs, %d empty incumbents, sources=%s",
                     name, len(b.inputs), sum(not i.incumbent for i in b.inputs.values()), b.sources)
            if not args.check_inputs:
                prepare(b)
                if not complete(b):
                    batches.append(b)
        if batches:
            asyncio.run(run(batches, args.reserve_until_pid, identity, args.progress_seconds))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
