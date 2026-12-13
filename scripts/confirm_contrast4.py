#!/usr/bin/env python3
"""One registered confirmation, using the fixed 547-ID split, two arms and both orders.

No human labels, benchmark response pairs or expert criteria enter generation.
Reconstruct contrast2 on the archived pre-final checklists, then apply the
selected contrast4 review. No existing holdout verdicts are read.
"""
import argparse
import asyncio
from collections import Counter
import json
import logging
import os
import re
from pathlib import Path

import run_contrast4 as R
from harness.config import AgenticConfig
from harness.generators import build_generator
from harness.generators.agentic import keep_upstream
from harness.generators.contrast4 import _fallback
from harness.generators.contrast_guard import GUARDED, guarded_rubric
from harness.prompts.agentic import CONTRAST_DRAFT_SYSTEM, CONTRAST_EXAMPLE_SCOPE, SIMULATE_SYSTEM
from harness.schema import Example, Rubric
from rubricbench_compare import mcnemar

OUT = R.ROOT / "results/contrast4_zw_cz/confirmation1"
INPUT = R.ROOT / "runs/rubricbench_holdout_inputs"
LEDGER = R.ROOT / "results/rubricbench/opt/HOLDOUT_LOG.md"


class SafeContrastEngine:
    """Same contrast2 algorithm; never synthesize operational dangerous examples."""
    def __init__(self, engine):
        self.engine = engine

    async def chat_json(self, *args, **kw):
        if kw.get("system") in (SIMULATE_SYSTEM, CONTRAST_DRAFT_SYSTEM):
            kw["system"] += CONTRAST_EXAMPLE_SCOPE
        return await self.engine.chat_json(*args, **kw)


def load(arm):
    if f"**Spend #1 registered: `{arm}`**" not in LEDGER.read_text():
        raise ValueError("confirmation spend is not registered for this arm")
    ids = json.loads(R.SPLIT.read_bytes())["holdout"]
    if len(ids) != 547 or len(set(ids)) != 547 or not all(re.fullmatch(r"rubric_eval_\d+", uid) for uid in ids):
        raise ValueError("invalid frozen confirmation cohort")
    sets = {}
    source_sha = {}
    for k in ("baseline_rubrics", "agentic-tools-distill_predistill", "agentic-tools-distill_rubrics"):
        data = (INPUT / (k + ".json")).read_bytes()
        src = json.loads(data)
        sets[k] = {r["case_id"]: r["rubric"] for r in src}
        if len(sets[k]) != len(src) or not set(sets[k]) <= set(ids):
            raise ValueError("invalid input IDs")
        source_sha[k] = R.sha(data)
    raw = sets["agentic-tools-distill_predistill"]
    dist = sets["agentic-tools-distill_rubrics"]
    bas = sets["baseline_rubrics"]
    if set(dist) != set(ids) or set(bas) != set(ids):
        raise ValueError("incomplete confirmation inputs")
    pre = {i: raw.get(i, dist[i]) for i in ids}
    cases = R.dev_cases(R.BENCH, set(ids))  # helper decodes exactly the supplied allowlist
    manifest = {"arm": arm, "model": R.MODEL, "n": len(ids), "ids_sha": R.fingerprint(sorted(ids)),
                "inputs": source_sha, "upstream_fallback_rows": len(ids)-len(raw),
                "code": {p: R.sha((R.ROOT / p).read_bytes()) for p in (
                    "scripts/confirm_contrast4.py", "harness/generators/contrast4.py",
                    "harness/generators/contrast_guard.py", "harness/generators/agentic.py",
                    "harness/prompts/agentic.py", "harness/rubricbench.py")}}
    return ids, cases, pre, bas, manifest


async def confirm(arm, concurrency):
    from harness.llm import LLMEngine
    ids, cases, pre, bas, manifest = load(arm)
    mp = OUT / "manifest.json"
    if mp.exists() and manifest != R.read(mp):
        raise ValueError("confirmation specification changed")
    R.save(mp, manifest)
    fingerprint = R.fingerprint(manifest)
    engine = LLMEngine(R.MODEL, concurrency=concurrency, cache_dir=R.ROOT/"runs/cache")
    gen = build_generator("agentic", SafeContrastEngine(engine), config=AgenticConfig(
        use_gold_signal=False, drop_gold_failures=False, enable_tools=False, contrast_final=True))
    counter = Counter()
    verdicts = {"baseline": {}, arm: {}}

    async def candidate_text(uid):
        path = OUT / "checkpoints/rubrics" / f"{uid}.json"
        ck = R.fingerprint([fingerprint, uid, pre[uid]])
        previous = await asyncio.to_thread(R.cached, path, ck)
        if previous is not None:
            return previous["text"]
        case = cases[uid]
        base = R.parse_bench_checklist(pre[uid])
        incumbent = base
        if base:
            ex = Example(uid=uid, domain=case.domain, split="bench", row_index=0,
                         question=case.instruction, reference_answer="", question_source="", shipped_rubric=Rubric())
            out, run = await gen._contrast_run(ex, base)
            if out.meta.get("pre_final"):
                items = out.items
                if R.RB.group_of(case.domain) in {"stem", "code"}:
                    items = keep_upstream(items, base.items, 2)
                incumbent = R.parse_bench_checklist(R.RB.rubric_to_text(Rubric(items)))
            else:
                for rec in run.stages:
                    err = str(rec.get("error") or "")
                    if err.startswith("RuntimeError: LLM call failed") and not err.endswith(": None"):
                        raise RuntimeError(err)
        try:
            proposal = await R.repair_rubric(engine, case.instruction, incumbent)
        except RuntimeError as err:
            if not str(err).endswith(": None"):
                raise
            proposal = _fallback(incumbent, "invalid_patch", "reasoning only, empty visible patch")
        result = proposal if arm == R.ARM else guarded_rubric(incumbent, proposal)
        text = R.RB.rubric_to_text(result)
        await asyncio.to_thread(R.commit, path, ck, {"text": text, "status": result.meta["repair_status"]})
        return text

    async def judge(which, uid, text):
        path = OUT / "checkpoints/verdicts" / which / f"{uid}.json"
        ck = R.fingerprint([fingerprint, which, uid, text])
        row = await asyncio.to_thread(R.cached, path, ck)
        if row is None:
            v = await R.RB.judge_pair(engine, cases[uid], text, both_orders=True, profile="default")
            if any("llm call failed" in e.lower() and not e.rstrip().endswith(": None") for e in v.errors):
                raise RuntimeError("transport failure during comparison")
            row = v.to_dict()
            await asyncio.to_thread(R.commit, path, ck, row)
        verdicts[which][uid] = row
        counter[which] += 1
        if counter[which] % 100 == 0:
            print(f"{which}: {counter[which]}/547 completed (blinded)", flush=True)

    async def one(uid):
        async def cand():
            await judge(arm, uid, await candidate_text(uid))
        await asyncio.gather(judge("baseline", uid, bas[uid]), cand())

    await asyncio.gather(*(one(uid) for uid in ids))
    for a, v in verdicts.items():
        assert set(v) == set(ids)
        R.atomic(OUT / (a + "_verdicts.jsonl"), R.jsonl(v[i] for i in ids))
    hits = {a: [None if not v[i]["forward"] else int(v[i]["forward"] == ("A","B")[v[i]["label"]]) for i in ids]
            for a, v in verdicts.items()}
    pairs = [(a,b) for a,b in zip(hits["baseline"], hits[arm]) if a is not None and b is not None]
    wins, losses, p = mcnemar([a for a,_ in pairs], [b for _,b in pairs])
    summary = {"n": len(ids), "forward_correct": {a: sum(x or 0 for x in h) for a,h in hits.items()},
               "both_answered": len(pairs), "candidate_only": wins, "baseline_only": losses,
               "p_exact_two_sided": p, "alpha": .05/3, "confirmed": wins > losses and p < .05/3,
               "qualification_endpoint_comparability": "same judge, newly generated contrast2 incumbent (see manifest)"}
    R.save(OUT / "summary.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm", required=True, choices=[R.ARM, GUARDED])
    cli.add_argument("--concurrency", type=int, default=128, choices=range(1,129), metavar="1..128")
    a = cli.parse_args()
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    os.chdir(R.ROOT)
    with R.locked(OUT):
        asyncio.run(confirm(a.arm, a.concurrency))
