"""Offline runner tests. No endpoint discovery, client construction or real run writes."""
import asyncio
from collections import Counter
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import run_contrast4 as R
from harness.generators.contrast4 import PATCH_SYSTEM, TASK_SYSTEM
from harness.llm import LLMStats
from harness.schema import Rubric


class FixtureEngine(R.RunEngine):
    """Keep the real generation, judge, retry, caching and semaphore code."""
    def __init__(self, respond):
        self.model = R.MODEL
        self._client = type("Offline", (), {"chat": staticmethod(respond)})()
        self._semaphore = R.RequestSlots()
        self.concurrency = R.CAP
        self._cache_dir = None
        self.stats = LLMStats()
        self.reasoning_effort = "high"
        self.default_max_tokens = 16384
        self.max_attempts = 1
        self.escalate_max_tokens = 1.5
        self._rng = random.Random(0)


NOTES = {"must": ["one result"], "accept": [], "false_positive": "", "false_negative": ""}
PATCH = {"groups": [{"from": [1], "category": "Essential", "weight": 5}], "add": [], "drop": []}
TEXT = "1. [Answer] Returns the\nrequested result. (importance 4/5)"


def batch(out, name="dev", uids=("one",)):
    inputs = {uid: R.Input(uid, "question-" + uid, R.parse_bench_checklist(TEXT),
                           "reference" if name == "pilot" else "") for uid in uids}
    cases = {uid: R.RB.BenchCase(uid, i.question, "CANDIDATE-A", "CANDIDATE-B", 0, "math",
                                 expert_rubrics="EXPERT-SENTINEL") for uid, i in inputs.items()}
    return R.Batch(name, out, inputs, {}, cases=cases if name == "dev" else {},
                   examples=b'{"uid":"one","question":"question-one"}\n',
                   manifest={"generation_sha256": "gen-spec", "judging_sha256": "judge-spec"})


class RunnerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)

    async def test_generation_outage_resumes_only_missing_subcall(self):
        seen = Counter()
        async def respond(messages, *, system=None, **kw):
            self.assertNotIn("CANDIDATE", messages)
            self.assertNotIn("EXPERT", messages)
            args = json.loads(messages)
            self.assertEqual(args["reference"], "reference")
            if system == TASK_SYSTEM:
                self.assertEqual(set(args), {"instruction", "reference"})
                seen["notes"] += 1
                return json.dumps(NOTES)
            self.assertEqual(system, PATCH_SYSTEM)
            seen["patch"] += 1
            if seen["patch"] == 1:
                raise OSError("test outage")
            return json.dumps(PATCH)

        b = batch(self.out, "pilot")
        e, counts, i = FixtureEngine(respond), Counter(), b.inputs["one"]
        with self.assertRaises(RuntimeError):
            await R.generation(e, b, i, counts, R.repair_rubric)
        self.assertFalse((b.out / "checkpoints/generation/one.json").exists())
        await R.generation(e, b, i, counts, R.repair_rubric)
        await R.generation(e, b, i, counts, R.repair_rubric)
        self.assertEqual(seen, {"notes": 1, "patch": 2})
        R.publish(b, 1, e.stats_snapshot())
        self.assertTrue(R.complete(b))
        record = json.loads((b.out / f"rubrics_{R.ARM}.jsonl").read_bytes())
        self.assertEqual(record["rubric"]["meta"]["repair_status"], "patched")
        self.assertEqual((b.out / "examples.jsonl").read_bytes(), b.examples)

    async def test_protocol_partial_judge_and_restart(self):
        calls = Counter()
        b, counts = batch(self.out), Counter()
        async def respond(messages, *, system=None, **kw):
            if system in (TASK_SYSTEM, PATCH_SYSTEM):
                self.assertNotIn("reference", json.loads(messages))
                self.assertNotIn("CANDIDATE", messages)
                self.assertNotIn("EXPERT", messages)
                calls["gen"] += 1
                # Invalid patch is a measured, nonempty fallback, not an outage.
                return json.dumps(NOTES if system == TASK_SYSTEM else {})
            self.assertEqual(system, R.RB.RUBRIC_SYSTEM)
            self.assertEqual(kw["max_tokens"], 8192)
            swapped = "<response_A>\nCANDIDATE-B\n" in messages
            self.assertEqual(messages, R.RB.build_pair_prompt(b.cases["one"], TEXT, swapped=swapped))
            order = "swap" if swapped else "fwd"
            calls[order] += 1
            if swapped and calls[order] < 3:
                raise OSError("test judge transport outage")
            return json.dumps({"winner": "B" if swapped else "A"})

        e = FixtureEngine(respond)
        with self.assertLogs("contrast4", level="ERROR"):
            await R.pipeline(e, [b], counts)
        self.assertFalse(R.complete(b))
        self.assertTrue((b.out / "cache/judging/one/forward.json").exists())
        self.assertFalse((b.out / "cache/judging/one/swapped.json").exists())
        self.assertFalse((b.out / "checkpoints/judging/one.json").exists())
        with self.assertRaisesRegex(ValueError, "incomplete"):
            R.publish(b, 0, {})
        b = batch(self.out)
        await R.pipeline(e, [b], counts)
        await R.pipeline(e, [b], counts)
        self.assertEqual(calls, {"gen": 2, "fwd": 1, "swap": 3})
        R.publish(b, 1, e.stats_snapshot())
        score = R.read(b.out / f"{R.ARM}_score.json")
        self.assertTrue(R.complete(b))
        self.assertEqual(score["scores"]["swap_consistent"]["acc"], 1.)
        self.assertEqual(score["repair"]["repair_status"]["invalid_patch"], 1)
        self.assertEqual(R.read(b.out / f"{R.ARM}_rubrics.json")[0]["rubric"], TEXT)

    async def test_empty_failures_and_hidden_json_repair_outage(self):
        async def respond(messages, *, system=None, **kwargs):
            if system == TASK_SYSTEM:
                return "bad json"
            raise OSError("repair endpoint down")

        e = FixtureEngine(respond)
        b = batch(self.out, "pilot")
        i = b.inputs["one"]
        with self.assertRaisesRegex(RuntimeError, "repair endpoint down"):
            await R.generation(e, b, i, Counter(), R.repair_rubric)
        self.assertFalse((b.out / "checkpoints/generation/one.json").exists())
        i.incumbent = Rubric()
        sent = e._semaphore.sent
        self.assertEqual(await R.generation(e, b, i, Counter(), R.repair_rubric), "")
        self.assertEqual(e._semaphore.sent, sent)
        with self.assertRaisesRegex(ValueError, "all-empty"):
            R.publish(b, 1, {})

    async def test_judge_starts_before_slow_generation(self):
        judged = asyncio.Event()
        b = batch(self.out / "dev", uids=("fast", "slow"))
        pilot = batch(self.out / "pilot", "pilot")
        async def respond(messages, *, system=None, **kw):
            if system == TASK_SYSTEM:
                if json.loads(messages)["instruction"] == "question-slow":
                    await asyncio.wait_for(judged.wait(), 5)
                return json.dumps(NOTES)
            if system == PATCH_SYSTEM:
                return json.dumps(PATCH)
            if "<instruction>\nquestion-fast\n" in messages:
                judged.set()
            return '{"winner":"A"}'

        await R.pipeline(FixtureEngine(respond), [b, pilot], Counter())
        R.publish(b, 1, {})
        R.publish(pilot, 1, {})
        self.assertEqual(set(b.judged), {"slow", "fast"})
        self.assertTrue(R.complete(b) and R.complete(pilot))

    def test_preflight_and_completed_cli_never_construct_engine(self):
        dev = batch(self.out / "dev")
        with patch.object(R, "DEV", dev.out), patch.object(R, "load_dev", return_value=dev), \
             patch.object(R, "RunEngine", side_effect=AssertionError("unexpected client construction")):
            self.assertEqual(R.main(["--only", "dev", "--check-inputs"]), 0)
            self.assertFalse(dev.out.exists())
            with R.locked(dev.out):
                R.prepare(dev)
                i = dev.inputs["one"]
                rubric = Rubric(i.incumbent.items, {"repair_status": "unchanged"})
                dev.gen[i.uid] = {"uid": i.uid, "rubric": rubric.to_dict()}
                dev.judged[i.uid] = R.RB.PairVerdict(i.uid, 0, "math")
                # The official scorer records an undecodable order as a miss;
                # do not demand a new vote solely for the experimental arm.
                R.publish(dev, 0, {})
                self.assertEqual(R.read(dev.out / f"{R.ARM}_score.json")["scores"]["forward"]["acc"], 0.)
            self.assertEqual(R.main(["--only", "dev"]), 0)

    async def test_pid_reuse_releases_capacity_and_counts_only_actual_requests(self):
        slots = R.RequestSlots()
        identity = [b"101"]
        with patch.object(R, "pid_identity", side_effect=lambda _: identity[0]):
            watcher = await R.reserve(slots, 123, b"101", poll=.001)
            self.assertEqual(slots.reserved, 80)
            for _ in range(48):
                await slots.acquire()
            self.assertTrue(slots.locked())
            identity[0] = b"102"  # same PID but a different process
            await asyncio.wait_for(watcher, 1)
            self.assertEqual(slots.reserved, 0)
            for _ in range(80):
                await slots.acquire()
            self.assertTrue(slots.locked())
            self.assertEqual(slots.sent, 0)

    async def test_isolated_caches_and_exclusive_writer(self):
        with patch.object(R.LLMEngine, "__init__", autospec=True) as init:
            engine = R.RunEngine()
            self.assertIsNone(init.call_args.kwargs["cache_dir"])
        with patch.object(R.LLMEngine, "_cache_get", side_effect=AssertionError("global cache read")), \
             patch.object(R.LLMEngine, "_cache_put", side_effect=AssertionError("global cache write")):
            self.assertIsNone(await engine._cache_get("not-cached"))
            await engine._cache_put("judge-raw", {"response": "?"})
            token = R.RAW_CACHE.set(self.out / "gen-only")
            try:
                await engine._cache_put("test-key", {"response": "notes"})
                self.assertEqual(await engine._cache_get("test-key"), {"response": "notes"})
            finally:
                R.RAW_CACHE.reset(token)
            self.assertIsNone(await engine._cache_get("test-key"))
        b = batch(self.out / "locks")
        with R.locked(b.out):
            with self.assertRaisesRegex(RuntimeError, "another writer"):
                with R.locked(b.out):
                    self.fail("double writer")
            R.prepare(b)
            R.prepare(b)
            b.manifest["generation_sha256"] = "changed"
            with self.assertRaisesRegex(ValueError, "fingerprint changed"):
                R.prepare(b)

    def test_only_dev_objects_are_decoded(self):
        path = self.out / "mixed.json"
        raw = [{"case_id": "hold", "label": "UNREAD"},
               {"case_id": "dev", "instruction": "q", "response_a": "a", "response_b": "b",
                "label": 0, "domain": "math", "rubrics": "expert"}]
        # A non-dev body that could not even be parsed as a JSON object.
        path.write_text(json.dumps(raw, indent=2).replace('"UNREAD"', "{invalid"))
        rows = R.dev_cases(path, {"dev"})
        self.assertEqual(list(rows), ["dev"])
        self.assertFalse(rows["dev"].expert_rubrics)


if __name__ == "__main__":
    unittest.main()
