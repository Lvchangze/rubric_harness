#!/usr/bin/env python3
"""Network-free tests of the contrast5 revision of agentic-tools rubrics."""
import asyncio
import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness.generators import REGISTRY
from harness.generators.contrast4 import TASK_SYSTEM, parse_bench_checklist
from harness.generators.contrast5 import ARM, apply_revision, is_pitfall, limits, revise_rubric
from harness.rubricbench import rubric_to_text
from harness.schema import Category, Criterion, Rubric


class Fixture:
    def __init__(self, *answers):
        self.answers, self.calls = iter(answers), []

    async def chat_json(self, msg, **kwargs):
        self.calls.append((msg, kwargs))
        value = next(self.answers)
        if isinstance(value, Exception):
            raise value
        return value


def base():
    return Rubric([
        Criterion("Names drug", "Names naloxone as the antidote.", 5, Category.ESSENTIAL),
        Criterion("Antidote stated", "States that naloxone is the drug to give.", 5, Category.ESSENTIAL),
        Criterion("Mechanism", "Explains that naloxone competitively blocks mu-opioid receptors.", 5,
                  Category.ESSENTIAL, validation={"gold": True}),
        Criterion("Route", "Mentions an intravenous or intranasal route.", 3, Category.IMPORTANT),
        Criterion("History", "Describes the history of opioid antagonists.", 2, Category.OPTIONAL),
        Criterion("Not flumazenil", "Avoids recommending flumazenil for opioid overdose.", -2, Category.PITFALL),
    ])


def revision():
    return {"groups": [
        {"from": [1, 2], "category": "Essential", "weight": 5},
        {"from": [3], "category": "Important", "weight": 5},
        {"from": [4], "category": "Important", "weight": 3},
        {"from": [5], "category": "Optional", "weight": 1,
         "description": "If the response gives history, it is accurate."},
        {"from": [6], "category": "Pitfall", "weight": 2},
    ], "drop": [], "add": [{"title": "Not too slow", "description": "Avoids delaying naloxone to obtain "
                                    "laboratory confirmation.", "category": "Pitfall", "weight": 4}]}


NOTES = {"must": ["name the antidote"], "accept": ["brand names"], "false_positive": "long but wrong drug",
         "false_negative": "drug name only"}


class TestContrast5(unittest.TestCase):
    def test_limits_keep_coverage_and_pitfalls(self):
        self.assertEqual(limits(base()), {"min_final_items": 5, "min_pitfalls": 1, "max_additions": 3})
        three = Rubric(base().items[:3])
        self.assertEqual(limits(three)["min_final_items"], 3)
        self.assertEqual(limits(three)["min_pitfalls"], 0)
        bench = parse_bench_checklist(
            "1. [A] Gives 4. (importance 5/5)\n2. [B] Avoids rounding early. (importance 2/5)\n"
            "3. [C] Avoids padding. (importance 4/5)\n4. [D] Shows work. (importance 2/5)")
        self.assertEqual([is_pitfall(c) for c in bench], [False, True, False, False])

    def test_revision_merges_reweights_and_sorts(self):
        original = base()
        before = copy.deepcopy(original.to_dict())
        out = apply_revision(original, revision(), limits(original))
        self.assertEqual(original.to_dict(), before)
        self.assertEqual(out.meta["repair_status"], "patched")
        self.assertEqual([c.category for c in out], [Category.ESSENTIAL, Category.IMPORTANT, Category.IMPORTANT,
                                                     Category.OPTIONAL, Category.PITFALL, Category.PITFALL])
        # Weights are clamped into the category band instead of rejecting the patch.
        self.assertEqual([c.weight for c in out], [5, 4, 3, 1, -2, -2])
        self.assertEqual([c.provenance["edit"] for c in out],
                         ["merged", "kept", "kept", "reworded", "kept", "added"])
        self.assertEqual(out[1].validation, {"gold": True})
        self.assertIsNone(out[0].validation)
        self.assertEqual(out.meta["n_merged"], 1)

    def test_structural_floors(self):
        def broken(edit):
            raw = revision()
            edit(raw)
            with self.assertRaises(ValueError):
                apply_revision(base(), raw, limits(base()))

        broken(lambda r: r.update(drop=[{"id": 4, "why": "x"}, {"id": 5, "why": "y"}],
                                  groups=r["groups"][:2] + r["groups"][4:], add=[]))   # too few items
        broken(lambda r: r.update(groups=r["groups"][:4] + [{"from": [6], "category": "Optional", "weight": 1}],
                                  add=[]))                                              # Pitfall layer lost
        broken(lambda r: [g.update(category="Essential") for g in r["groups"][:4]])     # Essential inflation
        broken(lambda r: r["add"][0].update(description="Recommends lab tests first."))  # failure phrasing
        broken(lambda r: r["add"][0].update(description="Names naloxone as the antidote."))  # duplicate text
        broken(lambda r: r["groups"][0].update({"from": [1]}))                         # ID 2 unaccounted
        broken(lambda r: r["groups"][1].update({"from": [1]}))                         # ID used twice
        broken(lambda r: r["groups"][0].update(category="Core"))
        broken(lambda r: r.update(add=r["add"] * 4))

    def test_unchanged_is_reported_as_such(self):
        rubric = Rubric([base()[i] for i in (0, 3, 4, 5)])
        same = {"groups": [{"from": [i], "category": c.category.value, "weight": c.magnitude}
                           for i, c in enumerate(rubric, 1)], "drop": [], "add": []}
        out = apply_revision(rubric, same, limits(rubric))
        self.assertEqual(out.meta["repair_status"], "unchanged")
        self.assertEqual(out.items, rubric.items)

    def test_retry_with_validator_feedback(self):
        bad = revision()
        bad["groups"][4]["category"] = "Optional"
        bad["add"] = []
        engine = Fixture(NOTES, bad, revision())
        out = asyncio.run(revise_rubric(engine, "Which antidote?", base(), reference_answer="Naloxone."))
        self.assertEqual(out.meta["repair_status"], "patched")
        self.assertEqual(out.meta["attempts"], 2)
        self.assertEqual(out.meta["repair_calls"], 3)
        self.assertIn("rejected", engine.calls[2][0])
        self.assertIn("Pitfalls", engine.calls[2][0])

    def test_fallback_and_transport_errors(self):
        out = asyncio.run(revise_rubric(Fixture(NOTES, {}, {}), "question", base()))
        self.assertEqual(out.meta["repair_status"], "invalid_patch")
        self.assertEqual(out.items, base().items)
        with self.assertRaises(RuntimeError):
            asyncio.run(revise_rubric(Fixture(RuntimeError("endpoint down")), "question", base()))
        self.assertEqual(asyncio.run(revise_rubric(Fixture(), "Q", Rubric())).meta["repair_status"], "empty")
        self.assertIn(ARM, REGISTRY)

    def test_contrast6_reuses_the_machinery_with_its_own_prompt(self):
        from harness.generators.contrast6 import ARM as ARM6, REVISE_SYSTEM as SYSTEM6, revise_rubric_v6
        engine = Fixture(NOTES, revision())
        out = asyncio.run(revise_rubric_v6(engine, "Which antidote?", base()))
        self.assertEqual(engine.calls[1][1]["system"], SYSTEM6)
        self.assertEqual(out.meta["source"], ARM6)
        self.assertEqual({c.provenance["stage"] for c in out}, {"contrast6_revision"})
        self.assertEqual(asyncio.run(revise_rubric_v6(Fixture(NOTES, {}, {}), "Q", base())).meta["source"], ARM6)
        self.assertIn(ARM6, REGISTRY)

    def test_contract_request_matches_contrast4_cache(self):
        txt = "1. [Count] Gives a count of three. (importance 5/5)\n2. [Trap] Avoids counting twice. (importance 2/5)"
        keep = {"groups": [{"from": [1], "category": "Essential", "weight": 5},
                           {"from": [2], "category": "Pitfall", "weight": 2}], "drop": [], "add": []}
        engine = Fixture(NOTES, keep)
        out = asyncio.run(revise_rubric(engine, "How many?", parse_bench_checklist(txt)))
        msg, kwargs = engine.calls[0]
        self.assertEqual(json.loads(msg), {"instruction": "How many?"})
        self.assertEqual(kwargs["system"], TASK_SYSTEM)
        sent = json.loads(engine.calls[1][0])
        self.assertNotIn("category", sent["checklist"][0])
        self.assertEqual(sent["limits"]["min_final_items"], 2)
        self.assertEqual(rubric_to_text(out), txt)


if __name__ == "__main__":
    unittest.main()
