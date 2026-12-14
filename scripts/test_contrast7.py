#!/usr/bin/env python3
"""Network-free tests of contrast7, the audit-shaped rewrite of agentic-tools rubrics."""
import asyncio
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness.generators import REGISTRY
from harness.generators import contrast7 as C7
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
        Criterion("Names drug", "Names clioquinol as the drug responsible for SMON.", 5, Category.ESSENTIAL),
        Criterion("Long-term use", "States that SMON followed long-term clioquinol use.", 4, Category.ESSENTIAL),
        Criterion("Japan epidemic", "Mentions the Japanese SMON epidemic of the 1960s.", 4, Category.IMPORTANT),
        Criterion("Withdrawn", "States that clioquinol was later withdrawn.", 3, Category.IMPORTANT),
        Criterion("Neurotoxicity", "Explains the mechanism of clioquinol neurotoxicity.", 2, Category.OPTIONAL),
        Criterion("Not another drug", "Avoids naming another drug as the culprit.", -2, Category.PITFALL),
    ])


def compact():
    return {"data_issue": None, "groups": [
        {"from": [1, 2], "category": "Essential", "weight": 5,
         "description": "Names clioquinol (also accept iodochlorhydroxyquin) as the drug responsible for SMON."},
        {"from": [3, 4], "category": "Important", "weight": 3,
         "description": "Uses the history of long-term clioquinol exposure to support the answer."},
        {"from": [6], "category": "Pitfall", "weight": 2,
         "description": "Avoids giving a different drug as the final answer."},
    ], "drop": [{"id": 5, "why": "mechanism not asked for"}], "add": []}


NOTES = {"must": ["name the drug"], "accept": ["synonyms"], "false_positive": "long history, wrong drug",
         "false_negative": "drug name only"}


class TestContrast7(unittest.TestCase):
    def test_limits(self):
        self.assertEqual(C7.limits(base())["min_pitfalls"], 1)
        self.assertEqual(C7.limits(Rubric(base().items[:3]))["min_pitfalls"], 0)
        self.assertEqual(C7.limits(base())["max_final_items"], 8)

    def test_compact_rewrite(self):
        raw = compact()
        raw["data_issue"] = "  The stem names no time course.  "
        out = C7.apply_revision(base(), raw, C7.limits(base()))
        self.assertEqual(out.meta["repair_status"], "patched")
        self.assertEqual([c.category for c in out], [Category.ESSENTIAL, Category.IMPORTANT, Category.PITFALL])
        self.assertEqual(out.meta["data_issue"], "The stem names no time course.")
        self.assertEqual({c.provenance["stage"] for c in out}, {"contrast7_revision"})
        # Important accepts weight 2 for a key intermediate step; 1 is clamped into the band.
        raw = compact()
        raw["groups"][1]["weight"] = 1
        self.assertEqual(C7.apply_revision(base(), raw, C7.limits(base()))[1].weight, 2)

    def test_structural_rejections(self):
        def broken(edit):
            raw = compact()
            edit(raw)
            with self.assertRaises(ValueError):
                C7.apply_revision(base(), raw, C7.limits(base()))

        broken(lambda r: r["groups"][0].update(category="Important", weight=4))           # no Essential
        broken(lambda r: r["groups"][2].update(category="Optional", weight=1))             # Pitfall layer lost
        broken(lambda r: r.update(add=[{"title": f"T{k}", "description": f"Avoids giving drug {k} as the final answer.",
                                        "category": "Pitfall", "weight": 1} for k in range(2)]))  # three Pitfalls
        broken(lambda r: r.update(groups=r["groups"][:2] + [r["groups"][2]] + [
            {"from": [5], "category": "Important", "weight": 4}], drop=[], add=[
            {"title": "Extra", "description": "Explains why the stem's symptoms localize to the cord.",
             "category": "Important", "weight": 4}]))                                       # Essential < 40%
        broken(lambda r: r["groups"][1].update(description="Is concise and stays on topic."
                                               ) or r.update(drop=[], groups=r["groups"] + [
            {"from": [5], "category": "Optional", "weight": 1, "description": "Uses clear formatting with headings."}]))
        broken(lambda r: r["groups"][2].update(description="Avoids claiming that the given data are erroneous."))

    def test_questioning_rule_detector(self):
        for s in ("Does not claim the data are erroneous.", "Avoids challenging the answer options.",
                  "Does not suggest that the question contains a typo."):
            self.assertTrue(C7.NO_QUESTIONING_RE.search(s), s)
        for s in ("Avoids giving 2 mol as the final answer.", "States that the given data are inconsistent.",
                  "Avoids claiming that the reaction is exothermic."):
            self.assertFalse(C7.NO_QUESTIONING_RE.search(s), s)

    def test_end_to_end_uses_the_audit_prompt(self):
        engine = Fixture(NOTES, compact())
        out = asyncio.run(C7.revise_rubric_v7(engine, "Which drug caused SMON?", base(), reference_answer="Clioquinol."))
        self.assertEqual(engine.calls[1][1]["system"], C7.REVISE_SYSTEM)
        self.assertEqual(json.loads(engine.calls[1][0])["limits"]["max_essential"], 3)
        self.assertEqual(out.meta["source"], C7.ARM)
        fallback = asyncio.run(C7.revise_rubric_v7(Fixture(NOTES, {}, {}), "Q", base()))
        self.assertEqual((fallback.meta["repair_status"], fallback.items), ("invalid_patch", base().items))
        self.assertIn(C7.ARM, REGISTRY)


if __name__ == "__main__":
    unittest.main()
