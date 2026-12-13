#!/usr/bin/env python3
"""Network-free tests of the contrast4 reviewer and its input boundary."""
import asyncio
import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness.generators import REGISTRY
from harness.generators.contrast4 import ARM, apply_patch, parse_bench_checklist, repair_rubric
from harness.generators.contrast_guard import guarded_rubric
from harness.rubricbench import rubric_to_text
from harness.schema import Category, Criterion, Rubric


class Fixture:
    def __init__(self, *answers):
        self.answers, self.calls = iter(answers), []

    async def chat_json(self, msg, **kwargs):
        self.calls.append((json.loads(msg), kwargs))
        value = next(self.answers)
        if isinstance(value, Exception):
            raise value
        return value


def rubric():
    return Rubric([Criterion("Count", "Gives a count of three.", 5, Category.ESSENTIAL),
                   Criterion("Option", "Selects the option corresponding to three.", 4),
                   Criterion("Digression", "Offers background.", 1, Category.OPTIONAL)])


def patch():
    return {"groups": [{"from": [1, 2], "category": "Essential", "weight": 5}],
            "drop": [{"id": 3, "why": "unrequested"}], "add": []}


NOTES = {"must": ["choose a count"], "accept": ["just the number"], "false_positive": "wrong count",
         "false_negative": "correct number only"}


class TestContrast4(unittest.TestCase):
    def test_guard_does_not_inspect_judgments(self):
        base = rubric()
        proposed = apply_patch(base, patch())
        self.assertEqual(guarded_rubric(base, proposed).meta["guard"], "accept")
        # Two high-weight criteria deleted -> keep exact incumbent, including scoring fields.
        risky = {"groups": [{"from": [3], "category": "Optional", "weight": 2}],
                 "drop": [{"id": 1, "why": "dup"}, {"id": 2, "why": "dup"}], "add": []}
        rejected = guarded_rubric(base, apply_patch(base, risky))
        self.assertEqual(rejected.meta["guard"], "reject")
        self.assertEqual(rejected.items, base.items)
        # A wholesale rewrite with no source wording retained also gets rejected.
        op = patch()
        op["groups"][0]["description"] = "A revised precise check."
        self.assertEqual(guarded_rubric(base, apply_patch(base, op)).meta["guard"], "reject")

    def test_patch(self):
        original = rubric()
        before = copy.deepcopy(original.to_dict())
        out = apply_patch(original, patch())
        self.assertEqual(original.to_dict(), before)
        self.assertEqual(rubric_to_text(out), "1. [Count] Gives a count of three. (importance 5/5)")
        self.assertEqual(out[0].provenance["source_ids"], [1, 2])
        self.assertEqual(out.meta["dropped_ids"], [3])
        self.assertIsNone(out[0].validation)

    def test_bad_transactions(self):
        for ids in ([1], [1, 1], [1, 7], [True, 2], [1, 2, 3]):
            raw = patch()
            raw["groups"][0]["from"] = ids
            with self.assertRaises(ValueError):
                apply_patch(rubric(), raw)
        for k, v in (("category", "wrong"), ("weight", True), ("weight", 1), ("description", None)):
            raw = patch()
            raw["groups"][0][k] = v
            with self.assertRaises(ValueError):
                apply_patch(rubric(), raw)
        raw = patch()
        raw["add"] = [{"title": "X", "description": "Avoids repeating.",
                       "category": "Pitfall", "weight": 2}]
        with self.assertRaises(ValueError):
            apply_patch(rubric(), raw)

    def test_input_boundary_and_known_missing_category(self):
        txt = "1. [Count] A criterion\nin two lines. (importance 5/5)"
        old = parse_bench_checklist(txt)
        self.assertEqual(rubric_to_text(old), txt)
        keep = {"groups": [{"from": [1], "category": "Essential", "weight": 5}], "drop": [], "add": []}
        engine = Fixture(NOTES, keep)
        result = asyncio.run(repair_rubric(engine, "How many?", old))
        self.assertEqual(result.meta["repair_calls"], 2)
        self.assertEqual(engine.calls[0][0], {"instruction": "How many?"})
        self.assertEqual(set(engine.calls[1][0]), {"instruction", "independent_notes", "checklist"})
        self.assertNotIn("category", engine.calls[1][0]["checklist"][0])
        self.assertEqual(rubric_to_text(result), txt)
        with self.assertRaises(ValueError):
            parse_bench_checklist("line without an importance field")

    def test_fallback_is_not_transport_success(self):
        old = rubric()
        out = asyncio.run(repair_rubric(Fixture(NOTES, {}), "question", old, reference_answer="reference"))
        self.assertEqual(out.meta["repair_status"], "invalid_patch")
        self.assertEqual(out.items, old.items)
        with self.assertRaises(RuntimeError):
            asyncio.run(repair_rubric(Fixture(RuntimeError("endpoint down")), "question", old))
        self.assertEqual(asyncio.run(repair_rubric(Fixture(), "Q", Rubric())).meta["repair_status"], "empty")
        self.assertIn(ARM, REGISTRY)


if __name__ == "__main__":
    unittest.main()
