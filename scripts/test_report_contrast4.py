"""Quick offline regression suite: python3 scripts/test_report_contrast4.py"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import report_contrast4 as r


def save(path, data, *, lines=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x) + "\n" for x in data) if lines else json.dumps(data), encoding="utf-8")


def crit(text, category="Essential", weight=5):
    return {"title": text, "description": text, "category": category, "weight": weight, "polarity": "positive"}


def old_verdicts(arm):
    return r.ROOT / r.PREVIOUS / f"{arm}_verdicts.jsonl"


class ReportTest(unittest.TestCase):
    def test_published_dec04_counts(self):
        baseline = r.read_verdicts(old_verdicts(r.BASE))
        v2 = r.read_verdicts(old_verdicts(r.V2), baseline)
        v3 = r.read_verdicts(old_verdicts(r.V3), baseline)
        for ref, expected in ((baseline, (59, 71, .3346877587369278, 60, 72, .33838023893982416)),
                              (v2, (40, 70, .005447429511444482, 41, 70, .007584811775431653))):
            pair = r.paired_forward(v3, ref)
            a, b = pair["both_answered"], pair["unanswered_wrong"]
            self.assertEqual((a["n"], b["n"]), (598, 600))
            self.assertEqual((a["wins"], a["losses"], b["wins"], b["losses"]), (*expected[:2], *expected[3:5]))
            self.assertAlmostEqual(a["p_exact_two_sided"], expected[2])
            self.assertAlmostEqual(b["p_exact_two_sided"], expected[5])

    def test_frozen_alignment_rejects_bad_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dev.jsonl"
            row = {"case_id": "x", "domain": "code", "label": 0, "forward": "A", "swapped": "B"}
            save(path, [row], lines=True)
            base = r.read_verdicts(path)
            for bad in ([row, row], [dict(row, label=1)], [dict(row, domain="stem")], [dict(row, case_id="y")],
                        [dict(row, consistent=True)], [dict(row, swapped=None)], [dict(row, swapped="fail")],
                        [{k: v for k, v in row.items() if k != "swapped"}]):
                with self.subTest(bad=bad):
                    save(path, bad, lines=True)
                    with self.assertRaises(ValueError):
                        r.read_verdicts(path, base)

    def test_gate_thresholds_and_separate_decisions(self):
        def result(base_net, v2_net, p, content=True):
            pair = {"both_answered": {"p_exact_two_sided": p},
                    "unanswered_wrong": {"n": 600, "net": base_net, "p_exact_two_sided": p}}
            dev = {"baseline_gate": r.baseline_gate(pair),
                   "v4_minus_reference_forward": {r.V2: {"unanswered_wrong": {"n": 600, "net": v2_net}}}}
            return r.decision(dev, {d: {"content_gate": {"anchor": content}} for d in r.DOMAINS})

        self.assertFalse(result(0, 0, 0)["release"])       # tie is not a win
        self.assertTrue(result(1, -9, 1)["release"])      # exactly .015 is allowed
        self.assertFalse(result(1, -10, 1)["release"])
        self.assertFalse(result(22, 0, 0)["holdout_gate"])
        self.assertFalse(result(23, 0, .05)["holdout_gate"])
        self.assertFalse(result(23, 0, .049, False)["release"])
        good = result(23, 0, .049, False)
        self.assertTrue(good["holdout_gate"])
        self.assertFalse(good["holdout_opened"])

    def test_retention_duplicates_and_lineage(self):
        a = crit("alpha beta gamma", "Important", 5)  # historical, outside [3,4]
        b = crit("alpha beta gamma delta")
        c = dict(a, weight=3, provenance={"stage": "contrast4_review", "source_ids": [1], "base_source": r.V2})
        d = crit("delta epsilon zeta")
        diff = r.compare_items([a, b], [a, b, d], [a, d])
        self.assertEqual(diff["duplicate_pairs_retained_retained"], 1)
        self.assertEqual(diff["retained_items_matching_upstream_text"], 1)
        self.assertEqual(diff["new_copies_matching_upstream_text"], 1)
        self.assertEqual(diff["retained_illegal_weight"], 1)
        self.assertEqual(diff["changed_illegal_weight"], 0)
        _, bad = r.patch_lineage([a, b], [a, b, d], [a, d], {})
        self.assertEqual(bad["unreviewed_upstream_text"], 1)
        good, bad = r.patch_lineage([a, b], [c], [a], {"dropped_ids": [2]})
        self.assertFalse(bad)
        self.assertEqual((good["review_dropped_items"], good["review_rescored_items"]), (1, 1))
        _, bad = r.patch_lineage([a, b], [a], [a], {"dropped_ids": [2]})
        self.assertFalse(bad)  # retained original need not have v4-added tracing metadata
        duplicate = r.compare_items([a], [a, a], [a])
        self.assertEqual(duplicate["new_copies_matching_upstream_text"], 1)
        self.assertEqual(duplicate["duplicate_pairs_changed_retained"], 1)
        self.assertFalse(r.compare_items([a], [dict(a, title="new title")], [a])["substantively_changed_questions"])

    def test_same_seven_content_tests(self):
        before = {"anchor_grounded_pct": 50, "weight_pct": {"4": 20, "5": 50},
                  "category_pct": {"Essential": 60}, "mean_criteria_longest_quartile": 3,
                  "mean_criteria_shortest_quartile": 3, "corr_criteria_vs_reference_chars": -.1}
        after = dict(before, anchor_grounded_pct=51, weight_pct={"5": 69},
                     category_pct={"Essential": 59, "Pitfall": 1},
                     mean_criteria_longest_quartile=4, corr_criteria_vs_reference_chars=0)
        good = r.content_gate(before, after, 1, {})
        self.assertEqual(set(good), {"applied", "hard_invariants", "anchor", "weight_spread",
                                     "category_spread", "adaptivity_quartiles", "adaptivity_r"})
        self.assertTrue(all(good.values()))
        self.assertFalse(any(r.content_gate(before, before, 0, {"bad": 1}).values()))

    def test_offline_cli_and_no_partial_publish(self):
        # A v3-as-v4 stand-in exercises the real frozen dev hash, score and rubric
        # formats. No candidate/control artifacts or decisions in the repo are changed.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = r.ROOT / r.PREVIOUS
            (root / r.PREVIOUS).parent.mkdir(parents=True)
            (root / r.PREVIOUS).symlink_to(old, target_is_directory=True)
            dev = root / r.RESULT / "dev"
            control = dev.parent / "control"
            dev.mkdir(parents=True)
            control.mkdir()
            (control / "upstream_verdicts.jsonl").symlink_to(old_verdicts(r.BASE))
            (dev / f"{r.V4}_verdicts.jsonl").symlink_to(old_verdicts(r.V3))
            texts = r.load_json(old / f"{r.V3}_rubrics.json")
            text = next(row for row in texts if row["rubric"])
            text["rubric"] = text["rubric"].replace(" (importance", "\ncontinued (importance", 1)
            save(dev / f"{r.V4}_rubrics.json", texts)
            score = r.load_json(old / f"{r.V3}_score.json")
            save(dev / f"{r.V4}_score.json", dict(score, source=r.V4))
            examples, v4, v3 = [], [], []
            sizes = {d: 4 for d in r.DOMAINS}
            for d in sizes:
                up, v2 = [], []
                for j, status in enumerate(("patched", "unchanged", "invalid_patch", "unchanged")):
                    uid = f"{d}-{j}"
                    ex = {"uid": uid, "domain": d, "question": "alpha", "reference_answer": "beta " * (1+j)}
                    before = [crit("alpha beta gamma", "Important", 5), crit("alpha beta gamma delta")]
                    after = before[1:] if j == 0 else before
                    rec = dict(ex, rubric=before)
                    examples.append(ex)
                    up.append(rec)
                    v2.append(rec)
                    v3.append({"uid": uid, "domain": d, "source": r.V3, "rubric": {"items": before}})
                    v4.append({"uid": uid, "domain": d, "source": r.V4,
                               "rubric": {"items": after, "meta": {"repair_status": status}}})
                for arm, seq in ((r.UP, up), (r.V2, v2)):
                    save(root / "exports/train" / f"{d}_{arm}_glm53.jsonl", seq, lines=True)
            for folder in (r.OLD_PILOT, r.NEW_PILOT):
                save(root / folder / "examples.jsonl", examples, lines=True)
            save(root / r.OLD_PILOT / f"rubrics_{r.V3}.jsonl", v3, lines=True)
            out4 = root / r.NEW_PILOT / f"rubrics_{r.V4}.jsonl"
            save(out4, [{"uid": v4[0]["uid"], "error": "failed attempt"}, *reversed(v4)], lines=True)
            with patch.dict(r.DOMAINS, sizes), patch.dict(r.CORPUS_N, sizes), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(r.main(["--root", tmp]), 0)
                out = dev.parent / "summary.json"
                summary = r.load_json(out)
                self.assertFalse(summary["decision"]["release"])
                self.assertEqual(summary["dev"]["arms"][r.V4]["forward"]["correct"], 354)
                for dom in summary["pilot"].values():
                    self.assertTrue(dom["content_gate"]["hard_invariants"])  # retained legacy is not a patched error
                    self.assertEqual(dom["status_questions"], {"patched": 1, "unchanged": 2, "invalid_patch": 1,
                                                             "empty": 0})
                    self.assertEqual(dom["substantive_patch_questions"], 1)  # pure deletion
                    self.assertEqual(dom["by_status_counts"]["unchanged"]["retained_illegal_weight"], 2)
                    self.assertEqual(dom["whole_output_checks"]["illegal_weight_items"], 3)
                    self.assertEqual(dom["v4_item_metrics"]["retained_v2"]["near_duplicate_pairs_per_question"], .75)
                    self.assertEqual(dom["paired_metrics_by_question_class"]["retained"][r.V4]
                                     ["questions_with_a_duplicate_pct"], 100)
                # Move a retained illegal v2 weight into a genuinely patched
                # rubric: strict patched-output structural invariants must fail.
                v4[0]["rubric"]["items"] = v3[0]["rubric"]["items"][:1]
                save(out4, v4, lines=True)
                self.assertFalse(r.pilot_report(root)["rar_medicine"]["content_gate"]["hard_invariants"])
                v4[0]["rubric"] = {"items": [], "meta": {"repair_status": "empty"}}
                save(out4, v4, lines=True)
                self.assertIn("empty_output", r.pilot_report(root)["rar_medicine"]["violations"][v4[0]["uid"]])
                save(out4, v4[:-1], lines=True)
                with self.assertRaises(ValueError):
                    r.main(["--root", tmp])
                self.assertEqual(r.load_json(out), summary)


if __name__ == "__main__":
    unittest.main()
