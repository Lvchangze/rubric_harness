#!/usr/bin/env python3
"""Materialize guarded edits without outcomes, then score via identical-rubric reuse."""
from __future__ import annotations

import json
from collections import Counter

import report_contrast4 as A
import run_contrast4 as R
from harness.generators.contrast_guard import GUARDED, guarded_rubric
from harness.rubricbench import rubric_to_text, score
from harness.schema import Rubric


def materialize():
    frozen = {r["case_id"]: r["rubric"] for r in R.read(R.DEV_V2)}
    manifest = R.read(R.DEV / "manifest.json")
    choices, texts, reasons = {}, [], Counter()
    for uid, text in frozen.items():
        row = R.cached(R.DEV / "checkpoints/generation" / (uid + ".json"),
                       manifest["generation_sha256"] + ":" + uid)
        if row is None:
            raise RuntimeError(f"unfinished generation: {uid}")
        base, proposal = R.parse_bench_checklist(text), Rubric.from_dict(row["rubric"])
        out = guarded_rubric(base, proposal)
        final = rubric_to_text(out)
        # If both judge prompts are identical, use the frozen v2 observation
        # by convention. Do not select among repeated votes for the same text.
        use_v2 = final == text
        if not use_v2 and final != rubric_to_text(proposal):
            raise ValueError(f"cannot reuse either judgment: {uid}")
        choices[uid] = R.BASE if use_v2 else R.ARM
        reasons[out.meta["guard"]] += 1
        texts.append({"case_id": uid, "rubric": final})
    folder = R.DEV.parent / "guard"
    R.save(folder / "routes.json", choices)
    R.save(folder / f"{GUARDED}_rubrics.json", texts)
    return folder, choices, reasons


def pilot():
    raw = R.load_pilot()
    examples = A.indexed(A.rows(R.PILOT / "examples.jsonl"))
    proposals = A.indexed(A.rows(R.PILOT / f"rubrics_{R.ARM}.jsonl"))
    A.match_ids(proposals, raw.inputs, "pilot")
    prepared = {i: guarded_rubric(raw.inputs[i].incumbent, Rubric.from_dict(proposals[i]["rubric"]))
                for i in proposals}
    out = {}
    for dom in A.DOMAINS:
        subset = {i: e for i, e in examples.items() if e["domain"] == dom}
        by_arm, rare = A.export_controls(R.ROOT / "exports/train", dom, subset)
        by_arm[GUARDED] = {i: [c.to_dict() for c in prepared[i]] for i in subset}
        out[dom] = A.audit_domain(subset, by_arm, {i: prepared[i].meta for i in subset},
                                  rare, candidate_arm=GUARDED)
        out[dom]["guard_actions"] = dict(Counter(prepared[i].meta["guard"] for i in subset))
    return out


def main():
    folder, choices, reasons = materialize()
    # No labels, verdicts or scores were consulted when choosing the arm above.
    before = R.ROOT / A.PREVIOUS
    bas = A.read_verdicts(before / "baseline_verdicts.jsonl")
    arms = {R.BASE: A.read_verdicts(before / f"{R.BASE}_verdicts.jsonl", bas),
            R.ARM: A.read_verdicts(R.DEV / f"{R.ARM}_verdicts.jsonl", bas)}
    A.match_ids(choices, bas, "dev guard")
    selected = {i: arms[a][i] for i, a in choices.items()}
    pairs = {a: A.paired_forward(selected, v) for a, v in {"baseline": bas, **arms}.items()}
    content = pilot()
    dev = {"n": len(selected), "baseline_gate": A.baseline_gate(pairs["baseline"]),
           "v4_minus_reference_forward": pairs}
    decision = A.decision(dev, content)
    summary = {"arm": GUARDED, "decision": decision,
               "scores": {m: score(selected.values(), mode=m) for m in ("forward", "swap_consistent")},
               "dev_source_verdict_counts": dict(Counter(choices.values())),
               "dev_guard_actions": reasons, "paired_forward": pairs, "pilot": content}
    R.atomic(folder / f"{GUARDED}_verdicts.jsonl", R.jsonl(v.to_dict() for v in selected.values()))
    R.save(folder / "summary.json", summary)
    print(json.dumps({"guard": decision, "forward": summary["scores"]["forward"]["acc"],
                      "routes": summary["dev_source_verdict_counts"],
                      "tests": pairs}, ensure_ascii=False))


if __name__ == "__main__":
    main()
