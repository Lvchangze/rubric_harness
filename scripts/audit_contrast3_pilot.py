#!/usr/bin/env python3
"""Paired, offline content check of the fixed 200-question contrast3 pilot.

Use the full train domain's document frequencies for the anchor metric; on
100 rows a 1% threshold would otherwise measure something different. The
correlation with reference length is a sizing proxy, not a difficulty label.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from audit_train_rubric_content import audit, content_tokens

V2 = "agentic-tools-contrast2"
V3 = "agentic-tools-contrast3"
UP = "agentic-tools"
DOMAINS = {"rar_medicine": 100, "rar_science": 100}
BANDS = {"Essential": {5}, "Important": {3, 4}, "Optional": {1, 2}, "Pitfall": {-1, -2}}


def rows(path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def indexed(seq):
    out = {}
    for row in seq:
        uid = row["uid"]
        if uid in out:
            raise ValueError(f"duplicate UID {uid}")
        out[uid] = row
    return out


def replay_selection(pilot, examples, records):
    """Reapply only the post-judge selector. Never contact an endpoint or rewrite source rows."""
    from harness.generators.agentic import (
        _EXPLICIT_BREVITY_RE, _parse_candidates, normalise_contrast_v3_candidate, select_contrast_v3,
    )
    upstream = indexed(rows(pilot / f"rubrics_{UP}.jsonl"))
    out = {}
    for uid, record in records.items():
        old = record["rubric"]
        if not old["meta"]["contrast_applied"]:
            out[uid] = record
            continue
        trace = json.loads((pilot / "traces" / f"{V3}_{uid}.json").read_text())
        rec, = [stage for stage in trace["stages"] if stage["stage"] == "contrast" and stage["ok"]]
        inp, data = rec["input"], rec["output"]
        cands = _parse_candidates(data["draft_items"])
        flags = [normalise_contrast_v3_candidate(
            c, normal_request=(inp["request_type"] or "normal").lower() == "normal",
            explicit_brevity=bool(_EXPLICIT_BREVITY_RE.search(examples[uid]["question"])),
        ) for c in cands]
        assert [c.description for c in cands] == data["draft"], f"candidate drift: {uid}"
        budget, truth = inp["budget"], data["truth"]
        selected, _, _ = select_contrast_v3(cands, truth, [k for k in truth if k != "good"], flags,
                                            low=budget["low"], high=budget["high"],
                                            has_reference=budget["has_reference"])
        items = []
        for cand in selected:
            cand.provenance["stage"] = "contrast"
            items.append(cand.to_criterion().to_dict())
        def fields(seq):
            return [(i["description"], i["category"], i["weight"]) for i in seq]
        if sum(i["category"] == "Pitfall" for i in old["items"]) * 4 <= len(old["items"]):
            assert fields(items) == fields(old["items"]), f"unexpected change outside cap fix: {uid}"
        out[uid] = {**record, "rubric": {"items": items or upstream[uid]["rubric"]["items"],
                                         "meta": {"contrast_applied": bool(items)}}}
    return out


def run(pilot, exports, replay=False):
    ex = indexed(rows(pilot / "examples.jsonl"))
    # A resumed generation may have a failed attempt ahead of its one
    # successful row. Do not lose that UID or count the failed attempt twice.
    v3 = indexed(r for r in rows(pilot / f"rubrics_{V3}.jsonl") if not r.get("error"))
    if set(ex) != set(v3) or Counter(r["domain"] for r in ex.values()) != DOMAINS:
        raise ValueError("pilot must cover the same 100+100 distinct UIDs")
    if replay:
        v3 = replay_selection(pilot, ex, v3)
    report = {}
    for dom in DOMAINS:
        ids = sorted(uid for uid, e in ex.items() if e["domain"] == dom)
        subset = set(ids)
        df = Counter()
        n = 0
        by_arm = {}
        for arm in [UP, V2]:
            matched = []
            for row in rows(exports / f"{dom}_{arm}_glm53.jsonl"):
                if arm == UP:
                    n += 1
                    df.update(set(content_tokens(f"{row['question']} {row['reference_answer']}")))
                if row["uid"] in subset:
                    matched.append(row)
            by_arm[arm] = indexed(matched)
            if set(by_arm[arm]) != subset:
                raise ValueError(f"{dom}/{arm}: unmatched UIDs")
            for uid, r in by_arm[arm].items():
                if any(r[k] != ex[uid][k] for k in ("domain", "question", "reference_answer")):
                    raise ValueError(f"{arm}/{uid}: mismatched input")
        rare = {token for token, count in df.items() if count <= max(2, int(.01 * n))}
        checks = Counter()
        violations = {}
        by_arm[V3] = {}
        for uid in ids:
            row = v3[uid]
            r = row["rubric"]
            if row.get("error") or not r["items"] or row["domain"] != dom or row["source"] != V3:
                raise ValueError(f"{uid}: missing, wrong-source or failed pilot result")
            by_arm[V3][uid] = {**ex[uid], "rubric": r["items"]}
            if not r["meta"]["contrast_applied"]:
                checks["fallback_questions"] += 1
                continue
            checks["applied_questions"] += 1
            items = r["items"]
            checks["applied_items"] += len(items)
            errs = [
                (k, n) for k, n in (
                    ("illegal_weight", sum(i["weight"] not in BANDS[i["category"]] for i in items)),
                    ("wrong_polarity", sum(i.get("polarity") != "positive" for i in items)),
                    ("appended_upstream", sum(i.get("provenance", {}).get("stage") != "contrast" for i in items)),
                    ("over_pitfall_cap", int(sum(i["category"] == "Pitfall" for i in items) * 4 > len(items))),
                ) if n
            ]
            if errs:
                violations[uid] = dict(errs)
                checks.update(dict(errs))
        measures = {arm: audit([by_arm[arm][i] for i in ids], arm, rare=rare)
                    for arm in by_arm}
        report[dom] = {"n": len(ids), "full_domain_size": n, "checks": dict(checks),
                       "violations": violations, "paired_metrics": measures}
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pilot", type=Path, default=Path("runs/contrast3_audit200"))
    ap.add_argument("--exports", type=Path, default=Path("exports/train"))
    ap.add_argument("--out", type=Path, default=Path("results/contrast3_zw_cz/pilot.json"))
    ap.add_argument("--replay-selector", action="store_true", help="offline ablation on stored pilot judgments")
    args = ap.parse_args()
    result = run(args.pilot, args.exports, args.replay_selector)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(args.out)
    for dom, res in result.items():
        print(dom, res["checks"])
        for arm, m in res["paired_metrics"].items():
            print(arm, "n/mean/r/anchor%:", m["criteria"], m["mean_criteria"],
                  m["corr_criteria_vs_reference_chars"], m["anchor_grounded_pct"],
                  m["category_pct"], m["weight_pct"])
