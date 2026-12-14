#!/usr/bin/env python3
"""Zero-call report for a revision of agentic-tools: paired dev accuracy and the RaR 200 content gate.

    python scripts/report_contrast5.py [--arm ARM]    # writes results/<arm dir>/summary.json

The thresholds are the ones logged in results/rubricbench/opt/HOLDOUT_LOG.md before each run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "analysis")]
import report_contrast4 as RC4  # noqa: E402
import run_contrast4 as R4  # noqa: E402
from harness.generators.contrast4 import _ITEM  # noqa: E402
from harness.generators.contrast5 import ARM, BANDS, BASE  # noqa: E402
from harness.generators import contrast7 as C7  # noqa: E402
from harness.rubricbench import score  # noqa: E402
from harness.schema import Category, Polarity, Rubric, detect_polarity  # noqa: E402
from rubric_grounding import instance_anchors  # noqa: E402

V2, V4, V6, V7 = ("agentic-tools-contrast2", "agentic-tools-contrast4", "agentic-tools-contrast6",
                  "agentic-tools-contrast7")
CANDIDATES = {ARM: ("results/contrast5_zw_cz", "runs/contrast5_audit200"),
              V6: ("results/contrast6_zw_cz", "runs/contrast6_audit200"),
              V7: ("results/contrast7_zw_cz", "runs/contrast7_audit200")}
# contrast6 onwards: (4) and (7) use the refined measures below, fixed before contrast6 ran.
REFINED_GATE = {V6}
# contrast7 is gated on the rubric_judge_audit.md structure instead (audit_gate below).
AUDIT_GATE = {V7}
GENERIC_STYLE_RE = C7.GENERIC_STYLE_RE
CONCLUSION_RE = re.compile(r"\b(final|conclu\w*|select\w*|choos\w*|answer\w*|as the|as its|as a|culprit|diagnos\w*)\b",
                           re.I)
DEV = {  # name -> (verdicts, judged rubric text)
    "baseline": ("results/contrast3_zw_cz/dec04/baseline_verdicts.jsonl",
                 "results/rubricbench_glm53/baseline_rubrics.json"),
    "baseline_rejudge": ("results/contrast5_zw_cz/baseline_rejudge/baseline_verdicts.jsonl",
                         "results/rubricbench_glm53/baseline_rubrics.json"),
    BASE: ("results/contrast4_zw_cz/control/upstream_verdicts.jsonl",
           "results/rubricbench_glm53/agentic-tools-prefinal_rubrics.json"),
    V2: ("results/contrast3_zw_cz/dec04/agentic-tools-contrast2_verdicts.jsonl",
         "results/rubricbench_glm53/agentic-tools-contrast2_rubrics.json"),
    V4: ("results/contrast4_zw_cz/dev/agentic-tools-contrast4_verdicts.jsonl",
         "results/contrast4_zw_cz/dev/agentic-tools-contrast4_rubrics.json"),
    ARM: ("results/contrast5_zw_cz/dev/agentic-tools-contrast5_verdicts.jsonl",
          "results/contrast5_zw_cz/dev/agentic-tools-contrast5_rubrics.json"),
}
AVOID_OPENING = ("avoid", "does not", "do not", "doesn't", "never", "refrain", "decline", "without", "no ")
IDENT_RE = re.compile(r"[a-z]*\d[a-z0-9]*|\([a-h]\)")


def text_structure(path, ids):
    """What the judge sees: counts, importance mix and the avoidance layer of each checklist."""
    texts = {r["case_id"]: r["rubric"] for r in RC4.load_json(ROOT / path)}
    RC4.match_ids(texts, ids, path)
    n_q = n = w5 = w12 = avoid = no_avoid = dup_q = 0
    for uid in ids:
        items = [(d, int(w)) for _, _, d, w in _ITEM.findall(texts[uid].strip())]
        if not items:
            continue
        n_q += 1
        n += len(items)
        w5 += sum(w == 5 for _, w in items)
        w12 += sum(w <= 2 for _, w in items)
        flags = [d.lower().startswith(AVOID_OPENING) for d, _ in items]
        avoid += sum(flags)
        no_avoid += not any(flags)
        toks = [set(RC4.content_tokens(d.lower())) | set(RC4.NUMBER_RE.findall(d.lower())) for d, _ in items]
        dup_q += any(RC4.jaccard(toks[i], toks[j]) >= .5 for i in range(len(toks)) for j in range(i + 1, len(toks)))
    return {"questions_with_rubric": n_q, "mean_items": round(n / n_q, 2), "importance5_pct": round(100 * w5 / n, 1),
            "importance1_2_pct": round(100 * w12 / n, 1), "avoidance_pct": round(100 * avoid / n, 1),
            "questions_without_avoidance_pct": round(100 * no_avoid / n_q, 1),
            "questions_with_lexical_duplicate_pct": round(100 * dup_q / n_q, 1)}


def dev_report(cand, spec):
    arms, reference = {}, None
    for name, (verdicts, _) in spec.items():
        arms[name] = RC4.read_verdicts(ROOT / verdicts, reference)
        if reference is None:
            digest = hashlib.sha256(json.dumps(sorted(arms[name])).encode()).hexdigest()
            RC4.require(len(arms[name]) == 600 and digest == RC4.DEV_HASH, "not the frozen 600 dev UIDs")
            reference = arms[name]
    ids = sorted(reference)
    summary = {}
    for name, v in arms.items():
        s = score(v.values(), mode="forward")
        summary[name] = {"forward_correct": sum(RC4.hit(x, "forward") or 0 for x in v.values()),
                         "answered": s["answered"], "by_group": s["by_group"],
                         "swap_consistent_correct": sum(RC4.hit(x, "swap_consistent") or 0 for x in v.values()),
                         "checklists": text_structure(spec[name][1], ids)}
    comparisons = {name: RC4.paired_forward(arms[cand], v) for name, v in arms.items() if name != cand}
    rejudge = RC4.paired_forward(arms["baseline_rejudge"], arms["baseline"])
    agree = sum(arms["baseline"][u].forward == arms["baseline_rejudge"][u].forward for u in ids)
    drift = {"forward_agreement": agree, "rejudge_minus_stored": rejudge["unanswered_wrong"],
             "flag": abs(rejudge["unanswered_wrong"]["net"]) >= 18 or rejudge["both_answered"]["p_exact_two_sided"] < .05}
    gates = {ref: RC4.baseline_gate(comparisons[ref]) for ref in ("baseline", "baseline_rejudge")}
    return {"arms": summary, "candidate_minus_reference_forward": comparisons, "judge_drift": drift,
            "baseline_gates": gates,
            "dev_pass": gates["baseline"]["strict_forward_win"] and gates["baseline_rejudge"]["strict_forward_win"],
            "holdout_eligible": gates["baseline"]["holdout_gate"] and gates["baseline_rejudge"]["holdout_gate"]}


def export_items(rubric_raw):
    return [{"title": c.title, "description": c.description, "weight": int(c.weight), "category": c.category.value,
             "polarity": (c.polarity or Polarity.POSITIVE).value} for c in Rubric.from_dict(rubric_raw)]


def layer_stats(by_uid):
    rubrics = [items for items in by_uid.values() if items]
    pit = [sum(i["category"] == "Pitfall" for i in items) for items in rubrics]
    ess = [sum(i["category"] == "Essential" for i in items) for items in rubrics]
    return {"pitfalls_per_question": round(sum(pit) / len(rubrics), 2),
            "questions_with_pitfall_pct": round(100 * sum(p > 0 for p in pit) / len(rubrics), 1),
            "essential_per_question": round(sum(ess) / len(rubrics), 2)}


def invariants(base_items, items, meta):
    """Patched rows obey the bands and floors by construction; fallbacks equal the base exactly."""
    if meta["repair_status"] != "patched":
        return [] if items == base_items else ["fallback differs from agentic-tools"]
    errs = []
    for i in items:
        cat = Category(i["category"])
        if abs(i["weight"]) not in range(BANDS[cat][0], BANDS[cat][1] + 1):
            errs.append("weight outside band")
        if cat is Category.PITFALL and detect_polarity(i["description"], cat)[0] is Polarity.NEGATIVE:
            errs.append("failure-phrased Pitfall")
    lim, pit = meta["limits"], sum(i["category"] == "Pitfall" for i in items)
    if len(items) < lim["min_final_items"] or pit < lim["min_pitfalls"]:
        errs.append("below floor")
    return errs


def refined_measures(records, rare):
    """A pair of items carrying distinct identifiers (ΔG vs ΔH values, N2 vs O2, part (a) vs (b))
    checks parallel results, not one fact twice. content_tokens drops tokens of two characters
    or fewer, so formulas such as O2 are collected separately."""
    dup_q = style = n_items = n_q = 0
    for r in records:
        items = r["rubric"]
        if not items:
            continue
        n_q += 1
        anchors = instance_anchors(r["question"], r["reference_answer"], rare)
        toks, anch = [], []
        for it in items:
            low = it["description"].lower()
            idents = set(RC4.NUMBER_RE.findall(low)) | set(IDENT_RE.findall(low))
            t = set(RC4.content_tokens(low)) | set(RC4.NUMBER_RE.findall(low))
            toks.append(t)
            anch.append((t & anchors) | idents)
            n_items += 1
            style += bool(GENERIC_STYLE_RE.search(it["description"]))
        dup_q += any(RC4.jaccard(toks[a], toks[b]) >= .5 and not ((anch[a] - anch[b]) and (anch[b] - anch[a]))
                     for a in range(len(items)) for b in range(a + 1, len(items)))
    return {"questions_with_unanchored_duplicate_pct": round(100 * dup_q / n_q, 2),
            "generic_style_pct": round(100 * style / n_items, 2)}


def content_gate(base, cand, xb, xc, status, n, refined=None):
    def gap(m):
        a, b = m.get("mean_criteria_longest_quartile"), m.get("mean_criteria_shortest_quartile")
        return a - b if a is not None and b is not None else None

    corr_b, corr_c = base.get("corr_criteria_vs_reference_chars"), cand.get("corr_criteria_vs_reference_chars")
    if refined is not None:
        rb, rc = refined
        dup_ok = rc["questions_with_unanchored_duplicate_pct"] <= 0.5 * rb["questions_with_unanchored_duplicate_pct"]
        style_ok = rc["generic_style_pct"] <= rb["generic_style_pct"] + 1
    else:
        dup_ok = cand["questions_with_a_duplicate_pct"] <= 0.5 * base["questions_with_a_duplicate_pct"]
        style_ok = cand["style_pct"] <= base["style_pct"] + 1
    return {
        "no_shrink": cand["mean_criteria"] >= 0.85 * base["mean_criteria"],
        "adaptivity": (corr_b is not None and corr_c is not None and corr_c >= corr_b - 0.15
                       and gap(cand) is not None and gap(base) is not None and gap(cand) >= 0.5 * gap(base)),
        "pitfall_layer": (cand["category_pct"].get("Pitfall", 0) >= 15
                          and xc["questions_with_pitfall_pct"] >= xb["questions_with_pitfall_pct"]),
        "duplicates_halved": dup_ok,
        "essential_not_inflated": cand["category_pct"].get("Essential", 0) <= min(35, base["category_pct"].get("Essential", 0) + 5),
        "fallback_at_most_10pct": status["invalid_patch"] <= 0.10 * n,
        "grounding_and_style": cand["anchor_grounded_pct"] >= base["anchor_grounded_pct"] - 3 and style_ok,
    }


def core_stats(by_uid):
    """How much of each checklist rides on the core answer, and how Pitfalls are phrased."""
    rubrics = [items for items in by_uid.values() if items]
    shares, n_ess, pit, concl, banned = [], 0, 0, 0, 0
    for items in rubrics:
        ess = [i for i in items if i["category"] == "Essential"]
        positive = sum(abs(i["weight"]) for i in items if i["category"] != "Pitfall")
        shares.append(sum(abs(i["weight"]) for i in ess) / positive if positive else 0.0)
        n_ess += len(ess)
        for i in items:
            banned += bool(C7.NO_QUESTIONING_RE.search(i["description"]))
            if i["category"] == "Pitfall":
                pit += 1
                concl += bool(CONCLUSION_RE.search(i["description"]))
    return {"essential_per_question": round(n_ess / len(rubrics), 2),
            "essential_weight_share": round(sum(shares) / len(shares), 3),
            "pitfalls_phrased_as_conclusion_pct": round(100 * concl / pit, 1) if pit else None,
            "criteria_penalizing_questioning_the_data": banned}


def invariants_v7(base_items, items, meta):
    if meta["repair_status"] != "patched":
        return [] if items == base_items else ["fallback differs from agentic-tools"]
    lim, errs = meta["limits"], []
    count = Counter(i["category"] for i in items)
    for i in items:
        cat = Category(i["category"])
        if abs(i["weight"]) not in range(C7.BANDS[cat][0], C7.BANDS[cat][1] + 1):
            errs.append("weight outside band")
        if cat is Category.PITFALL and detect_polarity(i["description"], cat)[0] is Polarity.NEGATIVE:
            errs.append("failure-phrased Pitfall")
    if (len(items) > lim["max_final_items"] or not 1 <= count["Essential"] <= lim["max_essential"]
            or not lim["min_pitfalls"] <= count["Pitfall"] <= lim["max_pitfalls"]):
        errs.append("outside structural limits")
    return errs


def audit_gate(dom, base, cand, rb, rc, xb, xc, cb, cc, status, n):
    """The rubric_judge_audit.md structure, per domain, fixed before contrast7 ran."""
    def gap(m):
        a, b = m.get("mean_criteria_longest_quartile"), m.get("mean_criteria_shortest_quartile")
        return a - b if a is not None and b is not None else None

    science = dom == "rar_science"
    return {
        "core_answer_carries_the_score": (cc["essential_per_question"] <= (2.0 if science else 1.6)
                                          and cc["essential_weight_share"] >= (0.45 if science else 0.5)),
        "duplicates_halved": rc["questions_with_unanchored_duplicate_pct"]
                             <= 0.5 * rb["questions_with_unanchored_duplicate_pct"],
        "style_not_increased": rc["generic_style_pct"] <= rb["generic_style_pct"] + 1,
        "pitfall_layer_kept": (xc["questions_with_pitfall_pct"] >= xb["questions_with_pitfall_pct"] - 5
                               and cc["criteria_penalizing_questioning_the_data"] == 0),
        "still_adaptive": ((cand.get("corr_criteria_vs_reference_chars") or -1) >= 0.15
                           and (gap(cand) or 0) >= 0.5),
        "fallback_at_most_10pct": status["invalid_patch"] <= 0.10 * n,
        "anchoring_kept": cand["anchor_grounded_pct"] >= base["anchor_grounded_pct"] - 5,
    }


def pilot_report(arm, pilot):
    ex = RC4.indexed(RC4.rows(ROOT / pilot / "examples.jsonl"))
    cand = RC4.load_pilot_records(ROOT / pilot, arm, ex)
    others = {name: ROOT / CANDIDATES[name][1] for name in CANDIDATES if name != arm}
    others[V4] = ROOT / "runs/contrast4_audit200"
    others = {name: RC4.load_pilot_records(d, name, ex) for name, d in others.items()
              if (d / f"rubrics_{name}.jsonl").exists()}
    out = {}
    for dom in ("rar_medicine", "rar_science"):
        subset = {u: r for u, r in ex.items() if r["domain"] == dom}
        by_arm, rare = RC4.export_controls(ROOT / "exports/train", dom, subset)
        by_arm[arm] = {u: export_items(cand[u]["rubric"]) for u in subset}
        for name, records in others.items():
            by_arm[name] = {u: export_items(records[u]["rubric"]) for u in subset}
        meta = {u: cand[u]["rubric"]["meta"] for u in subset}
        status = Counter(m["repair_status"] for m in meta.values())
        check = invariants_v7 if arm in AUDIT_GATE else invariants
        violations = {u: e for u in subset if (e := check(by_arm[BASE][u], by_arm[arm][u], meta[u]))}
        with_base = [u for u in subset if meta[u]["repair_status"] == "patched"]
        records = {name: [{**subset[u], "rubric": rows[u]} for u in sorted(subset)] for name, rows in by_arm.items()}
        metrics = {name: RC4.measure(recs, name, rare) for name, recs in records.items()}
        refined = {name: refined_measures(recs, rare) for name, recs in records.items()}
        layers = {name: layer_stats(rows) for name, rows in by_arm.items()}
        cores = {name: core_stats(rows) for name, rows in by_arm.items()}
        if arm in AUDIT_GATE:
            gate = audit_gate(dom, metrics[BASE], metrics[arm], refined[BASE], refined[arm], layers[BASE],
                              layers[arm], cores[BASE], cores[arm], status, len(subset))
        else:
            gate = content_gate(metrics[BASE], metrics[arm], layers[BASE], layers[arm], status, len(subset),
                                (refined[BASE], refined[arm]) if arm in REFINED_GATE else None)
        gate["hard_invariants"] = not violations
        issues = {u: meta[u]["data_issue"] for u in with_base if meta[u].get("data_issue")}
        edits = Counter(i.get("provenance", {}).get("edit") for u in with_base
                        for i in cand[u]["rubric"]["items"])
        out[dom] = {"n": len(subset), "repair_status": dict(status),
                    "attempts": dict(Counter(m.get("attempts", 0) for m in meta.values())),
                    "fallback_reasons": Counter((m.get("reason") or "")[:160] for m in meta.values()
                                                if m["repair_status"] == "invalid_patch").most_common(8),
                    "item_edits_in_patched": dict(edits),
                    "items_vs_base_in_patched": round(sum(len(by_arm[arm][u]) for u in with_base)
                                                      / max(1, sum(len(by_arm[BASE][u]) for u in with_base)), 3),
                    "metrics": metrics, "refined_measures": refined, "layers": layers, "core": cores,
                    "data_issues": {"n": len(issues), "examples": dict(list(issues.items())[:8])},
                    "violations": violations, "content_gate": gate,
                    "gate_measures": ("audit" if arm in AUDIT_GATE else "refined" if arm in REFINED_GATE
                                      else "original")}
    return out


def clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=sorted(CANDIDATES), default=ARM)
    ap.add_argument("--only", choices=["all", "dev", "pilot"], default="all")
    args = ap.parse_args(argv)
    arm, (out, pilot) = args.arm, CANDIDATES[args.arm]
    spec = dict(DEV)
    spec[arm] = (f"{out}/dev/{arm}_verdicts.jsonl", f"{out}/dev/{arm}_rubrics.json")
    report = {"arm": arm, "base_arm": BASE}
    if args.only in ("all", "dev"):
        report["dev"] = dev_report(arm, spec)
        d = report["dev"]
        print(f"{'arm':28s} fwd  swap-cons  items  imp5%  imp1-2%  avoid%  dupQ%")
        for name, s in d["arms"].items():
            c = s["checklists"]
            print(f"{name:28s} {s['forward_correct']:3d}  {s['swap_consistent_correct']:3d}        {c['mean_items']:5.2f}"
                  f"  {c['importance5_pct']:5.1f}  {c['importance1_2_pct']:6.1f}  {c['avoidance_pct']:6.1f}"
                  f"  {c['questions_with_lexical_duplicate_pct']:5.1f}")
        for name, cmp in d["candidate_minus_reference_forward"].items():
            b = cmp["both_answered"]
            print(f"  {arm} vs {name:26s} wins {b['wins']:3d} losses {b['losses']:3d} p={b['p_exact_two_sided']:.4f}")
        print("judge drift (rejudged baseline vs stored):", json.dumps(d["judge_drift"]))
        print("dev_pass:", d["dev_pass"], " holdout_eligible:", d["holdout_eligible"])
    if args.only in ("all", "pilot"):
        report["pilot"] = pilot_report(arm, pilot)
        for dom, r in report["pilot"].items():
            m, layers, rf = r["metrics"], r["layers"], r["refined_measures"]
            print(f"\n{dom}: status {r['repair_status']} attempts {r['attempts']} items/base(patched) {r['items_vs_base_in_patched']}")
            for name in m:
                x = m[name]
                print(f"  {name:30s} n/q {x['mean_criteria']:5.2f}  Ess% {x['category_pct'].get('Essential', 0):5.1f}"
                      f"  Pit% {x['category_pct'].get('Pitfall', 0):5.1f}  q_with_pit% {layers[name]['questions_with_pitfall_pct']:5.1f}"
                      f"  dupQ% {x['questions_with_a_duplicate_pct']:5.1f} (unanchored {rf[name]['questions_with_unanchored_duplicate_pct']:5.1f})"
                      f"  r_ref {x.get('corr_criteria_vs_reference_chars')}  anchor% {x['anchor_grounded_pct']:5.1f}"
                      f"  style% {x['style_pct']:4.1f} (generic {rf[name]['generic_style_pct']:4.1f})")
                c = r["core"][name]
                print(f"  {'':30s} Ess/q {c['essential_per_question']}  Ess weight share {c['essential_weight_share']}"
                      f"  Pitfalls as conclusions {c['pitfalls_phrased_as_conclusion_pct']}%"
                      f"  anti-questioning items {c['criteria_penalizing_questioning_the_data']}")
            print(f"  data issues flagged: {r['data_issues']['n']}")
            print(f"  gate ({r['gate_measures']} measures):", r["content_gate"])
    if "dev" in report and "pilot" in report:
        content = all(all(r["content_gate"].values()) for r in report["pilot"].values())
        report["decision"] = {"dev_pass": report["dev"]["dev_pass"], "content_pass": content,
                              "release": report["dev"]["dev_pass"] and content,
                              "holdout_eligible": report["dev"]["holdout_eligible"] and content}
        print("\ndecision:", report["decision"])
        R4.atomic(ROOT / out / "summary.json", (json.dumps(clean(report), ensure_ascii=False, indent=1) + "\n").encode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
