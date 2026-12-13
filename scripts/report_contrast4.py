#!/usr/bin/env python3
"""Offline contrast4 acceptance. Run: python3 scripts/report_contrast4.py

Reads only frozen dev verdicts/artifacts and train pilot/corpus files. The
decision is data, not an instruction to start training or spend a holdout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import tempfile
import warnings
from collections import Counter
from pathlib import Path

from audit_contrast3_pilot import BANDS, DOMAINS, UP, V2, V3, indexed, rows
from audit_train_rubric_content import NUMBER_RE, audit, content_tokens, jaccard
from rubricbench_compare import mcnemar
from harness.rubricbench import PairVerdict, score

ROOT = Path(__file__).resolve().parents[1]
BASE, V4 = "baseline", "agentic-tools-contrast4"
RESULT = Path("results/contrast4_zw_cz")
PREVIOUS = Path("results/contrast3_zw_cz/dec04")
OLD_PILOT = Path("runs/contrast3_audit200_dec04")
NEW_PILOT = Path("runs/contrast4_audit200")
# SHA-256 of json.dumps(sorted(dev_ids)) in the Dec 4 frozen dev manifest.
# This verifies membership without even opening the mixed dev/holdout split.
DEV_HASH = "7f274ecb146134c7137f8a3b819640b79ff54a25f50fbcc1422395583712f526"
CORPUS_N = {"rar_medicine": 16028, "rar_science": 12692}
STATUSES = ("patched", "unchanged", "invalid_patch", "empty")
CRITERION_END = re.compile(r"\(importance [1-5]/5\)(?=\n\d+\. |\Z)")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def match_ids(actual, expected, label):
    a, e = set(actual), set(expected)
    require(a == e, f"{label}: missing {len(e-a)}, unexpected {len(a-e)} UIDs")


def read_verdicts(path, reference=None):
    result = {}
    for r in rows(path):
        uid = r["case_id"]
        require(uid not in result, f"{path}: duplicate {uid}")
        require(type(r["label"]) is int and r["label"] in (0, 1) and r["domain"],
                f"{path}/{uid}: invalid label/domain")
        for k in ("forward", "swapped"):
            require(k in r and r[k] in (None, "A", "B"), f"{path}/{uid}: invalid/missing {k}")
        v = PairVerdict(uid, r["label"], r["domain"], r["forward"], r["swapped"])
        if "consistent" in r:
            require(r["consistent"] is v.consistent, f"{path}/{uid}: inconsistent position flag")
        errors = str(r.get("errors", [])).lower()
        require(not any(s in errors for s in ("llm call failed", "runtimeerror")),
                f"{path}/{uid}: transport failure, not a scored abstention")
        result[uid] = v
    require(all(any(v.prediction(k) for v in result.values()) for k in ("forward", "swapped")),
            f"{path}: no valid predictions for one or both orders")
    if reference is not None:
        match_ids(result, reference, path)
        for uid, v in result.items():
            ref = reference[uid]
            require((v.label, v.domain) == (ref.label, ref.domain), f"{path}/{uid}: label/domain drift")
    return result


def hit(v, mode):
    prediction = v.prediction(mode)
    return None if prediction is None else int(prediction == ("A", "B")[v.label])


def paired_forward(candidate, reference):
    """Positive wins/delta always mean *candidate* beat reference on the same UID."""
    pairs = [(hit(reference[i], "forward"), hit(candidate[i], "forward")) for i in reference]
    paired = [(a, b) for a, b in pairs if a is not None and b is not None]

    def test(seq):
        wins, losses, p = mcnemar([a for a, _ in seq], [b for _, b in seq])
        return {"n": len(seq), "wins": wins, "losses": losses, "net": wins - losses,
                "delta": (wins - losses) / len(seq) if seq else None,
                "p_exact_two_sided": p if seq else None}

    return {"both_answered": test(paired),
            "unanswered_wrong": test([(a or 0, b or 0) for a, b in pairs]),
            "both_answered_coverage": len(paired) / len(pairs)}


def baseline_gate(pair):
    all_rows, both = pair["unanswered_wrong"], pair["both_answered"]
    enough = 1000 * all_rows["net"] >= 37 * all_rows["n"]
    return {"strict_forward_win": all_rows["net"] > 0, "official_delta_at_least_0.037": enough,
            "holdout_gate": enough and both["p_exact_two_sided"] is not None and both["p_exact_two_sided"] < .05,
            "holdout_gate_unanswered_wrong_sensitivity": enough and all_rows["p_exact_two_sided"] < .05}


def dev_report(root):
    old, new = root / PREVIOUS, root / RESULT
    files = {BASE: old / BASE, V2: old / V2, V4: new / "dev" / V4, "upstream": new / "control/upstream"}
    if (old / f"{V3}_verdicts.jsonl").exists():
        files[V3] = old / V3  # supplemental; not a release gate
    arms, summaries = {}, {}
    repair_counts = None
    for arm, prefix in files.items():
        verdicts = read_verdicts(Path(f"{prefix}_verdicts.jsonl"), arms.get(BASE))
        if arm == BASE:
            ids_hash = hashlib.sha256(json.dumps(sorted(verdicts)).encode()).hexdigest()
            require(len(verdicts) == 600 and ids_hash == DEV_HASH, "not the frozen 600 dev UIDs")
        arms[arm] = verdicts
        scores = {k: score(verdicts.values(), mode=k) for k in ("forward", "swapped", "swap_consistent")}
        saved_path = Path(f"{prefix}_score.json")
        if arm == V4 or saved_path.exists():
            saved = load_json(saved_path)
            require(saved["source"] == prefix.name and saved["judge_profile"] == "default"
                    and saved["n_cases"] == len(verdicts), f"{saved_path}: wrong source/profile/size")
            if "model" in saved:
                require(saved["model"] == "GLM-5.3-H20-zw-cz", f"{saved_path}: mismatched endpoint")
            for k in ("forward", "swap_consistent"):
                require(saved["scores"].get(k) == scores[k], f"{saved_path}: {k} score/verdict mismatch")
        for mode, s in scores.items():
            s["correct"] = sum(hit(v, mode) or 0 for v in verdicts.values())
        summaries[arm] = scores
        if arm == V4:
            path = Path(f"{prefix}_rubrics.json")
            texts = load_json(path)
            require(isinstance(texts, list) and len(texts) == len(verdicts), f"{path}: wrong rubric count")
            match_ids([r["case_id"] for r in texts], verdicts, path)
            require(all(isinstance(r["rubric"], str) for r in texts), f"{path}: expected judged rubric text")
            # The frozen official score artifact counts rendered lines. Report
            # the logical-item mean separately for multiline descriptions.
            nonempty = [r["rubric"] for r in texts if r["rubric"].strip()]
            sizes = [len(CRITERION_END.findall(t)) for t in nonempty]
            require(all(sizes), f"{path}: nonempty rubric with no rendered criterion")
            rubric_stats = {"n_with_rubric": len(sizes),
                            "mean_criteria": round(sum(len(t.splitlines()) for t in nonempty)/len(sizes), 2)
                            if sizes else 0.0}
            require(all(saved["rubric"].get(k) == v for k, v in rubric_stats.items()), f"{path}: rubric/score mismatch")
            rubric_stats["mean_logical_items"] = round(sum(sizes)/len(sizes), 2) if sizes else 0.0
            if "repair" in saved:
                repair_counts = saved["repair"]["repair_status"]
                require(set(repair_counts) == set(STATUSES) and
                        all(type(n) is int and n >= 0 for n in repair_counts.values()) and
                        sum(repair_counts.values()) == len(verdicts), f"{saved_path}: invalid repair counts")
    comparisons = {arm: paired_forward(arms[V4], values) for arm, values in arms.items() if arm != V4}
    return {"n": len(arms[V4]), "frozen_dev_ids_sha256": DEV_HASH, "arms": summaries,
            "verdict_files": {k: str(v.relative_to(root)) + "_verdicts.jsonl" for k, v in files.items()},
            "v4_rubrics": rubric_stats, "v4_repair_status": repair_counts, "v4_minus_reference_forward": comparisons,
            "baseline_gate": baseline_gate(comparisons[BASE])}


def scoring_key(item):
    # Display titles, tracing metadata, whitespace and ordering alone do not
    # constitute an actual change to a criterion's content or scoring.
    return (" ".join(item["description"].split()), item["category"], item["weight"], item.get("polarity"))


def visible_fields(items):
    return [(i.get("title", ""), i["description"], *scoring_key(i)[1:]) for i in items]


def retained_flags(before, after):
    remaining = Counter(map(scoring_key, before))
    retained = []
    for key in map(scoring_key, after):
        retained.append(remaining[key] > 0)
        if remaining[key]:
            remaining[key] -= 1
    return retained


def compare_items(before, after, upstream, retained=None):
    """Match multiplicities, not sets: an extra copy of a v2 item is not retention."""
    before_keys = Counter(map(scoring_key, before))
    after_keys = list(map(scoring_key, after))
    if retained is None:
        retained = retained_flags(before, after)
    after_counts = Counter(after_keys)
    new_keys = after_counts - before_keys
    old_keys = before_keys - after_counts
    new_desc = Counter(k[0] for k, count in new_keys.items() for _ in range(count))
    old_desc = Counter(k[0] for k, count in old_keys.items() for _ in range(count))
    up_desc = {scoring_key(i)[0] for i in upstream}
    new_text = new_desc - old_desc
    counts = {
        "v2_items": len(before), "v4_items": len(after), "retained_v2_items": sum(retained),
        "new_or_modified_items": new_keys.total(), "removed_or_replaced_v2_items": old_keys.total(),
        "same_text_rescored_items": (new_desc & old_desc).total(),
        "new_text_items": new_text.total(), "removed_text_items": (old_desc - new_desc).total(),
        "retained_items_matching_upstream_text": sum(r and k[0] in up_desc for r, k in zip(retained, after_keys)),
        "new_copies_matching_upstream_text": sum(v for desc, v in new_text.items() if desc in up_desc),
        "substantively_changed_questions": int(bool(new_keys or old_keys)),
        "duplicate_pairs_changed_changed": 0, "duplicate_pairs_changed_retained": 0,
        "duplicate_pairs_retained_retained": 0,
    }
    for flag, group in ((True, "retained"), (False, "changed")):
        items = [i for i, keep in zip(after, retained) if keep == flag]
        counts[group + "_illegal_weight"] = sum(
            type(i["weight"]) is not int or i["weight"] not in BANDS.get(i["category"], set()) for i in items)
        counts[group + "_wrong_polarity"] = sum(i.get("polarity") != "positive" for i in items)
    counts["over_pitfall_cap"] = int(4 * sum(i["category"] == "Pitfall" for i in after) > len(after))
    counts["empty_output"] = int(not after)
    # Same within-question duplicate definition as audit(), including cross-group pairs.
    tokens = [set(content_tokens(k[0].lower())) | set(NUMBER_RE.findall(k[0].lower())) for k in after_keys]
    for i, t in enumerate(tokens):
        for j in range(i):
            if jaccard(t, tokens[j]) >= .5:
                kinds = ("changed_changed", "changed_retained", "retained_retained")
                key = "duplicate_pairs_" + kinds[int(retained[i]) + int(retained[j])]
                counts[key] += 1
    return counts


def patch_lineage(before, after, upstream, meta):
    """Attribute actual patch operations when the producer recorded its ID partition.

    An inherited v2 criterion (including one originally written upstream) isn't
    an appended item. Conversely a freshly appended upstream copy is not v2
    retention just because another copy appeared in v2. Reviewed text overlap
    alone does not establish a blind append.
    """
    counts, errors = Counter(), Counter()
    have = Counter(map(scoring_key, before))
    up_text = {scoring_key(i)[0] for i in upstream}
    claimed, uncited_v2 = [], Counter()
    for i in after:
        key = scoring_key(i)
        p = i.get("provenance") or {}
        if p.get("stage") != "contrast4_review":
            if have[key]:
                have[key] -= 1
                uncited_v2[key] += 1
            else:
                # The previous gate checked item provenance. Missing lineage is
                # unverified, not proof of an upstream or reviewed origin.
                errors["unverified_non_v2_item"] += 1
                if key[0] in up_text:
                    errors["unreviewed_upstream_text"] += 1
            continue
        src = p.get("source_ids")
        if not (p.get("base_source") == V2 and isinstance(src, list)
                and all(type(j) is int and 1 <= j <= len(before) for j in src)):
            errors["invalid_review_source"] += 1
            continue
        claimed.extend(src)
        if not src:
            counts["review_added_items"] += 1
            continue
        original = before[src[0] - 1]
        counts["review_merged_away_items"] += len(src) - 1
        counts["review_reworded_items"] += scoring_key(original)[0] != key[0]
        counts["review_rescored_items"] += scoring_key(original)[1:] != key[1:]
    if "dropped_ids" in meta:
        dropped = meta["dropped_ids"]
        if not isinstance(dropped, list) or not all(type(j) is int for j in dropped):
            errors["invalid_drop_list"] += 1
        else:
            counts["review_dropped_items"] = len(dropped)
            explicit = claimed + dropped
            valid = set(range(1, len(before) + 1))
            free = valid - set(explicit)
            if (not set(explicit) <= valid or len(explicit) != len(set(explicit))
                    or Counter(scoring_key(before[j-1]) for j in free) != uncited_v2):
                errors["incomplete_or_reused_source_id"] += 1
    return counts, errors


def measure(records, arm, rare):
    # audit() deliberately excludes empty rubrics. Publish both denominators
    # and null for undefined correlations/quartiles in a tiny status stratum.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = audit(records, arm, rare=rare)
    m["input_questions"] = len(records)
    for k, v in list(m.items()):
        if isinstance(v, float) and not math.isfinite(v):
            m[k] = None
    if m["questions"] < 4:
        for k in ("mean_criteria_shortest_quartile", "mean_criteria_longest_quartile"):
            m[k] = None
    return m


def content_gate(before, after, applied, violations):
    """The seven Dec 4 tests, per domain, not tests on just the changed items."""
    def heavy(m):
        return sum(v for k, v in m["weight_pct"].items() if int(k) >= 4)

    def qgap(m):
        a, b = (m.get(f"mean_criteria_{q}_quartile") for q in ("longest", "shortest"))
        return a - b if a is not None and b is not None else None

    def better(a, b):
        return a is not None and b is not None and a > b

    return {"applied": applied > 0, "hard_invariants": not violations,
            "anchor": after["anchor_grounded_pct"] > before["anchor_grounded_pct"],
            "weight_spread": heavy(after) < heavy(before),
            "category_spread": after["category_pct"].get("Essential", 0) < before["category_pct"].get("Essential", 0)
                              and after["category_pct"].get("Pitfall", 0) > 0,
            "adaptivity_quartiles": better(qgap(after), qgap(before)),
            "adaptivity_r": better(after.get("corr_criteria_vs_reference_chars"),
                                   before.get("corr_criteria_vs_reference_chars"))}


def load_pilot_records(folder, arm, ex):
    source = folder / f"rubrics_{arm}.jsonl"
    records = indexed(r for r in rows(source) if not r.get("error"))
    match_ids(records, ex, source)
    for uid, r in records.items():
        require(r["source"] == arm and r["domain"] == ex[uid]["domain"], f"{source}/{uid}: source/domain drift")
        if "model" in r:
            require(r["model"] == "GLM-5.3-H20-zw-cz", f"{source}/{uid}: wrong pilot model")
        require(isinstance(r["rubric"]["items"], list), f"{source}/{uid}: invalid rubric")
    return records


def export_controls(exports, dom, subset):
    df, by_arm = Counter(), {}
    for arm in (UP, V2):
        seen, matched = set(), {}
        for row in rows(exports / f"{dom}_{arm}_glm53.jsonl"):
            uid = row["uid"]
            require(uid not in seen and row["domain"] == dom, f"invalid {dom}/{arm}/{uid}")
            seen.add(uid)
            if arm == UP:
                df.update(set(content_tokens(f"{row['question']} {row['reference_answer']}")))
            if uid in subset:
                require(all(row[k] == subset[uid][k] for k in ("domain", "question", "reference_answer")),
                        f"{dom}/{arm}/{uid}: mismatched export input")
                matched[uid] = row["rubric"]
        require(len(seen) == CORPUS_N[dom], f"{dom}/{arm}: incomplete train corpus")
        match_ids(matched, subset, f"{dom}/{arm}")
        by_arm[arm] = matched
    n = CORPUS_N[dom]
    return by_arm, {token for token, count in df.items() if count <= max(2, int(.01 * n))}


def audit_domain(ex, by_arm, metadata, rare, *, candidate_arm=V4):
    ids = sorted(ex)
    statuses = {i: metadata[i]["repair_status"] for i in ids}
    by_status = {s: [i for i in ids if statuses[i] == s] for s in STATUSES}
    counts = {s: Counter() for s in STATUSES}
    reasons = Counter()
    violations = {}
    item_classes = {"retained_v2": [], "new_or_modified": []}
    for uid in ids:
        old, items = by_arm[V2][uid], by_arm[candidate_arm][uid]
        status = statuses[uid]
        retained = retained_flags(old, items)
        diff = compare_items(old, items, by_arm[UP][uid], retained)
        for label, keep in (("retained_v2", True), ("new_or_modified", False)):
            group = [i for i, flag in zip(items, retained) if flag == keep]
            item_classes[label].append({**ex[uid], "rubric": group})
        counts[status].update(diff)
        errs = {}
        if status == "patched":
            # Last round's invariant applies to the whole *applied* rubric:
            # inherited out-of-band weights remain violations, not legal edits.
            for k in ("retained_illegal_weight", "changed_illegal_weight", "retained_wrong_polarity",
                      "changed_wrong_polarity", "over_pitfall_cap"):
                if diff[k]:
                    errs[k] = diff[k]
            lineage, err = patch_lineage(old, items, by_arm[UP][uid], metadata[uid])
            counts[status].update(lineage)
            errs.update(err)
        else:
            if visible_fields(old) != visible_fields(items):
                errs["retention_does_not_match_v2"] = 1
            if status == "empty" and old:
                errs["empty_status_but_nonempty_incumbent"] = 1
            if status in ("invalid_patch", "empty"):
                reasons[(metadata[uid].get("reason") or status)[:200]] += 1
        if not items:
            errs["empty_output"] = 1
        if errs:
            violations[uid] = errs

    def measures(uids):
        return {arm: measure([{**ex[i], "rubric": arm_rows[i]} for i in uids], arm, rare)
                for arm, arm_rows in by_arm.items()}

    metrics = measures(ids)
    item_metrics = {}
    for label, records in item_classes.items():
        # These are subsets of criteria, not full checklists; their sizes don't
        # estimate adaptivity. Mixed-class duplicate pairs are counted above.
        item_metrics[label] = {k: v for k, v in measure(records, label, rare).items()
                               if not k.startswith(("corr_", "mean_criteria_shortest", "mean_criteria_longest"))}
    applied = counts["patched"]["substantively_changed_questions"]
    gate = content_gate(metrics[V2], metrics[candidate_arm], applied, violations)
    all_counts = sum(counts.values(), Counter())
    whole_checks = {
        "illegal_weight_items": all_counts["retained_illegal_weight"] + all_counts["changed_illegal_weight"],
        "wrong_polarity_items": all_counts["retained_wrong_polarity"] + all_counts["changed_wrong_polarity"],
        "over_pitfall_cap_questions": all_counts["over_pitfall_cap"], "empty_questions": all_counts["empty_output"],
        "duplicate_pairs_retained_retained": all_counts["duplicate_pairs_retained_retained"],
        "duplicate_pairs_changed_retained": all_counts["duplicate_pairs_changed_retained"],
        "duplicate_pairs_changed_changed": all_counts["duplicate_pairs_changed_changed"],
    }
    return {"n": len(ids), "full_domain_size": CORPUS_N[ex[ids[0]]["domain"]],
            "status_questions": {s: len(v) for s, v in by_status.items()},
            "substantive_patch_questions": applied, "cosmetic_or_noop_patches": len(by_status["patched"]) - applied,
            "failed_or_empty_questions": len(by_status["invalid_patch"]) + len(by_status["empty"]),
            "failed_or_empty_reasons": reasons,
            "by_status_counts": counts, "whole_output_checks": whole_checks,
            "violations": violations, "paired_metrics": metrics, "v4_item_metrics": item_metrics,
            "paired_metrics_by_question_class": {
                "patched": measures(by_status["patched"]),
                "retained": measures([i for i in ids if statuses[i] != "patched"])},
            "content_gate": gate}


def pilot_report(root):
    old, new = root / OLD_PILOT, root / NEW_PILOT
    ex = indexed(rows(new / "examples.jsonl"))
    old_ex = indexed(rows(old / "examples.jsonl"))
    match_ids(ex, old_ex, "Dec 4 pilot")
    require(Counter(r["domain"] for r in ex.values()) == DOMAINS, "pilot is not 100+100")
    for i, r in ex.items():
        require(all(r[k] == old_ex[i][k] for k in ("domain", "question", "reference_answer")),
                f"v3/v4 pilot {i}: mismatched input")
    v3, v4 = load_pilot_records(old, V3, ex), load_pilot_records(new, V4, ex)
    metadata = {i: r["rubric"]["meta"] for i, r in v4.items()}
    require(all(m["repair_status"] in STATUSES for m in metadata.values()), "unrecognized v4 repair status")
    require(all(r["rubric"]["items"] for r in v3.values()), "empty Dec 4 v3 control rubric")
    out = {}
    for dom in DOMAINS:
        subset = {i: r for i, r in ex.items() if r["domain"] == dom}
        by_arm, rare = export_controls(root / "exports/train", dom, subset)
        for arm, records in ((V3, v3), (V4, v4)):
            by_arm[arm] = {i: records[i]["rubric"]["items"] for i in subset}
        out[dom] = audit_domain(subset, by_arm, metadata, rare)
    return out


def decision(dev, pilot):
    tests = dev["baseline_gate"]
    vs_v2 = dev["v4_minus_reference_forward"][V2]["unanswered_wrong"]
    within_v2 = 1000 * vs_v2["net"] >= -15 * vs_v2["n"]
    dev_ok = tests["strict_forward_win"] and within_v2
    content_ok = all(all(d["content_gate"].values()) for d in pilot.values())
    return {**tests, "within_0.015_of_v2": within_v2, "dev_pass": dev_ok, "content_pass": content_ok,
            "release": dev_ok and content_ok, "holdout_opened": False, "training_started": False}


def print_dev(dev):
    gate = dev["baseline_gate"]
    print(f"冻结 dev：v4 官方 forward 严格胜 baseline={gate['strict_forward_win']}；"
          f"holdout 资格={gate['holdout_gate']}（仅判定，不开启）。")
    for arm, m in dev["arms"].items():
        f = m["forward"]
        print(f"  {arm}: forward {f['correct']}/{f['n']}={f['acc']:.2%}，"
              f"作答 {f['answered']}/{f['n']}；双序一致 {m['swap_consistent']['answered']}/{f['n']}")
    for arm, pair in dev["v4_minus_reference_forward"].items():
        both, full = pair["both_answered"], pair["unanswered_wrong"]
        p = both["p_exact_two_sided"]
        print(f"  v4 − {arm}: 官方 Δ {full['delta']:+.2%}；双方作答 n={both['n']} "
              f"W/L={both['wins']}/{both['losses']} p={format(p, '.5g') if p is not None else 'NA'}；"
              f"未答计错 W/L={full['wins']}/{full['losses']} p={full['p_exact_two_sided']:.5g}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT, help="repository or isolated offline fixture root")
    args = ap.parse_args(argv)
    root = args.root
    dev = dev_report(root)
    print_dev(dev)
    pilot = pilot_report(root)
    result = decision(dev, pilot)
    summary = {"decision": result, "dev": dev, "pilot": pilot, "definitions": {
        "dev": "Official forward ACC and delta: all frozen UIDs, unanswered wrong. Primary p: two-sided "
               "exact McNemar on both answered. Holdout eligibility uses official delta >= .037 and primary p < .05.",
        "pilot": "Whole-pilot content gates use the previous seven per-domain checks versus v2. "
                 "Hard band, positive polarity and 25% Pitfall checks cover every item in patched rubrics. "
                 "Retained v2 rows' historical violations are counted separately. Unchanged is a model-reviewed "
                 "keep, invalid_patch and empty are not successful reviews. Full-domain train DF for all arms.",
        "edits": "Scoring fields, not just status, determine applied changes. Text-copy diagnostics count only "
                 "additional copies beyond v2 multiplicity; retained overlap is not blind upstream append. "
                 "Duplicate pairs use within-question content-token Jaccard >= .5, including retained pairs.",
        "release": "Strictly beat baseline, within .015 of v2 on official forward ACC, pass all seven checks "
                   "in each pilot domain; holdout eligibility is a separate informational gate."}}
    out = root / RESULT / "summary.json"
    # Don't publish a partial report if a producer is still writing a file.
    data = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    f = tempfile.NamedTemporaryFile("w", dir=out.parent, suffix=".tmp", encoding="utf-8", delete=False)
    tmp = Path(f.name)
    try:
        with f:
            f.write(data)
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    for dom, d in pilot.items():
        failed = [k for k, passed in d["content_gate"].items() if not passed]
        old, new = (d["paired_metrics"][arm] for arm in (V2, V4))
        print(f"{dom}: {d['status_questions']}；实改 {d['substantive_patch_questions']}/{d['n']}；"
              f"锚定率 {old['anchor_grounded_pct']}% → {new['anchor_grounded_pct']}%；"
              f"全套权重越界 {d['whole_output_checks']['illegal_weight_items']} 条；"
              f"未过门槛：{', '.join(failed) or '无'}")
    print(f"release={result['release']}（dev={result['dev_pass']}，content={result['content_pass']}）；"
          f"未启动训练或 holdout。\n{out}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"离线验收未完成：{exc}")
