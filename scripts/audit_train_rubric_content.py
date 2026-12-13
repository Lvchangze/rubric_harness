#!/usr/bin/env python3
"""Check the content criticisms of the train rubrics against the exported files.

Written to answer RUBRIC_CONTENT_FEEDBACK: duplication, category inflation,
style criteria, negative phrasing, and whether the criterion count tracks how
hard the question is. Every measure reuses the definitions the report's
structural numbers were produced with (``analysis/rubric_stats.py`` term lists,
``analysis/rubric_grounding.py`` anchors), so these rows sit beside the
published ones rather than beside a fresh set of regexes.

All three arms are measured together. A property shared with `baseline` is a
property of RaR-style rubrics, not something an arm introduced, and the two
cases call for different fixes. For `agentic-tools-contrast2` the criteria are
also split into the ones the contrastive stage wrote and the ones it inherited
from `agentic-tools`, which is what says whether the stage caused a problem.

    python scripts/audit_train_rubric_content.py --domains medicine science
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]

from common import NUMBER_RE, content_tokens  # noqa: E402
from rubric_grounding import instance_anchors  # noqa: E402
from rubric_stats import STYLE_TERMS, SUBJECTIVE_TERMS  # noqa: E402

ARMS = ("baseline", "agentic-tools", "agentic-tools-contrast2")

_SUBJECT = r"(?:the\s+)?(?:response|answer|explanation)\s+"
NEGATIVE_RE = re.compile(
    rf"^\s*(?:{_SUBJECT})?(?:does\s+not|do\s+not|doesn't|avoids?|refrains|declines|omits|"
    r"never|without\s+\w+ing|no\s+\w+)\b",
    re.IGNORECASE,
)
# "Answer the question" with no statement of what the answer is: the judge
# cannot check it without the reference, which it never sees.
VACUOUS_RE = re.compile(
    r"\b(correct answer|right answer|correct option|correct choice|correct value|"
    r"correct result|correct diagnosis|accurate answer|expected answer)\b",
    re.IGNORECASE,
)


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


def audit(rows: list[dict], label: str, only: str | None = None,
          inherited: dict[str, set[str]] | None = None, *, rare: set[str] | None = None) -> dict:
    """``only`` keeps 'new' or 'inherited' criteria; ``inherited`` maps uid -> descriptions."""
    if rare is None:
        doc_freq: collections.Counter = collections.Counter()
        for r in rows:
            doc_freq.update(set(content_tokens(f"{r['question']} {r['reference_answer']}")))
        rare_cut = max(2, int(0.01 * len(rows)))
        rare = {t for t, c in doc_freq.items() if c <= rare_cut}

    n_crit = n_style = n_subj = n_neg = n_vacuous = n_grounded = 0
    cats: collections.Counter = collections.Counter()
    weights: collections.Counter = collections.Counter()
    dup_pairs = dup_questions = 0
    per_q: list[int] = []
    complexity: list[tuple[int, int, int]] = []  # n_criteria, question chars, reference chars

    for r in rows:
        items = r["rubric"]
        if only is not None:
            prev = (inherited or {}).get(r["uid"], set())
            items = [it for it in items if (it["description"] in prev) == (only == "inherited")]
        if not items:
            continue
        anchors = instance_anchors(r["question"], r["reference_answer"], rare)
        toks = []
        for it in items:
            body = it["description"]
            low = body.lower()
            n_crit += 1
            cats[it["category"]] += 1
            weights[abs(int(it["weight"]))] += 1
            n_style += any(t in low for t in STYLE_TERMS)
            n_subj += any(t in low for t in SUBJECTIVE_TERMS)
            n_neg += bool(NEGATIVE_RE.match(body))
            n_vacuous += bool(VACUOUS_RE.search(body))
            t = set(content_tokens(low)) | set(NUMBER_RE.findall(low))
            n_grounded += bool(t & anchors)
            toks.append(t)
        hits = sum(jaccard(toks[i], toks[j]) >= 0.5
                   for i in range(len(toks)) for j in range(i + 1, len(toks)))
        dup_pairs += hits
        dup_questions += hits > 0
        per_q.append(len(items))
        if only is None:
            complexity.append((len(items), len(r["question"]), len(r["reference_answer"])))

    n_q = len(per_q)
    pct = lambda k: round(100.0 * k / n_crit, 2) if n_crit else 0.0  # noqa: E731
    out = {
        "label": label, "questions": n_q, "criteria": n_crit,
        "mean_criteria": round(n_crit / n_q, 2) if n_q else 0.0,
        "category_pct": {k: round(100.0 * v / n_crit, 2) for k, v in sorted(cats.items())},
        "weight_pct": {k: round(100.0 * v / n_crit, 2) for k, v in sorted(weights.items())},
        "style_pct": pct(n_style), "subjective_pct": pct(n_subj),
        "negative_opening_pct": pct(n_neg), "vacuous_correctness_pct": pct(n_vacuous),
        "anchor_grounded_pct": pct(n_grounded),
        "near_duplicate_pairs_per_question": round(dup_pairs / n_q, 3) if n_q else 0.0,
        "questions_with_a_duplicate_pct": round(100.0 * dup_questions / n_q, 2) if n_q else 0.0,
    }
    if complexity:
        import numpy as np

        arr = np.array(complexity, dtype=float)
        out["corr_criteria_vs_question_chars"] = round(float(np.corrcoef(arr[:, 0], arr[:, 1])[0, 1]), 3)
        out["corr_criteria_vs_reference_chars"] = round(float(np.corrcoef(arr[:, 0], arr[:, 2])[0, 1]), 3)
        # Does the count move at all between the easiest and hardest questions?
        order = arr[arr[:, 2].argsort()]
        q = len(order) // 4
        out["mean_criteria_shortest_quartile"] = round(float(order[:q, 0].mean()), 2)
        out["mean_criteria_longest_quartile"] = round(float(order[-q:, 0].mean()), 2)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export-dir", default="exports/train")
    ap.add_argument("--domains", nargs="+", default=["medicine", "science"])
    ap.add_argument("--tag", default="glm53")
    ap.add_argument("--out", default="results/train_rubric_content_audit.json")
    args = ap.parse_args()

    report: dict = {}
    for dom in args.domains:
        loaded = {}
        for arm in ARMS:
            path = Path(args.export_dir) / f"rar_{dom}_{arm}_{args.tag}.jsonl"
            loaded[arm] = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
        upstream = {r["uid"]: {it["description"] for it in r["rubric"]} for r in loaded["agentic-tools"]}

        rows = [audit(loaded[arm], arm) for arm in ARMS]
        rows.append(audit(loaded["agentic-tools-contrast2"], "  of which: written by contrast",
                          only="new", inherited=upstream))
        rows.append(audit(loaded["agentic-tools-contrast2"], "  of which: kept from upstream",
                          only="inherited", inherited=upstream))
        report[dom] = rows

        print(f"\n=== {dom} ===")
        keys = ["mean_criteria", "style_pct", "subjective_pct", "negative_opening_pct",
                "vacuous_correctness_pct", "anchor_grounded_pct",
                "near_duplicate_pairs_per_question", "questions_with_a_duplicate_pct"]
        print(f"{'arm':34s}" + "".join(f"{k.replace('_pct', '%').replace('_', ' ')[:17]:>19s}" for k in keys))
        for r in rows:
            print(f"{r['label']:34s}" + "".join(f"{r[k]:>19}" for k in keys))
        print("\n  categories / weights / complexity")
        for r in rows[:3]:
            print(f"  {r['label']:30s} {r['category_pct']}")
            print(f"  {'':30s} weights {r['weight_pct']}")
            print(f"  {'':30s} criteria vs reference length r={r['corr_criteria_vs_reference_chars']}, "
                  f"shortest quartile {r['mean_criteria_shortest_quartile']} vs "
                  f"longest {r['mean_criteria_longest_quartile']}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
