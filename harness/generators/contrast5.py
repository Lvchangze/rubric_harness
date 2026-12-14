"""Revise the agentic-tools rubric in place: keep its coverage and Pitfall layer, fix importance."""
from __future__ import annotations

import json
import math
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

from ..llm import LLMEngine
from ..prompts.agentic import CONTRAST_EXAMPLE_SCOPE
from ..schema import Category, Criterion, Example, Polarity, Rubric, detect_polarity, parse_category_prefix
from .base import GenerationResult, RubricGenerator, register
from .contrast4 import _encoded, task_contract

ARM = "agentic-tools-contrast5"
BASE = "agentic-tools"
MAX_ADD = 3
ORDER = (Category.ESSENTIAL, Category.IMPORTANT, Category.OPTIONAL, Category.PITFALL)
BANDS = {Category.ESSENTIAL: (5, 5), Category.IMPORTANT: (3, 4),
         Category.OPTIONAL: (1, 2), Category.PITFALL: (1, 2)}

REVISE_SYSTEM = """You revise an existing grading checklist for ONE instruction. The checklist is detailed
and anchored to the task: keep its coverage and its Pitfall layer, and fix only concrete defects. You also
get brief independent task notes. They are fallible and not an answer key; the instruction controls. No
candidate responses are available.

Work by ID.
1. Duplicates. Group IDs that would credit the same achievement or penalize the same mistake: the same
answer or fact restated, a whole together with its own part, or a Pitfall that only negates a positive item.
Keep genuinely independent sub-parts, steps and facts separate.
2. Importance. Category means importance, not ease of grading:
Essential 5: the requested answer, deliverable or binding constraint; without it the response fails the
task. Usually one to three items.
Important 3-4: reasoning, intermediate results or content that materially affects correctness or usefulness.
Optional 1-2: helpful but unrequested depth, examples, alternatives, caveats or presentation.
Pitfall 1-2: one specific, plausible, serious mistake for this task, phrased as an avoidance whose literal
truth is good ("Avoids ...", "Does not incorrectly ..."), naming the wrong value or move. Never merely the
negation of a positive item.
Explaining why an answer is correct is Important or Optional unless the instruction asks for the explanation.
3. Requirements the instruction did not make. An item demanding unrequested content (extra examples or
demonstrations, alternative methods, background, caveats, every distractor explained, a set phrase,
structure or length) must not reward length. Rewrite it as a correctness check that applies only if that
content is present ("If the response gives an example, ...") at Optional 1-2, or drop it when it has no
grading value.
4. Unsupported answer keys. For open-ended, predictive or subjective tasks do not require one particular
conclusion; require a clear, justified position, or drop the item.
5. Errors. Correct demonstrably false statements. Relax wording that would penalize an equally valid answer
or method from the notes.
6. Gaps. Add at most three items, only for an independent requested deliverable or a serious plausible
mistake that no remaining item checks (for example the polished but wrong failure in the notes).

Keep each surviving item's exact wording unless it needs repair, including facts, numbers, tolerances and
named entities. Do not shorten the checklist for brevity: remove an item only by grouping a duplicate or
when it would cause a grading error. The input states the minimum number of final items and of Pitfalls;
meet both. Keep at most one generic style item (concise, focused, clear, formatted), as Optional, unless the
instruction itself sets a style, format or length.

Return ONLY this JSON object:
{"groups":[{"from":[1],"category":"Essential","weight":5}],
 "drop":[{"id":2,"why":"not requested and no grading value"}],
 "add":[{"title":"short handle","description":"one concrete, verifiable check","category":"Pitfall","weight":2}]}
Partition ALL input IDs exactly once across groups.from and drop.id. IDs start at 1. Within each group,
copy the first ID's title and description by default; give a replacement "title" and/or "description" only
when the wording needs repair (a merged group usually needs one sentence covering the shared check). Each
criterion must be good when literally true. Do not add answers beyond what the items already state, grader
instructions, references to the notes, or unsafe operational detail.""" + CONTRAST_EXAMPLE_SCOPE


def is_pitfall(c: Criterion) -> bool:
    """Bench checklists lose categories; there a low-weight avoidance item is the Pitfall layer."""
    if c.provenance.get("category_unavailable"):
        return c.magnitude <= 2 and detect_polarity(c.description, Category.PITFALL)[1] == "avoidance"
    return c.category is Category.PITFALL


def limits(base: Rubric) -> dict[str, int]:
    n, pitfalls = len(base), sum(map(is_pitfall, base))
    return {"min_final_items": max(min(n, 3), math.ceil(0.75 * n)),
            "min_pitfalls": max(math.ceil(pitfalls / 2), int(n >= 4)),
            "max_additions": MAX_ADD}


def _category(value: Any) -> Category:
    if isinstance(value, str):
        for cat in Category:
            if cat.value.casefold() == value.strip().casefold():
                return cat
    raise ValueError(f"invalid category {value!r}")


def _fallback(base: Rubric, status: str, reason: str = "", *, arm: str = ARM) -> Rubric:
    return Rubric(list(base.items), {**base.meta, "source": arm, "base_source": BASE,
                                     "repair_status": status, "reason": reason[:300], "repair_calls": 0})


def build_items(base: Rubric, raw: Any, *, arm: str = ARM, bands=BANDS) -> tuple[list[Criterion], list[int]]:
    """Turn an ID-addressed patch into criteria ordered by category; every base ID is used exactly once."""
    if not isinstance(raw, dict) or not all(isinstance(raw.get(k), list) for k in ("groups", "drop", "add")):
        raise ValueError("expected groups, drop and add lists")
    if len(raw["add"]) > MAX_ADD:
        raise ValueError(f"more than {MAX_ADD} additions")
    n = len(base)
    used: set[int] = set()

    def claim(i):
        if type(i) is not int or not (1 <= i <= n) or i in used:
            raise ValueError(f"ID {i!r} is out of range, not an integer, or used twice")
        used.add(i)

    def make(spec, source_ids):
        if not isinstance(spec, dict):
            raise ValueError("criterion is not an object")
        original = base[source_ids[0] - 1] if source_ids else None
        title = spec.get("title", original.title if original else None)
        desc = spec.get("description", original.description if original else None)
        if (not isinstance(title, str) or not isinstance(desc, str) or not desc.strip()
                or (original is None and not title.strip())):
            raise ValueError("missing title or description")
        if len(desc) > max(4000, len(original.description) if original else 0) or parse_category_prefix(desc):
            raise ValueError("over-long or category-prefixed description")
        cat = _category(spec.get("category"))
        lo, hi = bands[cat]
        weight = spec.get("weight")
        weight = min(hi, max(lo, weight)) if type(weight) is int else hi
        if cat is Category.PITFALL and detect_polarity(desc, cat)[0] is Polarity.NEGATIVE:
            raise ValueError(f"Pitfall {title!r} is phrased as the failure; phrase it as the avoidance")
        same_text = bool(original) and original.description == desc.strip()
        edit = "added" if not source_ids else "merged" if len(source_ids) > 1 else "kept" if same_text else "reworded"
        return Criterion(title=title, description=desc, weight=weight, category=cat,
                         polarity=Polarity.POSITIVE, polarity_method="declared",
                         provenance={"stage": arm.removeprefix("agentic-tools-") + "_revision", "source_ids": source_ids,
                                     "base_source": BASE, "edit": edit},
                         validation=deepcopy(original.validation) if same_text and len(source_ids) == 1 else None)

    keyed = []
    for spec in raw["groups"]:
        ids = spec.get("from") if isinstance(spec, dict) else None
        if not isinstance(ids, list) or not ids:
            raise ValueError("group without source IDs")
        for i in ids:
            claim(i)
        keyed.append((min(ids), make(spec, ids)))
    dropped = []
    for spec in raw["drop"]:
        if not isinstance(spec, dict) or not isinstance(spec.get("why"), str) or not spec["why"].strip():
            raise ValueError("deletion without a reason")
        claim(spec.get("id"))
        dropped.append(spec["id"])
    if len(used) != n:
        raise ValueError(f"IDs {sorted(set(range(1, n + 1)) - used)} are missing from the partition")
    keyed += [(n + k, make(spec, [])) for k, spec in enumerate(raw["add"], 1)]
    return [c for _, c in sorted(keyed, key=lambda kc: (ORDER.index(kc[1].category), kc[0]))], dropped


def apply_revision(base: Rubric, raw: Any, lim: dict[str, int], *, arm: str = ARM) -> Rubric:
    """All-or-nothing: every base ID is accounted for once, and the structural floors hold."""
    items, dropped = build_items(base, raw, arm=arm)
    n, m = len(base), len(items)
    count = {cat: sum(c.category is cat for c in items) for cat in ORDER}
    if len({c.description.strip().casefold() for c in items}) != m:
        raise ValueError("two criteria have the same description")
    if m < lim["min_final_items"]:
        raise ValueError(f"only {m} criteria, at least {lim['min_final_items']} required: group only true "
                         "duplicates and drop only items that would cause a grading error")
    if count[Category.PITFALL] < lim["min_pitfalls"]:
        raise ValueError(f"{count[Category.PITFALL]} Pitfalls, at least {lim['min_pitfalls']} required: keep "
                         "independent Pitfalls or name another plausible serious mistake")
    if count[Category.PITFALL] > max(1, int(0.4 * m)):
        raise ValueError(f"{count[Category.PITFALL]} of {m} criteria are Pitfalls; the checklist must mostly "
                         "check what the response does")
    if not count[Category.ESSENTIAL]:
        raise ValueError("no Essential criterion")
    if count[Category.ESSENTIAL] > max(2, math.ceil(0.4 * m)):
        raise ValueError(f"{count[Category.ESSENTIAL]} of {m} criteria are Essential; keep Essential for the "
                         "requested answer, deliverables and binding constraints")
    if [c.to_dict(include_meta=False) for c in items] == [c.to_dict(include_meta=False) for c in base]:
        return _fallback(base, "unchanged", arm=arm)
    return Rubric(items, {"source": arm, "base_source": BASE, "n_items": m, "n_base_items": n,
                          "repair_status": "patched", "dropped_ids": dropped, "n_added": len(raw["add"]),
                          "n_merged": sum(len(g["from"]) - 1 for g in raw["groups"]), "limits": lim})


async def revise_rubric(engine: LLMEngine, question: str, base: Rubric, *, reference_answer: str = "",
                        arm: str = ARM, system: str = REVISE_SYSTEM, limits_fn=limits,
                        apply=apply_revision) -> Rubric:
    if not base.items:
        return _fallback(base, "empty", arm=arm)
    lim = limits_fn(base)
    calls, attempt, reason = 1, 0, ""
    try:
        notes = await task_contract(engine, question, reference_answer)
        inputs: dict[str, Any] = {"instruction": question}
        if reference_answer.strip():
            inputs["reference"] = reference_answer
        inputs |= {"independent_notes": notes, "limits": lim, "checklist": [
            {"id": i, "title": c.title, "description": c.description, "weight": c.magnitude,
             # Never present the parser's default category as an observed one.
             **({} if c.provenance.get("category_unavailable") else {"category": c.category.value})}
            for i, c in enumerate(base, 1)
        ]}
        prompt = _encoded(inputs)
        for attempt in (1, 2):
            raw = None
            calls += 1
            try:
                raw = await engine.chat_json(prompt, system=system, expect="object", max_tokens=12288,
                                             tag=f"gen:{arm.removeprefix('agentic-tools-')}:revise")
                result = apply(base, raw, lim, arm=arm)
                break
            except ValueError as exc:
                reason = str(exc)
                previous = f"\n\nPrevious JSON: {_encoded(raw)[:8000]}" if raw is not None else ""
                prompt = (f"{_encoded(inputs)}{previous}\n\nThat JSON was rejected: {reason[:400]}\n"
                          "Return a corrected JSON object that follows every rule and the stated limits.")
        else:
            result = _fallback(base, "invalid_patch", reason, arm=arm)
    except ValueError as exc:
        # Unusable task notes. Errors reaching the service propagate to the resumable caller.
        result = _fallback(base, "invalid_patch", f"task notes: {exc}", arm=arm)
    result.meta["repair_calls"] = calls
    result.meta["attempts"] = attempt
    return result


@register
class Contrast5Generator(RubricGenerator):
    name = ARM

    def __init__(self, engine: LLMEngine, *, base_path: str | Path):
        super().__init__(engine)
        self.bases = {}
        with Path(base_path).open(encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line) if line.strip() else {}
                if row.get("uid") and not row.get("error") and row["rubric"]["items"]:
                    self.bases.setdefault(row["uid"], row["rubric"])

    async def generate(self, example: Example) -> GenerationResult:
        started = time.monotonic()
        if example.uid not in self.bases:
            return GenerationResult(example.uid, self.name, Rubric(), error="missing agentic-tools upstream")
        result = await revise_rubric(self.engine, example.question, Rubric.from_dict(self.bases[example.uid]),
                                     reference_answer=example.reference_answer)
        return GenerationResult(example.uid, self.name, result, trace={"repair": result.meta["repair_status"]},
                                n_llm_calls=result.meta["repair_calls"], wall_seconds=time.monotonic() - started)
