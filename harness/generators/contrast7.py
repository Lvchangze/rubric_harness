"""Rewrite the agentic-tools rubric into a short checklist whose score tracks whether the answer is right.

Follows rubric_judge_audit.md: one core-answer Essential per requested result with its accepted answer
set, merged evidence, Optional background, Pitfalls only for a wrong final answer, at most one style
item, and inconsistent question data rewarded rather than overruled by the reference. Same base, task
notes and patch format as contrast5; different prompt and structural checks.
"""
from __future__ import annotations

import re
import time
from typing import Any

from ..llm import LLMEngine
from ..prompts.agentic import CONTRAST_EXAMPLE_SCOPE
from ..schema import Category, Example, Rubric
from .base import GenerationResult, register
from .contrast5 import BASE, MAX_ADD, Contrast5Generator, _fallback, build_items, is_pitfall, revise_rubric

ARM = "agentic-tools-contrast7"
# The audit puts a key intermediate step at Important 2-3.
BANDS = {Category.ESSENTIAL: (5, 5), Category.IMPORTANT: (2, 4),
         Category.OPTIONAL: (1, 2), Category.PITFALL: (1, 2)}
MAX_ITEMS, MAX_ESSENTIAL, MAX_PITFALLS, MAX_STYLE = 8, 3, 2, 1
MIN_ESSENTIAL_SHARE = 0.4
# Names what a response should look like. The analysis STYLE_TERMS substring list also matches
# clinical and physical senses ("clinical presentation", "anatomical structure", "flow rate").
GENERIC_STYLE_RE = re.compile(
    r"\b(concise(ly|ness)?|succinct(ly|ness)?|brevity|verbos\w*|padding|filler|word[- ]count"
    r"|(appropriate|reasonable|excessive|overall|response|answer) length|length of the (response|answer)"
    r"|well[- ](organi[sz]ed|structured|formatted)|formatting|headings?|bullet(ed)?[- ](points?|lists?)"
    r"|readab\w*|plain language|jargon|on[- ](topic|task)|stays? (focused|on (topic|task))|scope discipline"
    r"|unrequested (background|detail|details|elaboration|content|padding|tangents?)"
    r"|clear(ly)? (structured|organi[sz]ed|written|conclusion))\b", re.I)
# A rule against questioning the premise punishes the response that finds a real inconsistency.
NO_QUESTIONING_RE = re.compile(
    r"\b(does not|doesn't|do not|avoids?|never|refrains? from)\b[^.;]{0,60}?"
    r"\b(challeng\w*|question\w*|disput\w*|claim\w*|suggest\w*|assert\w*|argu\w*|call\w*|flag\w*)\b[^.;]{0,60}?"
    r"\b(data|premise|question|problem|options?|choices?|stem|given (values?|information))\b[^.;]{0,40}?"
    r"\b(erroneous|wrong|incorrect|flawed|inconsistent|contradictory|invalid|mistaken|faulty|errors?|typos?)\b"
    r"|\b(does not|doesn't|avoids?)\s+challeng\w*\s+the\s+(answer\s+)?(options?|choices|premise|question)", re.I)

REVISE_SYSTEM = """You rewrite an existing grading checklist for ONE question into a short, non-overlapping one
whose score tracks whether the answer is right. The current checklist over-specifies: it demands the
reference's wording and background facts, makes every step and mechanism required, scores one fact several
times, and adds style items. You also get brief independent task notes. They are fallible; the question
controls. No candidate responses are available.

First check the question itself. Does the reference answer follow from the question's own data? Report in
"data_issue" if the data are inconsistent (no consistent solution, or the reference silently uses other
numbers), if the question depends on an image or table that is not in the text, or if it admits more than
one defensible answer. Otherwise set "data_issue" to null.

Then build the checklist by ID, in this shape.
Essential 5: the core answer or deliverable that was asked for (a diagnosis, drug, treatment, value, final
result, working code, the requested piece of writing). One item per explicitly requested final answer,
usually exactly one. Name the accepted answer set: synonyms, eponyms, generic or brand names,
abbreviations, mathematically equivalent forms and rounding, R versus k_B, unit systems, sign conventions
(heat released versus negative heat), magnitude versus vector where the meaning is the same. If the data are
inconsistent, the Essential item rewards identifying the inconsistency and where it comes from, and the
reference's result appears only in an Optional item ("If the response adopts the likely intended
correction, it obtains ..."). If several conclusions are defensible, accept each of them.
Important 2-4: the key evidence from the question that supports the answer (merged into one item), the key
law, formula or principle (one or two items), and at most one key intermediate result. Say what must be
established, not one derivation path.
Optional 1-2: mechanism, differential diagnosis, background, extra steps, units or format. At most two
items, and at most one about style (concise, focused, formatted).
Pitfall 1-2: a specific tempting wrong final answer, phrased as "Avoids giving X as the final answer" (or
diagnosis, drug, value). It penalizes concluding X, never merely mentioning X or discussing it as a
differential. At most two.

Never keep an item that penalizes questioning the data, the options or the premise. Never require
explaining every distractor, restating every symptom, or reproducing a full derivation for a
multiple-choice or one-step question. Group IDs that check the same answer, evidence, step or mistake;
drop items that only add background or detail; rewrite items that hard-code the reference's wording. A
multi-part question gets one Essential per requested result and the key step for each; a one-step question
gets the answer, one supporting item and at most one Optional. The Essential items carry most of the score:
for a single-answer question about 5 of 8 positive weight.

Return ONLY this JSON object:
{"data_issue": null,
 "groups":[{"from":[1,2],"category":"Essential","weight":5,"title":"short handle","description":"one check"}],
 "drop":[{"id":3,"why":"background not asked for"}],
 "add":[{"title":"short handle","description":"Avoids giving X as the final answer.","category":"Pitfall","weight":2}]}
Partition ALL input IDs exactly once across groups.from and drop.id. IDs start at 1. Within each group copy
the first ID's wording unless it needs repair; a merged group usually needs one new sentence. The input
states the limits; meet them. Each criterion must be good when literally true. Do not add facts beyond the
question, reference and checklist, grader instructions, references to the notes, or unsafe operational
detail.""" + CONTRAST_EXAMPLE_SCOPE


def limits(base: Rubric) -> dict[str, int]:
    n, pitfalls = len(base), sum(map(is_pitfall, base))
    return {"max_final_items": MAX_ITEMS, "max_essential": MAX_ESSENTIAL,
            "min_pitfalls": int(pitfalls > 0 and n >= 4), "max_pitfalls": MAX_PITFALLS,
            "max_style_items": MAX_STYLE, "max_additions": MAX_ADD}


def apply_revision(base: Rubric, raw: Any, lim: dict[str, int], *, arm: str = ARM) -> Rubric:
    items, dropped = build_items(base, raw, arm=arm, bands=BANDS)
    n, m = len(base), len(items)
    count = {cat: sum(c.category is cat for c in items) for cat in Category}
    if len({c.description.strip().casefold() for c in items}) != m:
        raise ValueError("two criteria have the same description")
    if m > lim["max_final_items"]:
        raise ValueError(f"{m} criteria, at most {lim['max_final_items']}: group items that check the same "
                         "answer, evidence, step or mistake and drop background")
    if m < min(2, n):
        raise ValueError("keep the core answer and at least one supporting check")
    if not 1 <= count[Category.ESSENTIAL] <= lim["max_essential"]:
        raise ValueError(f"{count[Category.ESSENTIAL]} Essential criteria: use one per explicitly requested "
                         f"final answer, between 1 and {lim['max_essential']}")
    if not lim["min_pitfalls"] <= count[Category.PITFALL] <= lim["max_pitfalls"]:
        raise ValueError(f"{count[Category.PITFALL]} Pitfalls, need {lim['min_pitfalls']} to "
                         f"{lim['max_pitfalls']}: each names a tempting wrong final answer")
    essential = sum(c.weight for c in items if c.category is Category.ESSENTIAL)
    positive = sum(c.weight for c in items if c.category is not Category.PITFALL)
    if essential < MIN_ESSENTIAL_SHARE * positive:
        raise ValueError(f"Essential criteria carry {essential} of {positive} positive weight; the core answer "
                         "must carry most of the score, so merge or lower the supporting items")
    if sum(bool(GENERIC_STYLE_RE.search(c.description)) for c in items) > lim["max_style_items"]:
        raise ValueError("more than one style criterion")
    if any(NO_QUESTIONING_RE.search(c.description) for c in items):
        raise ValueError("a criterion penalizes questioning the data, options or premise; remove it")
    if [c.to_dict(include_meta=False) for c in items] == [c.to_dict(include_meta=False) for c in base]:
        return _fallback(base, "unchanged", arm=arm)
    issue = raw.get("data_issue")
    return Rubric(items, {"source": arm, "base_source": BASE, "n_items": m, "n_base_items": n,
                          "repair_status": "patched", "dropped_ids": dropped, "n_added": len(raw["add"]),
                          "n_merged": sum(len(g["from"]) - 1 for g in raw["groups"]), "limits": lim,
                          "data_issue": issue.strip()[:500] if isinstance(issue, str) and issue.strip() else None})


async def revise_rubric_v7(engine: LLMEngine, question: str, base: Rubric, *, reference_answer: str = "") -> Rubric:
    return await revise_rubric(engine, question, base, reference_answer=reference_answer, arm=ARM,
                               system=REVISE_SYSTEM, limits_fn=limits, apply=apply_revision)


@register
class Contrast7Generator(Contrast5Generator):
    name = ARM

    async def generate(self, example: Example) -> GenerationResult:
        started = time.monotonic()
        if example.uid not in self.bases:
            return GenerationResult(example.uid, self.name, Rubric(), error="missing agentic-tools upstream")
        result = await revise_rubric_v7(self.engine, example.question, Rubric.from_dict(self.bases[example.uid]),
                                        reference_answer=example.reference_answer)
        return GenerationResult(example.uid, self.name, result, trace={"repair": result.meta["repair_status"]},
                                n_llm_calls=result.meta["repair_calls"], wall_seconds=time.monotonic() - started)
