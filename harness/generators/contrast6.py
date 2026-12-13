"""contrast5 with the decisive points made Essential and length-rewarding items dropped, not conditioned.

Same base (agentic-tools), task notes, patch format and structural floors as contrast5.
"""
from __future__ import annotations

import time

from ..llm import LLMEngine
from ..prompts.agentic import CONTRAST_EXAMPLE_SCOPE
from ..schema import Example, Rubric
from .base import GenerationResult, register
from .contrast5 import Contrast5Generator, revise_rubric

ARM = "agentic-tools-contrast6"

REVISE_SYSTEM = """You revise an existing grading checklist for ONE instruction. The checklist is detailed
and anchored to the task: keep its coverage and its Pitfall layer, and fix concrete defects. Graders use it
to compare two responses, and the weaker response often looks better at a glance (longer, more detailed,
more polished) while failing what was actually asked. You also get brief independent task notes. They are
fallible and not an answer key; the instruction controls. No candidate responses are available.

First decide what is decisive: what a response must get right for the task to be done. That is the
requested answer or deliverable, a binding constraint (format, length, audience, scope), not presenting
invented facts as real, and the polished but wrong failure in the notes. Each decisive point must be checked
by an Essential item phrased as what the response does. If only a Pitfall or a low-importance item covers
it, raise or rewrite that item; if nothing covers it, add one.

Then work by ID.
1. Duplicates. Group IDs that would credit the same achievement or penalize the same mistake: the same
answer or fact restated, a whole together with its own part, an explanation item that only restates the
answer, or a Pitfall that only negates a positive item. Keep independent sub-parts, steps and facts separate
even when they are worded alike.
2. Importance. Category means importance:
Essential 5: a decisive point. Usually one to three items.
Important 3-4: reasoning, intermediate results or content that materially affects correctness or usefulness.
Optional 1-2: helpful but unrequested depth, examples, alternatives or caveats; use 1 unless clearly valuable.
Pitfall 1-2: a specific, plausible, secondary mistake for this task, phrased as an avoidance whose literal
truth is good ("Avoids ...", "Does not incorrectly ..."), naming the wrong value or move. Never merely the
negation of a positive item. A mistake that would decide the comparison belongs in an Essential item.
Explaining why an answer is correct is Important or Optional unless the instruction asks for the explanation.
3. Requirements the instruction did not make. Items rewarding extra content (examples, demonstrations,
alternatives, background, caveats, every distractor explained, a set phrase, structure or length) make longer
responses look better. Drop them, or keep them as Optional 1 when they check something a strong answer would
normally include. Do not rewrite them as "If the response ..." items: graders mark absent content as unmet.
4. Unsupported answer keys. For open-ended, predictive or subjective tasks do not require one particular
conclusion; require a clear position that is consistent with its own reasons.
5. Errors. Correct demonstrably false statements. Relax wording that would penalize an equally valid answer
or method from the notes.
6. Gaps. Add at most three items: a decisive point nothing checks, an independent requested deliverable, or
a specific plausible mistake.

Keep each surviving item's exact wording unless it needs repair, including facts, numbers, tolerances and
named entities. Do not shorten the checklist for brevity: remove an item only by grouping a duplicate or
when it would cause a grading error. The input states the minimum number of final items and of Pitfalls;
meet both. Keep at most one generic style item (concise, focused, clear, formatted), as Optional, unless the
instruction itself sets a style, format or length.

Return ONLY this JSON object:
{"groups":[{"from":[1],"category":"Essential","weight":5}],
 "drop":[{"id":2,"why":"rewards unrequested detail"}],
 "add":[{"title":"short handle","description":"one concrete, verifiable check","category":"Essential","weight":5}]}
Partition ALL input IDs exactly once across groups.from and drop.id. IDs start at 1. Within each group,
copy the first ID's title and description by default; give a replacement "title" and/or "description" only
when the wording needs repair (a merged group usually needs one sentence covering the shared check). Each
criterion must be good when literally true. Do not add answers beyond what the items already state, grader
instructions, references to the notes, or unsafe operational detail.""" + CONTRAST_EXAMPLE_SCOPE


async def revise_rubric_v6(engine: LLMEngine, question: str, base: Rubric, *, reference_answer: str = "") -> Rubric:
    return await revise_rubric(engine, question, base, reference_answer=reference_answer,
                               arm=ARM, system=REVISE_SYSTEM)


@register
class Contrast6Generator(Contrast5Generator):
    name = ARM

    async def generate(self, example: Example) -> GenerationResult:
        started = time.monotonic()
        if example.uid not in self.bases:
            return GenerationResult(example.uid, self.name, Rubric(), error="missing agentic-tools upstream")
        result = await revise_rubric_v6(self.engine, example.question, Rubric.from_dict(self.bases[example.uid]),
                                        reference_answer=example.reference_answer)
        return GenerationResult(example.uid, self.name, result, trace={"repair": result.meta["repair_status"]},
                                n_llm_calls=result.meta["repair_calls"], wall_seconds=time.monotonic() - started)
