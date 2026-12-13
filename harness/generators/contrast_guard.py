"""Label-blind bounded-edit ablation of contrast4, using exactly the same proposal."""
import time

from .base import GenerationResult, register
from .contrast4 import ARM, INCUMBENT, Contrast4Generator, repair_rubric
from ..schema import Rubric

GUARDED = ARM + "-guard"


def guarded_rubric(base: Rubric, proposal: Rubric) -> Rubric:
    status = proposal.meta["repair_status"]
    if status != "patched":
        return Rubric(list(base.items), {**proposal.meta, "source": GUARDED, "guard": status})
    lost = sum(base[i-1].magnitude >= 4 for i in proposal.meta["dropped_ids"])
    carried = 0
    for item in proposal:
        ids = item.provenance["source_ids"]
        if ids and item.description == base[ids[0]-1].description:
            carried += 1
    accept = lost <= 1 and 2 * carried >= len(proposal)
    if accept:
        out = Rubric(list(proposal.items), dict(proposal.meta))
    else:
        out = Rubric(list(base.items), {**base.meta, "base_source": INCUMBENT, "repair_status": "unchanged",
                                        "repair_calls": proposal.meta.get("repair_calls", 2)})
    out.meta.update(source=GUARDED, guard="accept" if accept else "reject",
                    dropped_high_weight=lost, carried_descriptions=carried, proposed_size=len(proposal))
    return out


@register
class GuardedContrast4(Contrast4Generator):
    name = GUARDED

    async def generate(self, example):
        started = time.monotonic()
        if example.uid not in self.bases:
            return GenerationResult(example.uid, self.name, Rubric(), error="missing contrast2 upstream")
        base = Rubric.from_dict(self.bases[example.uid])
        proposal = await repair_rubric(self.engine, example.question, base, reference_answer=example.reference_answer)
        out = guarded_rubric(base, proposal)
        return GenerationResult(example.uid, self.name, out, trace={"guard": out.meta["guard"]},
                                n_llm_calls=proposal.meta["repair_calls"], wall_seconds=time.monotonic()-started)
