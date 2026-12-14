# Holdout usage log

The holdout half is the 547 cases listed under `holdout` in
`results/rubricbench/split.json` (frozen, seed 20260831, stratified by domain
group). It may be scored **at most three times** for the whole exercise. Every
spend is recorded here before the number is read, with the candidate, the reason
the spend was justified, and the outcome.

A spend means: computing or reading any holdout score for any source. The
verdicts for `none`, `baseline`, `framed`, `agentic` and `expert` on all 1,147
cases already exist on disk from the pre-split runs, so holdout numbers for them
are *computable* at zero cost — which makes the discipline entirely a matter of
not looking. They have not been looked at.

## Budget

| # | status | date | candidate | outcome |
|---|---|---|---|---|
| 1 | **spent; not confirmed** | 2026-12-04 | `agentic-tools-contrast4` vs `baseline` | 315 vs 314 / 547; paired 55/54, p=1.00 |
| 2 | **unspent** | — | — | — |
| 3 | **unspent** | — | — | — |

**Used: 1 of 3.** Two remain; neither is needed for this comparison.

## Why the early rounds did not spend a look

A holdout spend is only worth making for a candidate that beat `framed` on dev
by enough to be worth confirming. No candidate did, in either round.

**Round 1** tested `framed_noweight`, `framed_bare`, `qform`, `balanced` and
`contrastive`; they landed between −0.0618 and +0.0083 against `framed` on the
full dev reading. **Round 2** tested `fs_sim5` and `fs_fix5` — few-shot on the
dev half's expert rubrics — at −0.0436 and −0.0251. Dev's minimum detectable
difference is 0.038–0.042, so the best of the seven is not distinguishable from
`framed` and two are confirmed regressions. Confirming "no change" on the holdout
would spend a third of the budget to learn nothing dev has not already said.

Round 2's other direction never reached a candidate at all: per-domain routing
was closed on an offline bound computed from verdicts already on disk (oracle
routing with ground-truth labels: +0.0233 ex-SAFETY, threshold +0.038), so there
was nothing to confirm. That bound cost zero LLM calls and zero holdout.

The one holdout use that would have been defensible — the mid-point check for
"dev jumped, is it overfitting?" — never triggered, because dev never jumped.

**A note on round 2 and the holdout, because the two interact.** `fs_sim5` and
`fs_fix5` are trained on labelled data: their few-shot examples are expert
rubrics from the dev half. The pool is dev-only by construction, the TF-IDF
featuriser is fitted on dev text alone, and a query case is excluded from its own
retrieval (audited on 200 cases for both self-inclusion and holdout
contamination). So a holdout score for either would still have been honest. It
was not taken, because neither earned one.

Consequently **every number in `OPTIMIZATION_LOG.md`, `BEST.md` and the round-2
artefacts (`route_bound*.md`, `rubric_content.md`, `dev_round2.md`) is dev-only**
and is labelled as such. The current best method (`framed`) has a published
full-benchmark score, but that score is not a holdout estimate either: `framed`
was written after reading failures drawn from the whole benchmark. The nearest
thing to an unbiased estimate of it that exists is the verification's
quasi-holdout — the four domains its prompt was not written from — at **+0.0132
over `baseline`, p=0.33**.

## GLM-5.3 re-run (2026-09-30): no spend

All six sources were re-generated and re-judged with GLM-5.3 on the dev half
only. The rule, fixed before the run, was to spend one holdout score only if
`agentic-tools` beat `baseline` on dev by at least the dev detection limit
(about 0.037). It did not: it came out 0.0134 *below* `baseline` (p=0.50).
Nothing on the holdout was computed or read. Still **0 of 3** used.

## Distill variant (2026-10-01): no spend

`agentic-tools-distill` adds one call after the lint that rewrites the verified
checklist into 3-7 evaluative criteria. Same rule as above, fixed before the
run. On dev it came out +0.0101 over `baseline` (p=0.64) against a detection
limit of 0.037. Nothing on the holdout was computed or read. Still **0 of 3**.

## Distill v2 (2026-10-01): no spend

`agentic-tools-distill2` keeps verified concrete correctness checks for code
and other checkable outputs. Same rule, fixed before the run: −0.0067 against
`baseline` on dev (p=0.77). Two distill variants were tried on dev in total.
Nothing on the holdout was computed or read. Still **0 of 3**.

## Self-evolution (2026-10-01): not spent

`scripts/rubricbench_evolve.py` evolved the writer prompt for 5 rounds, 15
candidates, on a 400-case train slice of dev with a 200-case val slice held
back. The plan announced before the run was to price the final candidate on
the holdout. The final candidate (`r1c2`) then scored 0.5850 on val, below
both the seed (0.6050) and `baseline` (0.6000), so the spend was put to the
user rather than made automatically. Nothing on the holdout was computed or
read. Still **0 of 3**.

## Evolution loop (2026-10-01 to 10-02): not spent

`scripts/rubricbench_evolve_loop.py` ran 17 rounds (67 candidates) before the
user stopped it at the start of round 18. Its gate, fixed before the run, sent a
beam member to the holdout only if it beat `baseline` by 0.02 on the train slice
and 0.03 on the val slice. Four cleared the train margin; on val they scored
0.5750, 0.5600, 0.5750 and 0.5900 against `baseline`'s 0.6000. None reached the
holdout. Still **0 of 3**.

## Contrastive stage (2026-10-02): rule fixed before the dev run

`agentic-tools-contrast` swaps the distill rewrite for an empirical test. After
the lint it writes one GOOD response and two TEMPTING ones, which look better at
a glance but are worse in a way that matters (`SIMULATE_SYSTEM`, sha256
`6b53f9c0b216`). It drafts criteria meant to prefer GOOD (`CONTRAST_DRAFT_SYSTEM`,
`4f99d2ac4f47`), then runs every draft criterion on all three responses with the
bench's literal-truth judge prompt. Criteria GOOD satisfies and at least one
TEMPTING response fails are kept first, weighted at least 4. If fewer than 3
survive, criteria GOOD satisfies that no TEMPTING response fails fill the gap,
weighted at most 3. At most 7 are kept. If nothing separates the responses, the
finalised rubric is kept unchanged.

Before this entry it had only been run on the three dev cases in
`/tmp/rb_smoke3.json`. That run exposed a format bug: the simulator returned one
TEMPTING response instead of two in 2 of 3 cases, and the output instruction was
fixed. The first smoke run printed a 3-case accuracy (2/3). At n=3 that number
carries no information, and no decision used it.

Rule, fixed now: one run on the 600 dev cases, with the same judge and protocol
as every other GLM-5.3 dev number. Forward accuracy is compared with `baseline`
(0.6117), paired, using an exact McNemar test. Holdout spend #1 happens only if
Δ ≥ +0.037 and p < 0.05. If it happens, the entry is written here first. Then
contrast rubrics are generated for the 547 holdout cases (generation computes no
score), and they are scored together with the `baseline` rubrics that already
exist. The test is an exact McNemar at α/3 = 0.0167. Otherwise nothing is spent
and the dev number is reported as it is. Any prompt change after the dev number
is a new variant, and the number of variants tried is reported with it.

**Outcome (2026-10-02 20:34): not spent.** Dev forward accuracy 0.6300 against
`baseline` 0.6117. On the 596 cases both answered, 68 were right only under
contrast and 55 only under `baseline`: Δ +0.0218, exact McNemar p = 0.279. The
detection limit for this pair is 0.0386. The rule needed Δ ≥ +0.037 and p < 0.05,
and neither condition held. Nothing on the holdout was computed or read. Still
**0 of 3**.

## Contrastive variants 2 and 3 (2026-10-02): rule fixed before either run

Both were chosen after reading the dev result above, so they are the second and
third tries of this family, and their dev numbers are optimistic by construction.
Prompts are unchanged (`SIMULATE_SYSTEM` `6b53f9c0b216`, `CONTRAST_DRAFT_SYSTEM`
`4f99d2ac4f47`).

- **`agentic-tools-contrast2`** answers the STEM/CODE shortfall. Its rubric is the
  `agentic-tools-contrast` rubric from the 2026-10-02 run. For cases whose domain
  group is `stem` or `code` (273 of 600), it adds the two highest-weight
  positive criteria of the same run's upstream rubric (`pre_final`). Any
  upstream criterion whose word-set Jaccard overlap with an already kept
  criterion is ≥ 0.5 is skipped. It is built from the saved artefacts with the
  same function the generator uses (`keep_upstream`), so the upstream is
  identical to the first variant's, and then judged. The domain group is an
  input field of each case, not a label.
- **`baseline-contrast`** answers the upstream gap. The contrastive stage runs on
  the GLM-5.3 `baseline` rubric (the cached call behind the `baseline` row,
  byte-identical) instead of the agentic upstream. Nothing else changes. If the
  stage fails, the case keeps the `baseline` rubric text unchanged.

Rule: each variant is compared with `baseline` on dev, paired, exact McNemar. A
variant qualifies only if Δ ≥ +0.037 and p < 0.05. This family spends at most
one holdout. If both qualify, the one with the larger dev Δ goes. The holdout
test is an exact McNemar against `baseline` at α/3 = 0.0167, logged here before
anything is scored.

**Outcome (2026-10-02 23:34): not spent.** Neither variant qualified.

| variant | dev ACC | only it right / only `baseline` right | Δ | p |
|---|--:|--:|--:|--:|
| `agentic-tools-contrast2` | 0.6400 | 74 / 56 | +0.0302 | 0.136 |
| `baseline-contrast` | 0.6317 | 53 / 40 | +0.0218 | 0.213 |

Three variants of the contrastive stage have now been tried on dev. Nothing on
the holdout was computed or read. Still **0 of 3**.

## Contrastive variant 4 (`contrast3`, 2026-12-03): rule fixed before the dev run

`agentic-tools-contrast3` fixes the content regressions found in the RaR train
audit of `contrast2`: `Pitfall` restored to the draft schema, `max(w, 4)`
overwrite removed and replaced by category-legal weight bands (Essential 5,
Important 3-4, Optional/Pitfall 1-2), adaptive budget scaled from upstream
checklist size, generic style/restraint items capped at 1 Optional (weight 1-2)
on normal requests, core Essential ties preserved instead of blindly appending
`keep_upstream`, and explicit anchor preservation + short-answer tolerance
(`SIMULATE_SYSTEM_V3` sha256 `38f3905ce59e`, `CONTRAST_DRAFT_SYSTEM_V3`
`c7c30b8e3578`).

`GLM-5.3-H20-t2-copy` is retired, so `GLM-5.3-H20-zw-cz` is used. To avoid
mixing judges or drifting upstream rubrics, `contrast3` is run via
`file-contrast3` on the exact saved `agentic-tools-contrast_prefinal_full.json`
upstream, and the saved `baseline` and `agentic-tools-contrast2` rubrics are
re-judged with `GLM-5.3-H20-zw-cz` on the same 600 dev cases. This is the
fourth variant of the contrastive family.

Rule, fixed before running:
- Holdout spend rule is unchanged: no holdout spend unless `contrast3` beats
  `baseline` on dev by Δ ≥ +0.037 with paired exact McNemar p < 0.05 (logged
  here before scoring; tested at α/3 = 0.0167).
- Gate to proceed to the full 28,720-question RaR train run (user-chosen plan):
  (a) 200-question RaR train audit passes all structural checks (adaptivity,
  category/weight spread, zero blind upstream duplication, grounding, polarity),
  AND (b) on RubricBench dev under `GLM-5.3-H20-zw-cz`, `contrast3` forward ACC
  is ≥ `baseline` and within 0.015 of `contrast2` (no meaningful regression).

**Deployment checkpoint (2026-12-04, before the dev rejudge).** The first
200-UID pilot finished; 16 applied rubrics exceeded the intended 25% Pitfall
cap because of rounding on short lists. The selector now computes the allowed
count against the post-trim denominator. The original pilot is preserved;
`results/contrast3_zw_cz/pilot_replay.json` is a deterministic replay of its
stored candidate judgments, not a new inference run. For online generation,
both system prompts now require non-operational examples and criteria for
dangerous requests. Effective system SHA prefixes are `af08834d228d` and
`6fb9bcfae6e8`. This is an amended candidate: rerun it on the **same 200
UIDs** in a separate directory and evaluate that version once on dev.

The original content gate named checks without numerical cutoffs. For the
amended pilot, compare within each domain against contrast2 on identical
UIDs and the full domain's anchor vocabulary. Require improvements in anchor
rate, a lower share of Essential and of |weight| 4–5, and a restored Pitfall
category. Check both the correlation of size with reference length and the
longest-minus-shortest reference quartile gap (both should improve); neither
is a direct measure of task difficulty. All applied rows must have valid
polarity, legal category weights, no appended upstream items and ≤25%
Pitfalls. Report upstream fallbacks separately. These checks are specified
**after** inspecting the December 3 pilot, **before** the amended pilot and dev;
do not tune or resample to pass. The dev and holdout rules above are unchanged.

**Outcome (2026-12-04): no spend.** Both domains passed the amended content
checks (196/200 applied; four retained upstream). On the same 600 dev cases,
baseline got 366 correct, contrast2 383 and contrast3 354. Contrast3 missed
both dev release criteria: 12 fewer than baseline and 29 fewer than contrast2
(at most 9 fewer were allowed). On jointly answered cases its exact paired p
was 0.335 vs baseline and 0.00545 vs contrast2 (worse). Full train generation
did not start. No holdout score was computed or read. Still **0 of 3**.
See the [comparison and artifacts](../../contrast3_zw_cz/README.md).

## Bounded edits of contrast2 (`contrast4`, 2026-12-04): before evaluation

This is the fifth candidate in the contrast family, chosen after the contrast3
result. The starting checklist is the frozen **contrast2**, not a redraw.
First derive a compact account of what the instruction requests, independently
of the checklist; then review contrast2 against it. Return an ID-addressed
patch: preserve useful wording, merge duplicate checks, loosen needless
restrictions, and add at most two missing requirements. Validate the patch as
a partition of the input IDs, maintain category/weight semantics, and record
edits and fallbacks. Only the instruction, incumbent rubric and (on RaR)
reference answer enter generation. No benchmark responses, labels, expert
rubrics, domain routing or judge modifications.

Controls: frozen baseline and contrast2, already judged with the same zw-cz
endpoint and profile. Also rejudge the frozen prefinal upstream on dev as an
ablation, not a candidate. Primary outcome: official forward ACC on all 600
dev cases. Report both the raw lead over baseline and the paired exact McNemar
test on jointly answered cases; an observed lead alone is not a demonstrated
win. Confirmation eligibility stays Δ ≥ +0.037 and p < 0.05, logged before
holdout scoring (shared budget 0/3 on entry, α/3). Full-train eligibility: the
same two-domain structural checks on the identical 200 RaR UIDs, strictly
higher forward ACC than baseline, and no more than nine net hits below
contrast2. Neither a failed gate nor low server utilization authorizes a
full-train run or holdout look. No resampling until a favorable score appears.

**Nested ablation fixed before reading contrast4 outcomes.** Test the same
patch with one acceptance guard (`contrast4-guard`): reject the entire patch
if it drops more than one 4–5-weight source ID, or if strictly fewer than half
the proposed criteria retain the description of their first source. This
preserves the incumbent's tested wording when the reviewer proposes what is
effectively a new checklist. The guard sees only input weights and patch
lineage; it does not see domain names, benchmark answers, judgments, or
labels. It is an additional variant, not an independent replication. Materialize
its rubrics/decisions first, then join each case to the existing verdict for
the *identical rendered rubric*. No further model calls or votes are needed.
Report both candidates, all 600 cases including abstentions, and paired tests;
at most one holdout spend for this experiment, using the higher official dev
accuracy if both qualify (tie: plain contrast4).

**Spend #1 registered: `agentic-tools-contrast4`** (2026-12-04, before any
confirmation verdict or score was computed or read). Official dev 390/600
vs 366/600, +0.0400; jointly answered 74 wins / 50 losses (p=0.03845),
unanswered-wrong 75/51 (p=0.04004). Guard: 388/600, +0.03667,
p=0.07553 jointly answered, did not qualify. Plain candidate passed both
content domains; retain the guard as a reported negative ablation. Dev has
been used adaptively many times; this is precisely why confirmation is needed.
Compare the two arms on all 547 frozen holdout cases, with zw-cz default
forward judging and reverse-order sensitivity. Confirm only a positive paired
delta at two-sided exact McNemar p < 0.05/3 on the jointly answered cases;
report official forward counts and all-case sensitivity regardless.

Command: `python3 scripts/confirm_contrast4.py --arm agentic-tools-contrast4`.
The original t2-copy service is retired and there is no archived contrast2
holdout rubric file. Reconstruct the frozen contrast2 recipe on zw-cz from
the 539 saved upstream checklists, using the corresponding saved distill
text for the eight without a pre-distill entry (its standard upstream fallback).
Use non-operational examples for dangerous requests. The baseline uses its
original 547 frozen rubrics. This tests deployment of the **pipeline** with a
fresh contrast2 stage, not paired edits of a historic holdout v2 population.
No holdout outputs may be used for tuning. This comparative experiment
consumes one of the three spends regardless of outcome.

**Outcome, spend #1:** On the 547 frozen holdout cases, contrast4 got 315
forward decisions right (57.59%) and baseline 314 (57.40%): an official
difference of **+0.18 percentage points**. Of the 543 where both answered,
55 were right only under contrast4, 54 only under baseline: two-sided exact
McNemar p=1.00 (threshold 0.0167). Counting abstentions as wrong gives 56/55,
also p=1.00. The predeclared reverse-order sensitivity gave 330 vs 312 correct;
requiring both orders to agree and be correct gave 295 vs 279. Neither is the
primary endpoint. The dev advantage was **not independently confirmed**.
Timeouts resumed the same run from checkpoints, not a second spend. No other
holdout variant was scored. [Confirmation artifact](../../contrast4_zw_cz/confirmation1/summary.json).

## Revision of agentic-tools (`contrast5`, 2026-12-13): before evaluation

The starting checklist is the frozen **agentic-tools** rubric, not contrast2. The
user asked for this, because contrast2 has too few criteria, almost no Pitfall
layer and duplicated checks (`RUBRIC_CONTENT_FEEDBACK`, and
`results/train_rubric_content_audit.json`). The instruction-only task notes
are contrast4's, sent as identical requests and so served from its cache. One
ID-addressed revision follows: group duplicates, set importance (Essential 5
for the requested answer, deliverable or binding constraint; Important 3-4;
Optional 1-2; Pitfall 1-2 as an avoidance), rewrite unrequested demands as
conditional Optional checks, drop unsupported answer keys, add at most three
items. Deterministic floors, with n base items, p base Pitfalls and m final
items: m ≥ max(min(n, 3), ⌈0.75n⌉); Pitfalls ≥ max(⌈p/2⌉, 1 if n ≥ 4) and
≤ 40% of m; 1 ≤ Essential ≤ max(2, ⌈0.4m⌉); weights are clamped into the
category band. One retry carries the validator's reason; otherwise
agentic-tools is kept unchanged. Output is ordered by category. Only the
instruction, the base rubric and, on RaR, the reference enter generation.

Dev controls (600, zw-cz default judge, both orders): stored baseline 366,
agentic-tools upstream 356, contrast2 383, contrast4 390. The endpoint was
redeployed, so the frozen baseline rubrics are also re-judged in the same
session.

Rules, fixed before running:
- Dev criterion: official forward correct strictly above both the stored
  baseline (366) and the same-session baseline rejudge.
- Content gate on the identical 200 RaR UIDs, per domain, against agentic-tools
  on the same UIDs: (1) mean criteria ≥ 0.85× base; (2) r(count, reference
  length) ≥ base − 0.15 and longest-minus-shortest reference quartile gap
  ≥ 0.5× base; (3) Pitfall ≥ 15% of criteria and the share of questions with a
  Pitfall ≥ base; (4) questions with a lexical near-duplicate pair
  (Jaccard ≥ .5) ≤ 0.5× base; (5) Essential ≤ min(35%, base + 5 pp);
  (6) invalid-patch fallback ≤ 10%; (7) anchoring ≥ base − 3 pp and style
  ≤ base + 1 pp; and no hard-invariant violation.
- A full-train export needs both. The shared endpoint is reclaimed when it
  idles, so full-train *generation* may run speculatively while dev is judged;
  nothing is exported or delivered unless both gates pass.
- Holdout rule unchanged (Δ ≥ +0.037 over baseline and p < 0.05, now against
  both baselines; tested at α/3). 1 of 3 spent.

**Outcome (2026-12-13): no release, no spend.** Dev 371/600 against 366
stored and 368 re-judged in the same session (judge drift: net +2 on the
control, p=0.90), so the dev criterion passed; +15 over agentic-tools, −12
vs contrast2, −19 vs contrast4 (p=0.047). All gaps to baseline are far from
significant, so the holdout rule was not met. Content: (1)-(3), (5), (6) and
the invariants passed in both domains (7.73/8.59 criteria per question, a
Pitfall in every question), but (4) and (7) failed in both. Reading the
flagged rows: most lexical pairs are parallel sub-results (ΔG vs ΔH, N₂ vs
O₂ bond orders, two complexes' isomer counts) and most style hits are
clinical or physical senses of "presentation", "structure", "flow". That
explains the failure; it does not reverse it. The decision stands. A
speculative full-train generation was started and is not exported.

## Decisive points made Essential (`contrast6`, 2026-12-13): before evaluation

Chosen after reading contrast5's dev losses: judges counted satisfied items
on long checklists, a decisive error (invented facts presented as real) sat
in a low-weight Pitfall, and "If the response ..." rewrites did not stop
rewarding length because the judge marks absent content as unmet. Same base,
task notes, patch format, floors and retry as contrast5. Only the revision
prompt changes: decisive points (requested answer or deliverable, binding
format/length/audience/scope, not presenting invented facts as real, the
polished-but-wrong failure from the notes) must be Essential items phrased
as what the response does; length-rewarding unrequested items are dropped
or kept as Optional 1, never rewritten as conditionals; an explanation item
that only restates the answer is grouped with it.

Rules, fixed before running:
- Dev criterion: forward correct strictly above the stored baseline (366)
  and the contrast5-session rejudge (368). No new control: that session
  showed no drift.
- Content gate: contrast5's seven checks, except that (4) and (7) use
  refined measures defined now. (4′) A near-duplicate pair (content-token
  Jaccard ≥ .5) does not count when each item carries an identifier the other
  lacks: a number, a token containing a digit (O2, C2O4), a part label such
  as "(a)", or a rare token from the question or reference. Gate: questions
  with such a pair ≤ 0.5× agentic-tools. (7′) Style counts criteria that ask
  for concision, length, organisation, formatting, headings or bullets,
  readability, staying on topic or scope discipline (word-boundary phrase
  list in `scripts/report_contrast5.py`), not substrings such as "presentation"
  or "flow". Gate: ≤ agentic-tools + 1 pp, plus anchoring ≥ base − 3 pp.
  Both original measures are reported alongside. On the contrast5 pilot the
  refined measures give, base → contrast5, 3.0% → 1.0% (medicine) and
  8.0% → 3.0% (science) duplicates and no rise in style; they were written
  after seeing that pilot, so they are not used for contrast5's decision.
- If contrast6 passes both, it replaces contrast5 as the full-train
  candidate. The speculative contrast5 generation is paused while contrast6
  runs on the whole endpoint.
- Holdout rule unchanged. 1 of 3 spent.

**Outcome (2026-12-13): no release, no spend.** Dev 360/600: below both
baselines (62/68 and 56/63 on jointly answered cases) and 11 below contrast5
(41/51, p=0.35), so the dev criterion failed. Medicine passed every content
check; science failed (6) with 15% invalid-patch fallbacks, mostly patches
rejected for too many Essential items. Making decisive points Essential
lowered accuracy instead of raising it. The speculative contrast5 generation
was resumed afterwards, still unexported.

**User decision (2026-12-14): deliver contrast5 as the fifth train arm
anyway.** This overrides contrast5's registered content gate; it is not a
pass. The grounds are the reading above and the refined measures, which were
written after contrast5's pilot and so cannot count as a registered test.
`results/contrast5_zw_cz/summary.json` keeps the registered decision
(`release: false`). The export runs through `scripts/release_contrast5.py
--override-gate`, which writes the reason into the release receipt beside
`registered_gate_passed: false`. Nothing about RubricBench changes: dev
371/600 is not a demonstrated win over baseline, and no holdout was read.

## Audit-shaped rewrite (`contrast7`, 2026-12-14): before evaluation

Motivated by `rubric_judge_audit.md`, an RL-side audit of judged rubrics.
It finds that rubrics hard-code the reference (exact names, background
facts, mechanisms, every step), split one fact into several items, carry
near-synonymous style items, force the reference's answer when the
question's own data are inconsistent, are intolerant of equivalent forms
and sign conventions, and word Pitfalls so that merely mentioning an
alternative is penalized. Same base (agentic-tools), task notes and patch
format as contrast5; a new prompt asks for one core-answer Essential per
requested result naming its accepted answer set, the key evidence merged
into one Important, the key law or formula in one or two, at most one key
intermediate result (Important 2-4), at most two Optional items for
mechanism, background or format with at most one about style, and
Pitfalls only of the form "Avoids giving X as the final answer". When the
data are inconsistent the Essential item rewards finding that, and the
reference's value moves to a conditional Optional; contested questions
accept each defensible conclusion. A `data_issue` note is recorded.
Deterministic checks: at most 8 criteria; 1-3 Essential carrying ≥ 40% of
the positive weight; Pitfalls between 1 (when the base has one and ≥ 4
items, else 0) and 2; at most one generic style criterion; no criterion
that penalizes questioning the data, options or premise. One retry with
the reason, otherwise agentic-tools unchanged.

This moves toward fewer criteria, as the audit recommends. That trades
against the earlier concern about too few criteria, so adaptivity is gated.

Rules, fixed before running:
- Dev criterion: forward correct strictly above the stored baseline (366)
  and the contrast5-session rejudge (368).
- Content gate on the same 200 RaR UIDs, per domain, against agentic-tools
  on those UIDs: (1) mean Essential per question ≤ 1.6 (medicine) / 2.0
  (science) and mean Essential share of positive weight ≥ 0.50 / 0.45;
  (2) duplicates halved on the refined measure (4′); (3) generic style
  ≤ base + 1 pp (7′); (4) share of questions with a Pitfall ≥ base − 5 pp,
  and no criterion that penalizes questioning the data; (5) still adaptive:
  r(count, reference length) ≥ 0.15 and longest-minus-shortest quartile
  gap ≥ 0.5; (6) invalid-patch fallback ≤ 10%; (7) anchoring ≥ base − 5 pp;
  (8) no hard-invariant violation. Reported but not gated: mean criteria,
  Pitfall phrasing, and the `data_issue` notes, of which a sample is read.
- A full-train export needs both. The endpoint is reclaimed after an hour
  without requests, so full-train generation may start speculatively;
  nothing is exported unless both pass. A user override, as for contrast5,
  would be recorded as one.
- Holdout rule unchanged. 1 of 3 spent.

**Outcome (2026-12-14): release, no spend.** Dev 376/600 against 366 stored
and 368 re-judged (jointly answered 56/44, p=0.27; 54/43, p=0.31), so the
dev criterion passed; +20 over its agentic-tools base (59/38, p=0.042), +5
over contrast5, −7 vs contrast2 and −14 vs contrast4 (both n.s.). Every
content check passed in both domains: 4.71/5.66 criteria per question, 1.09/
1.92 Essential carrying 0.56/0.65 of the positive weight, a Pitfall in
99%/100% of questions with 89%/70% phrased as a wrong final answer, no
duplicates beyond 1%, no style rise, r(count, reference length) 0.30/0.17,
4%/3% fallbacks. The model flagged a data problem in 6/8 pilot questions
(missing options, an undescribed biopsy, a garbled reference, an
inconsistent redox stoichiometry). This is the first candidate in the family
to pass its registered gate; the lead over baseline is not significant and
the holdout rule is not met. Full-train generation and export started.

## If a later run does spend one

Record, before reading the result: which of the three this is, the exact
candidate and its dev numbers, why dev was not sufficient, and the command. Then
the result, whatever it is. A spend that is logged after the number is known is
not a spend, it is a rationalisation.
