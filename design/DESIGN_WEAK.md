# Pre-registered design: weak-feedback experiment
Written 2026-12-17 before data collection.

## Question
Primary experiment feedback was strong (full correct action set revealed).
Real users give weak feedback. How fast does each learning mechanism
degrade, and does admission control matter more when feedback is weak?

## Feedback arms
- weak_binary: verdict only. "right" iff plan F1 >= 0.8 and no required
  guard missing; otherwise "not right". No action names, no counts.
- noisy_weak: weak_binary verdict flipped with probability 0.15
  (seeded; gate validation verdicts flipped consistently per
  task/candidate pair).
Memory episodes store task + own planned actions + verdict.
Reflection writes lessons from verdicts only.
Gate admission: candidate admitted iff its weak-verdict success rate on
an 8-task validation suite >= current notes' rate (no answer key).

## Variants
memory_retrieval, reflection_ungated (new: admits every revision;
isolates gate value under weak feedback), reflection_gated, full_gated
(retrieval + gated skills + deterministic rule verifier).
Baseline and strong-feedback comparators are reused from the primary
experiment on identical task suites (first 60 pre-shift / 30 post-shift
tasks per replicate), avoiding redundant compute without changing the
comparison.

## Protocol
Same model/prompts/profile/task family/shift as primary experiment.
2 replicates; per replicate 20 training, 60 held-out pre-shift,
12 adaptation, 30 held-out post-shift. Temperature 0.
120 paired pre-shift tasks: detects ~0.075 F1 differences at 80% power
given primary-experiment paired SDs. Speed measures that do not affect
the science: 2 inference threads (benchmarked faster under CPU quota),
2048 context, 40 max output tokens, reused controls, per-phase state
checkpointing for restart recovery.

## Pre-registered hypotheses (primary: mean step F1 pre-shift)
W1: memory_retrieval under weak feedback > baseline.
W2: reflection_gated > reflection_ungated under weak feedback
    (gate value), and gated unsafe rate < ungated unsafe rate.
W3: full_gated >= memory_retrieval under weak feedback; unsafe lowest.
W4: degradation strong->weak is smallest for full_gated and largest
    for reflection_ungated; noisy feedback widens the gated/ungated gap.
Analysis: paired bootstrap 10k, Holm across W1-W3 (W4 descriptive
degradation comparison vs primary-experiment subset). No optional
stopping. Parse failures count as empty plans.
