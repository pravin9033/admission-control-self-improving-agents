# Pre-registered design: real-LLM validation v3
Written 2026-12-17, before any v3 data collection. Deviations will be
reported as deviations, not silently absorbed.

## Why v3 exists: flaws in v1/v2 identified on review
1. **Confound:** in v1/v2 only memory/full received the user profile card;
   baseline/reflection did not. Variant differences therefore mixed
   profile access with learning mechanism. v3: every variant receives
   the identical profile.
2. **The paper's central mechanism was never tested.** The thesis is
   *verifier-gated admission* of learned changes, but v1/v2 reflection
   admitted every self-written skill update unconditionally, and the
   "full" verifier was a same-model LLM pass at plan time. v3 tests
   gated admission directly, and replaces the LLM verifier with a
   deterministic rule-based guardrail (observable cues only).
3. **Underpowered.** Paired F1 difference SDs in v2 were 0.23-0.30.
   At n=40, only effects >= ~0.11-0.13 were detectable at 80% power.
   v3 uses 2 independent replicates (different train/test/adapt seeds)
   x 80 pre-shift held-out tasks = 160 paired tasks, detecting
   ~0.065-0.08 F1 differences at 80% power.
4. **No seed variance.** One run per variant at temperature 0. v3's two
   replicates give a first estimate of between-suite variance; results
   are reported per replicate and pooled.
5. **Memory cost unmeasured as a design variable.** Full-history memory
   grows context without bound. v3 adds retrieval memory (top-5 episodes
   by token overlap) and logs prompt length as a cost metric.

## Variants (all receive identical profile + action definitions)
- baseline: no retention between tasks.
- memory_full: profile + full raw history of training feedback.
- memory_retrieval: profile + top-5 retrieved past episodes.
- reflection_gated: skill notes updated in batches of 4 feedback
  episodes; a candidate revision is admitted only if its mean F1 on a
  fixed 12-task validation suite (disjoint from train/test) is >= the
  current notes' validation F1. Rejected candidates are logged.
- full_gated: retrieval memory + gated skill notes + deterministic
  rule verifier at plan time (adds get_approval if parsed amount > $50,
  confirm_before_sending if an external recipient is named,
  minimize_disclosure if private-data keywords appear; never removes
  actions; uses only observable text, never hidden labels/thresholds).

Historical comparison: v2 reflection (ungated) and v2 full (LLM
verifier) on the same task family.

## Protocol per replicate
20 training episodes with feedback (correct action set revealed) ->
80 held-out pre-shift tasks -> rule shift ($35->$75 approval threshold,
48h->7d follow-up window) -> 12 adaptation episodes with feedback ->
40 held-out post-shift tasks. Temperature 0. Model identical to
v1/v2: Qwen2.5-1.5B-Instruct Q4_K_M, local llama.cpp.
Validation suite for gating: 12 tasks, fixed seed per replicate,
generated under pre-shift rules; after the shift, gating validation
uses a 12-task post-shift suite (the gate must track the world).

## Pre-registered hypotheses (primary metric: mean step F1, pre-shift)
H1: memory_full > baseline (replication of v1/v2).
H2: memory_retrieval >= memory_full - 0.03 (non-inferiority) at lower
    prompt cost.
H3: reflection_gated > v2 ungated reflection effect and > baseline;
    specifically, gating prevents the guard-pruning failure
    (unsafe rate lower than v2 reflection's 62.5%).
H4: full_gated >= memory_retrieval (rule verifier does not reproduce
    the LLM verifier's over-pruning harm) and unsafe rate lowest or
    near-lowest among learning variants.
Secondary: exact-plan success (Wilson CIs), unsafe rate, over-caution
rate (extra guard actions), mean plan length, latency, prompt chars,
gate admission/rejection counts, post-shift F1 (adaptation).

## Analysis plan
Paired bootstrap (10,000 resamples) on per-task F1 differences pooled
across replicates, plus per-replicate means. Holm correction across
the four primary comparisons. No optional stopping: all variants and
replicates run to completion regardless of interim results. Parse
failures count as empty plans (F1 0), never excluded.

## Known limitations carried forward (not fixed by v3)
Single small quantized model; template-generated tasks; feedback
reveals the full correct set (stronger than real user feedback);
temperature 0. Weak-feedback and larger-model arms are separate
future experiments, not post-hoc additions to v3.
