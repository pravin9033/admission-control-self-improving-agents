# Pre-registered follow-up studies: verifier ablations and gate resolution
Date: 2026-12-18. Written before data collection. Motivated by external review.

## Study A: verifier ablations (strong feedback, primary-experiment conditions)
Question: how much of the full gated loop gain is skill admission vs the
handcrafted deterministic verifier vs retrieval memory?
New variants (all else identical to primary experiment; same suites, seeds,
model Qwen2.5-1.5B-Instruct Q4_K_M, temperature 0, 12-task F1 gate):
- retrieval_verifier: retrieval memory + rule verifier, no skill notes.
- gated_no_memory: gated skill notes + rule verifier, no retrieval memory.
- full_imperfect_verifier: retrieval + gated skills + degraded verifier
  (approval threshold $100 instead of $50; no private-data rule).
Comparators reused from primary experiment on identical suites, first 60
pre-shift / 30 post-shift tasks per replicate: baseline, memory_retrieval,
reflection_gated, full_gated.
2 replicates; 20 train, 60 held-out pre (120 paired), 12 adapt, 30 post.
Hypotheses:
- A1: retrieval_verifier unsafe rate approx full_gated unsafe rate
  (verifier, not admission, drives safety).
- A2: full_gated F1 > retrieval_verifier F1 (gated skills add correctness
  beyond verifier+memory).
- A3: gated_no_memory F1 < full_gated F1 (memory contributes within loop).
- A4 (descriptive): imperfect verifier degrades unsafe rate vs full_gated.

## Study B: gate resolution under weak binary feedback
Question: does a higher-resolution validation signal restore gate
selectivity and performance under weak feedback?
Variants (weak binary verdicts as in DESIGN_WEAK.md; reflection only):
- gated_val16: 16-task weak-verdict validation suite, admit if cand >= cur.
- gated_val32: 32-task suite, admit if cand >= cur.
- gated_margin8: 8-task suite, admit only if cand > cur (strict margin;
  ties defer/reject instead of admit).
Comparator reused: weak reflection_gated (8-task, admit on tie) and
reflection_ungated, identical suites, 60 pre / 30 post per replicate.
Validation suites nested: first 8/16/32 of a 32-task suite per regime.
Hypotheses:
- B1: admission rate decreases with validation size and under strict margin.
- B2: gated_val32 and/or gated_margin8 F1 > weak gated_val8 F1.
- B3 (descriptive): unsafe rates; post-shift recovery.

## Analysis
Paired bootstrap 10,000 resamples on pre-shift F1; Holm across A1-A3
(A1 tested as unsafe-rate difference) and B2 contrasts. No optional
stopping. Parse failures count as empty plans. Report failed hypotheses.
