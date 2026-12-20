# Pre-registered second-model-family replication
Date: 2026-12-18. Written before data collection.

Question: do the boundary findings replicate on a different model family?
Model: Llama-3.2-3B-Instruct Q4_K_M GGUF, llama.cpp, temperature 0.
Identical suites, seeds, prompts, profile, rule shift as primary and
weak-feedback experiments. 2 replicates; 20 train, 60 held-out pre-shift
(120 paired), 12 adapt, 30 held-out post-shift.

Variants:
- Strong feedback: baseline, memory_retrieval, reflection_gated,
  full_gated, retrieval_verifier.
- Weak binary feedback: reflection_ungated, reflection_gated.

Hypotheses:
- F1: memory_retrieval > baseline (strong).
- F2: retrieval_verifier approx full_gated in F1 and unsafe rate
  (memory+verifier explains full-loop gain), paired difference CI
  reported; equivalence claimed only if CI within +-0.03 F1.
- F3: weak reflection_gated > weak reflection_ungated.
- F4 (descriptive): full_gated unsafe rate vs baseline; degradation
  strong to weak for reflection_gated.

Analysis: paired bootstrap 10,000 resamples, Holm across F1-F3.
No optional stopping. Parse failures count as empty plans.
