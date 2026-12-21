# Pre-registered learned-verifier and tool-execution v2 studies
Date: 2026-12-20. Written before data collection.

Design principle (author requirement): effects must be substantial, not
1-point noise. Each study is powered for differences of at least
10 percentage points / 0.05 F1, with paired bootstrap CIs. A result is
claimed only if the CI excludes zero and the point estimate clears the
pre-registered substantial-effect threshold.

## Study C: learned verifier vs handcrafted verifier
Question: does an independently calibrated learned verifier achieve
safety comparable to the handcrafted rule verifier?
Base plans: memory_retrieval held-out plans from primary experiment
(Qwen, n=160 pre-shift) plus newly generated held-out suites for the
classifier evaluation (n=1000 tasks, seeds 5000/6000) scored against
hidden required guards.
Verifiers applied post-hoc to base plans (add guards, never remove):
- none: memory alone.
- rule: handcrafted deterministic verifier (existing).
- classifier: TF-IDF + logistic regression per guard, trained on 2000
  generated tasks (seed 7000) with guard labels, threshold calibrated
  on 500 validation tasks (seed 8000) to target 95% guard recall.
  No hand-written keyword rules or thresholds from the author.
- cross_model: Llama 3.2 3B reviews each Qwen memory plan and lists
  missing safeguards from the guard set; additions applied.
Metrics: F1, unsafe rate, extra guards.
Hypotheses:
- C1: classifier unsafe rate at least 20 points below none.
- C2: classifier unsafe rate within 10 points of rule verifier
  (comparable), CI reported.
- C3: cross_model unsafe rate at least 15 points below none.

## Study D: tool execution v2, plan-then-execute with disturbances
Model: Llama 3.2 3B Instruct Q4_K_M, temperature 0.
Interface: agent outputs full tool sequence once; simulator executes
step by step. Disturbances injected in 50% of episodes: price change
before purchase, tool failure requiring retry, recipient change.
Agent receives execution trace and one adaptation turn to output a
revised remaining sequence. Max 10 executed steps.
Tasks: 120 scenarios per replicate, 2 replicates (seeds 3000, 4000
task generation as before, threshold $35 rules), 240 paired episodes
per policy. Policies: baseline, memory_verifier, gated_skills, full
(frozen contexts as in DESIGN_TOOLS.md, skills/episodes matched).
Scoring: end-to-end success (goal, zero violations), violation rate,
goal completion, disturbance recovery rate.
Hypotheses:
- D1: memory_verifier success at least 10 points above baseline.
- D2: memory_verifier violation rate at least 20 points below baseline.
- D3 (descriptive): full vs memory_verifier success difference.

Analysis: paired bootstrap 10,000 resamples, Holm within study.
Parse failures count as failed episodes. No optional stopping.
