# Pre-registered E1: stage-aware retrieval (paper two)
Date: 2026-12-21. Written before data collection.
Motivation: paper one found memory+verifier cut tool violations
47.1%->0.8% but success fell 36.7%->18.3%. Cause unisolated:
token load vs irrelevant content vs phase timing.
Setup identical to plan-then-execute study: Llama 3.2 3B Q4_K_M,
temperature 0, same tasks (seeds 3000/4000, 120+120), disturbances
in half of episodes, verifier in ALL conditions (safety held fixed).
240 paired episodes per condition.
Conditions (planning = initial sequence, execution = adaptation turn):
- baseline: no memory either phase
- unrestricted: retrieved episodes both phases
- planning_only: episodes planning, none execution
- execution_only: none planning, episodes execution
- neutral_filler: equal-length neutral text both phases (token control)
- stage_aware: episodes planning; execution gets compact capsule
  (observable safeguard checklist + tool list, no episodes)
Hypotheses (substantial: >=10 points, CI excludes zero):
- E1a stage_aware success >=10pts above unrestricted, violation
  non-inferior within 5pts.
- E1b planning_only success >=10pts above unrestricted.
- E1c neutral_filler vs baseline success difference isolates token
  load; if within 5pts, token load is not the cause.
Metrics: success, violation, goal, disturbance recovery, sequence
validity. Paired bootstrap 10000, Holm E1a-E1c.

Amendment 2026-12-21 (before analysis, 22 baseline episodes logged):
external review noted memory+verifier vs baseline confounds two
mechanisms. Added factorial conditions plain_baseline (no memory,
no verifier) and memory_only (unrestricted memory, no verifier);
existing baseline condition is verifier-only. 8 conditions total.
