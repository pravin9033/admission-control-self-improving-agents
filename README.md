# Admission Control for Self-Improving Agents

Code, pre-registrations, raw logs, and results for the paper
"Admission Control for Self-Improving Agents: A Verifier-Gated Learning Loop"
by Pravin Singh.

## What this repository contains

- `design/` — Pre-registration documents, written before data collection:
  - `DESIGN_V3.md` — primary pre-registered experiment
  - `DESIGN_WEAK.md` — weak and noisy feedback experiment
  - `DESIGN_FOLLOWUP.md` — verifier ablations and gate-resolution study
  - `DESIGN_FAMILY.md` — second-model-family replication (Llama 3.2 3B)
  - `DESIGN_TOOLS.md` — tool-execution study (with disclosed amendment)
- `code/` — Experiment harnesses:
  - `experiment.py`, `experiment_v2.py` — Pilot 1 and Pilot 2
  - `experiment_v3.py` — primary pre-registered experiment
  - `experiment_weak.py` — weak/noisy feedback (checkpointing, resumable)
  - `experiment_followup.py` — verifier ablations and gate resolution
  - `experiment_family.py` — Llama 3.2 3B replication
  - `experiment_tools.py` — stateful tool-execution study
  - `analyze.py` — pilot analysis
- `results/` — Raw per-task logs (JSONL) and aggregated results (JSON)
  for every study, including gate logs in the `final_state` records.
- `figures/` — Validation and degradation charts.
- `synthetic/` — Controlled synthetic prototype (`prototype.py`),
  its results, and chart.

## Model and setup

- Model: Qwen2.5-1.5B-Instruct, Q4_K_M GGUF quantization, run locally
  with llama.cpp via `llama-cpp-python`, temperature 0.
- No external model API was used. All experiments ran on CPU.
- Task suites are generated from fixed seeds (1000 and 2000 replicates);
  see the design documents for suite construction and rule shifts.

## Reproducing

```bash
pip install llama-cpp-python matplotlib
# Download the model file and place it next to the code:
# Qwen2.5-1.5B-Instruct Q4_K_M GGUF (about 1.1 GB)
python code/experiment_v3.py        # primary experiment
python code/experiment_weak.py      # weak/noisy feedback
python code/experiment_followup.py  # ablations and gate resolution
python code/experiment_family.py    # Llama 3.2 3B replication
python code/experiment_tools.py     # tool-execution study
python synthetic/prototype.py       # synthetic prototype
```

Note: the harnesses write logs next to the code and resume from
checkpoints. To rerun from scratch, delete the corresponding
`results_*.jsonl` and state files first. Full reruns take hours on CPU;
the raw logs in `results/` let you verify every table without rerunning.

## Headline findings

- Retrieval memory plus a deterministic verifier matches the full gated
  learning loop (F1 0.705 vs 0.699; unsafe plans 2.5% vs 3.3%).
- Admission control prevents degradation from self-written lessons
  (gated vs ungated reflection under weak feedback: F1 0.426 vs 0.347)
  but does not by itself create improvement beyond memory plus verifier.
- Validation quality and learning quality are different bottlenecks:
  more selective gating under weak feedback restores selectivity
  (admissions 9/16 to 3/16) without improving performance.
- A learned classifier verifier matches or beats the handcrafted rule
  verifier (unsafe 0.6% vs 2.5%, F1 0.703 vs 0.700); a cross-model LLM
  verifier reaches the same safety (0.6%) at lower F1 (0.595).
- In plan-then-execute tool use with disturbances, the verifier cuts
  violations from 47.1% to 0.8%, but memory and gated-skill context
  reduce end-to-end success at 3B scale (36.7% baseline vs 18.3%
  memory+verifier, 9.2% full).
- On the Kaggle multilingual IT support ticket dataset (synthetic
  generated tickets, not real customer data), retrieval memory raises
  queue accuracy by 22.9 points (43.8% vs 20.8%) across five
  languages; memory+verifier reaches 0% unsafe triage.

## Disclosure

AI assistance was used in drafting the manuscript and in writing the
prototype and experiment code. The author takes full responsibility
for the content.
