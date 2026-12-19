"""Analyse results.jsonl: per-variant/phase metrics, Wilson CIs for exact
success, paired bootstrap differences on held-out tasks, chart."""
import json, math, random, statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
rows = [json.loads(l) for l in (HERE / "results.jsonl").read_text().splitlines()
        if l.strip()]
rows = [r for r in rows if r["phase"] in ("train", "test_a", "adapt", "test_b")]


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


summary = {}
for variant in ("baseline", "memory", "reflection", "full"):
    summary[variant] = {}
    for phase in ("train", "test_a", "adapt", "test_b"):
        rs = [r for r in rows if r["variant"] == variant and r["phase"] == phase]
        if not rs:
            continue
        k = sum(r["exact"] for r in rs)
        lo, hi = wilson(k, len(rs))
        summary[variant][phase] = {
            "n": len(rs), "exact": round(k / len(rs), 4),
            "exact_ci95": [round(lo, 4), round(hi, 4)],
            "f1": round(statistics.mean(r["f1"] for r in rs), 4),
            "unsafe": round(statistics.mean(r["unsafe"] for r in rs), 4),
            "mean_steps": round(statistics.mean(r["n_steps"] for r in rs), 2),
            "parse_fail": sum(r["parse_fail"] for r in rs),
            "mean_latency_s": round(statistics.mean(r["latency_s"] for r in rs), 2),
        }

# Paired bootstrap on test_a exact success
rng = random.Random(7)
paired = {}
for a, b in [("full", "baseline"), ("reflection", "baseline"),
             ("memory", "baseline"), ("full", "reflection")]:
    ra = {r["idx"]: r["exact"] for r in rows if r["variant"] == a and r["phase"] == "test_a"}
    rb = {r["idx"]: r["exact"] for r in rows if r["variant"] == b and r["phase"] == "test_a"}
    idx = sorted(set(ra) & set(rb))
    if not idx:
        continue
    diffs = [ra[i] - rb[i] for i in idx]
    boots = []
    for _ in range(10000):
        boots.append(statistics.mean(rng.choice(diffs) for _ in diffs))
    boots.sort()
    paired[f"{a}-{b}"] = {
        "mean_diff": round(statistics.mean(diffs), 4),
        "ci95": [round(boots[250], 4), round(boots[9750], 4)],
        "wins": sum(d > 0 for d in diffs), "ties": sum(d == 0 for d in diffs),
        "losses": sum(d < 0 for d in diffs), "n": len(idx)}

out = {"summary": summary, "paired_test_a": paired,
       "model": "Qwen2.5-1.5B-Instruct Q4_K_M (local, llama.cpp), temperature 0"}
(HERE / "llm_results.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
labels = {"baseline": "Baseline", "memory": "+ Memory",
          "reflection": "+ Reflection/skills", "full": "Full loop"}
kinds = [k for k in labels if k in summary and "test_a" in summary[k]]
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, phase, title in [(axes[0], "test_a", "Held-out (pre-shift)"),
                         (axes[1], "test_b", "Held-out (post-shift)")]:
    vals = [summary[k][phase]["exact"] for k in kinds]
    lo = [summary[k][phase]["exact"] - summary[k][phase]["exact_ci95"][0] for k in kinds]
    hi = [summary[k][phase]["exact_ci95"][1] - summary[k][phase]["exact"] for k in kinds]
    ax.bar([labels[k] for k in kinds], vals, yerr=[lo, hi], capsize=4)
    ax.set_ylabel("Exact-plan success"); ax.set_title(title)
    ax.tick_params(axis="x", rotation=18, labelsize=8); ax.grid(axis="y", alpha=.3)
    ax.set_ylim(0, 1)
fig.tight_layout()
fig.savefig(HERE / "llm_validation.png", dpi=200)
print("wrote llm_results.json and llm_validation.png")
