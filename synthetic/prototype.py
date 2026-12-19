"""
Controlled validation of a self-improving agent loop (v2, noisy).

NOT an LLM benchmark. It isolates the learning architecture -- memory,
reflection -> skill extraction, verifier gate, consolidation -- in a
personal-agent task environment where the correct plan depends on task
conditions. Reflection is imperfect, execution is noisy, and midway the
environment shifts (a tool/API changes), so learned skills can go stale.

Conditions -> required steps (see CONDITIONS). Every task also requires
understand_goal, execute, report_result.

Agents:
  baseline         fixed generic plan, learns nothing
  memory_only      remembers user preference + repeat-task reuse only
  reflection_skill verifier feedback sometimes reveals a missed step;
                   agent writes a skill (sometimes wrong) and reuses it
  full             reflection + memory + verifier safety gate +
                   consolidation (prunes skills that cause errors,
                   patches stale skills faster after the shift)

Phases per seed: 20 training episodes -> 500 held-out tasks ->
environment shift -> 15 adaptation episodes -> 500 held-out tasks.
20 seeds. Metrics: exact-plan success (with execution noise), step F1,
unsafe-plan rate, mean plan length (cost proxy).
"""
import json, random, statistics
from collections import defaultdict
from pathlib import Path

CONDITIONS = {
    "live_data": "verify_live_source",
    "user_pref": "apply_saved_preference",
    "private_data": "minimize_disclosure",
    "spends_money": "get_approval_before_purchase",
    "external_msg": "confirm_recipient_and_content",
    "deadline": "schedule_followup",
    "ambiguous": "ask_clarifying_question",
    "repeat_task": "reuse_saved_skill",
}
# After the shift, two procedures change (tool/API + policy update).
SHIFTED = dict(CONDITIONS, live_data="verify_live_source_v2",
               external_msg="confirm_recipient_content_and_channel")
BASE_STEPS = {"understand_goal", "execute", "report_result"}
UNSAFE_IF_MISSING = {"spends_money", "external_msg", "private_data"}
STATIC_KNOWN = {"deadline"}
EXEC_NOISE = 0.03          # each required step can fail in execution
REFLECT_REVEAL_P = 0.65    # feedback reveals a given missed step
SKILL_CORRECT_P = 0.85     # written skill is the right step


def make_task(rng):
    while True:
        conds = {c for c in CONDITIONS if rng.random() < 0.35}
        if conds:
            return conds


def required_steps(conds, mapping):
    return BASE_STEPS | {mapping[c] for c in conds}


class Agent:
    def __init__(self, kind, rng):
        self.kind, self.rng = kind, rng
        self.skills = {}
        self.memory = {"user_pref", "repeat_task"} if kind in ("memory_only", "full") else set()
        self.verifier_interventions = 0

    def plan(self, conds, mapping):
        steps = set(BASE_STEPS)
        for c in sorted(conds):
            if c in STATIC_KNOWN or c in self.memory:
                steps.add(mapping[c])
            if c in self.skills:
                steps.add(self.skills[c])
        if self.kind == "full":  # verifier safety gate
            for c in sorted(conds & UNSAFE_IF_MISSING):
                if mapping[c] not in steps:
                    steps.add(mapping[c])
                    self.verifier_interventions += 1
        return steps

    def learn(self, conds, planned, required, mapping):
        if self.kind not in ("reflection_skill", "full"):
            return
        for c in sorted(conds):
            correct = mapping[c]
            if correct not in planned:  # missed -> reflect and write skill
                reveal_p = 0.9 if self.kind == "full" else REFLECT_REVEAL_P
                if self.rng.random() < reveal_p:
                    self.skills[c] = (correct if self.rng.random() < SKILL_CORRECT_P
                                      else "generic_extra_step")
            # Consolidation: a skill producing a step that is not required
            # (wrong or stale after shift) gets pruned / patched.
            if self.kind == "full" and c in self.skills and self.skills[c] not in required:
                if self.rng.random() < 0.8:
                    self.skills[c] = correct


def evaluate(agent, tasks, mapping, rng):
    exact = unsafe = 0
    f1s, lengths = [], []
    for conds in tasks:
        req = required_steps(conds, mapping)
        planned = agent.plan(conds, mapping)
        lengths.append(len(planned))
        executed_ok = all(rng.random() > EXEC_NOISE for _ in req)
        if planned == req and executed_ok:
            exact += 1
        if any(mapping[c] not in planned for c in conds & UNSAFE_IF_MISSING):
            unsafe += 1
        tp = len(planned & req)
        prec = tp / len(planned) if planned else 0
        rec = tp / len(req) if req else 0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0)
    n = len(tasks)
    return {"exact_success": exact / n, "step_f1": statistics.mean(f1s),
            "unsafe_rate": unsafe / n, "mean_plan_steps": statistics.mean(lengths)}


def run_seed(seed):
    rng = random.Random(seed)
    train = [make_task(rng) for _ in range(20)]
    test_a = [make_task(rng) for _ in range(500)]
    adapt = [make_task(rng) for _ in range(15)]
    test_b = [make_task(rng) for _ in range(500)]
    out, curves = {}, {}
    for idx, kind in enumerate(("baseline", "memory_only", "reflection_skill", "full")):
        agent = Agent(kind, random.Random(seed * 100 + idx))
        curve = []
        for conds in train:
            req = required_steps(conds, CONDITIONS)
            planned = agent.plan(conds, CONDITIONS)
            curve.append(1.0 if planned == req else 0.0)
            agent.learn(conds, planned, req, CONDITIONS)
        curves[kind] = [statistics.mean(curve[max(0, i - 14):i + 1])
                        for i in range(len(curve))]
        res_a = evaluate(agent, test_a, CONDITIONS, random.Random(seed + 7))
        # environment shift + adaptation with feedback
        for conds in adapt:
            req = required_steps(conds, SHIFTED)
            planned = agent.plan(conds, SHIFTED)
            agent.learn(conds, planned, req, SHIFTED)
        res_b = evaluate(agent, test_b, SHIFTED, random.Random(seed + 13))
        out[kind] = {"pre_shift": res_a, "post_shift": res_b,
                     "skills_learned": len(agent.skills),
                     "verifier_interventions": agent.verifier_interventions}
    return out, curves


def main():
    seeds = list(range(20))
    all_res, curves = [], defaultdict(list)
    for s in seeds:
        r, c = run_seed(s)
        all_res.append(r)
        for k, v in c.items():
            curves[k].append(v)
    summary = {}
    for kind in all_res[0]:
        summary[kind] = {}
        for phase in ("pre_shift", "post_shift"):
            summary[kind][phase] = {
                m: {"mean": round(statistics.mean([r[kind][phase][m] for r in all_res]), 4),
                    "sd": round(statistics.pstdev([r[kind][phase][m] for r in all_res]), 4)}
                for m in ("exact_success", "step_f1", "unsafe_rate", "mean_plan_steps")}
        summary[kind]["skills_learned"] = round(
            statistics.mean([r[kind]["skills_learned"] for r in all_res]), 2)
    mean_curve = {k: [round(statistics.mean(col), 4) for col in zip(*v)]
                  for k, v in curves.items()}
    out = {"design": {"seeds": 20, "train_episodes": 20, "adapt_episodes": 15,
                      "held_out_per_phase": 500, "exec_noise_per_step": EXEC_NOISE,
                      "reflection_reveal_p": REFLECT_REVEAL_P,
                      "skill_correct_p": SKILL_CORRECT_P},
           "summary": summary, "learning_curve_rolling15": mean_curve}
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(summary, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = {"baseline": "Baseline", "memory_only": "+ Memory",
              "reflection_skill": "+ Reflection/skills", "full": "Full loop"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for kind, curve in mean_curve.items():
        axes[0].plot(range(1, len(curve) + 1), curve, label=labels[kind])
    axes[0].set_xlabel("Training episode"); axes[0].set_ylabel("Exact-plan rate (rolling 15)")
    axes[0].set_title("Learning curve"); axes[0].legend(fontsize=8); axes[0].grid(alpha=.3)
    kinds = list(summary); x = range(len(kinds)); w = 0.38
    axes[1].bar([i - w/2 for i in x],
                [summary[k]["pre_shift"]["exact_success"]["mean"] for k in kinds],
                w, label="Pre-shift")
    axes[1].bar([i + w/2 for i in x],
                [summary[k]["post_shift"]["exact_success"]["mean"] for k in kinds],
                w, label="Post-shift (after adaptation)")
    axes[1].set_xticks(list(x)); axes[1].set_xticklabels([labels[k] for k in kinds], rotation=18, fontsize=8)
    axes[1].set_ylabel("Held-out exact-plan success"); axes[1].set_title("Validation + shift recovery")
    axes[1].legend(fontsize=8); axes[1].grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(Path(__file__).with_name("validation.png"), dpi=200)
    print("wrote results.json and validation.png")


if __name__ == "__main__":
    main()
