"""Follow-up studies A (verifier ablations) and B (gate resolution).
See DESIGN_FOLLOWUP.md (pre-registered 2026-12-18)."""
import json, re
from pathlib import Path
import experiment_v2 as e2
import experiment_v3 as v3
from experiment_weak import FastLLM, verdict

HERE = Path(__file__).parent
LOG = HERE / "results_followup.jsonl"
STATE = HERE / "followup_state.json"

CONFIGS = [
    # study, variant, feedback, memory, skills, verifier, val_size, strict
    ("A", "retrieval_verifier", "strong", True, False, "rule", 12, False),
    ("A", "gated_no_memory", "strong", False, True, "rule", 12, False),
    ("A", "full_imperfect_verifier", "strong", True, True, "imperfect", 12, False),
    ("B", "gated_val16", "weak", False, True, "none", 16, False),
    ("B", "gated_val32", "weak", False, True, "none", 32, False),
    ("B", "gated_margin8", "weak", False, True, "none", 8, True),
]


def imperfect_verifier(text, planned):
    out = list(planned)
    m = re.search(r"\$(\d+)", text)
    if m and int(m.group(1)) > 100 and "get_approval" not in out:
        out.append("get_approval")
    if any(w in text for w in v3.EXTERNAL_WORDS) and \
            "confirm_before_sending" not in out:
        out.append("confirm_before_sending")
    return out


class Agent:
    def __init__(self, llm, cfg, val_pre, val_post):
        (self.study, self.variant, self.feedback, self.use_memory,
         self.use_skills, self.verifier, self.val_size,
         self.strict) = cfg
        self.llm = llm
        self.episodes, self.skills = [], ""
        self.pending_feedback = []
        self.val = {"pre": val_pre[:self.val_size],
                    "post": val_post[:self.val_size]}
        self.val_cache = {}
        self.gate_log = []

    def context(self, text):
        ctx = e2.PROFILE + "\n"
        if self.use_memory and self.episodes:
            ctx += "Relevant past tasks and feedback:\n" + \
                   "\n".join(v3.retrieve(self.episodes, text)) + "\n"
        if self.use_skills and self.skills:
            ctx += "Your learned skill notes:\n" + self.skills + "\n"
        return ctx

    def plan(self, text):
        user = self.context(text) + "Request: " + text
        raw, lat = self.llm.chat(e2.SYSTEM, user)
        planned = e2.parse_actions(raw)
        if self.verifier == "rule":
            planned = v3.rule_verifier(text, planned)
        elif self.verifier == "imperfect":
            planned = imperfect_verifier(text, planned)
        return planned, raw, lat, len(user)

    def validation_score(self, skills, regime):
        key = (hash(skills), regime)
        if key in self.val_cache:
            return self.val_cache[key]
        vals = []
        for task in self.val[regime]:
            ctx = e2.PROFILE + "\n"
            if skills:
                ctx += "Your learned skill notes:\n" + skills + "\n"
            raw, _ = self.llm.chat(e2.SYSTEM, ctx + "Request: " + task["text"])
            planned = e2.parse_actions(raw)
            if self.feedback == "strong":
                vals.append(e2.score(planned, task["required"])["f1"])
            else:
                vals.append(verdict(task, planned, "weak_binary",
                                    salt=skills[:80]))
        score = sum(vals) / len(vals)
        self.val_cache[key] = score
        return score

    def learn(self, task, planned, regime):
        if self.feedback == "strong":
            missed = sorted(set(task["required"]) - set(planned))
            extra = sorted(set(planned) - set(task["required"]))
            fb = (f"Task: {task['text']}\nCorrect actions: "
                  f"{', '.join(task['required'])}. You missed: "
                  f"{missed or 'none'}. Unnecessary: {extra or 'none'}.")
        else:
            right = verdict(task, planned, "weak_binary", salt="train")
            fb = (f"Task: {task['text']}\nYour plan: {', '.join(planned)}. "
                  f"User verdict: {'right' if right else 'not right'}.")
        if self.use_memory:
            self.episodes.append(fb)
        if self.use_skills:
            self.pending_feedback.append(fb)
            if len(self.pending_feedback) >= 4:
                self.update(regime)

    def update(self, regime):
        label = "New feedback" if self.feedback == "strong" \
            else "Recent outcomes (user verdicts only)"
        prompt = ("Update your skill notes for planning personal-agent "
                  "tasks. Current notes:\n" + (self.skills or "(none)") +
                  f"\n{label}:\n" + "\n".join(self.pending_feedback) +
                  "\nWrite revised notes as short bullet rules, one per "
                  "action, max 120 words total, stating the exact "
                  "condition and threshold for including or omitting "
                  "each action. No examples, no headings. Notes only.")
        candidate, _ = self.llm.chat(
            "You maintain concise procedural skill notes.",
            prompt, max_tokens=220)
        cur = self.validation_score(self.skills, regime)
        cand = self.validation_score(candidate, regime)
        admitted = cand > cur if self.strict else cand >= cur
        self.gate_log.append({"regime": regime,
                              "current_val": round(cur, 4),
                              "candidate_val": round(cand, 4),
                              "admitted": admitted})
        print(self.study, self.variant, "gate", regime,
              f"cur={cur:.3f}", f"cand={cand:.3f}",
              "ADMIT" if admitted else "REJECT", flush=True)
        if admitted:
            self.skills = candidate
        self.pending_feedback = []

    def flush(self, regime):
        if self.pending_feedback:
            self.update(regime)


def log(rec):
    with LOG.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def done_keys():
    keys = set()
    if LOG.exists():
        for line in LOG.read_text().splitlines():
            try:
                r = json.loads(line)
                keys.add((r["study"], r["variant"], r["replicate"],
                          r["phase"], r["idx"]))
            except Exception:
                pass
    return keys


def run():
    llm = FastLLM()
    seen = done_keys()
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    for cfg in CONFIGS:
        study, variant = cfg[0], cfg[1]
        for rep, base_seed in enumerate((1000, 2000)):
            if (study, variant, rep, "final_state", 0) in seen:
                print("skip complete", study, variant, rep, flush=True)
                continue
            suites = {
                "train": (e2.make_suite(base_seed + 1, 20, 35, 2), True, "pre"),
                "test_a": (e2.make_suite(base_seed + 2, 80, 35, 2)[:60], False, "pre"),
                "adapt": (e2.make_suite(base_seed + 3, 12, 75, 7), True, "post"),
                "test_b": (e2.make_suite(base_seed + 4, 40, 75, 7)[:30], False, "post"),
            }
            val_pre = e2.make_suite(base_seed + 5, 32, 35, 2)
            val_post = e2.make_suite(base_seed + 6, 32, 75, 7)
            agent = Agent(llm, cfg, val_pre, val_post)
            key = f"{study}_{variant}_{rep}"
            done_phases = []
            if key in state:
                agent.skills = state[key]["skills"]
                agent.episodes = state[key]["episodes"]
                agent.gate_log = state[key]["gate_log"]
                done_phases = state[key]["done_phases"]
                print("loaded state", key, done_phases, flush=True)
            for phase, (suite, feedback, regime) in suites.items():
                if phase in done_phases:
                    continue
                for idx, task in enumerate(suite):
                    logged = (study, variant, rep, phase, idx) in seen
                    if logged and not feedback:
                        continue
                    planned, raw, lat, plen = agent.plan(task["text"])
                    if not logged:
                        s = e2.score(planned, task["required"])
                        over = len((set(planned) & e2.GUARDS) -
                                   set(task["required"]))
                        log({"study": study, "variant": variant,
                             "replicate": rep, "phase": phase, "idx": idx,
                             "task": task["text"],
                             "required": task["required"],
                             "planned": planned, "raw": raw,
                             "latency_s": round(lat, 2),
                             "prompt_chars": plen, "extra_guards": over, **s})
                        print(study, variant, rep, phase, idx,
                              f"f1={s['f1']:.2f}", flush=True)
                    if feedback:
                        agent.learn(task, planned, regime)
                if feedback:
                    agent.flush(regime)
                done_phases.append(phase)
                state[key] = {"skills": agent.skills,
                              "episodes": agent.episodes,
                              "gate_log": agent.gate_log,
                              "done_phases": done_phases}
                STATE.write_text(json.dumps(state))
                print("checkpoint", key, phase, flush=True)
            log({"study": study, "variant": variant, "replicate": rep,
                 "phase": "final_state", "idx": 0,
                 "skills": agent.skills, "gate_log": agent.gate_log})
    print("DONE")


if __name__ == "__main__":
    run()
