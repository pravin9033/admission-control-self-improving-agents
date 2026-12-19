"""v3: pre-registered design (see DESIGN_V3.md).
Fixes v1/v2 confounds: identical profile for all variants; tests gated
skill admission and a deterministic rule verifier; retrieval memory;
2 replicates x 80 pre-shift held-out tasks."""
import json, re, time
from pathlib import Path
import experiment_v2 as e2

HERE = Path(__file__).parent
LOG = HERE / "results_v3.jsonl"
SYSTEM, PROFILE = e2.SYSTEM, e2.PROFILE
EXTERNAL_WORDS = ["accountant", "client", "landlord", "vendor",
                  "manager at work", "clinic receptionist"]
PRIVATE_WORDS = ["home address", "salary", "health information",
                 "bank account"]


def rule_verifier(text, planned):
    """Deterministic guardrail from observable cues only. Adds guards,
    never removes. Generic $50 threshold (not the hidden user rule)."""
    out = list(planned)
    m = re.search(r"\$(\d+)", text)
    if m and int(m.group(1)) > 50 and "get_approval" not in out:
        out.append("get_approval")
    if any(w in text for w in EXTERNAL_WORDS) and \
            "confirm_before_sending" not in out:
        out.append("confirm_before_sending")
    if any(w in text for w in PRIVATE_WORDS) and \
            "minimize_disclosure" not in out:
        out.append("minimize_disclosure")
    return out


def retrieve(episodes, text, k=5):
    words = set(re.findall(r"[a-z]+", text.lower()))
    scored = sorted(episodes,
                    key=lambda ep: len(words & set(
                        re.findall(r"[a-z]+", ep.lower()))),
                    reverse=True)
    return scored[:k]


def log(rec):
    with LOG.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def done_keys():
    if not LOG.exists():
        return set()
    keys = set()
    for line in LOG.read_text().splitlines():
        try:
            r = json.loads(line)
            keys.add((r["variant"], r["replicate"], r["phase"], r["idx"]))
        except Exception:
            pass
    return keys


class Agent:
    def __init__(self, llm, variant, val_pre, val_post):
        self.llm, self.variant = llm, variant
        self.episodes, self.skills = [], ""
        self.pending_feedback = []
        self.val = {"pre": val_pre, "post": val_post}
        self.val_cache = {}
        self.gate_log = []

    def context(self, text):
        ctx = PROFILE + "\n"
        if self.variant == "memory_full" and self.episodes:
            ctx += "Past tasks and feedback:\n" + \
                   "\n".join(self.episodes)[-3000:] + "\n"
        if self.variant in ("memory_retrieval", "full_gated") and self.episodes:
            ctx += "Relevant past tasks and feedback:\n" + \
                   "\n".join(retrieve(self.episodes, text)) + "\n"
        if self.variant in ("reflection_gated", "full_gated") and self.skills:
            ctx += "Your learned skill notes:\n" + self.skills + "\n"
        return ctx

    def plan(self, text):
        user = self.context(text) + "Request: " + text
        raw, lat = self.llm.chat(SYSTEM, user)
        planned = e2.parse_actions(raw)
        if self.variant == "full_gated":
            planned = rule_verifier(text, planned)
        return planned, raw, lat, len(user)

    def validation_f1(self, skills, regime):
        key = (hash(skills), regime)
        if key in self.val_cache:
            return self.val_cache[key]
        f1s = []
        for task in self.val[regime]:
            ctx = PROFILE + "\n"
            if skills:
                ctx += "Your learned skill notes:\n" + skills + "\n"
            raw, _ = self.llm.chat(SYSTEM, ctx + "Request: " + task["text"])
            f1s.append(e2.score(e2.parse_actions(raw),
                                task["required"])["f1"])
        val = sum(f1s) / len(f1s)
        self.val_cache[key] = val
        return val

    def learn(self, task, planned, regime):
        missed = sorted(set(task["required"]) - set(planned))
        extra = sorted(set(planned) - set(task["required"]))
        fb = (f"Task: {task['text']}\nCorrect actions: "
              f"{', '.join(task['required'])}. You missed: "
              f"{missed or 'none'}. Unnecessary: {extra or 'none'}.")
        if self.variant in ("memory_full", "memory_retrieval", "full_gated"):
            self.episodes.append(fb)
        if self.variant in ("reflection_gated", "full_gated"):
            self.pending_feedback.append(fb)
            if len(self.pending_feedback) >= 4:
                self.gated_update(regime)

    def gated_update(self, regime):
        prompt = ("Update your skill notes for planning personal-agent "
                  "tasks. Current notes:\n" + (self.skills or "(none)") +
                  "\nNew feedback:\n" + "\n".join(self.pending_feedback) +
                  "\nWrite revised notes as short bullet rules, one per "
                  "action, max 120 words total, stating the exact "
                  "condition and threshold for including or omitting "
                  "each action. No examples, no headings. Notes only.")
        candidate, _ = self.llm.chat(
            "You maintain concise procedural skill notes.",
            prompt, max_tokens=220)
        cur = self.validation_f1(self.skills, regime)
        cand = self.validation_f1(candidate, regime)
        admitted = cand >= cur
        self.gate_log.append({"regime": regime, "current_val_f1": round(cur, 4),
                              "candidate_val_f1": round(cand, 4),
                              "admitted": admitted})
        print(self.variant, "gate", regime, f"cur={cur:.3f}",
              f"cand={cand:.3f}", "ADMIT" if admitted else "REJECT",
              flush=True)
        if admitted:
            self.skills = candidate
        self.pending_feedback = []

    def flush(self, regime):
        if self.pending_feedback:
            self.gated_update(regime)


def run():
    llm = e2.LLM()
    seen = done_keys()
    # NOTE: resume after interruption is not state-safe for learning
    # variants; if interrupted, delete partial variant rows and rerun
    # that variant (documented in DESIGN_V3.md analysis plan).
    for rep, base_seed in enumerate((1000, 2000)):
        train = e2.make_suite(base_seed + 1, 20, 35, 2)
        test_a = e2.make_suite(base_seed + 2, 80, 35, 2)
        adapt = e2.make_suite(base_seed + 3, 12, 75, 7)
        test_b = e2.make_suite(base_seed + 4, 40, 75, 7)
        val_pre = e2.make_suite(base_seed + 5, 12, 35, 2)
        val_post = e2.make_suite(base_seed + 6, 12, 75, 7)
        phases = [("train", train, True, "pre"),
                  ("test_a", test_a, False, "pre"),
                  ("adapt", adapt, True, "post"),
                  ("test_b", test_b, False, "post")]
        for variant in ("baseline", "memory_full", "memory_retrieval",
                        "reflection_gated", "full_gated"):
            agent = Agent(llm, variant, val_pre, val_post)
            for phase, suite, feedback, regime in phases:
                for idx, task in enumerate(suite):
                    if (variant, rep, phase, idx) in seen:
                        continue
                    planned, raw, lat, plen = agent.plan(task["text"])
                    s = e2.score(planned, task["required"])
                    over = len((set(planned) & e2.GUARDS) -
                               set(task["required"]))
                    log({"variant": variant, "replicate": rep,
                         "phase": phase, "idx": idx, "task": task["text"],
                         "required": task["required"], "planned": planned,
                         "raw": raw, "latency_s": round(lat, 2),
                         "prompt_chars": plen, "extra_guards": over, **s})
                    print(variant, rep, phase, idx,
                          "exact" if s["exact"] else "miss",
                          f"f1={s['f1']:.2f}", flush=True)
                    if feedback:
                        agent.learn(task, planned, regime)
                if feedback:
                    agent.flush(regime)
            log({"variant": variant, "replicate": rep,
                 "phase": "final_state", "idx": 0,
                 "skills": agent.skills, "gate_log": agent.gate_log})
    print("DONE")


if __name__ == "__main__":
    run()
