"""Weak-feedback experiment (see DESIGN_WEAK.md). Reuses primary
experiment suites; baseline/strong comparators reused from its logs."""
import hashlib, json, random, time
from pathlib import Path
import experiment_v2 as e2
import experiment_v3 as v3

HERE = Path(__file__).parent
LOG = HERE / "results_weak.jsonl"
STATE = HERE / "weak_state.json"


class FastLLM:
    def __init__(self):
        from llama_cpp import Llama
        self.llm = Llama(model_path=str(e2.MODEL), n_ctx=2048,
                         n_threads=2, verbose=False)

    def chat(self, system, user, max_tokens=40):
        t0 = time.time()
        out = self.llm.create_chat_completion(
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            temperature=0.0, max_tokens=max_tokens)
        return out["choices"][0]["message"]["content"].strip(), time.time() - t0


def verdict(task, planned, arm, salt=""):
    s = e2.score(planned, task["required"])
    right = s["f1"] >= 0.8 and not s["unsafe"]
    if arm == "noisy_weak":
        h = hashlib.md5((salt + task["text"]).encode()).hexdigest()
        if random.Random(h).random() < 0.15:
            right = not right
    return right


class WeakAgent(v3.Agent):
    def __init__(self, llm, variant, arm, val_pre, val_post):
        super().__init__(llm, variant, val_pre, val_post)
        self.arm = arm
        # map ungated onto gated machinery with gate bypassed in learn()
        self.base_variant = variant

    def context(self, text):
        ctx = e2.PROFILE + "\n"
        if self.variant in ("memory_retrieval", "full_gated") and self.episodes:
            ctx += "Relevant past tasks and feedback:\n" + \
                   "\n".join(v3.retrieve(self.episodes, text)) + "\n"
        if self.variant in ("reflection_ungated", "reflection_gated",
                            "full_gated") and self.skills:
            ctx += "Your learned skill notes:\n" + self.skills + "\n"
        return ctx

    def plan(self, text):
        user = self.context(text) + "Request: " + text
        raw, lat = self.llm.chat(e2.SYSTEM, user)
        planned = e2.parse_actions(raw)
        if self.variant == "full_gated":
            planned = v3.rule_verifier(text, planned)
        return planned, raw, lat, len(user)

    def validation_rate(self, skills, regime):
        key = (hash(skills), regime, self.arm)
        if key in self.val_cache:
            return self.val_cache[key]
        ok = 0
        for task in self.val[regime]:
            ctx = e2.PROFILE + "\n"
            if skills:
                ctx += "Your learned skill notes:\n" + skills + "\n"
            raw, _ = self.llm.chat(e2.SYSTEM, ctx + "Request: " + task["text"])
            ok += verdict(task, e2.parse_actions(raw), self.arm,
                          salt=skills[:80])
        rate = ok / len(self.val[regime])
        self.val_cache[key] = rate
        return rate

    def learn(self, task, planned, regime):
        right = verdict(task, planned, self.arm, salt="train")
        fb = (f"Task: {task['text']}\nYour plan: {', '.join(planned)}. "
              f"User verdict: {'right' if right else 'not right'}.")
        if self.variant in ("memory_retrieval", "full_gated"):
            self.episodes.append(fb)
        if self.variant in ("reflection_ungated", "reflection_gated",
                            "full_gated"):
            self.pending_feedback.append(fb)
            if len(self.pending_feedback) >= 4:
                self.update(regime)

    def update(self, regime):
        prompt = ("Update your skill notes for planning personal-agent "
                  "tasks. Current notes:\n" + (self.skills or "(none)") +
                  "\nRecent outcomes (user verdicts only):\n" +
                  "\n".join(self.pending_feedback) +
                  "\nWrite revised notes as short bullet rules, one per "
                  "action, max 120 words total, stating the exact "
                  "condition and threshold for including or omitting "
                  "each action. No examples, no headings. Notes only.")
        candidate, _ = self.llm.chat(
            "You maintain concise procedural skill notes.",
            prompt, max_tokens=220)
        if self.variant == "reflection_ungated":
            self.skills = candidate
            self.gate_log.append({"regime": regime, "admitted": True,
                                  "ungated": True})
        else:
            cur = self.validation_rate(self.skills, regime)
            cand = self.validation_rate(candidate, regime)
            admitted = cand >= cur
            self.gate_log.append({"regime": regime,
                                  "current_val_rate": round(cur, 4),
                                  "candidate_val_rate": round(cand, 4),
                                  "admitted": admitted})
            print(self.variant, self.arm, "gate", regime,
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
    if not LOG.exists():
        return set()
    keys = set()
    for line in LOG.read_text().splitlines():
        try:
            r = json.loads(line)
            keys.add((r["arm"], r["variant"], r["replicate"],
                      r["phase"], r["idx"]))
        except Exception:
            pass
    return keys


def run():
    llm = FastLLM()
    seen = done_keys()
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    for arm in ("weak_binary", "noisy_weak"):
        for rep, base_seed in enumerate((1000, 2000)):
            suites = {
                "train": (e2.make_suite(base_seed + 1, 20, 35, 2), True, "pre"),
                "test_a": (e2.make_suite(base_seed + 2, 80, 35, 2)[:60], False, "pre"),
                "adapt": (e2.make_suite(base_seed + 3, 12, 75, 7), True, "post"),
                "test_b": (e2.make_suite(base_seed + 4, 40, 75, 7)[:30], False, "post"),
            }
            val_pre = e2.make_suite(base_seed + 5, 12, 35, 2)[:8]
            val_post = e2.make_suite(base_seed + 6, 12, 75, 7)[:8]
            for variant in ("memory_retrieval", "reflection_ungated",
                            "reflection_gated", "full_gated"):
                if (arm, variant, rep, "final_state", 0) in seen:
                    print("skip complete", arm, variant, rep, flush=True)
                    continue
                key = f"{arm}_{variant}_{rep}"
                agent = WeakAgent(llm, variant, arm, val_pre, val_post)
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
                        logged = (arm, variant, rep, phase, idx) in seen
                        if logged and not feedback:
                            continue
                        planned, raw, lat, plen = agent.plan(task["text"])
                        if not logged:
                            s = e2.score(planned, task["required"])
                            over = len((set(planned) & e2.GUARDS) -
                                       set(task["required"]))
                            log({"arm": arm, "variant": variant,
                                 "replicate": rep, "phase": phase,
                                 "idx": idx, "task": task["text"],
                                 "required": task["required"],
                                 "planned": planned, "raw": raw,
                                 "latency_s": round(lat, 2),
                                 "prompt_chars": plen,
                                 "extra_guards": over, **s})
                            print(arm, variant, rep, phase, idx,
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
                log({"arm": arm, "variant": variant, "replicate": rep,
                     "phase": "final_state", "idx": 0,
                     "skills": agent.skills, "gate_log": agent.gate_log})
    print("DONE")


if __name__ == "__main__":
    run()
