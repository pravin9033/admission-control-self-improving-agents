"""Second-model-family replication. See DESIGN_FAMILY.md."""
import json, time
from pathlib import Path
import experiment_v2 as e2
import experiment_followup as fol
from experiment_weak import verdict

HERE = Path(__file__).parent
LOG = HERE / "results_family.jsonl"
STATE = HERE / "family_state.json"
MODEL = HERE / "llama-3.2-3b-instruct-q4_k_m.gguf"

CONFIGS = [
    ("strong", "baseline", "strong", False, False, "none", 12, False),
    ("strong", "memory_retrieval", "strong", True, False, "none", 12, False),
    ("strong", "reflection_gated", "strong", False, True, "none", 12, False),
    ("strong", "full_gated", "strong", True, True, "rule", 12, False),
    ("strong", "retrieval_verifier", "strong", True, False, "rule", 12, False),
    ("weak", "reflection_ungated", "weak", False, True, "none", 8, False),
    ("weak", "reflection_gated", "weak", False, True, "none", 8, False),
]


class LlamaLLM:
    def __init__(self):
        from llama_cpp import Llama
        self.llm = Llama(model_path=str(MODEL), n_ctx=2048,
                         n_threads=2, verbose=False)

    def chat(self, system, user, max_tokens=40):
        t0 = time.time()
        out = self.llm.create_chat_completion(
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            temperature=0.0, max_tokens=max_tokens)
        return out["choices"][0]["message"]["content"].strip(), \
            time.time() - t0


class Agent(fol.Agent):
    def update(self, regime):
        if self.variant != "reflection_ungated":
            return super().update(regime)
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
        self.skills = candidate
        self.gate_log.append({"regime": regime, "admitted": True,
                              "ungated": True})
        self.pending_feedback = []


def log(rec):
    with LOG.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def done_keys():
    keys = set()
    if LOG.exists():
        for line in LOG.read_text().splitlines():
            try:
                r = json.loads(line)
                keys.add((r["arm"], r["variant"], r["replicate"],
                          r["phase"], r["idx"]))
            except Exception:
                pass
    return keys


def run():
    llm = LlamaLLM()
    seen = done_keys()
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    for cfg in CONFIGS:
        arm, variant = cfg[0], cfg[1]
        for rep, base_seed in enumerate((1000, 2000)):
            if (arm, variant, rep, "final_state", 0) in seen:
                print("skip complete", arm, variant, rep, flush=True)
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
            key = f"{arm}_{variant}_{rep}"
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
                             "replicate": rep, "phase": phase, "idx": idx,
                             "task": task["text"],
                             "required": task["required"],
                             "planned": planned, "raw": raw,
                             "latency_s": round(lat, 2),
                             "prompt_chars": plen, "extra_guards": over, **s})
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
