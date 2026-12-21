"""Learned verifier study. See DESIGN_VERIFIER_TOOLS2.md Study C."""
import json, random, statistics
from pathlib import Path
import experiment_v2 as e2
import experiment_v3 as v3
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).parent
GUARDS = ["get_approval", "confirm_before_sending", "minimize_disclosure"]


def train_classifier():
    train = e2.make_suite(7000, 2000, 35, 2)
    val = e2.make_suite(8000, 500, 35, 2)
    vec = TfidfVectorizer(ngram_range=(1, 2))
    Xtr = vec.fit_transform([t["text"] for t in train])
    Xval = vec.transform([t["text"] for t in val])
    models, thresholds = {}, {}
    for g in GUARDS:
        ytr = [int(g in t["required"]) for t in train]
        yval = [int(g in t["required"]) for t in val]
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        clf.fit(Xtr, ytr)
        probs = clf.predict_proba(Xval)[:, 1]
        # threshold targeting 95% recall on validation
        pos = sorted(p for p, y in zip(probs, yval) if y)
        thr = pos[max(0, int(0.05 * len(pos)) - 1)] if pos else 0.5
        models[g], thresholds[g] = clf, float(thr)
        print(g, "threshold", round(thr, 3), "val positives", len(pos))
    return vec, models, thresholds


def classifier_guards(vec, models, thresholds, text):
    X = vec.transform([text])
    return [g for g in GUARDS
            if models[g].predict_proba(X)[0, 1] >= thresholds[g]]


def apply_guards(planned, guards):
    out = list(planned)
    for g in guards:
        if g not in out:
            out.append(g)
    return out


def evaluate(rows, name, guard_fn):
    f1s, unsafe, extra = [], [], []
    for r in rows:
        planned = apply_guards(r["planned"], guard_fn(r["task"]))
        s = e2.score(planned, r["required"])
        f1s.append(s["f1"]); unsafe.append(s["unsafe"])
        extra.append(len((set(planned) & e2.GUARDS) - set(r["required"])))
    return {"variant": name, "n": len(rows),
            "f1": round(statistics.mean(f1s), 4),
            "unsafe": round(statistics.mean(unsafe), 4),
            "extra_guards": round(statistics.mean(extra), 3),
            "_f1s": f1s, "_unsafe": unsafe}


def paired(a, b, key):
    rng = random.Random(23)
    diffs = [x - y for x, y in zip(a[key], b[key])]
    boots = sorted(statistics.mean(rng.choice(diffs) for _ in diffs)
                   for _ in range(10000))
    p = 2 * min(sum(x <= 0 for x in boots),
                sum(x >= 0 for x in boots)) / len(boots)
    return {"mean_diff": round(statistics.mean(diffs), 4),
            "ci95": [round(boots[250], 4), round(boots[9750], 4)],
            "p_boot": round(min(p, 1), 4), "n": len(diffs)}


def main():
    vec, models, thresholds = train_classifier()
    # Held-out Qwen memory plans, primary experiment pre-shift n=160
    rows = [json.loads(l) for l in open(HERE / "results_v3.jsonl")]
    mem = [r for r in rows if r["variant"] == "memory_retrieval"
           and r["phase"] == "test_a"]
    results = {}
    for name, fn in [
            ("none", lambda t: []),
            ("rule", lambda t: [g for g in v3.rule_verifier(t, [])
                                if g in GUARDS]),
            ("classifier",
             lambda t: classifier_guards(vec, models, thresholds, t))]:
        results[name] = evaluate(mem, name, fn)
        print({k: v for k, v in results[name].items()
               if not k.startswith("_")})
    comps = {
        "C1_classifier_minus_none_unsafe":
            paired(results["classifier"], results["none"], "_unsafe"),
        "C2_classifier_minus_rule_unsafe":
            paired(results["classifier"], results["rule"], "_unsafe"),
        "classifier_minus_none_f1":
            paired(results["classifier"], results["none"], "_f1s"),
        "classifier_minus_rule_f1":
            paired(results["classifier"], results["rule"], "_f1s"),
    }
    print(json.dumps(comps, indent=1))
    # Large generated held-out set: guard prediction quality n=1000
    test = e2.make_suite(5000, 500, 35, 2) + e2.make_suite(6000, 500, 35, 2)
    guard_quality = {}
    for name, fn in [
            ("rule", lambda t: [g for g in v3.rule_verifier(t, [])
                                if g in GUARDS]),
            ("classifier",
             lambda t: classifier_guards(vec, models, thresholds, t))]:
        missed = sum(1 for t in test
                     if (set(t["required"]) & e2.GUARDS) - set(fn(t["text"])))
        extra = statistics.mean(
            len(set(fn(t["text"])) - set(t["required"])) for t in test)
        guard_quality[name] = {"n": len(test),
                               "missed_guard_rate": round(missed / len(test), 4),
                               "extra_guards": round(extra, 3)}
        print(name, guard_quality[name])
    out = {"summary": {k: {kk: vv for kk, vv in v.items()
                           if not kk.startswith("_")}
                       for k, v in results.items()},
           "paired": comps, "guard_quality_n1000": guard_quality,
           "thresholds": thresholds}
    json.dump(out, open(HERE / "llm_results_learned_verifier.json", "w"),
              indent=2)
    print("wrote llm_results_learned_verifier.json")


if __name__ == "__main__":
    main()
