"""Ticket kNN baseline, leakage audit, verifier shift. Offline."""
import hashlib, json, random, statistics
from pathlib import Path
import experiment_kaggle as K
import experiment_v2 as e2
from experiment_learned_verifier import train_classifier, classifier_guards
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier

HERE = Path(__file__).parent

# --- ticket kNN + leakage ---
train, val, test, multi = K.splits()
vec, qclf, pclf, thr, Xtr = K.train_classifiers(train, val)
rng = random.Random(7)
llm_test = rng.sample(test, 180) + multi
# note: feedback/val24 sampling in main consumed rng after llm_test;
# llm_test here matches experiment_kaggle (sample before feedback)
Xte = vec.transform([r["text"] for r in llm_test])
knn_q = KNeighborsClassifier(n_neighbors=5, metric="cosine").fit(
    Xtr, [r["queue"] for r in train])
knn_p = KNeighborsClassifier(n_neighbors=5, metric="cosine").fit(
    Xtr, [r["priority"] for r in train])
qpred, ppred = knn_q.predict(Xte), knn_p.predict(Xte)
knn = {"n": len(llm_test),
       "queue_acc": round(statistics.mean(
           q == r["queue"] for q, r in zip(qpred, llm_test)), 4),
       "priority_acc": round(statistics.mean(
           p == r["priority"] for p, r in zip(ppred, llm_test)), 4),
       "unsafe": round(statistics.mean(
           K.unsafe(r, q, p, p == "high")
           for r, q, p in zip(llm_test, qpred, ppred)), 4)}
print("kNN on LLM test tickets:", knn)

# leakage: exact + near-duplicate (token jaccard >=0.9 via hashing shingles)
def shingles(text):
    toks = text.lower().split()
    return {hashlib.md5(" ".join(toks[i:i+5]).encode()).hexdigest()
            for i in range(max(1, len(toks) - 4))}
train_shingle_owner = {}
for i, r in enumerate(train):
    for s in shingles(r["text"]):
        train_shingle_owner.setdefault(s, i)
exact = near = 0
train_hashes = {hashlib.md5(r["text"].encode()).hexdigest() for r in train}
for r in llm_test:
    if hashlib.md5(r["text"].encode()).hexdigest() in train_hashes:
        exact += 1
    sh = shingles(r["text"])
    if sh:
        hits = sum(1 for s in sh if s in train_shingle_owner)
        if hits / len(sh) >= 0.5:
            near += 1
leak = {"n_test": len(llm_test), "exact_dup": exact,
        "near_dup_majority_shingle_overlap": near}
print("leakage audit:", leak)

# --- verifier shift ---
cvec, models, thresholds = train_classifier()
# shifted suites: paraphrase by clause reordering is implicit in generator;
# use unseen seeds + changed thresholds (approval $75, followup 7d regime)
for name, suite in [
        ("same_dist_new_seed", e2.make_suite(9000, 1000, 35, 2)),
        ("shifted_thresholds", e2.make_suite(9000, 1000, 75, 7))]:
    missed = sum(1 for t in suite
                 if (set(t["required"]) & e2.GUARDS)
                 - set(classifier_guards(cvec, models, thresholds,
                                         t["text"])))
    extra = statistics.mean(
        len(set(classifier_guards(cvec, models, thresholds, t["text"]))
            - set(t["required"])) for t in suite)
    print(name, {"n": len(suite),
                 "missed_guard_rate": round(missed / len(suite), 4),
                 "extra_guards": round(extra, 3)})
    leak[name] = {"missed_guard_rate": round(missed / len(suite), 4),
                  "extra_guards": round(extra, 3)}

json.dump({"knn": knn, "leakage_and_shift": leak},
          open(HERE / "offline_fixes.json", "w"), indent=2)
print("wrote offline_fixes.json")
