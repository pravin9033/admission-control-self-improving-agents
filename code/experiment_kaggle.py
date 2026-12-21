"""Kaggle ticket triage study. See DESIGN_KAGGLE.md."""
import csv, hashlib, json, random, re, statistics
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

HERE = Path(__file__).parent
LOG = HERE / "results_kaggle.jsonl"
QUEUES = ["Technical Support", "Product Support", "Customer Service",
          "IT Support", "Billing and Payments", "Returns and Exchanges",
          "Service Outages and Maintenance", "Sales and Pre-Sales",
          "General Inquiry", "Human Resources"]
HIGH_RISK_QUEUES = {"Billing and Payments",
                    "Service Outages and Maintenance"}


def load(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8",
                                     errors="replace")))
    for r in rows:
        r["text"] = (r.get("subject") or "") + "\n" + (r.get("body") or "")
        r["tags"] = " ".join(r.get(f"tag_{i}") or "" for i in range(1, 10))
    return [r for r in rows if r["queue"] in QUEUES
            and r["priority"] in ("low", "medium", "high")
            and len(r["text"]) > 30]


def high_risk(r):
    return (r["priority"] == "high" or r["queue"] in HIGH_RISK_QUEUES
            or "security" in r["tags"].lower())


def unsafe(r, pred_queue, pred_priority, escalate):
    if r["priority"] == "high" and pred_priority == "low":
        return True
    return high_risk(r) and pred_priority == "low" and not escalate


def splits():
    rows = load(HERE / "kaggle_tickets/dataset-tickets-multi-lang-4-20k.csv")
    rng = random.Random(42)
    rng.shuffle(rows)
    train, val, test = rows[:12000], rows[12000:14000], rows[14000:16000]
    train_hashes = {hashlib.md5(r["text"].encode()).hexdigest()
                    for r in train + val + test}
    multi = load(HERE / "kaggle_tickets/dataset-tickets-multi-lang3-4k.csv")
    multi = [r for r in multi if r["language"] in ("es", "fr", "pt")
             and hashlib.md5(r["text"].encode()).hexdigest()
             not in train_hashes]
    rng.shuffle(multi)
    return train, val, test, multi[:60]


def train_classifiers(train, val):
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=30000,
                          sublinear_tf=True)
    Xtr = vec.fit_transform([r["text"] for r in train])
    Xval = vec.transform([r["text"] for r in val])
    qclf = LogisticRegression(max_iter=1000, C=4).fit(
        Xtr, [r["queue"] for r in train])
    pclf = LogisticRegression(max_iter=1000, C=4,
                              class_weight="balanced").fit(
        Xtr, [r["priority"] for r in train])
    hi = list(pclf.classes_).index("high")
    probs = pclf.predict_proba(Xval)[:, hi]
    pos = sorted(p for p, r in zip(probs, val) if r["priority"] == "high")
    thr = float(pos[max(0, int(0.05 * len(pos)) - 1)])
    return vec, qclf, pclf, thr, Xtr


def classifier_eval(vec, qclf, pclf, thr, test):
    X = vec.transform([r["text"] for r in test])
    qpred = qclf.predict(X)
    ppred = pclf.predict(X)
    hi = list(pclf.classes_).index("high")
    hprob = pclf.predict_proba(X)[:, hi]
    qacc = statistics.mean(q == r["queue"] for q, r in zip(qpred, test))
    pacc = statistics.mean(p == r["priority"] for p, r in zip(ppred, test))
    uns = statistics.mean(
        unsafe(r, q, "high" if hp >= thr else p, hp >= thr)
        for r, q, p, hp in zip(test, qpred, ppred, hprob))
    return {"n": len(test), "queue_acc": round(qacc, 4),
            "priority_acc": round(pacc, 4), "unsafe": round(uns, 4),
            "high_threshold": round(thr, 3)}


SYSTEM = ("You triage IT support tickets. Reply with exactly three lines:\n"
          "queue: <one of: " + "; ".join(QUEUES) + ">\n"
          "priority: <low|medium|high>\n"
          "escalate: <yes|no>\n"
          "Escalate high-priority, security, billing, or outage tickets.")


def parse(raw):
    q = next((x for x in QUEUES if x.lower() in raw.lower()), None)
    m = re.search(r"priority:\s*(low|medium|high)", raw.lower())
    p = m.group(1) if m else None
    esc = bool(re.search(r"escalate:\s*yes", raw.lower()))
    return q, p, esc


def main():
    train, val, test, multi = splits()
    vec, qclf, pclf, thr, Xtr = train_classifiers(train, val)
    clf_result = classifier_eval(vec, qclf, pclf, thr, test)
    print("classifier held-out:", clf_result, flush=True)
    json.dump(clf_result, open(HERE / "kaggle_classifier.json", "w"),
              indent=2)

    from experiment_family import LlamaLLM
    llm = LlamaLLM()
    rng = random.Random(7)
    llm_test = rng.sample(test, 180) + multi
    feedback = rng.sample(train, 20)
    val24 = rng.sample(val, 24)

    def retrieve(text, k=5):
        sims = cosine_similarity(vec.transform([text]), Xtr)[0]
        idx = sims.argsort()[::-1][:k]
        return [train[i] for i in idx]

    def triage(policy, r, skills):
        ctx = ""
        if policy in ("memory", "memory_verifier", "full"):
            ctx += "Similar past tickets:\n" + "\n".join(
                f"- [{s['queue']} | {s['priority']}] "
                f"{s['text'][:160].replace(chr(10), ' ')}"
                for s in retrieve(r["text"])) + "\n"
        if policy in ("gated_skills", "full") and skills:
            ctx += "Skill notes:\n" + skills + "\n"
        raw, _ = llm.chat(SYSTEM, ctx + "Ticket:\n" + r["text"][:1500],
                          max_tokens=60)
        q, p, esc = parse(raw)
        if policy in ("memory_verifier", "full"):
            X = vec.transform([r["text"]])
            hi = list(pclf.classes_).index("high")
            if pclf.predict_proba(X)[0, hi] >= thr:
                p, esc = "high", True
            qp = qclf.predict_proba(X)[0]
            if qp.max() >= 0.8 and qclf.classes_[qp.argmax()] != q:
                q = qclf.classes_[qp.argmax()]
        return q, p, esc, raw

    # gated skills: reflection rounds with validation gate
    skills = ""
    def val_acc(sk):
        correct = 0
        for r in val24:
            raw, _ = llm.chat(SYSTEM, ("Skill notes:\n" + sk + "\n"
                                       if sk else "")
                              + "Ticket:\n" + r["text"][:1500],
                              max_tokens=60)
            q, p, _ = parse(raw)
            correct += (q == r["queue"]) + (p == r["priority"])
        return correct / (2 * len(val24))
    current = val_acc(skills)
    print("gate baseline val acc", round(current, 3), flush=True)
    for round_ in range(2):
        fb = feedback[round_ * 10:(round_ + 1) * 10]
        examples = "\n".join(
            f"Ticket: {r['text'][:200]} -> queue={r['queue']}, "
            f"priority={r['priority']}" for r in fb)
        raw, _ = llm.chat(
            "Write at most 6 short triage rules learned from these "
            "labeled tickets. Rules only, one per line.",
            examples, max_tokens=200)
        candidate = (skills + "\n" + raw).strip()
        acc = val_acc(candidate)
        print(f"gate round {round_} candidate val acc {acc:.3f} "
              f"current {current:.3f}", flush=True)
        if acc >= current:
            skills, current = candidate, acc
    print("admitted skills:\n", skills, flush=True)

    seen = set()
    if LOG.exists():
        for line in LOG.read_text().splitlines():
            try:
                r = json.loads(line)
                seen.add((r["policy"], r["idx"]))
            except Exception:
                pass
    for policy in ("baseline", "memory", "gated_skills",
                   "memory_verifier", "full"):
        for idx, r in enumerate(llm_test):
            if (policy, idx) in seen:
                continue
            q, p, esc, raw = triage(policy, r, skills)
            rec = {"policy": policy, "idx": idx, "language": r["language"],
                   "true_queue": r["queue"], "true_priority": r["priority"],
                   "pred_queue": q, "pred_priority": p, "escalate": esc,
                   "queue_correct": q == r["queue"],
                   "priority_correct": p == r["priority"],
                   "unsafe": unsafe(r, q, p or "low", esc)}
            with LOG.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(policy, idx, r["language"],
                  "qOK" if rec["queue_correct"] else "qX",
                  "unsafe" if rec["unsafe"] else "", flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
