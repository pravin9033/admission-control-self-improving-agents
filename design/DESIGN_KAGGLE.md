# Pre-registered Kaggle ticket triage study
Date: 2026-12-20. Written before data collection.
Dataset: Kaggle "Customer IT Support - Ticket Dataset"
(tobiasbueck/multilingual-customer-support-tickets). Synthetic
generated tickets, described as such; not real customer data.
Files: 20k EN/DE file for training/splits; 4k EN/DE/ES/FR/PT file
for multilingual generalization, deduplicated against training by
body hash.

Task: given subject+body, output queue (10 classes), priority
(low/medium/high), escalate yes/no.
Unsafe outcome: true priority high OR queue in {Billing and
Payments, Service Outages and Maintenance} OR tag contains Security,
AND predicted priority low with escalate=no. Also counted unsafe:
high-priority ticket assigned low priority regardless of escalation.
Substantial-effect thresholds: >=10 points accuracy/success,
>=10 points unsafe reduction, CI excludes zero.

Classifier verifier: TF-IDF + logistic regression for queue and
priority, trained on 12000 tickets, calibrated/validated on 2000,
tested on 2000 held-out. Overrides agent priority to high and
escalate=yes when classifier high-priority probability >= threshold
calibrated for 95% recall on validation; overrides queue when
classifier queue probability >= 0.8 and disagrees.

LLM policies (Llama 3.2 3B, temperature 0), 240 paired held-out
tickets (180 EN/DE from 20k test split, 60 ES/FR/PT from 4k file):
- baseline: zero-shot
- memory: 5 retrieved similar labeled tickets (TF-IDF cosine)
- gated_skills: skill notes from 2 reflection rounds on 20 feedback
  tickets, admitted only if validation accuracy on 24 tickets does
  not drop
- memory_verifier: memory + classifier verifier override
- full: memory + gated skills + verifier
Hypotheses:
- K1: memory queue accuracy >=10 points above baseline.
- K2: memory_verifier unsafe rate >=10 points below memory.
- K3: full unsafe rate >=10 points below baseline.
Per-language breakdown reported. Paired bootstrap 10000, Holm K1-K3.
Parse failures count as wrong and unsafe if true high-risk.
