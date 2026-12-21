# Dec 20 follow-up results (for paper integration)
Designs: DESIGN_VERIFIER_TOOLS2.md, DESIGN_KAGGLE.md (pre-registered).
Substantial-effect thresholds: >=10 points / >=0.05 F1, CI excludes zero.

## Study C learned verifier (Qwen memory plans, n=160)
- none: F1 0.638, unsafe 37.5%
- rule: F1 0.700, unsafe 2.5%
- classifier (TF-IDF+logreg, train 2000, val 500, 95% recall thr):
  F1 0.703, unsafe 0.6%. Unsafe diff vs none -36.9pts [-44.4,-29.4];
  vs rule -1.9pts [-5.0,0.6] ns. F1 diff vs none +0.065 [0.051,0.080].
- cross-model Llama verifier: F1 0.595, unsafe 0.6%, diff vs none
  -36.9pts. Over-adds guards, precision cost.
- n=1000 generated held-out guard quality: missed-guard classifier
  3.7% vs rule 5.8%, extra guards 0 both.
Caveat: classifier needs labeled training data from same distribution.

## Study D tool execution v2 (Llama, plan-then-execute, disturbances
## in half of episodes, 240 paired episodes/policy)
- baseline: success 36.7%, violation 47.1%, disturbance recovery 51.7%
- memory_verifier: success 18.3%, violation 0.8%, recovery 43.3%
- gated_skills: success 12.9%, violation 64.2%, recovery 28.3%
- full: success 9.2%, violation 1.3%, recovery 18.3%
- D1 memory_verifier-baseline success -18.3pts [-26.3,-10.4] FAILED reversed
- D2 violation -46.3pts [-52.5,-40.0] supported
- full-memory_verifier success -9.2pts [-13.8,-5.0]
Interpretation: success no longer floor-limited; verifier eliminates
violations; memory/skills context hurts sequence execution at 3B.

## Kaggle ticket triage (synthetic dataset, say so; 240 paired tickets,
## 180 EN/DE + 60 ES/FR/PT; classifier train 12000/val 2000/test 2000)
Classifier held-out n=2000: queue acc 46.2%, priority 50.2%, unsafe 2.0%.
LLM policies queue/priority/unsafe:
- baseline 20.8/44.2/2.9
- memory 43.8/46.3/5.0
- gated_skills 25.8/48.8/2.5 (gate admitted both rounds, val 0.25->0.312)
- memory_verifier 44.2/42.9/0.0
- full 43.3/45.4/1.3
- K1 memory-baseline queue +22.9pts [16.3,29.6] supported
- K2 memory_verifier-memory unsafe -5.0pts [-7.9,-2.5] significant but
  below 10pt substantial threshold (base unsafe already low)
- K3 full-baseline unsafe -1.7pts [-4.2,0.8] ns, not supported
- gated-baseline queue +5.0pts [-0.8,10.8] ns
Per-language queue acc memory vs baseline: en .505/.238, de .387/.187,
es .345/.138, fr .267/.133, pt .562/.312.
