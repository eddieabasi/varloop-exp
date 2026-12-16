"""Code-path self-test with FABRICATED residuals (not model output). Planted signal strength grows with pass index;
the analysis must show rising AUC/acc and chance-level shuffled controls. Writes to a scratch dir, never to results/."""
import json, sys, os, numpy as np
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
data = [json.loads(l) for l in open("data/dataset.jsonl")]
N, H, MAXF, rng = len(data), 256, 5, np.random.RandomState(0)
emb = rng.randn(24, H)                       # one direction per joint (type,value) label
def build(P):
    pres = np.zeros((N, 24), np.int8); asked = np.zeros((N, 24), np.int8)
    ft = np.full((N, MAXF), -1); fv = np.full((N, MAXF), -1); fm = np.zeros((N, MAXF), bool)
    last = np.zeros((N, P + 1, H), np.float16); facts = np.zeros((N, MAXF, P + 1, H), np.float16)
    lp = np.full((N, P + 1), np.nan); rk = np.full((N, P + 1), -1)
    for n, ex in enumerate(data):
        for j, f in enumerate(ex["facts"]):
            pres[n, f["joint"]] = 1; asked[n, f["joint"]] = int(f["asked"])
            ft[n, j] = ["code", "date", "number", "name"].index(f["type"]); fv[n, j] = f["vidx"]; fm[n, j] = True
        for p in range(P + 1):
            g = 0.15 * p                      # signal grows with pass
            last[n, p] = rng.randn(H) + g * sum(emb[f["joint"]] * (1.5 if f["asked"] else 0.5) for f in ex["facts"])
            for j, f in enumerate(ex["facts"]): facts[n, j, p] = rng.randn(H) + 2 * g * emb[f["joint"]]
            if len(ex["asked"]) == 1: lp[n, p] = -8 + 1.2 * p + rng.randn() * .3; rk[n, p] = 0 if rng.rand() < .15 * p else 5
    return pres, asked, ft, fv, fm, last, facts, lp, rk
for P in (1, 3, 5):
    pres, asked, ft, fv, fm, last, facts, lp, rk = build(P)
    np.savez_compressed(f"{out}/residuals_P{P}.npz", last=last, facts=facts, fact_mask=fm, fact_type=ft, fact_vidx=fv,
                        presence=pres, asked=asked, lens_logprob=lp, lens_rank=rk, loop_start=6, loop_end=18, n_layers=24, P=P)
    with open(f"{out}/answers_P{P}.jsonl", "w") as f:
        for n, ex in enumerate(data[:40]):
            ok = rng.rand() < 0.3 + 0.12 * P
            f.write(json.dumps(dict(id=n, P=P, n_tokens=2000, multi=ex["multi"], gold=ex["gold"], answer="x", correct=bool(ok),
                                    partial=float(ok), correct_anywhere=bool(ok))) + "\n")
