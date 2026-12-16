"""Probe + score analysis for the varloop experiment (numpy/sklearn only; no GPU needed).

Reads results/residuals_P{P}.npz and results/answers_P{P}.jsonl written by run_experiment.py.

Probes (all cross-validated, ridge on standardised residuals, plus a shuffled-label control):
  presence   : multi-label probe on the LAST-token residual -> is value v (24 joint labels) planted in the context?
               AUC overall, and split into  "relevant" (value is the answer to the asked question)
               vs "irrelevant" (planted but not asked). Pooled across labels after per-label z-scoring.
  fact-pos   : at the value token of each planted fact, predict which of K values it is (per type, pooled accuracy).
  logit lens : mean log-prob / top-1 rate of the gold answer's first token read out from the last-token state.

Two views:
  final-pass : for run P=k, state after pass k (the state the answer is actually produced from) vs accuracy at k.
  trajectory : within the largest-P run, state after pass p = 0..Pmax (p=0 = pre-loop baseline).
"""
import argparse, glob, json, os, re
import numpy as np
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

SEEDS = (0, 1, 2)


def zscore_fit(Xtr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    return (Xtr - mu) / sd, (Xte - mu) / sd


def presence_scores(X, pres, alpha, seed, shuffle):
    N = len(X); y = pres.astype(float)
    if shuffle: y = y[np.random.RandomState(seed + 100).permutation(N)]
    sc = np.zeros_like(y)
    for tr, te in KFold(5, shuffle=True, random_state=seed).split(X):
        a, b = zscore_fit(X[tr], X[te])
        sc[te] = Ridge(alpha=alpha).fit(a, y[tr]).predict(b)
    return sc


def auc_pooled(sc, pres, asked):
    # per-label z-score against that label's absent examples, then pool
    z = np.zeros_like(sc)
    for l in range(sc.shape[1]):
        neg = sc[pres[:, l] == 0, l]
        if len(neg) > 2: z[:, l] = (sc[:, l] - neg.mean()) / (neg.std() + 1e-6)
    neg = z[pres == 0]
    out = {}
    for name, m in (("all", pres == 1), ("rel", (pres == 1) & (asked == 1)), ("irr", (pres == 1) & (asked == 0))):
        pos = z[m]
        out[name] = float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])) if len(pos) > 1 else np.nan
    return out


def factpos_acc(F, ftype, fvidx, fmask, alpha, seed, shuffle):
    """F: (N, MAX_FACTS, H) residual at each fact's value token."""
    hit = tot = 0
    for t in range(4):
        n, j = np.where((ftype == t) & fmask)
        if len(n) < 10: continue
        X, y = F[n, j], fvidx[n, j].copy()
        if shuffle: y = y[np.random.RandomState(seed + 200).permutation(len(y))]
        for tr, te in KFold(5, shuffle=True, random_state=seed).split(X):
            a, b = zscore_fit(X[tr], X[te])
            hit += (RidgeClassifier(alpha=alpha).fit(a, y[tr]).predict(b) == y[te]).sum(); tot += len(te)
    return hit / max(tot, 1)


def probe_state(last, facts, d, alpha):
    """last: (N,H), facts: (N,MAXF,H) for one pass. Returns dict of real + shuffled-control metrics."""
    r = {}
    for tag, sh in (("", False), ("_ctrl", True)):
        aucs = [auc_pooled(presence_scores(last, d["presence"], alpha, s, sh), d["presence"], d["asked"]) for s in SEEDS]
        for k in ("all", "rel", "irr"):
            r[f"auc_{k}{tag}"] = float(np.nanmean([a[k] for a in aucs]))
        r[f"factpos_acc{tag}"] = float(np.mean([factpos_acc(facts, d["fact_type"], d["fact_vidx"], d["fact_mask"], alpha, s, sh) for s in SEEDS]))
    return r


def lens_stats(d, p):
    lp = d["lens_logprob"][:, p]; rk = d["lens_rank"][:, p]; ok = ~np.isnan(lp)
    return dict(lens_logprob=float(lp[ok].mean()) if ok.any() else np.nan,
                lens_top1=float((rk[ok] == 0).mean()) if ok.any() else np.nan, lens_n=int(ok.sum()))


def acc_stats(path):
    rows = [json.loads(l) for l in open(path)]
    g = [r for r in rows if "correct" in r]
    if not g: return dict(acc=np.nan, partial=np.nan, acc_anywhere=np.nan, n_gen=0, mean_tokens=np.nan)
    return dict(acc=float(np.mean([r["correct"] for r in g])), partial=float(np.mean([r["partial"] for r in g])),
                acc_anywhere=float(np.mean([r["correct_anywhere"] for r in g])), n_gen=len(g),
                mean_tokens=float(np.mean([r["n_tokens"] for r in rows])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--alpha", type=float, default=3000.0, help="ridge strength (large: H >> N)")
    a = ap.parse_args()
    runs = {}
    for f in sorted(glob.glob(f"{a.results}/residuals_P*.npz")):
        P = int(re.search(r"P(\d+)\.npz", f).group(1)); runs[P] = dict(np.load(f))
    assert runs, "no residual files found"
    Pmax = max(runs); summ = dict(final_pass={}, trajectory={}, consistency={}, alpha=a.alpha)

    for P, d in sorted(runs.items()):
        N = len(d["last"]); f32 = lambda x: x.astype(np.float32)
        m = probe_state(f32(d["last"][:, P]), f32(d["facts"][:, :, P]), d, a.alpha)
        m.update(lens_stats(d, P)); m.update(acc_stats(f"{a.results}/answers_P{P}.jsonl")); m["N"] = N
        summ["final_pass"][P] = m
    d = runs[Pmax]
    for p in range(Pmax + 1):
        m = probe_state(d["last"][:, p].astype(np.float32), d["facts"][:, :, p].astype(np.float32), d, a.alpha)
        m.update(lens_stats(d, p)); summ["trajectory"][p] = m
    # does the state after pass p depend on the total pass count?  (should be ~0 if the loop is P-agnostic)
    for P, dd in runs.items():
        if P == Pmax: continue
        for p in range(P + 1):
            x, y = dd["last"][:, p].astype(np.float32), d["last"][:, p].astype(np.float32)
            summ["consistency"][f"P{P}_vs_P{Pmax}_pass{p}"] = float(np.abs(x - y).max() / (np.abs(y).max() + 1e-9))

    json.dump(summ, open(f"{a.results}/summary.json", "w"), indent=1)
    fmt = lambda v: "  n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"
    L = ["## Final-pass view (state after the last pass of each run, i.e. what the answer is generated from)",
         "| P | acc | partial | n_gen | AUC all | AUC relevant | AUC irrelevant | AUC all (shuf) | fact-pos acc | (shuf) | lens logp | lens top1 | N |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for P, m in sorted(summ["final_pass"].items()):
        L.append(f"| {P} | {fmt(m['acc'])} | {fmt(m['partial'])} | {m['n_gen']} | {fmt(m['auc_all'])} | {fmt(m['auc_rel'])} | {fmt(m['auc_irr'])} | "
                 f"{fmt(m['auc_all_ctrl'])} | {fmt(m['factpos_acc'])} | {fmt(m['factpos_acc_ctrl'])} | {fmt(m['lens_logprob'])} | {fmt(m['lens_top1'])} | {m['N']} |")
    L += ["", f"## Trajectory view (within the P={Pmax} run; pass 0 = pre-loop baseline)",
          "| after pass | AUC all | AUC relevant | AUC irrelevant | AUC all (shuf) | fact-pos acc | (shuf) | lens logp | lens top1 |", "|---|---|---|---|---|---|---|---|---|"]
    for p, m in summ["trajectory"].items():
        L.append(f"| {p} | {fmt(m['auc_all'])} | {fmt(m['auc_rel'])} | {fmt(m['auc_irr'])} | {fmt(m['auc_all_ctrl'])} | "
                 f"{fmt(m['factpos_acc'])} | {fmt(m['factpos_acc_ctrl'])} | {fmt(m['lens_logprob'])} | {fmt(m['lens_top1'])} |")
    if summ["consistency"]:
        L += ["", "## State-vs-total-P consistency (max |diff| / max |state|; ~0 => pass-p state independent of total P)"]
        L += [f"- {k}: {v:.2e}" for k, v in summ["consistency"].items()]
    open(f"{a.results}/summary.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        Ps = sorted(summ["final_pass"]); fig, ax = plt.subplots(figsize=(6, 4))
        for key, lab in (("acc", "answer accuracy"), ("auc_all", "probe AUC (all facts)"), ("auc_rel", "probe AUC (relevant)"),
                         ("auc_irr", "probe AUC (irrelevant)"), ("factpos_acc", "fact-pos probe acc")):
            ax.plot(Ps, [summ["final_pass"][P][key] for P in Ps], marker="o", label=lab)
        ax.set_xlabel("loop passes"); ax.set_xticks(Ps); ax.legend(fontsize=7); ax.set_title("final-pass view")
        fig.tight_layout(); fig.savefig(f"{a.results}/passes_vs_metrics.png", dpi=150)
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
