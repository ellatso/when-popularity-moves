"""Calibrated TRP (C-TRP): TRP fixes *which* items count as popular now; calibration fixes *how many* to show.

Step 1  TRP score (unchanged): e_u.e_i + lambda * std * prior_i, using the lambda already tuned on valid (runs/*_trp).
Step 2  Re-rank the top-20 head and top-20 tail candidates so the share of head items in the top-20 equals a per-user target
        t_u(rho) = 1 - rho * (1 - h_u),  h_u = user's own head share in past interactions (shrunk to the global mean,
        k=10 pseudo-counts). rho=0 -> no calibration (plain TRP), rho=1 -> full calibration to the user's history.
Ablation: the same calibration on plain MF scores (is TRP needed, or is calibration enough?).
Head = top 20% items by popularity in the data the model was trained on (same as every other result).

usage: python src/ctrp.py   (both datasets, 3 seeds, MF backbone, TRP variant R-G and F-P)
"""
import json, os, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rec, ddc, trp, eval2

RHOS = [0, 0.25, 0.5, 0.75, 1.0]
NC, K = 200, 20


def head_share(data, head, nu, k=10):
    h = np.bincount(data.user.values, weights=head[data.item.values].astype(float), minlength=nu)
    n = np.bincount(data.user.values, minlength=nu); g = h.sum() / n.sum()
    return (h + k * g) / (n + k)


def run(name, base):
    tr, va, te, nu, ni = rec.load(name)
    trg, vag, teg = rec.groups(tr), rec.groups(va), rec.groups(te)
    trva = pd.concat([tr, va]); pop = np.bincount(trva.item.values, minlength=ni).astype(float); head = trp.heads(pop, ni)
    mask = {u: np.concatenate([trg.get(u, []), vag.get(u, [])]).astype(np.int64) for u in teg}
    lam = json.load(open(os.path.join(rec.ROOT, 'runs', f'{base}_trp', 'result.json')))
    U, I = ddc.base_emb(name, base, 'refit'); sc = float((U @ I.T).std())
    pri, s_star = trp.window_stats(trva, nu, ni)
    hu = head_share(trva, head, nu)
    users = np.array(sorted(teg)); out = {}
    scorers = {'MF': (U, I)}
    for v in ['R-G', 'F-P']:
        pk, lk = v.split('-'); w = s_star if lk == 'P' else np.ones(nu)
        s = trp.Scorer(U, I, pri[pk], lam[v]['lam'] * sc * w); scorers['TRP ' + v] = s.all()
    for nm, (A, B) in scorers.items():
        hpen = torch.as_tensor(np.where(head, 0., -1e9), dtype=torch.float32)  # head-only / tail-only pools,
        hid, hsc = eval2.topk(lambda ub: A[ub] @ B.T + hpen, users, mask, K)  # so any head share is reachable
        tpen = -1e9 - hpen
        tid, tsc = eval2.topk(lambda ub: A[ub] @ B.T + tpen, users, mask, K)
        ids = np.concatenate([hid, tid], 1); scs = np.concatenate([hsc, tsc], 1)
        cand = np.take_along_axis(ids, np.argsort(-scs, 1), 1)
        for rho in RHOS:
            t = 1 - rho * (1 - hu[users])
            r = cand[:, :K] if rho == 0 else eval2.calibrate(cand, head, t, K)
            res = eval2.metrics(r, users, teg, pop, head, K); out[f'{nm}|rho={rho}'] = res
            print(f'  {name} {base[-20:]} {nm:9s} rho {rho:4} NDCG {res["NDCG@20"]:.4f} Head {res["HeadRatio@20"]:.2f} '
                  f'(truth {res["HeadRatio_truth"]:.2f}) TailR {res["TailRecall@20"]:.4f} AvgPop {res["AvgPop@20"]:.0f} '
                  f'Cov {res["Coverage@20"]:.3f}', flush=True)
    d = os.path.join(rec.ROOT, 'runs', f'{base}_ctrp'); os.makedirs(d, exist_ok=True)
    json.dump(out, open(os.path.join(d, 'result.json'), 'w'), indent=1)


if __name__ == '__main__':
    torch.set_num_threads(1)
    for name in sys.argv[1:] or ['ml1m', 'douban']:
        for s in range(3):
            run(name, f'{name}_mf_s{s}_lr0.001_reg0.01')
