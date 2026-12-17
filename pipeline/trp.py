"""Temporal Recency Prior (TRP): our method.

score(u, i) = e_u . e_i + lambda_u * std(e_u.e_i) * prior_i
  prior_i   : log(1 + recent popularity of item i), standardized
              R  = count in the most recent window              (recency)
              F  = forecast for the next window by moving-average extrapolation of the item's window shares
                   (CausalEPP Eq. 14)                           (trend)
  lambda_u  : G  = one global lambda
              P  = lambda * s_u* / mean(s*), s_u* = the user's forecast personal popularity (CausalEPP Def. 3, Eq. 15),
                   so users who follow trends get more of the prior and niche users less
Variants: R-G, F-G, R-P, F-P. lambda is chosen on the validation period with the train-only model; the test uses the
train+valid (refit) model and windows recomputed on train+valid. No training beyond the backbone.

usage: python src/trp.py   (runs MF bases, both datasets, 3 seeds)
"""
import json, os, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rec, ddc, tddc

W, MA = 10, 3
GRID = [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5]


def window_stats(data, nu, ni):
    w = tddc.windows_of(data, W)
    C = np.stack([np.bincount(data.item.values[w == t], minlength=ni) for t in range(W)], 1).astype(float)  # (ni, W)
    n = C.sum(0); share = C / n
    ma = pd.DataFrame(share).T.rolling(MA, min_periods=1).mean().T.values
    f_share = np.clip(share[:, -1] + (ma[:, -1] - ma[:, -2]), 0, None)
    prior = {'R': np.log1p(C[:, -1]), 'F': np.log1p(f_share * n[-1])}
    prior = {k: v / v.std() for k, v in prior.items()}
    # personal popularity forecast s_u* (same definition as tddc)
    S = np.full((nu, W), np.nan); u, i = data.user.values, data.item.values
    for t in range(W):
        m = w == t; pw = C[:, t]
        head = np.zeros(ni, bool); head[np.argsort(-pw)[:int(np.ceil(0.2 * ni))]] = True
        hits = np.bincount(u[m], weights=head[i[m]].astype(float), minlength=nu); cnt = np.bincount(u[m], minlength=nu)
        S[cnt > 0, t] = hits[cnt > 0] / cnt[cnt > 0]
    Sf = pd.DataFrame(S).T.ffill().bfill().T.fillna(np.nanmean(S)).values
    sma = pd.DataFrame(Sf).T.rolling(MA, min_periods=1).mean().T.values
    s_star = np.clip(Sf[:, -1] + (sma[:, -1] - sma[:, -2]), 0, 1)
    return prior, s_star / max(s_star.mean(), 1e-6)


class Scorer:
    """rec.evaluate computes U @ I.T, so the prior is appended as one extra dimension: [e_u, lam_u] . [e_i, prior_i]."""
    def __init__(self, U, I, prior, lam_u):
        self.U2 = torch.cat([U, torch.as_tensor(lam_u, dtype=torch.float32)[:, None]], 1)
        self.I2 = torch.cat([I, torch.as_tensor(prior, dtype=torch.float32)[:, None]], 1)

    def eval(self):
        return self

    def all(self):
        return self.U2, self.I2


def heads(pop, ni):
    h = np.zeros(ni, bool); h[np.argsort(-pop)[:int(np.ceil(0.2 * ni))]] = True
    return h


def run(name, base):
    tr, va, te, nu, ni = rec.load(name)
    trg, vag, teg = rec.groups(tr), rec.groups(va), rec.groups(te)
    trva = pd.concat([tr, va])
    pop_tr = np.bincount(tr.item.values, minlength=ni).astype(float)
    pop = np.bincount(trva.item.values, minlength=ni).astype(float)
    mask = {u: np.concatenate([trg.get(u, []), vag.get(u, [])]).astype(np.int64) for u in teg}
    U, I = ddc.base_emb(name, base, 'train'); sc = float((U @ I.T).std())
    U2, I2 = ddc.base_emb(name, base, 'refit'); sc2 = float((U2 @ I2.T).std())
    pri_v, s_v = window_stats(tr, nu, ni); pri_t, s_t = window_stats(trva, nu, ni)
    out = {}
    for pk in ['R', 'F']:
        for lk in ['G', 'P']:
            w_v = s_v if lk == 'P' else np.ones(nu); w_t = s_t if lk == 'P' else np.ones(nu)
            val = {l: rec.evaluate(Scorer(U, I, pri_v[pk], l * sc * w_v), vag, trg, pop_tr, heads(pop_tr, ni), 20)['NDCG@20'] for l in GRID}
            lam = max(val, key=val.get)
            res = rec.evaluate(Scorer(U2, I2, pri_t[pk], lam * sc2 * w_t), teg, mask, pop, heads(pop, ni), 20)
            res.update(lam=lam, val_ndcg=val[lam]); out[f'{pk}-{lk}'] = res
            print(f'  {name} {base} {pk}-{lk} lam {lam} NDCG {res["NDCG@20"]:.4f} AvgPop {res["AvgPop@20"]:.0f} '
                  f'Head {res["HeadRatio@20"]:.2f} TailR {res["TailRecall@20"]:.4f}', flush=True)
    d = os.path.join(rec.ROOT, 'runs', f'{base}_trp'); os.makedirs(d, exist_ok=True)
    json.dump(out, open(os.path.join(d, 'result.json'), 'w'), indent=1)


if __name__ == '__main__':
    for name in ['ml1m', 'douban']:
        for s in range(3):
            run(name, f'{name}_mf_s{s}_lr0.001_reg0.01')
