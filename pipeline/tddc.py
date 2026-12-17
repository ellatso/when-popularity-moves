"""Temporal DDC variants (our method). Built on ddc.py (DDC re-implementation), same protocol and metrics.

V1 recent e_pop : e_pop (paper Eq. 4) computed from popularity in the most recent time window of the fine-tuning data,
                  instead of the whole history.
V2 alpha(t)     : alpha_u(t) = alpha_u + gamma * (s_u(t) - mean_s_u). s_u(t) is the user's personal popularity in time
                  window t (share of the user's clicks on that window's top-20% items, CausalEPP Def. 3). Training uses
                  the window of each interaction; prediction uses s_u* forecast by moving-average extrapolation
                  (CausalEPP Eq. 15). gamma is one learned scalar shared by all users.
V3              : V1 + V2.

usage: python src/tddc.py <dataset> <base_run> <v1|v2|v3> [seed]
"""
import json, os, sys, time
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rec, ddc
from ddc import DCFG

TCFG = dict(windows=10, head=0.2, ma=3, delta=1.0)


def windows_of(data, W):
    edges = np.quantile(data.ts.values, np.linspace(0, 1, W + 1))
    return np.clip(np.searchsorted(edges, data.ts.values, side='right') - 1, 0, W - 1)


def personal_popularity(data, w, nu, ni, W):
    """s[u, t] for each window, forward/back-filled over windows where the user is inactive; row z; forecast z*."""
    S = np.full((nu, W), np.nan)
    u_all, i_all = data.user.values, data.item.values
    for t in range(W):
        m = w == t
        pw = np.bincount(i_all[m], minlength=ni)
        head = np.zeros(ni, bool); head[np.argsort(-pw)[:int(np.ceil(TCFG['head'] * ni))]] = True
        hits = np.bincount(u_all[m], weights=head[i_all[m]].astype(float), minlength=nu)
        cnt = np.bincount(u_all[m], minlength=nu)
        S[cnt > 0, t] = hits[cnt > 0] / cnt[cnt > 0]
    mean = np.nanmean(S, axis=1); mean = np.where(np.isnan(mean), 0, mean)
    Sf = pd.DataFrame(S).T.ffill().bfill().T.fillna(0).values          # (nu, W)
    ma = pd.DataFrame(Sf).T.rolling(TCFG['ma'], min_periods=1).mean().T.values
    slope = ma[:, -1] - ma[:, -2]
    s_star = np.clip(Sf[:, -1] + slope * TCFG['delta'], 0, 1)
    z_row = Sf[u_all, w] - mean[u_all]
    z_star = s_star - mean
    return torch.tensor(z_row, dtype=torch.float32), torch.tensor(z_star, dtype=torch.float32), dict(
        mean_s=float(mean.mean()), std_z_star=float(z_star.std()))


class TDDC(ddc.DDC):
    def __init__(self, U, I, e_pop, e_pref, use_time, z_star):
        super().__init__(U, I, e_pop, e_pref, 'full')
        self.use_time, self.z_star = use_time, z_star
        self.g = torch.nn.Parameter(torch.zeros(1))

    def alpha(self, u, z):
        return self.a[u] + (self.g * z if self.use_time else 0)

    def all(self):
        u = torch.arange(self.U.shape[0])
        a = self.alpha(u, self.z_star)[:, None] * self.norm * self.ep
        b = self.b[:, None] * self.norm * self.er
        return self.U + a + b, self.I

    def loss(self, u, i, j, reg, z=None):
        a = self.alpha(u, z)[:, None] * self.norm[u] * self.ep          # rule b_a: negatives use alpha
        b = self.b[u, None] * self.norm[u] * self.er[u]                  # positives use beta
        up, un = self.U[u] + b, self.U[u] + a
        l = -F.logsigmoid((up * self.I[i]).sum(1) - (un * self.I[j]).sum(1)).mean()
        return l + reg * (self.a[u].pow(2).sum() + self.b[u].pow(2).sum()) / len(u)


def fit(U, I, data, groups, nu, ni, variant, seed, epochs=None, val=None):
    torch.manual_seed(seed); np.random.seed(seed)
    W = TCFG['windows']; w = windows_of(data, W)
    counts = np.bincount(data.item.values[w == W - 1] if variant in ('v1', 'v3') else data.item.values, minlength=ni).astype(float)
    ep = ddc.epop(I, counts, DCFG['rho'])
    er = ddc.epref(U, I, groups, nu, DCFG['topk'])
    z_row, z_star, info = personal_popularity(data, w, nu, ni, W)
    m = TDDC(U, I, ep, er, variant in ('v2', 'v3'), z_star)
    opt = torch.optim.Adam([m.a, m.b, m.g], lr=DCFG['lr'])
    ps = set(zip(data.user.values, data.item.values)); uu, ii = data.user.values, data.item.values
    best, best_ep, bad, state = -1, 0, 0, None
    for e in range(1, (epochs or DCFG['max_epochs']) + 1):
        perm = np.random.permutation(len(uu)); tot = 0.
        for s in range(0, len(perm), DCFG['batch']):
            b = perm[s:s + DCFG['batch']]; u, i = uu[b], ii[b]; j = np.random.randint(0, ni, len(b))
            for k in np.where([(x, y) in ps for x, y in zip(u, j)])[0]:
                while (u[k], j[k]) in ps:
                    j[k] = np.random.randint(ni)
            l = m.loss(*map(torch.as_tensor, (u, i, j)), DCFG['reg'], z=z_row[b])
            opt.zero_grad(); l.backward(); opt.step(); tot += l.item() * len(b)
        if val is not None and e % DCFG['eval_every'] == 0:
            v = rec.evaluate(m, *val)['NDCG@20']
            print(f'  {variant} ep {e} loss {tot / len(uu):.4f} val NDCG {v:.4f} gamma {m.g.item():+.3f}', flush=True)
            if v > best:
                best, best_ep, bad, state = v, e, 0, (m.a.detach().clone(), m.b.detach().clone(), m.g.detach().clone())
            else:
                bad += 1
                if bad >= DCFG['patience']:
                    break
    if val is not None:
        m.a.data, m.b.data, m.g.data = state
    return m, best_ep, tot / len(uu), info


def main(name, run, variant, seed=0):
    t0 = time.time()
    tr, va, te, nu, ni = rec.load(name); K = 20
    trg, vag, teg = rec.groups(tr), rec.groups(va), rec.groups(te)
    pop_tr = np.bincount(tr.item.values, minlength=ni).astype(float)
    head_tr = np.zeros(ni, bool); head_tr[np.argsort(-pop_tr)[:int(np.ceil(0.2 * ni))]] = True
    U, I = ddc.base_emb(name, run, 'train')
    _, best_ep, _, _ = fit(U, I, tr, trg, nu, ni, variant, seed, val=(vag, trg, pop_tr, head_tr, K))
    trva = pd.concat([tr, va]); tvg = rec.groups(trva)
    pop = np.bincount(trva.item.values, minlength=ni).astype(float)
    head = np.zeros(ni, bool); head[np.argsort(-pop)[:int(np.ceil(0.2 * ni))]] = True
    U2, I2 = ddc.base_emb(name, run, 'refit')
    m, _, final_loss, info = fit(U2, I2, trva, tvg, nu, ni, variant, seed, epochs=best_ep)
    mask = {u: np.concatenate([trg.get(u, []), vag.get(u, [])]).astype(np.int64) for u in teg}
    res = rec.evaluate(m, teg, mask, pop, head, K)
    res.update(dataset=name, base=run, variant=variant, seed=seed, best_epoch=best_ep, final_train_loss=final_loss,
               gamma=float(m.g.item()), alpha_mean=float(m.a.detach().mean()), beta_mean=float(m.b.detach().mean()),
               minutes=(time.time() - t0) / 60, cfg=dict(DCFG, **TCFG), **info)
    out = os.path.join(rec.ROOT, 'runs', f'{run}_ddc_{variant}_s{seed}'); os.makedirs(out, exist_ok=True)
    json.dump(dict(test=res), open(os.path.join(out, 'result.json'), 'w'), indent=1)
    print('TEST', json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if k != 'cfg'}))


if __name__ == '__main__':
    a = sys.argv
    main(a[1], a[2], a[3], int(a[4]) if len(a) > 4 else 0)
