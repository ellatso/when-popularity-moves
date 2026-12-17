"""DDC (Liu et al., KDD 2026) re-implemented on top of our frozen MF / LightGCN embeddings.

Follows the paper (Eq. 4 e_pop, Eq. 11-14) and the official code (github.com/LingFeng-Liu-AI/DDC, mfddc.py):
  * alpha/beta terms are scaled by the user's embedding norm:  e_u + a_u*||e_u||*e_pop + b_u*||e_u||*e_pref,u
  * e_pref,u = normalize(mean of L2-normalized embeddings of the user's top-k% interacted items, ranked by e_u.e_i)
  * a_u, b_u ~ U(-0.5, 0.5); L2 reg on a, b; Adam; BPR with loss rule 'b_a' (pos uses beta, neg uses alpha).
Differences from the official code (documented on purpose):
  * e_pop uses the paper's Eq. 4 (head 5% centroid - tail 5% centroid), not the notebook's PCA reader.

Protocol (same as rec.py): fine-tune on train with the train-only base model, early-stop on valid;
then rebuild e_pop / e_pref from the train+valid base model and fine-tune on train+valid for the best epoch count.

usage: python src/ddc.py <dataset> <run_name> [variant] [seed]
variants: full | no_pop (w/o alpha at prediction) | no_pref (w/o beta) | random_pop (random direction instead of e_pop)
"""
import json, os, sys, time
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rec

DCFG = dict(epop='centroid', lr=1e-3, reg=1e-4, batch=8192, topk=0.3, rho=0.05, rule='b_a', eval_every=2, patience=3, max_epochs=200)


def epop(I, pop, rho):
    o = np.argsort(-pop, kind='stable'); n = max(1, int(round(rho * len(o))))
    v = I[o[:n]].mean(0) - I[o[-n:]].mean(0)
    return F.normalize(v, dim=0)


def epop_pca(I, pop, seed=2020):
    """Official get_e_pop.ipynb: contrast pairs (low-count item, high-count item), PCA on pair differences,
    thresholds chosen from item_bins by held-out pair accuracy. Sign oriented so popular items project positive."""
    from sklearn.decomposition import PCA
    bins = [0, 5, 10, 15, 20, 30, 50, 75, 100, 200, 400, np.inf]
    rng = np.random.RandomState(seed); best = (-1, None, None); bkey = (-1, -1)
    E = I.numpy()
    for lo in bins:
        for hi in bins:
            if not lo < hi or not np.isfinite(hi):
                continue
            L = np.where(pop <= lo)[0]; H = np.where(pop >= hi)[0]
            if len(L) < 10 or len(H) < 10:
                continue
            L, H = rng.permutation(L), rng.permutation(H); n = min(len(L), len(H)); ntr = int(n * 0.8)
            D = E[H[:ntr]] - E[L[:ntr]]; D = D - D.mean(0)
            v = PCA(1).fit(D).components_[0]
            if (E[H[:ntr]] @ v).mean() < (E[L[:ntr]] @ v).mean():
                v = -v
            acc = ((E[H[ntr:n]] @ v) > (E[L[ntr:n]] @ v)).mean() if n > ntr else 0
            key = (round(float(acc), 3), hi - lo)  # ties (acc often 1.0): prefer the widest low/high gap
            if key > bkey:
                bkey, best = key, (acc, v, (lo, hi))
    print(f'  pca e_pop thresholds {best[2]} pair acc {best[0]:.3f}', flush=True)
    return F.normalize(torch.tensor(best[1], dtype=torch.float32), dim=0)


def epref(U, I, groups, nu, topk):
    out = torch.zeros_like(U); In = F.normalize(I, dim=1)
    for u, items in groups.items():
        it = torch.as_tensor(items)
        sc = I[it] @ U[u]
        sel = it[torch.argsort(sc, descending=True)[:max(1, int(len(it) * topk))]]
        out[u] = F.normalize(In[sel].mean(0), dim=0)
    return out


class DDC(torch.nn.Module):
    def __init__(self, U, I, e_pop, e_pref, variant):
        super().__init__()
        self.U, self.I, self.ep, self.er, self.variant = U, I, e_pop, e_pref, variant
        n = U.shape[0]; self.norm = U.norm(dim=1, keepdim=True)
        self.a = torch.nn.Parameter(torch.empty(n).uniform_(-0.5, 0.5))
        self.b = torch.nn.Parameter(torch.empty(n).uniform_(-0.5, 0.5))

    def terms(self, u):
        a = self.a[u, None] * self.norm[u] * self.ep
        b = self.b[u, None] * self.norm[u] * self.er[u]
        return a, b

    def all(self):  # prediction embedding (Eq. 14)
        u = torch.arange(self.U.shape[0]); a, b = self.terms(u)
        if self.variant == 'no_pop':
            a = 0
        if self.variant == 'no_pref':
            b = 0
        return self.U + a + b, self.I

    def loss(self, u, i, j, reg):
        a, b = self.terms(u); T = {'a': a, 'b': b, '': 0}
        pos_r, neg_r = DCFG['rule'].split('_')
        up = self.U[u] + sum(T[c] for c in pos_r); un = self.U[u] + sum(T[c] for c in neg_r)
        l = -F.logsigmoid((up * self.I[i]).sum(1) - (un * self.I[j]).sum(1)).mean()
        return l + reg * (self.a[u].pow(2).sum() + self.b[u].pow(2).sum()) / len(u)

    def eval(self):
        return self


def base_emb(name, run, which):
    """which='train': best.pt (train-only checkpoint); 'refit': emb.pt (train+valid)."""
    tr, va, te, nu, ni = rec.load(name)
    if which == 'refit':
        e = torch.load(os.path.join(rec.ROOT, 'runs', run, 'emb.pt')); return e['U'], e['I']
    sd = torch.load(os.path.join(rec.ROOT, 'runs', run, 'best.pt'))
    m = rec.MF(nu, ni, rec.CFG['dim']) if '_mf_' in run else rec.LightGCN(nu, ni, rec.CFG['dim'], tr, rec.CFG['layers'])
    m.load_state_dict(sd)
    with torch.no_grad():
        U, I = m.all()
    return U.detach().clone(), I.detach().clone()


def fit(U, I, data, groups, nu, ni, variant, seed, epochs=None, val=None):
    torch.manual_seed(seed); np.random.seed(seed)
    pop = np.bincount(data.item.values, minlength=ni).astype(float)
    ep = epop(I, pop, DCFG['rho']) if DCFG['epop'] == 'centroid' else epop_pca(I, pop)
    if variant == 'random_pop':
        ep = F.normalize(torch.randn(I.shape[1]), dim=0)
    er = epref(U, I, groups, nu, DCFG['topk'])
    m = DDC(U, I, ep, er, variant)
    opt = torch.optim.Adam([m.a, m.b], lr=DCFG['lr'])
    ps = set(zip(data.user.values, data.item.values)); uu, ii = data.user.values, data.item.values
    best, best_ep, bad, state = -1, 0, 0, None
    for e in range(1, (epochs or DCFG['max_epochs']) + 1):
        perm = np.random.permutation(len(uu)); tot = 0.
        for s in range(0, len(perm), DCFG['batch']):
            b = perm[s:s + DCFG['batch']]; u, i = uu[b], ii[b]; j = np.random.randint(0, ni, len(b))
            for k in np.where([(x, y) in ps for x, y in zip(u, j)])[0]:
                while (u[k], j[k]) in ps:
                    j[k] = np.random.randint(ni)
            l = m.loss(*map(torch.as_tensor, (u, i, j)), DCFG['reg'])
            opt.zero_grad(); l.backward(); opt.step(); tot += l.item() * len(b)
        if val is not None and e % DCFG['eval_every'] == 0:
            v = rec.evaluate(m, *val)['NDCG@20']
            print(f'  ddc ep {e} loss {tot / len(uu):.4f} val NDCG {v:.4f}', flush=True)
            if v > best:
                best, best_ep, bad, state = v, e, 0, (m.a.detach().clone(), m.b.detach().clone())
            else:
                bad += 1
                if bad >= DCFG['patience']:
                    break
    if val is not None:
        m.a.data, m.b.data = state
    return m, best_ep, tot / len(uu)


def main(name, run, variant='full', seed=0):
    t0 = time.time()
    tr, va, te, nu, ni = rec.load(name); K = 20
    trg, vag, teg = rec.groups(tr), rec.groups(va), rec.groups(te)
    pop_tr = np.bincount(tr.item.values, minlength=ni).astype(float)
    head_tr = np.zeros(ni, bool); head_tr[np.argsort(-pop_tr)[:int(np.ceil(0.2 * ni))]] = True
    U, I = base_emb(name, run, 'train')
    _, best_ep, _ = fit(U, I, tr, trg, nu, ni, variant, seed, val=(vag, trg, pop_tr, head_tr, K))
    trva = pd.concat([tr, va]); tvg = rec.groups(trva)
    pop = np.bincount(trva.item.values, minlength=ni).astype(float)
    head = np.zeros(ni, bool); head[np.argsort(-pop)[:int(np.ceil(0.2 * ni))]] = True
    U2, I2 = base_emb(name, run, 'refit')
    m, _, final_loss = fit(U2, I2, trva, tvg, nu, ni, variant, seed, epochs=best_ep)
    mask = {u: np.concatenate([trg.get(u, []), vag.get(u, [])]).astype(np.int64) for u in teg}
    res = rec.evaluate(m, teg, mask, pop, head, K)
    res.update(dataset=name, base=run, variant=variant, seed=seed, best_epoch=best_ep, final_train_loss=final_loss,
               alpha_mean=float(m.a.detach().mean()), beta_mean=float(m.b.detach().mean()), minutes=(time.time() - t0) / 60, cfg=DCFG)
    out = os.path.join(rec.ROOT, 'runs', f'{run}_ddc_{variant}' + ('' if DCFG['epop'] == 'centroid' else '_pca') + f'_s{seed}'); os.makedirs(out, exist_ok=True)
    json.dump(dict(test=res), open(os.path.join(out, 'result.json'), 'w'), indent=1)
    print('TEST', json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if k != 'cfg'}))


if __name__ == '__main__':
    a = sys.argv
    if len(a) > 5:
        DCFG['epop'] = a[5]
    main(a[1], a[2], a[3] if len(a) > 3 else 'full', int(a[4]) if len(a) > 4 else 0)
