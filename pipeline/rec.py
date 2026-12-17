"""MF / LightGCN trained with BPR; full-ranking evaluation with accuracy and popularity metrics.

usage: python src/rec.py <dataset> <mf|lightgcn> [seed]
"""
import json, os, sys, time
import numpy as np, pandas as pd, scipy.sparse as sp, torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = dict(refit=True, dim=64, lr=5e-3, reg=1e-4, layers=3, batch=8192, max_epochs=300, eval_every=5, patience=4, K=20)


def load(name):
    p = os.path.join(ROOT, 'data', 'proc', name)
    tr, va, te = (pd.read_csv(os.path.join(p, f + '.csv')) for f in ['train', 'valid', 'test'])
    st = json.load(open(os.path.join(p, 'stats.json')))
    return tr, va, te, st['users'], st['items']


class MF(nn.Module):
    def __init__(self, nu, ni, d):
        super().__init__()
        self.u = nn.Embedding(nu, d); self.i = nn.Embedding(ni, d)
        nn.init.normal_(self.u.weight, std=0.1); nn.init.normal_(self.i.weight, std=0.1)

    def all(self):
        return self.u.weight, self.i.weight


class LightGCN(MF):
    def __init__(self, nu, ni, d, tr, layers):
        super().__init__(nu, ni, d)
        self.nu, self.layers = nu, layers
        r, c = tr.user.values, tr.item.values + nu
        n = nu + ni
        A = sp.coo_matrix((np.ones(2 * len(r)), (np.r_[r, c], np.r_[c, r])), shape=(n, n)).tocsr()
        deg = np.asarray(A.sum(1)).ravel(); dinv = np.power(deg, -0.5, where=deg > 0)
        A = sp.diags(dinv) @ A @ sp.diags(dinv); A = A.tocoo()
        self.A = torch.sparse_coo_tensor(np.vstack([A.row, A.col]), A.data.astype(np.float32), (n, n)).coalesce()

    def all(self):
        e = torch.cat([self.u.weight, self.i.weight]); out = [e]
        for _ in range(self.layers):
            e = torch.sparse.mm(self.A, e); out.append(e)
        e = torch.stack(out).mean(0)
        return e[:self.nu], e[self.nu:]


def evaluate(model, truth, mask, pop, head, K):
    """truth/mask: dict user -> np.array of items. Returns metric dict."""
    model.eval()
    with torch.no_grad():
        U, I = model.all()
    users = np.array(sorted(truth)); rec = np.zeros((len(users), K), dtype=np.int64)
    for s in range(0, len(users), 2048):
        ub = users[s:s + 2048]
        sc = (U[ub] @ I.T).clone()
        for j, u in enumerate(ub):
            m = mask.get(u)
            if m is not None and len(m):
                sc[j, m] = -1e9
        rec[s:s + len(ub)] = torch.topk(sc, K).indices.numpy()
    disc = 1 / np.log2(np.arange(2, K + 2))
    R, N, TR, gt_head, tail_users = [], [], [], [], 0
    for row, u in zip(rec, users):
        t = set(truth[u].tolist()); hit = np.array([x in t for x in row])
        R.append(hit.sum() / len(t))
        idcg = disc[:min(len(t), K)].sum(); N.append((hit * disc).sum() / idcg)
        tail_t = {x for x in t if not head[x]}
        if tail_t:
            TR.append(sum(x in tail_t for x in row) / len(tail_t))
        gt_head.append(head[list(t)].mean())
    rec_head = head[rec].mean(); gt_h = float(np.mean(gt_head))
    return {f'Recall@{K}': float(np.mean(R)), f'NDCG@{K}': float(np.mean(N)), f'TailRecall@{K}': float(np.mean(TR)),
            f'AvgPop@{K}': float(pop[rec].mean()), f'HeadRatio@{K}': float(rec_head), 'HeadRatio_truth': gt_h,
            'HeadGap': float(rec_head - gt_h), f'Coverage@{K}': float(len(np.unique(rec)) / len(pop)), 'eval_users': len(users)}


def groups(df):
    return {u: g.item.values for u, g in df.groupby('user')}


def main(name, model_name, seed=0, tag=''):
    torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(os.cpu_count())
    tr, va, te, nu, ni = load(name); K = CFG['K']
    pop = np.bincount(tr.item.values, minlength=ni).astype(float)
    head = np.zeros(ni, bool); head[np.argsort(-pop)[:int(np.ceil(0.2 * ni))]] = True
    tr_g = groups(tr); va_g = groups(va); te_g = groups(te)
    te_mask = {u: np.concatenate([tr_g.get(u, []), va_g.get(u, [])]).astype(np.int64) for u in te_g}
    model = MF(nu, ni, CFG['dim']) if model_name == 'mf' else LightGCN(nu, ni, CFG['dim'], tr, CFG['layers'])
    opt = torch.optim.Adam(model.parameters(), lr=CFG['lr'])
    pos_set = set(zip(tr.user.values, tr.item.values)); uu, ii = tr.user.values, tr.item.values
    best, best_ep, bad, log = -1, 0, 0, []
    out = os.path.join(ROOT, 'runs', f'{name}_{model_name}_s{seed}' + (f'_{tag}' if tag else '')); os.makedirs(out, exist_ok=True)
    t0 = time.time()
    for ep in range(1, CFG['max_epochs'] + 1):
        model.train(); perm = np.random.permutation(len(uu)); tot = 0.
        for s in range(0, len(perm), CFG['batch']):
            b = perm[s:s + CFG['batch']]; u, i = uu[b], ii[b]
            j = np.random.randint(0, ni, len(b))
            for k in np.where([(a, c) in pos_set for a, c in zip(u, j)])[0]:  # resample false negatives
                while (u[k], j[k]) in pos_set:
                    j[k] = np.random.randint(ni)
            U, I = model.all()
            u_t, i_t, j_t = map(torch.as_tensor, (u, i, j))
            eu, ei, ej = U[u_t], I[i_t], I[j_t]
            loss = -torch.nn.functional.logsigmoid((eu * ei).sum(1) - (eu * ej).sum(1)).mean()
            e0u, e0i, e0j = model.u(u_t), model.i(i_t), model.i(j_t)
            loss = loss + CFG['reg'] * (e0u.pow(2).sum() + e0i.pow(2).sum() + e0j.pow(2).sum()) / (2 * len(b))
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        msg = f'ep {ep} loss {tot / len(uu):.4f} {time.time() - t0:.0f}s'
        if ep % CFG['eval_every'] == 0:
            v = evaluate(model, va_g, tr_g, pop, head, K); msg += f" val NDCG {v[f'NDCG@{K}']:.4f} R {v[f'Recall@{K}']:.4f}"
            log.append(dict(epoch=ep, loss=tot / len(uu), **v))
            if v[f'NDCG@{K}'] > best:
                best, best_ep, bad = v[f'NDCG@{K}'], ep, 0
                torch.save(model.state_dict(), os.path.join(out, 'best.pt'))
            else:
                bad += 1
                if bad >= CFG['patience']:
                    print(msg, flush=True); break
        print(msg, flush=True)
    model.load_state_dict(torch.load(os.path.join(out, 'best.pt')))
    if CFG['refit']:  # retrain on train+valid for best_ep epochs, then test (closes the temporal gap)
        trva = pd.concat([tr, va]); torch.manual_seed(seed); np.random.seed(seed)
        pop = np.bincount(trva.item.values, minlength=ni).astype(float)
        head = np.zeros(ni, bool); head[np.argsort(-pop)[:int(np.ceil(0.2 * ni))]] = True
        model = MF(nu, ni, CFG['dim']) if model_name == 'mf' else LightGCN(nu, ni, CFG['dim'], trva, CFG['layers'])
        opt = torch.optim.Adam(model.parameters(), lr=CFG['lr'])
        ps = set(zip(trva.user.values, trva.item.values)); U2, I2 = trva.user.values, trva.item.values
        for ep in range(best_ep):
            perm = np.random.permutation(len(U2))
            for s in range(0, len(perm), CFG['batch']):
                b = perm[s:s + CFG['batch']]; u, i = U2[b], I2[b]; j = np.random.randint(0, ni, len(b))
                for k in np.where([(a, c) in ps for a, c in zip(u, j)])[0]:
                    while (u[k], j[k]) in ps:
                        j[k] = np.random.randint(ni)
                Ua, Ia = model.all(); u_t, i_t, j_t = map(torch.as_tensor, (u, i, j))
                eu, ei, ej = Ua[u_t], Ia[i_t], Ia[j_t]
                loss = -torch.nn.functional.logsigmoid((eu * ei).sum(1) - (eu * ej).sum(1)).mean()
                loss = loss + CFG['reg'] * (model.u(u_t).pow(2).sum() + model.i(i_t).pow(2).sum() + model.i(j_t).pow(2).sum()) / (2 * len(b))
                opt.zero_grad(); loss.backward(); opt.step()
            print(f'refit ep {ep + 1}/{best_ep}', flush=True)
    res = evaluate(model, te_g, te_mask, pop, head, K)
    with torch.no_grad():
        U, I = model.all()
    torch.save({'U': U.detach().clone(), 'I': I.detach().clone()}, os.path.join(out, 'emb.pt'))
    res.update(dataset=name, model=model_name, seed=seed, tag=tag, best_epoch=best_ep, train_minutes=(time.time() - t0) / 60, cfg=CFG)
    json.dump(dict(test=res, val_log=log), open(os.path.join(out, 'result.json'), 'w'), indent=1)
    print('TEST', json.dumps(res))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0)
