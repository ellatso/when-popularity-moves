"""PDA baseline (Zhang et al., SIGIR 2021, "Causal Intervention for Leveraging Popularity Bias in Recommendation").

Training (PD): P(u,i,t) = ELU'(e_u . e_i) * m_{i,t}^gamma, BPR on P, where m_{i,t} is item i's share of interactions in
the time stage t of the training interaction (W=10 equal-size stages, as in TRP). Inference:
  PD  : ELU'(e_u . e_i)                      (popularity removed)
  PDA : ELU'(e_u . e_i) * m~_i^gamma~        (m~ = share in the most recent stage; gamma~ tuned on valid)
Same protocol as everything else: select epoch and gamma, gamma~ on valid with the train-only model; refit on
train+valid for best_epoch; stages recomputed on train+valid for the test.

usage: python src/pda.py <dataset> <seed> [gammas comma-separated]
"""
import json, os, sys, time
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rec, tddc, eval2

W = 10
GT_GRID = [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]


def stage_pop(data, ni):
    w = tddc.windows_of(data, W)
    C = np.stack([np.bincount(data.item.values[w == t], minlength=ni) for t in range(W)], 1).astype(float)
    M = (C + 1) / (C.sum(0, keepdims=True) + ni)  # smoothed share per stage
    return w, M


def elu1(x):
    return F.elu(x) + 1


def train(data, nu, ni, gamma, seed, epochs=None, val=None):
    """epochs=None: early-stop on val (dict with groups/mask); else fixed epochs. Returns model, best_ep, log."""
    torch.manual_seed(seed); np.random.seed(seed)
    cfg = dict(rec.CFG, lr=1e-3, reg=1e-2)
    w, M = stage_pop(data, ni); logM = torch.as_tensor(np.log(M), dtype=torch.float32)
    model = rec.MF(nu, ni, cfg['dim']); opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    uu, ii, ww = data.user.values, data.item.values, w
    pos = set(zip(uu, ii)); best, best_ep, bad, state = -1, 0, 0, None
    for ep in range(1, (epochs or cfg['max_epochs']) + 1):
        perm = np.random.permutation(len(uu))
        for s in range(0, len(perm), cfg['batch']):
            b = perm[s:s + cfg['batch']]; u, i, t = uu[b], ii[b], ww[b]; j = np.random.randint(0, ni, len(b))
            for k in np.where([(a, c) in pos for a, c in zip(u, j)])[0]:
                while (u[k], j[k]) in pos:
                    j[k] = np.random.randint(ni)
            u_t, i_t, j_t, t_t = map(torch.as_tensor, (u, i, j, t))
            eu, ei, ej = model.u(u_t), model.i(i_t), model.i(j_t)
            pi = elu1((eu * ei).sum(1)) * torch.exp(gamma * logM[i_t, t_t])
            pj = elu1((eu * ej).sum(1)) * torch.exp(gamma * logM[j_t, t_t])
            loss = -F.logsigmoid(pi - pj).mean() + cfg['reg'] * (eu.pow(2).sum() + ei.pow(2).sum() + ej.pow(2).sum()) / (2 * len(b))
            opt.zero_grad(); loss.backward(); opt.step()
        if epochs is None and ep % cfg['eval_every'] == 0:
            v = score_eval(model, None, 0, val['truth'], val['mask'], val['pop'], val['head'])['NDCG@20']
            if v > best:
                best, best_ep, bad = v, ep, 0; state = {k: x.clone() for k, x in model.state_dict().items()}
            else:
                bad += 1
                if bad >= cfg['patience']:
                    break
    if state is not None:
        model.load_state_dict(state)
    return model, (best_ep if epochs is None else epochs), M


def score_eval(model, mt, gt, truth, mask, pop, head, K=20):
    U, I = model.u.weight.detach(), model.i.weight.detach()
    adj = None if (mt is None or gt == 0) else torch.as_tensor(mt ** gt, dtype=torch.float32)
    fn = (lambda ub: elu1(U[ub] @ I.T)) if adj is None else (lambda ub: elu1(U[ub] @ I.T) * adj)
    users = np.array(sorted(truth))
    r, _ = eval2.topk(fn, users, mask, K)
    return eval2.metrics(r, users, truth, pop, head, K)


def heads(pop, ni):
    h = np.zeros(ni, bool); h[np.argsort(-pop)[:int(np.ceil(0.2 * ni))]] = True
    return h


def run(name, seed, gammas):
    torch.set_num_threads(os.cpu_count())
    tr, va, te, nu, ni = rec.load(name)
    trg, vag, teg = rec.groups(tr), rec.groups(va), rec.groups(te)
    pop_tr = np.bincount(tr.item.values, minlength=ni).astype(float)
    val = dict(truth=vag, mask=trg, pop=pop_tr, head=heads(pop_tr, ni))
    best = None; t0 = time.time()
    for g in gammas:
        m, ep, M = train(tr, nu, ni, g, seed, val=val)
        vals = {gt: score_eval(m, M[:, -1], gt, **val)['NDCG@20'] for gt in GT_GRID}
        gt = max(vals, key=vals.get)
        print(f'{name} s{seed} gamma {g} ep {ep} PD {vals[0]:.4f} PDA(gt={gt}) {vals[gt]:.4f}  {time.time() - t0:.0f}s', flush=True)
        if best is None or vals[gt] > best[3]:
            best = (g, ep, gt, vals[gt], vals[0])
    g, ep, gt, vbest, _ = best
    trva = pd.concat([tr, va]); pop = np.bincount(trva.item.values, minlength=ni).astype(float)
    mask = {u: np.concatenate([trg.get(u, []), vag.get(u, [])]).astype(np.int64) for u in teg}
    m, _, M = train(trva, nu, ni, g, seed, epochs=ep)
    out = {'PD': score_eval(m, None, 0, teg, mask, pop, heads(pop, ni)),
           'PDA': score_eval(m, M[:, -1], gt, teg, mask, pop, heads(pop, ni))}
    for k in out:
        out[k].update(gamma=g, gamma_tilde=gt if k == 'PDA' else 0, best_epoch=ep, val_ndcg=vbest)
        print(f'TEST {name} s{seed} {k} NDCG {out[k]["NDCG@20"]:.4f} AvgPop {out[k]["AvgPop@20"]:.0f} '
              f'Head {out[k]["HeadRatio@20"]:.2f} TailR {out[k]["TailRecall@20"]:.4f}', flush=True)
    d = os.path.join(rec.ROOT, 'runs', f'{name}_pda_s{seed}'); os.makedirs(d, exist_ok=True)
    json.dump(out, open(os.path.join(d, 'result.json'), 'w'), indent=1)


if __name__ == '__main__':
    gs = [float(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else [0.05, 0.1, 0.2]
    run(sys.argv[1], int(sys.argv[2]), gs)
