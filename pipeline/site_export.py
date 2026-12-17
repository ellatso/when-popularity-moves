"""Export everything the in-browser engine needs, plus Python reference numbers to check the JS engine against.

Engine (runs in the browser): MF score = U_u . I_i ; DDC = (U_u + a_u|U_u|e_pop + b_u|U_u|e_pref,u) . I_i (exported as
the DDC prediction embedding); Ours = MF score + lam * sigma * prior_i, prior_i = log1p(recent_i) / std(log1p(recent)),
then calibrate: per-user head quota round(20 * (1 - rho (1 - h_u))) filled from a head-only and a tail-only top-20 pool.

Replay: the models are trained once (train+valid). Step s covers [T_s, T_s + 30 days). Before step s the platform knows
every interaction before T_s; 'recent' = interactions in [T_s - L, T_s) where L = length of the last training window
(10 equal-count windows, as in TRP), so step 0 reproduces the paper evaluation's prior exactly.
"""
import base64, json, os, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rec, ddc, trp, ctrp, eval2, tddc

ROOT = rec.ROOT
OUT = sys.argv[1] if len(sys.argv) > 1 else '/home/claude/when-popularity-moves/data'
K, STEP_DAYS, RHOS = 20, 30, [0, 0.25, 0.5, 0.75, 1.0]
CFG = {'ml1m': dict(base='ml1m_mf_s0_lr0.001_reg0.01', lg='ml1m_lightgcn_s0_lr0.005_reg0.0001', users=None, steps=12),
       'douban': dict(base='douban_mf_s0_lr0.001_reg0.01', lg='douban_lightgcn_s0_lr0.005_reg0.0001', users=1500, steps=12)}


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def rank_lists(A, B, users, mask, head=None, hu=None, rho=None):
    """top-K (or calibrated) lists. A: user rows (len(users), d) aligned with users; B: (ni, d) ; extra: (ni,) additive."""
    S = A @ B.T
    for j, u in enumerate(users):
        m = mask.get(u)
        if m is not None and len(m):
            S[j, m] = -1e9
    if rho is None:
        return torch.topk(S, K).indices.numpy()
    hp = torch.as_tensor(np.where(head, 0., -1e9), dtype=torch.float32)
    tp = -1e9 - hp  # precomputed: (S - 1e9) + 1e9 loses float32 precision
    hv, hi = torch.topk(S + hp, K); tv, ti = torch.topk(S + tp, K)
    ids = torch.cat([hi, ti], 1).numpy(); sc = torch.cat([hv, tv], 1).numpy()
    cand = np.take_along_axis(ids, np.argsort(-sc, 1, kind='stable'), 1)
    if rho == 0:
        return cand[:, :K]
    return eval2.calibrate(cand, head, 1 - rho * (1 - hu), K)


def step_metrics(L, users, truth, head):
    disc = 1 / np.log2(np.arange(2, K + 2)); hits = nd = th = act = 0; tail_tot = 0; ndcgs = []
    for row, u in zip(L, users):
        t = truth.get(u)
        if t is None or not len(t):
            continue
        ts = set(t.tolist()); h = np.array([x in ts for x in row]); act += 1
        hits += int(h.sum()); th += int(sum(1 for x in row if x in ts and not head[x]))
        ndcgs.append((h * disc).sum() / disc[:min(len(ts), K)].sum())
    return dict(active=act, hits=hits, tail_hits=th, ndcg=float(np.mean(ndcgs)) if ndcgs else 0., head_share=float(head[L].mean()))


def export(name):
    c = CFG[name]; torch.set_num_threads(2)
    tr, va, te, nu, ni = rec.load(name); trva = pd.concat([tr, va])
    pop = np.bincount(trva.item.values, minlength=ni).astype(float); head = trp.heads(pop, ni)
    hu_all = ctrp.head_share(trva, head, nu)
    U, I = ddc.base_emb(name, c['base'], 'refit'); sigma = float((U @ I.T).std())
    Ud = torch.load(os.path.join(ROOT, 'site_build', f'{name}_ddc_U.pt'))
    lam = json.load(open(os.path.join(ROOT, 'runs', f"{c['base']}_trp", 'result.json')))['R-G']['lam']
    Ul, Il = ddc.base_emb(name, c['lg'], 'refit'); sigma_l = float((Ul @ Il.T).std())
    lam_l = json.load(open(os.path.join(ROOT, 'runs', f"{c['lg']}_trp", 'result.json')))['R-G']['lam']
    teg = rec.groups(te); users_all = np.array(sorted(teg))
    users = users_all if c['users'] is None else np.sort(np.random.default_rng(0).choice(users_all, c['users'], replace=False))
    # windows exactly as trp.window_stats on train+valid
    edges = np.quantile(trva.ts.values, np.linspace(0, 1, trp.W + 1))
    T0 = int(trva.ts.max()) + 1; Lsec = T0 - float(edges[-2])
    alld = pd.concat([trva, te]).sort_values('ts')
    steps = [T0 + s * STEP_DAYS * 86400 for s in range(c['steps'] + 1)]
    t_rec = time.time()
    recent = np.stack([np.bincount(alld.item.values[(alld.ts.values >= T - Lsec) & (alld.ts.values < T)], minlength=ni) for T in steps[:-1]])
    t_rec = (time.time() - t_rec) / len(steps[:-1])
    w_last = trp.window_stats(trva, nu, ni)[0]['R']  # check step-0 prior parity
    p0 = np.log1p(recent[0]); p0 = p0 / p0.std()
    assert np.allclose(p0, w_last, atol=1e-6), 'step-0 prior differs from TRP'
    # per-user seen before each step (indices into time-sorted test interactions)
    teu = te[te.user.isin(users)].sort_values('ts')
    # monthly item counts over the whole timeline (for trend sparklines)
    mon = pd.to_datetime(alld.ts, unit='s').dt.to_period('M'); months = sorted(mon.unique())
    mi = {m: k for k, m in enumerate(months)}
    trend = np.zeros((len(months), ni), np.float32)
    np.add.at(trend, (mon.map(mi).values, alld.item.values), 1)
    trend = trend / trend.sum(1, keepdims=True) * 1000  # per-mille share each month

    # ---------- Python reference numbers ----------
    ref = {}
    trg, vag = rec.groups(tr), rec.groups(va)
    mask0 = {u: np.concatenate([trg.get(u, []), vag.get(u, [])]).astype(np.int64) for u in users}
    ui = torch.as_tensor(users)
    prior0 = torch.as_tensor(p0, dtype=torch.float32)
    A_mf, A_dd = U[ui], Ud['U'][ui]
    full = {u: teg[u] for u in users}
    for nm, A, B, extra in [('MF', A_mf, I, None), ('DDC', A_dd, I, None)]:
        ref[nm] = eval2.metrics(rank_lists(A, B, users, mask0), users, full, pop, head, K)
    A_t = torch.cat([A_mf, torch.full((len(users), 1), lam * sigma)], 1); B_t = torch.cat([I, prior0[:, None]], 1)
    for rho in RHOS:
        ref[f'Ours|rho={rho}'] = eval2.metrics(rank_lists(A_t, B_t, users, mask0, head, hu_all[users], rho), users, full, pop, head, K)
        ref[f'CalMF|rho={rho}'] = eval2.metrics(rank_lists(A_mf, I, users, mask0, head, hu_all[users], rho), users, full, pop, head, K)
    # replay reference (rho = 1 for ours, plus anchor-only)
    replay = {k: [] for k in ['MF', 'DDC', 'Ours|rho=0', 'Ours|rho=1']}
    seen = {u: set(mask0[u].tolist()) for u in users}
    tsv, tuv, tiv = teu.ts.values, teu.user.values, teu.item.values
    gu = {u: (g.ts.values, g.item.values) for u, g in teu.groupby('user')}
    for s in range(len(steps) - 1):
        a, b = steps[s], steps[s + 1]
        m_s = {u: np.array(sorted(seen[u] | (set(gu[u][1][gu[u][0] < a].tolist()) if u in gu else set())), np.int64) for u in users}
        inw = (tsv >= a) & (tsv < b); truth = {}
        for u, i in zip(tuv[inw], tiv[inw]):
            if i not in m_s[u]:
                truth.setdefault(u, set()).add(i)
        truth = {u: np.array(sorted(v)) for u, v in truth.items()}
        ps = np.log1p(recent[s]); ps = torch.as_tensor(ps / ps.std(), dtype=torch.float32)
        Bs = torch.cat([I, ps[:, None]], 1)
        replay['MF'].append(step_metrics(rank_lists(A_mf, I, users, m_s), users, truth, head))
        replay['DDC'].append(step_metrics(rank_lists(A_dd, I, users, m_s), users, truth, head))
        replay['Ours|rho=0'].append(step_metrics(rank_lists(A_t, Bs, users, m_s, head, hu_all[users], 0), users, truth, head))
        replay['Ours|rho=1'].append(step_metrics(rank_lists(A_t, Bs, users, m_s, head, hu_all[users], 1.0), users, truth, head))
        print(name, 'step', s, {k: (v[-1]['active'], v[-1]['hits'], v[-1]['tail_hits']) for k, v in replay.items()}, flush=True)

    # ---------- write ----------
    seen_u = np.concatenate([mask0[u] for u in users]); seen_off = np.cumsum([0] + [len(mask0[u]) for u in users])
    uidx = {u: k for k, u in enumerate(users)}
    titles = None
    if name == 'ml1m':
        sys.path.insert(0, os.path.join(ROOT, 'demo')); import build_data
        titles = build_data.titles('ml1m', ni)
    D = dict(name=name, nu=len(users), ni=ni, d=int(U.shape[1]), K=K, lam=lam, sigma=sigma, lam_lgcn=lam_l, sigma_lgcn=sigma_l,
             step_days=STEP_DAYS, steps=[int(x) for x in steps], months=[str(m) for m in months],
             users=[int(u) for u in users], hu=[round(float(x), 6) for x in hu_all[users]],
             head=b64(head.astype(np.uint8)), U_mf=b64(A_mf.numpy().astype(np.float32)), U_ddc=b64(A_dd.numpy().astype(np.float32)),
             I=b64(I.numpy().astype(np.float32)), U_lgcn=b64(Ul[ui].numpy().astype(np.float32)), I_lgcn=b64(Il.numpy().astype(np.float32)),
             seen=b64(seen_u.astype(np.int32)), seen_off=b64(np.array(seen_off, np.int32)),
             test_u=b64(np.array([uidx[u] for u in tuv], np.int32)), test_i=b64(tiv.astype(np.int32)), test_t=b64(tsv.astype(np.int32)),
             recent=b64(recent.astype(np.int32)), trend=b64(np.round(trend * 100).clip(0, 65535).astype(np.uint16)),
             titles=titles, ddc_refit_secs=float(Ud['secs']), ddc_best_epoch=int(Ud['best_epoch']), recount_secs=t_rec,
             ref=ref, replay=replay, eval_note='full test period, mask = train+valid')
    os.makedirs(OUT, exist_ok=True)
    s = 'window.WPM = window.WPM || {}; window.WPM.' + name + ' = ' + json.dumps(D) + ';\n'
    open(os.path.join(OUT, f'{name}.js'), 'w').write(s)
    json.dump(dict(ref=ref, replay=replay), open(os.path.join(ROOT, 'site_build', f'{name}_ref.json'), 'w'), indent=1)
    print(name, 'written', round(len(s) / 1e6, 2), 'MB', {k: round(v['NDCG@20'], 4) for k, v in ref.items() if k in ('MF', 'DDC', 'Ours|rho=0', 'Ours|rho=1', 'CalMF|rho=1')})


if __name__ == '__main__':
    for n in sys.argv[2:] or ['ml1m', 'douban']:
        export(n)
