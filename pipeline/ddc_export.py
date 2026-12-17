"""Refit DDC (seed 0) on the train+valid MF embeddings with the stored best epoch, save its prediction embeddings,
and check the test metrics match the stored result. Also records the refit wall time (for the demo's cost panel)."""
import json, os, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rec, ddc

def go(name, run):
    torch.set_num_threads(2)
    tr, va, te, nu, ni = rec.load(name)
    old = json.load(open(f'runs/{run}_ddc_full_s0/result.json'))['test']
    trva = pd.concat([tr, va]); tvg = rec.groups(trva)
    U2, I2 = ddc.base_emb(name, run, 'refit')
    t0 = time.time()
    m, _, _ = ddc.fit(U2, I2, trva, tvg, nu, ni, 'full', 0, epochs=old['best_epoch'])
    secs = time.time() - t0
    with torch.no_grad():
        Ud, Id = m.all()
    pop = np.bincount(trva.item.values, minlength=ni).astype(float)
    head = np.zeros(ni, bool); head[np.argsort(-pop)[:int(np.ceil(0.2 * ni))]] = True
    trg, vag, teg = rec.groups(tr), rec.groups(va), rec.groups(te)
    mask = {u: np.concatenate([trg.get(u, []), vag.get(u, [])]).astype(np.int64) for u in teg}
    res = rec.evaluate(m, teg, mask, pop, head, 20)
    torch.save({'U': Ud.detach().clone(), 'secs': secs, 'best_epoch': old['best_epoch']}, f'site_build/{name}_ddc_U.pt')
    print(name, 'refit secs', round(secs, 1), 'NDCG new', round(res['NDCG@20'], 4), 'stored', round(old['NDCG@20'], 4), flush=True)

if __name__ == '__main__':
    go(sys.argv[1], sys.argv[2])
