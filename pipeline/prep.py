"""Preprocess datasets: dedupe, 10-core filter, global chronological 80/10/10 split.

Output (data/proc/<name>/):
  train.csv, valid.csv, test.csv  columns: user,item,ts  (contiguous ids from train)
  stats.json
"""
import json, os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'data', 'raw')
OUT = os.path.join(ROOT, 'data', 'proc')


def load(name):
    if name == 'ml1m':
        d = pd.read_csv(os.path.join(RAW, 'ml1m_ratings.csv'), sep='\t', index_col=0)
        d = d.rename(columns={'user_id': 'user', 'movie_id': 'item', 'timestamp': 'ts'})
    elif name == 'douban':
        p = os.path.join(RAW, 'douban', 'data')
        d = pd.concat([pd.read_csv(os.path.join(p, f), sep='\t') for f in ['train.tsv', 'valid.tsv', 'test.tsv']])
        d = d.rename(columns={'UserId': 'user', 'ItemId': 'item', 'Timestamp': 'ts'})
    else:
        raise ValueError(name)
    d = d[['user', 'item', 'ts']].copy()
    d['ts'] = d['ts'].astype('int64')
    return d


def kcore(d, k):
    while True:
        uc = d.user.value_counts(); ic = d.item.value_counts()
        keep = d.user.map(uc).ge(k) & d.item.map(ic).ge(k)
        if keep.all():
            return d
        d = d[keep]


def gini(x):
    x = np.sort(np.asarray(x, dtype=float)); n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def main(name, k=10, q=(0.8, 0.9), split='time'):
    out_name = name if split == 'time' else f'{name}_{split}'
    raw = load(name)
    n_raw = len(raw)
    d = raw.sort_values('ts').drop_duplicates(['user', 'item'], keep='first')
    d = kcore(d, k)
    if split == 'random':  # as in DDC's official config: RecBole RS [0.8,0.1,0.1] with random order 'RO'
        d = d.sample(frac=1, random_state=2020); n = len(d)
        tr, va, te = d.iloc[:int(.8 * n)], d.iloc[int(.8 * n):int(.9 * n)], d.iloc[int(.9 * n):]
        t1, t2 = tr.ts.max(), va.ts.max()
    else:
        t1, t2 = d.ts.quantile(q[0]), d.ts.quantile(q[1])
        tr = d[d.ts <= t1]; va = d[(d.ts > t1) & (d.ts <= t2)]; te = d[d.ts > t2]
    # keep only users/items seen in training (cannot score unseen ids)
    us, its = set(tr.user), set(tr.item)
    va = va[va.user.isin(us) & va.item.isin(its)]
    te = te[te.user.isin(us) & te.item.isin(its)]
    umap = {u: i for i, u in enumerate(sorted(us))}; imap = {u: i for i, u in enumerate(sorted(its))}
    os.makedirs(os.path.join(OUT, out_name), exist_ok=True)
    for df, f in [(tr, 'train'), (va, 'valid'), (te, 'test')]:
        df = df.assign(user=df.user.map(umap), item=df.item.map(imap))
        df.to_csv(os.path.join(OUT, out_name, f + '.csv'), index=False)
    pop = tr.item.value_counts().values
    head_n = int(np.ceil(0.2 * len(pop)))
    fmt = lambda t: str(pd.to_datetime(int(t), unit='s').date())
    st = dict(dataset=out_name, split=split, raw_interactions=n_raw, after_kcore=len(d), k_core=k,
              users=len(us), items=len(its), train=len(tr), valid=len(va), test=len(te),
              valid_users=int(va.user.nunique()), test_users=int(te.user.nunique()),
              density=len(tr) / (len(us) * len(its)),
              time_start=fmt(d.ts.min()), cut_train=fmt(t1), cut_valid=fmt(t2), time_end=fmt(d.ts.max()),
              item_pop_gini=gini(pop), head20_share_of_train=float(pop[:head_n].sum() / pop.sum()))
    json.dump(st, open(os.path.join(OUT, out_name, 'stats.json'), 'w'), indent=1)
    print(json.dumps(st, indent=1))


if __name__ == '__main__':
    main(sys.argv[1], split=sys.argv[2] if len(sys.argv) > 2 else 'time')
