"""Generic evaluation: any score function, optional re-ranking of a candidate list (same metrics as rec.evaluate)."""
import numpy as np, torch


def topk(score_fn, users, mask, K, ncand=None):
    """score_fn(ub) -> torch (len(ub), ni). Returns (rec ids, cand ids, cand scores) for the users."""
    n = ncand or K
    rec_ids = np.zeros((len(users), n), dtype=np.int64); rec_sc = np.zeros((len(users), n), dtype=np.float32)
    for s in range(0, len(users), 2048):
        ub = users[s:s + 2048]
        with torch.no_grad():
            sc = score_fn(ub).clone()
        for j, u in enumerate(ub):
            m = mask.get(u)
            if m is not None and len(m):
                sc[j, m] = -1e9
        v, ix = torch.topk(sc, n)
        rec_ids[s:s + len(ub)] = ix.numpy(); rec_sc[s:s + len(ub)] = v.numpy()
    return rec_ids, rec_sc


def calibrate(cand, head, target, K):
    """Hard quota re-rank: keep round(target_u*K) head items and the rest tail items, each taken in score order."""
    out = np.zeros((len(cand), K), dtype=np.int64)
    for r, row in enumerate(cand):
        nh = int(round(target[r] * K))
        h = row[head[row]]; t = row[~head[row]]
        nh = min(nh, len(h)); nt = min(K - nh, len(t)); nh = K - nt  # fall back if a side runs short
        keep = set(h[:nh].tolist()) | set(t[:nt].tolist())
        out[r] = [x for x in row if x in keep][:K]
    return out


def metrics(rec, users, truth, pop, head, K):
    disc = 1 / np.log2(np.arange(2, K + 2))
    R, N, TR, gt_head = [], [], [], []
    for row, u in zip(rec, users):
        t = set(truth[u].tolist()); hit = np.array([x in t for x in row])
        R.append(hit.sum() / len(t)); N.append((hit * disc).sum() / disc[:min(len(t), K)].sum())
        tail_t = {x for x in t if not head[x]}
        if tail_t:
            TR.append(sum(x in tail_t for x in row) / len(tail_t))
        gt_head.append(head[list(t)].mean())
    rh = head[rec].mean(); gh = float(np.mean(gt_head))
    return {f'Recall@{K}': float(np.mean(R)), f'NDCG@{K}': float(np.mean(N)), f'TailRecall@{K}': float(np.mean(TR)),
            f'AvgPop@{K}': float(pop[rec].mean()), f'HeadRatio@{K}': float(rh), 'HeadRatio_truth': gh,
            'HeadGap': float(rh - gh), f'Coverage@{K}': float(len(np.unique(rec)) / len(pop)), 'eval_users': len(users)}
