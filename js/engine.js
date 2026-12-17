/* When Popularity Moves — in-browser recommendation engine.
 * Same logic as the Python experiments (src/trp.py, src/ctrp.py, src/eval2.py); checked to match them in tests/parity.js.
 *   MF        score(u,i) = U_u · I_i
 *   DDC       score(u,i) = U'_u · I_i   (U' = DDC prediction embedding: U_u + a_u|U_u| e_pop + b_u|U_u| e_pref,u)
 *   Ours ①    score(u,i) = U_u · I_i + λ σ p_i(t),  p_i(t) = log(1+n_i^recent(t)) / std_j log(1+n_j^recent(t))
 *   Ours ②    top-20 with k_u = round(20·[1 − ρ(1 − h_u)]) popular items (from a popular-only pool) + the rest niche
 */
(function (root) {
  'use strict';
  const K = 20;

  function b64(s, Type) {
    let bin;
    if (typeof atob === 'function') bin = atob(s); else bin = Buffer.from(s, 'base64').toString('binary');
    const buf = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) buf[i] = bin.charCodeAt(i);
    return new Type(buf.buffer);
  }
  // Python's round(): half to even
  function pyRound(x) {
    const f = Math.floor(x), d = x - f;
    if (Math.abs(d - 0.5) < 1e-12) return f % 2 === 0 ? f : f + 1;
    return Math.round(x);
  }

  class Engine {
    constructor(D) {
      this.D = D; this.nu = D.nu; this.ni = D.ni; this.d = D.d;
      this.head = b64(D.head, Uint8Array);
      this.emb = {
        mf: { U: b64(D.U_mf, Float32Array), I: b64(D.I, Float32Array), lam: D.lam, sigma: D.sigma },
        lgcn: { U: b64(D.U_lgcn, Float32Array), I: b64(D.I_lgcn, Float32Array), lam: D.lam_lgcn, sigma: D.sigma_lgcn },
        ddc: { U: b64(D.U_ddc, Float32Array), I: b64(D.I, Float32Array) },
      };
      this.seen = b64(D.seen, Int32Array); this.seenOff = b64(D.seen_off, Int32Array);
      this.tu = b64(D.test_u, Int32Array); this.ti = b64(D.test_i, Int32Array); this.tt = b64(D.test_t, Int32Array);
      this.recent = b64(D.recent, Int32Array); this.trendRaw = b64(D.trend, Uint16Array);
      this.nMonths = D.months.length; this.steps = D.steps; this.nSteps = D.steps.length - 1; this.hu = D.hu;
      // per-user test interactions (time-sorted)
      this.userTests = Array.from({ length: this.nu }, () => []);
      for (let k = 0; k < this.tu.length; k++) this.userTests[this.tu[k]].push([this.tt[k], this.ti[k]]);
      this.prior = [];
      for (let s = 0; s < this.nSteps; s++) this.prior.push(this.priorAt(s));
      this.baseCache = {};
    }
    // ---------- data helpers ----------
    priorAt(s) {
      const ni = this.ni, p = new Float32Array(ni); let m = 0, v = 0;
      for (let i = 0; i < ni; i++) { p[i] = Math.log1p(this.recent[s * ni + i]); m += p[i]; }
      m /= ni; for (let i = 0; i < ni; i++) v += (p[i] - m) * (p[i] - m);
      const sd = Math.sqrt(v / ni); for (let i = 0; i < ni; i++) p[i] /= sd;   // numpy std (ddof=0)
      return p;
    }
    trend(i) { const a = []; for (let m = 0; m < this.nMonths; m++) a.push(this.trendRaw[m * this.ni + i] / 100); return a; }
    monthIndexOf(ts) { const dt = new Date(ts * 1000); const key = dt.getUTCFullYear() + '-' + String(dt.getUTCMonth() + 1).padStart(2, '0'); return this.D.months.indexOf(key); }
    // items the platform knows the user has interacted with before time T (train+valid + earlier test)
    maskSet(u, T) {
      const s = new Set();
      for (let k = this.seenOff[u]; k < this.seenOff[u + 1]; k++) s.add(this.seen[k]);
      if (T !== null) for (const [t, i] of this.userTests[u]) if (t < T) s.add(i);
      return s;
    }
    truthAt(u, s, mask) {   // what the user actually watched during step s (new items only)
      const a = this.steps[s], b = this.steps[s + 1], out = new Set();
      for (const [t, i] of this.userTests[u]) if (t >= a && t < b && !mask.has(i)) out.add(i);
      return out;
    }
    truthAll(u) { const out = new Set(); for (const [, i] of this.userTests[u]) out.add(i); return out; }
    // ---------- scoring ----------
    base(model, u) {   // backbone scores for one user (cached per model)
      const key = model; let c = this.baseCache[key];
      if (!c) c = this.baseCache[key] = new Array(this.nu);
      if (c[u]) return c[u];
      const E = this.emb[model], d = this.d, ni = this.ni, out = new Float32Array(ni), U = E.U, I = E.I, o = u * d;
      for (let i = 0; i < ni; i++) { let s = 0; const q = i * d; for (let k = 0; k < d; k++) s += U[o + k] * I[q + k]; out[i] = s; }
      return (c[u] = out);
    }
    scores(engine, u, s, backbone = 'mf') {
      if (engine === 'DDC') return this.base('ddc', u);
      const b = this.base(backbone, u);
      if (engine === 'MF') return b;
      const E = this.emb[backbone], c = E.lam * E.sigma, p = this.prior[s], out = new Float32Array(this.ni);
      for (let i = 0; i < this.ni; i++) out[i] = Math.fround(b[i] + Math.fround(c * p[i]));
      return out;
    }
    // top-n of score among items not masked (optionally restricted to popular/niche)
    topN(sc, mask, n, only) {
      const ids = [], vals = [];
      for (let i = 0; i < sc.length; i++) {
        if (mask.has(i)) continue;
        if (only === 'head' && !this.head[i]) continue;
        if (only === 'tail' && this.head[i]) continue;
        const v = sc[i];
        if (ids.length < n) {
          let j = ids.length; ids.push(i); vals.push(v);
          while (j > 0 && (vals[j - 1] < v || (vals[j - 1] === v && ids[j - 1] > i))) { ids[j] = ids[j - 1]; vals[j] = vals[j - 1]; j--; }
          ids[j] = i; vals[j] = v;
        } else if (v > vals[n - 1]) {
          let j = n - 1;
          while (j > 0 && vals[j - 1] < v) { ids[j] = ids[j - 1]; vals[j] = vals[j - 1]; j--; }
          ids[j] = i; vals[j] = v;
        }
      }
      return { ids, vals };
    }
    // final top-20 list. engine: 'MF' | 'DDC' | 'Ours' | 'CalMF'; rho used for Ours / CalMF
    recommend(engine, u, s, rho, mask, backbone = 'mf') {
      const sc = this.scores(engine === 'CalMF' ? 'MF' : engine, u, s, backbone);
      if (engine === 'MF' || engine === 'DDC') return this.topN(sc, mask, K).ids;
      const h = this.topN(sc, mask, K, 'head'), t = this.topN(sc, mask, K, 'tail');
      const cand = h.ids.map((id, k) => [id, h.vals[k], k]).concat(t.ids.map((id, k) => [id, t.vals[k], K + k]));
      cand.sort((a, b) => (b[1] - a[1]) || (a[2] - b[2]));     // stable argsort(-score)
      const row = cand.map(c => c[0]);
      if (!rho) return row.slice(0, K);
      const target = 1 - rho * (1 - this.hu[u]);
      const hs = row.filter(x => this.head[x]), ts = row.filter(x => !this.head[x]);
      let nh = pyRound(target * K); nh = Math.min(nh, hs.length); const nt = Math.min(K - nh, ts.length); nh = K - nt;
      const keep = new Set(hs.slice(0, nh).concat(ts.slice(0, nt)));
      return row.filter(x => keep.has(x)).slice(0, K);
    }
    // ---------- visitor ("try it yourself") ----------
    // Fold a new visitor into the frozen backbone: BPR on the films they picked vs. random films,
    // item embeddings fixed, then rescaled to the median norm of real users (so λσ keeps its meaning).
    guestVector(items, backbone = 'mf') {
      const E = this.emb[backbone], d = this.d, I = E.I, ni = this.ni, U = E.U;
      const v = new Float64Array(d); items.forEach((i) => { for (let k = 0; k < d; k++) v[k] += I[i * d + k] / items.length; });
      let seed = 12345; const rnd = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 4294967296);
      const picked = new Set(items), lr = 0.05, reg = 1e-3;
      for (let it = 0; it < 300; it++) for (const i of items) for (let n = 0; n < 10; n++) {
        let j; do { j = Math.floor(rnd() * ni); } while (picked.has(j));
        let x = 0; for (let k = 0; k < d; k++) x += v[k] * (I[i * d + k] - I[j * d + k]);
        const g = 1 / (1 + Math.exp(x));
        for (let k = 0; k < d; k++) v[k] += lr * (g * (I[i * d + k] - I[j * d + k]) - reg * v[k]);
      }
      if (!E.medNorm) { const ns = []; for (let u = 0; u < this.nu; u++) { let q = 0; for (let k = 0; k < d; k++) q += U[u * d + k] ** 2; ns.push(Math.sqrt(q)); } ns.sort((a, b) => a - b); E.medNorm = ns[ns.length >> 1]; }
      let q = 0; for (let k = 0; k < d; k++) q += v[k] * v[k]; const f = E.medNorm / Math.sqrt(q || 1);
      const out = new Float32Array(d); for (let k = 0; k < d; k++) out[k] = v[k] * f; return out;
    }
    // same ranking rules as recommend(), for a visitor vector; h = visitor's popular share
    recommendGuest(engine, vec, s, rho, mask, h, backbone = 'mf') {
      const E = this.emb[backbone], d = this.d, I = E.I, b = new Float32Array(this.ni);
      for (let i = 0; i < this.ni; i++) { let x = 0; for (let k = 0; k < d; k++) x += vec[k] * I[i * d + k]; b[i] = x; }
      if (engine === 'MF') return this.topN(b, mask, K).ids;
      const c = E.lam * E.sigma, p = this.prior[s], sc = new Float32Array(this.ni);
      for (let i = 0; i < this.ni; i++) sc[i] = Math.fround(b[i] + Math.fround(c * p[i]));
      const hh = this.topN(sc, mask, K, 'head'), t = this.topN(sc, mask, K, 'tail');
      const cand = hh.ids.map((id, k) => [id, hh.vals[k], k]).concat(t.ids.map((id, k) => [id, t.vals[k], K + k]));
      cand.sort((a, b2) => (b2[1] - a[1]) || (a[2] - b2[2]));
      const row = cand.map(x => x[0]);
      if (!rho) return row.slice(0, K);
      const target = 1 - rho * (1 - h);
      const hs = row.filter(x => this.head[x]), ts = row.filter(x => !this.head[x]);
      let nh = pyRound(target * K); nh = Math.min(nh, hs.length); const nt = Math.min(K - nh, ts.length); nh = K - nt;
      const keep = new Set(hs.slice(0, nh).concat(ts.slice(0, nt)));
      return row.filter(x => keep.has(x)).slice(0, K);
    }
    // ---------- evaluation ----------
    static ndcg(list, truth) {
      let dcg = 0, idcg = 0; const n = Math.min(truth.size, K);
      list.forEach((x, k) => { if (truth.has(x)) dcg += 1 / Math.log2(k + 2); });
      for (let k = 0; k < n; k++) idcg += 1 / Math.log2(k + 2);
      return idcg ? dcg / idcg : 0;
    }
    // full test-period evaluation over all exported users (the paper's protocol)
    evaluateFull(engine, rho, backbone = 'mf') {
      let N = 0, TR = 0, nTR = 0, H = 0, cnt = 0; const cov = new Set();
      for (let u = 0; u < this.nu; u++) {
        const mask = this.maskSet(u, null), truth = this.truthAll(u);
        if (!truth.size) continue;
        const L = this.recommend(engine, u, 0, rho, mask, backbone);
        N += Engine.ndcg(L, truth); cnt++;
        const tail = [...truth].filter(x => !this.head[x]);
        if (tail.length) { TR += L.filter(x => tail.includes(x)).length / tail.length; nTR++; }
        H += L.filter(x => this.head[x]).length / L.length; L.forEach(x => cov.add(x));
      }
      return { ndcg: N / cnt, tailRecall: nTR ? TR / nTR : 0, headShare: H / cnt, coverage: cov.size / this.ni, users: cnt };
    }
    // one replay step over all users
    evaluateStep(engine, s, rho, backbone = 'mf') {
      let hits = 0, tail = 0, act = 0, N = 0, H = 0;
      for (let u = 0; u < this.nu; u++) {
        const mask = this.maskSet(u, this.steps[s]), truth = this.truthAt(u, s, mask);
        if (!truth.size) continue;
        const L = this.recommend(engine, u, s, rho, mask, backbone); act++;
        L.forEach(x => { if (truth.has(x)) { hits++; if (!this.head[x]) tail++; } });
        N += Engine.ndcg(L, truth); H += L.filter(x => this.head[x]).length / K;
      }
      return { active: act, hits, tail_hits: tail, ndcg: act ? N / act : 0, head_share: act ? H / act : 0 };
    }
  }
  Engine.K = K;
  root.WPMEngine = Engine;
  if (typeof module !== 'undefined') module.exports = Engine;
})(typeof window !== 'undefined' ? window : globalThis);
