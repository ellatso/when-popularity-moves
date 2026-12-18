/* ReelNow demo UI. All recommendations and metrics come from WPMEngine (js/engine.js), computed live. */
(function () {
  'use strict';
  const RHOS = [0, 0.25, 0.5, 0.75, 1];
  const EXAMPLES = { ml1m: [737, 283, 191, 635, 278], douban: [991, 1021, 862, 1425, 480] };
  const COL = { MF: '#9aa3ae', DDC: '#5b86e5', Ours: '#f08a3c', CalMF: '#9aa3ae' };
  const S = { ds: 'ml1m', E: null, engines: {}, u: 0, step: 0, before: 'MF', rhoP: 4, rhoO: 4, bb: 'mf', timer: null, cache: {}, charts: {} };
  const $ = (id) => document.getElementById(id);
  const fmt = (x, d = 4) => (x == null || isNaN(x)) ? '—' : x.toFixed(d);
  const pct = (a, b) => (b ? ((a / b - 1) * 100) : 0);
  const sgn = (x, d = 1) => (x >= 0 ? '+' : '−') + Math.abs(x).toFixed(d) + '%';
  const dateStr = (ts) => new Date(ts * 1000).toISOString().slice(0, 10);
  const later = (f) => new Promise((r) => setTimeout(() => r(f()), 0));

  // ---------------- dataset loading ----------------
  function loadScript(src) { return new Promise((res, rej) => { const s = document.createElement('script'); s.src = src; s.onload = res; s.onerror = rej; document.body.appendChild(s); }); }
  async function useDataset(ds) {
    $('loading').classList.add('on');
    $('loading').textContent = ds === 'douban' ? 'Loading the Douban model (≈15 MB)…' : 'Loading the trained model…';
    if (!window.WPM[ds]) await loadScript('data/' + ds + '.js');
    await later(() => { if (!S.engines[ds]) S.engines[ds] = new WPMEngine(window.WPM[ds]); });
    S.ds = ds; S.E = S.engines[ds]; S.step = 0; S.u = EXAMPLES[ds][0]; S.bb = 'mf';
    document.querySelectorAll('#dsSeg button').forEach((b) => b.classList.toggle('on', b.dataset.ds === ds));
    document.querySelectorAll('#bbSeg button').forEach((b) => b.classList.toggle('on', b.dataset.b === 'mf'));
    fillUsers(); $('nUsers').textContent = S.E.nu.toLocaleString();
    $('loading').classList.remove('on');
    renderPlatform(); renderWhy(); renderResults(); renderFormula();
    if (current() === 'operator') renderOperator();
    if (current() === 'try') { TRY.lists = null; tryDraw(); renderTry(); }
  }
  const current = () => document.querySelector('.view.active').id.replace('view-', '');

  // ---------------- item helpers ----------------
  const GENRE = { Drama: ['#7b5ea7', '#3d2b63'], Comedy: ['#f5b83d', '#e2703a'], Action: ['#e05252', '#7d1f1f'], Horror: ['#4a4a4a', '#5e1111'],
    Adventure: ['#35a07c', '#1d5244'], Crime: ['#4a5f7d', '#1b2533'], Thriller: ['#5c4f73', '#211b2b'], Animation: ['#45b2e0', '#2667b0'],
    "Children's": ['#9ccc56', '#4c8c2b'], Documentary: ['#9a9a9a', '#4a4a4a'], 'Sci-Fi': ['#2bb3c0', '#16486b'], Romance: ['#ea7aa3', '#9c3360'],
    Mystery: ['#6a6fae', '#2b2d4e'], Western: ['#c08445', '#6e4318'], Musical: ['#c77dde', '#7a3b9c'], 'Film-Noir': ['#666', '#111'], War: ['#7d8268', '#3b3d30'], Fantasy: ['#9b59b6', '#4a235a'] };
  function cover(i) {
    const meta = window.WPM.ml1m_meta, g = S.ds === 'ml1m' && meta ? meta.genre[i] : '';
    if (GENRE[g]) return { g, bg: `linear-gradient(160deg, ${GENRE[g][0]}, ${GENRE[g][1]})` };
    const h = (i * 137) % 360; return { g: S.ds === 'douban' ? 'Douban film' : g, bg: `linear-gradient(160deg, hsl(${h},45%,55%), hsl(${(h + 40) % 360},45%,28%))` };
  }
  function itemTitle(i) {
    const t = S.E.D.titles; if (!t) return { name: 'Movie #' + i, year: '' };
    const m = /^(.*) \((\d{4})\)$/.exec(t[i]); let name = m ? m[1] : t[i]; const a = /^(.*), (The|A|An|Les|La|Le|Il|El|Das|Der|Die)( \(.*\))?$/.exec(name); if (a) name = a[2] + ' ' + a[1] + (a[3] || ''); return { name, year: m ? m[2] : '' };
  }
  function itemTrend(i, ts) {   // 12 months of share up to (not incl.) the month of ts
    const E = S.E; let m = E.monthIndexOf(ts); if (m < 0) m = E.nMonths;
    const tr = E.trend(i), from = Math.max(0, m - 12), seg = tr.slice(from, m);
    const a = seg.slice(-3), b = seg.slice(-6, -3); const avg = (x) => x.reduce((p, q) => p + q, 0) / Math.max(1, x.length);
    return { seg, up: avg(a) >= avg(b) };
  }
  function spark(seg, up) {
    if (!seg.length) return '';
    const mx = Math.max(...seg, 1e-9), w = 46, h = 18;
    const pts = seg.map((v, k) => `${(k / Math.max(1, seg.length - 1)) * (w - 2) + 1},${h - 2 - (v / mx) * (h - 4)}`).join(' ');
    return `<svg viewBox="0 0 ${w} ${h}"><polyline fill="none" stroke="${up ? '#e8833a' : '#8a949c'}" stroke-width="1.8" points="${pts}"/></svg>`;
  }

  // ---------------- PLATFORM ----------------
  function fillUsers() {
    const sel = $('userSel'), E = S.E, ex = EXAMPLES[S.ds];
    let h = '<optgroup label="Example users">' + ex.map((u, k) => `<option value="${u}">Example ${k + 1} · user ${E.D.users[u]}</option>`).join('') + '</optgroup><optgroup label="All test users">';
    for (let u = 0; u < E.nu; u++) h += `<option value="${u}">user ${E.D.users[u]}</option>`;
    sel.innerHTML = h + '</optgroup>'; sel.value = S.u;
  }
  function listRow(label, cls, engine, rho) {
    const E = S.E, T = E.steps[S.step], mask = E.maskSet(S.u, T), truth = E.truthAt(S.u, S.step, mask);
    const t0 = performance.now(); const L = E.recommend(engine, S.u, S.step, rho, mask); const ms = performance.now() - t0; S.lastMs = Math.max(S.lastMs || 0, ms);
    let hits = 0, niche = 0, pop = 0;
    const cards = L.map((i) => {
      const ti = itemTitle(i), isPop = !!E.head[i], hit = truth.has(i), tr = itemTrend(i, T);
      if (hit) { hits++; if (!isPop) niche++; } if (isPop) pop++;
      const cv = cover(i);
      const pp = S.ds === 'ml1m' && window.WPM.posters ? window.WPM.posters[i] : null;
      const img = pp ? `<img src="https://image.tmdb.org/t/p/w185/${pp}.jpg" alt="" loading="lazy" onerror="this.parentNode.classList.remove('has-img');this.remove()">` : '';
      return `<div class="card ${isPop ? 'pop' : 'niche'} ${hit ? 'hit' : ''}" title="${ti.name} ${ti.year}"><div class="poster${pp ? ' has-img' : ''}" style="background:${cv.bg}">${img}<div class="g">${cv.g}</div><div><div class="t">${ti.name}</div><div class="y">${ti.year}</div></div></div><div class="meta"><span class="tag">${isPop ? 'Popular' : 'Niche'}</span>${spark(tr.seg, tr.up)}</div></div>`;
    }).join('');
    return { truth, html: `<div class="rowhead"><h3 class="${cls}">${label}</h3><span class="chip hit">watched this month <b>${hits}</b></span><span class="chip niche">of them niche <b>${niche}</b></span><span class="chip">popular items <b>${pop}/20</b></span><span class="chip">computed in <b>${ms.toFixed(1)}</b> ms</span></div><div class="cards">${cards}</div>` };
  }
  function renderPlatform() {
    const E = S.E; if (!E) return; const rho = RHOS[S.rhoP];
    $('rhoPv').textContent = rho.toFixed(2);
    const a = E.steps[S.step], b = E.steps[S.step + 1] - 86400;
    $('whenLbl').innerHTML = `Month ${S.step + 1} of ${E.nSteps}<small>${dateStr(a)} → ${dateStr(b)} · models trained before ${dateStr(E.steps[0])}</small>`;
    $('prevM').disabled = S.step === 0; $('nextM').disabled = S.step >= E.nSteps - 1;
    S.lastMs = 0;
    const before = listRow(S.before === 'MF' ? 'Before · MF (trained once, frozen)' : 'Before · DDC, KDD 2026 (trained once, frozen)', S.before === 'MF' ? 'c-mf' : 'c-ddc', S.before, 0);
    const after = listRow(`After · Ours (same frozen model + this month's popularity, ρ = ${rho.toFixed(2)})`, 'c-ours', 'Ours', rho);
    $('rowBefore').innerHTML = before.html; $('rowAfter').innerHTML = after.html;
    const nPast = E.seenOff[E.nu], nTest = E.tu.length, f = (x) => x.toLocaleString('en-US');
    $('scaleBar').innerHTML = `<span>${S.ds === 'ml1m' ? 'MovieLens-1M' : 'Douban (fixed sample of test users)'}</span><span><b>${f(E.nu)}</b> test users</span><span><b>${f(E.ni)}</b> films scored per request</span><span><b>${f(nPast)}</b> past + <b>${f(nTest)}</b> test-period interactions</span><span><b>${E.d}</b>-dim embeddings</span><span class="live">● live in your browser · ${S.lastMs.toFixed(1)} ms per list</span>`;
    const seen = E.seenOff[S.u + 1] - E.seenOff[S.u];
    const w = [...before.truth].map((i) => itemTitle(i).name);
    $('userBar').innerHTML = `<span>History before the test period: <b>${seen}</b> films · popular share <b>${(E.hu[S.u] * 100).toFixed(0)}%</b></span>` +
      `<span>Actually watched this month: <b>${w.length}</b>${w.length ? '' : ' <span class="note">(inactive this month — press Next month or pick another example)</span>'}</span><div class="watched">${w.slice(0, 14).map((x) => `<span>${x}</span>`).join('')}${w.length > 14 ? `<span>+${w.length - 14} more</span>` : ''}</div>`;
    updateBoard();
  }
  // scoreboard: cumulative hits over all users, computed lazily step by step
  let boardToken = 0;
  async function updateBoard() {
    const token = ++boardToken, E = S.E, rho = RHOS[S.rhoP], ds = S.ds;
    const series = [['MF', 0], ['DDC', 0], ['Ours', rho]];
    const get = (e, r, s) => S.cache[`${ds}|${e}|${r}|${s}`];
    for (let s = 0; s <= S.step; s++) for (const [e, r] of series) {
      if (get(e, r, s)) continue;
      $('boardBusy').textContent = `computing month ${s + 1} for ${e}… (${E.nu.toLocaleString()} users, live)`;
      const res = await later(() => E.evaluateStep(e, s, r));
      if (token !== boardToken) return;
      S.cache[`${ds}|${e}|${r}|${s}`] = res;
    }
    $('boardBusy').textContent = '';
    const labels = [], cum = {}, tail = {}, won = { n: 0 };
    series.forEach(([e]) => { cum[e] = []; tail[e] = 0; });
    for (let s = 0; s <= S.step; s++) {
      labels.push('M' + (s + 1)); const st = {};
      series.forEach(([e, r]) => { const x = get(e, r, s); st[e] = x; const prev = cum[e].length ? cum[e][cum[e].length - 1] : 0; cum[e].push(prev + x.hits); tail[e] += x.tail_hits; });
      if (st.Ours.hits > st.MF.hits) won.n++;
    }
    drawBoard(labels, cum);
    const last = (e) => cum[e][cum[e].length - 1];
    $('boardSum').innerHTML = `<h3>After ${S.step + 1} month${S.step ? 's' : ''} (all test users)</h3>
      <div class="legend" style="margin-bottom:6px">correct recommendations (a recommended film the user then watched)</div>
      <div><span class="big c-ours">${last('Ours').toLocaleString()}</span> <span class="note">ours</span> &nbsp; <span class="big c-mf" style="font-size:22px">${last('MF').toLocaleString()}</span> <span class="note">MF</span> &nbsp; <span class="big c-ddc" style="font-size:22px">${last('DDC').toLocaleString()}</span> <span class="note">DDC</span></div>
      <p style="margin:8px 0 4px">Ours vs MF: <b class="${last('Ours') >= last('MF') ? 'up' : 'down'}" style="font-size:18px">${sgn(pct(last('Ours'), last('MF')))}</b> · ahead in <b>${won.n} of ${S.step + 1}</b> months</p>
      <p style="margin:4px 0">Niche films correctly recommended: <b class="c-ours">${tail.Ours}</b> vs MF <b>${tail.MF}</b> vs DDC <b>${tail.DDC}</b></p>
      <p class="note" style="margin-top:10px">Each month, every engine recommends 20 films to every active user; MF and DDC use the frozen model, ours adds the popularity counted up to that month — no retraining.</p>`;
  }
  function drawBoard(labels, cum) {
    const ds = [['MF', 'MF'], ['DDC', 'DDC'], ['Ours', 'Ours']].map(([k, l]) => ({ label: l, data: cum[k], borderColor: COL[k], backgroundColor: COL[k], borderWidth: k === 'Ours' ? 3.5 : 2.5, pointRadius: 3, tension: .2, borderDash: k === 'DDC' ? [6, 4] : [] }));
    if (S.charts.board) { S.charts.board.data.labels = labels; S.charts.board.data.datasets = ds; S.charts.board.update(); return; }
    S.charts.board = new Chart($('boardChart'), { type: 'line', data: { labels, datasets: ds }, options: darkOpts('cumulative correct recommendations') });
  }
  function darkOpts(ytitle) {
    return { responsive: true, maintainAspectRatio: false, animation: { duration: 250 }, plugins: { legend: { display: false } },
      scales: { x: { ticks: { color: '#5b6676' }, grid: { color: '#eef1f5' } }, y: { beginAtZero: true, title: { display: true, text: ytitle, color: '#5b6676' }, ticks: { color: '#5b6676' }, grid: { color: '#eef1f5' } } } };
  }

  // ---------------- WHY ----------------
  function renderWhy() {
    const E = S.E, n = E.nMonths, sl = $('tmSlider');
    sl.max = n - 1; if (+sl.value > n - 1 || !sl.dataset.init) { sl.value = Math.min(n - 1, E.monthIndexOf(E.steps[1])); sl.dataset.init = 1; }
    $('tmTitle').textContent = `Top 10 films by share of all interactions · ${S.ds === 'ml1m' ? 'MovieLens-1M' : 'Douban (no titles in the data)'}`;
    renderTM(); drawH1(); drawH2();
  }
  function topMonth(m) {
    const E = S.E, arr = []; for (let i = 0; i < E.ni; i++) arr.push([E.trendRaw[m * E.ni + i], i]);
    return arr.sort((a, b) => b[0] - a[0]).slice(0, 10);
  }
  function renderTM() {
    const E = S.E, m = +$('tmSlider').value; $('tmLbl').textContent = E.D.months[m] + (m >= E.monthIndexOf(E.steps[0]) ? ' (test period)' : ' (training)');
    const first = topMonth(0), now = topMonth(m), fs = new Set(first.map((x) => x[1]));
    const li = (x, k, mark) => { const t = itemTitle(x[1]); return `<li class="${mark && !fs.has(x[1]) ? 'new' : ''}"><span class="r">${k + 1}</span><span>${t.name}${t.year ? ' (' + t.year + ')' : ''}</span><span class="note">${(x[0] / 100).toFixed(1)}‰</span></li>`; };
    $('tmFirst').innerHTML = first.map((x, k) => li(x, k, false)).join(''); $('tmNow').innerHTML = now.map((x, k) => li(x, k, true)).join('');
    $('tmNowLbl').textContent = 'Selected month: ' + E.D.months[m];
  }
  function lightOpts(ytitle, extra = {}) {
    return Object.assign({ responsive: true, maintainAspectRatio: false, animation: { duration: 300 }, plugins: { legend: { labels: { boxWidth: 14 } } },
      scales: { y: { title: { display: true, text: ytitle } } } }, extra);
  }
  function drawH1() {
    if (S.charts.h1) return; const st = window.WPM.static;
    S.charts.h1 = new Chart($('h1Chart'), { type: 'line', data: { labels: st.douban.h1.map((r) => r.window), datasets: [
      { label: 'Douban (9 years)', data: st.douban.h1.map((r) => r.spearman), borderColor: '#2f5bb7', backgroundColor: '#2f5bb7', borderWidth: 3 },
      { label: 'MovieLens-1M (3 years, control)', data: st.ml1m.h1.map((r) => r.spearman), borderColor: '#9aa3ae', backgroundColor: '#9aa3ae', borderWidth: 2.5 }] },
      options: lightOpts('ranking power (1 = perfect)', { scales: { y: { min: 0.4, max: 1, title: { display: true, text: 'ranking power (1 = perfect)' } } } }) });
  }
  function drawH2() {
    const st = window.WPM.static.tmall, which = document.querySelector('#splitSeg .on').dataset.s, v = st[which];
    const data = [v.paper_mf, v.reg_mf];
    const cfg = { type: 'bar', data: { labels: ['MF as in the paper', 'Regularized MF'], datasets: [{ label: which === 'random' ? 'Random split' : 'Time split', data, backgroundColor: data.map((x) => x < 0 ? '#e5595b' : '#5b86e5') }] },
      options: lightOpts('DDC gain over MF (%)', { plugins: { legend: { display: false } }, scales: { y: { min: -25, max: 20, title: { display: true, text: 'DDC gain over MF (%)' } } } }) };
    if (S.charts.h2) { S.charts.h2.data = cfg.data; S.charts.h2.update(); } else S.charts.h2 = new Chart($('h2Chart'), cfg);
    $('h2Table').innerHTML = '<tr><th>DDC vs. MF, time split</th><th>gain</th><th>p / seeds</th></tr>' + window.WPM.static.ddc_time_split.map((r) => `<tr><td>${r[0]}</td><td class="${r[1].startsWith('-') ? 'neg' : ''}">${r[1].replace('-', '−')}</td><td>${r[2].replace(/-/g, '−')}</td></tr>`).join('') + `<tr><td colspan="3" class="note">Tmall random split: paper reports +13.0%; we reproduce +11.9% with the official code.</td></tr>`;
  }

  // ---------------- OPERATOR ----------------
  let opToken = 0;
  async function renderOperator() {
    const E = S.E, token = ++opToken, rho = RHOS[S.rhoO], bb = S.bb, ds = S.ds; $('rhoOv').textContent = rho.toFixed(2);
    const key = (e, r) => `${ds}|full|${bb}|${e}|${r}`;
    const need = [['MF', 0], ['Ours', rho], ['CalMF', rho]]; if (bb === 'mf') need.push(['DDC', 0]);
    RHOS.forEach((r) => { need.push(['Ours', r]); need.push(['CalMF', r]); });
    for (const [e, r] of need) {
      if (S.cache[key(e, r)]) continue;
      $('opBusy').textContent = `computing ${e === 'CalMF' ? 'calibrate-only' : e} ρ=${r} over ${E.nu.toLocaleString()} users…`;
      const res = await later(() => E.evaluateFull(e, r, bb)); if (token !== opToken) return; S.cache[key(e, r)] = res;
    }
    $('opBusy').textContent = '';
    const mf = S.cache[key('MF', 0)], o = S.cache[key('Ours', rho)], c = S.cache[key('CalMF', rho)], dd = bb === 'mf' ? S.cache[key('DDC', 0)] : null;
    if (S.truthHead === undefined || S.truthHeadDs !== ds) { let h = 0, n = 0; for (let u = 0; u < E.nu; u++) { const t = E.truthAll(u); if (!t.size) continue; let k = 0; t.forEach((x) => { k += E.head[x]; }); h += k / t.size; n++; } S.truthHead = h / n; S.truthHeadDs = ds; }
    const bbName = bb === 'mf' ? 'MF' : 'LightGCN';
    $('opKpis').innerHTML = [
      ['NDCG@20 · ours', fmt(o.ndcg), sgn(pct(o.ndcg, mf.ndcg)) + ' vs ' + bbName, o.ndcg >= mf.ndcg],
      ['Popular share · ours', (o.headShare * 100).toFixed(0) + '%', 'users really: ' + (S.truthHead * 100).toFixed(0) + '%', null],
      ['Niche recall · ours', (o.tailRecall * 100).toFixed(2) + '%', bbName + ': ' + (mf.tailRecall * 100).toFixed(2) + '%', o.tailRecall >= mf.tailRecall],
      ['Calibrate only (same ρ)', fmt(c.ndcg), 'ours is ' + (o.ndcg / c.ndcg).toFixed(2) + '× as accurate', o.ndcg >= c.ndcg],
      [bbName + ' (no debiasing)', fmt(mf.ndcg), 'popular ' + (mf.headShare * 100).toFixed(0) + '%', null],
      ['DDC (KDD 2026)', dd ? fmt(dd.ndcg) : '—', dd ? sgn(pct(dd.ndcg, mf.ndcg)) + ' vs MF' : 'exported for MF only', dd ? dd.ndcg >= mf.ndcg : null],
      ['Catalogue coverage · ours', (o.coverage * 100).toFixed(1) + '%', bbName + ': ' + (mf.coverage * 100).toFixed(1) + '%', null],
      ['Users evaluated', o.users.toLocaleString(), 'full test period', null],
    ].map(([l, v, d, good]) => `<div class="kpi"><div class="l">${l}</div><div class="v">${v}</div><div class="d ${good === null ? 'note' : good ? 'up' : 'down'}">${d}</div></div>`).join('');
    drawTradeoff(key, rho);
  }
  function drawTradeoff(key, rho) {
    const pts = (e) => RHOS.map((r) => ({ x: S.cache[key(e, r)].headShare, y: S.cache[key(e, r)].ndcg }));
    const cur = S.cache[key('Ours', rho)];
    const data = { datasets: [
      { label: 'Anchor → calibrate (ours)', data: pts('Ours'), borderColor: COL.Ours, backgroundColor: COL.Ours, showLine: true, borderWidth: 3 },
      { label: 'Calibrate only', data: pts('CalMF'), borderColor: '#9aa3ae', backgroundColor: '#9aa3ae', showLine: true, borderWidth: 2.5 },
      { label: 'Current ρ', data: [{ x: cur.headShare, y: cur.ndcg }], pointRadius: 9, pointStyle: 'rectRot', backgroundColor: '#16233b', borderColor: '#16233b' },
      { label: "Users' real popular share", data: [{ x: S.truthHead, y: 0 }, { x: S.truthHead, y: 1 }], borderColor: '#2e7d32', borderDash: [5, 4], showLine: true, pointRadius: 0, borderWidth: 1.5 }] };
    const ys = data.datasets.slice(0, 2).flatMap((d) => d.data.map((p) => p.y)); const lo = Math.min(...ys), hi = Math.max(...ys), pad = (hi - lo) * .15 || .01;
    const opts = lightOpts('NDCG@20 (↑ more accurate)', { scales: { x: { reverse: true, min: Math.min(S.truthHead, ...data.datasets[0].data.map((p) => p.x)) - .03, max: 1.0, title: { display: true, text: 'share of popular items in the top-20 (→ less popularity bias)' } }, y: { min: lo - pad, max: hi + pad, title: { display: true, text: 'NDCG@20 (↑ more accurate)' } } } });
    if (S.charts.to) S.charts.to.destroy();
    S.charts.to = new Chart($('toChart'), { type: 'scatter', data, options: opts });
  }
  function measureCost() {
    const E = S.E, n = Math.min(150, E.nu), users = Array.from({ length: n }, (_, k) => Math.floor(k * E.nu / n));
    const time = (fn) => { const t0 = performance.now(); fn(); return (performance.now() - t0); };
    const fresh = (e, r) => time(() => users.forEach((u) => { delete (E.baseCache.mf || [])[u]; delete (E.baseCache.ddc || [])[u]; E.recommend(e, u, 0, r, E.maskSet(u, E.steps[0])); })) / n;
    const tMF = fresh('MF', 0), tDDC = fresh('DDC', 0), tOurs = fresh('Ours', 1);
    const tPrior = time(() => E.priorAt(Math.min(1, E.nSteps - 1)));
    $('costKpis').innerHTML = [
      ['Recommend one user · MF', tMF.toFixed(2) + ' ms', 'score all ' + E.ni.toLocaleString() + ' films + top-20'],
      ['Recommend one user · ours', tOurs.toFixed(2) + ' ms', 'MF + popularity bonus + calibration'],
      ['Monthly update · ours', (E.D.recount_secs * 1000).toFixed(1) + ' ms', 're-count recent interactions (Python); +' + tPrior.toFixed(1) + ' ms to re-normalise in the browser'],
      ['Training needed · ours', '0 s', 'DDC refit on CPU: ' + E.D.ddc_refit_secs.toFixed(1) + ' s (' + E.D.ddc_best_epoch + ' epochs)'],
    ].map(([l, v, d]) => `<div class="kpi"><div class="l">${l}</div><div class="v">${v}</div><div class="d note">${d}</div></div>`).join('');
    $('costNote').innerHTML = `Measured just now in this browser over ${n} users (DDC: ${tDDC.toFixed(2)} ms/user). No server: the whole engine runs client-side.`;
  }
  function renderFormula() {
    if (!window.katex) return; const E = S.E;
    katex.render(String.raw`s(u,i,t)=\mathbf{e}_u^{\top}\mathbf{e}_i+\lambda\,\sigma\,p_i(t),\qquad p_i(t)=\frac{\log\!\big(1+n_i^{\text{recent}}(t)\big)}{\operatorname{std}_j\,\log\!\big(1+n_j^{\text{recent}}(t)\big)}`, $('f1'), { displayMode: true, throwOnError: false });
    katex.render(String.raw`k_u=\operatorname{round}\!\Big(20\,\big[\,1-\rho\,(1-h_u)\,\big]\Big)`, $('f2'), { displayMode: true, throwOnError: false });
    $('f1note').innerHTML = `σ = standard deviation of all backbone scores (${E.D.sigma.toFixed(3)}, one constant), λ = ${E.D.lam} (tuned on validation only), n<sub>i</sub><sup>recent</sup>(t) = item i's interactions in the most recent window before t (same length as the last training window).`;
  }

  // ---------------- RESULTS ----------------
  function renderResults() {
    const st = window.WPM.static;
    const rows = [['MF', 'MF', ''], ['DDC', 'DDC (KDD 2026)', ''], ['PD', 'PD (SIGIR 2021)', ''], ['PDA', 'PDA (SIGIR 2021)', ''], ['TRP', '① Anchor only (TRP)', 'ours'],
      ['Calibrated MF (ρ=1)', 'Calibrate only (MF, ρ=1)', ''], ['C-TRP (ρ=0.5)', '①+② Ours (ρ=0.5)', 'ours'], ['C-TRP (ρ=1)', '①+② Ours (ρ=1)', 'best']];
    for (const [ds, el] of [['douban', 'resDouban'], ['ml1m', 'resMl']]) {
      const T = st[ds].table, mf = T.MF['NDCG@20'];
      $(el).innerHTML = '<tr><th>Method</th><th>NDCG@20</th><th>vs MF</th><th>Popular share</th><th>Niche recall</th></tr>' + rows.map(([k, l, cls]) => {
        const r = T[k]; const d = pct(r['NDCG@20'], mf);
        return `<tr class="${cls}"><td>${l}</td><td>${fmt(r['NDCG@20'])}</td><td class="${d < 0 ? 'neg' : ''}">${k === 'MF' ? '' : sgn(d)}</td><td>${(r['HeadRatio@20'] * 100).toFixed(0)}%</td><td>${(r['TailRecall@20'] * 100).toFixed(2)}%</td></tr>`;
      }).join('') + `<tr><td><i>Users' real popular share</i></td><td></td><td></td><td><b>${(st[ds].truth_head * 100).toFixed(0)}%</b></td><td></td></tr>`;
    }
  }

  // ---------------- TRY IT YOURSELF ----------------
  const TRY = { picks: [], popular: null, lists: null, want: new Set(), order: null, revealed: false };
  function posterCard(i, cls, attr) {
    const ti = itemTitle(i), cv = cover(i), pp = window.WPM.posters ? window.WPM.posters[i] : null;
    const img = pp ? `<img src="https://image.tmdb.org/t/p/w185/${pp}.jpg" alt="" loading="lazy" onerror="this.parentNode.classList.remove('has-img');this.remove()">` : '';
    return `<div class="card ${cls}" ${attr} title="${ti.name} ${ti.year}"><div class="poster${pp ? ' has-img' : ''}" style="background:${cv.bg}">${img}<div class="g">${cv.g}</div><div><div class="t">${ti.name}</div><div class="y">${ti.year}</div></div></div></div>`;
  }
  function renderTry() {
    const ok = S.ds === 'ml1m' && S.E;
    $('tryNeedMl').style.display = ok ? 'none' : ''; $('tryMain').style.display = ok ? '' : 'none'; $('tryOut').style.display = ok ? '' : 'none';
    if (!ok) return;
    const E = S.E;
    if (!TRY.popular) {
      const tot = new Float64Array(E.ni); for (let m = 0; m < E.nMonths; m++) for (let i = 0; i < E.ni; i++) tot[i] += E.trendRaw[m * E.ni + i];
      TRY.popular = Array.from({ length: E.ni }, (_, i) => i).sort((x, y) => tot[y] - tot[x]).slice(0, 48);
      $('tryMonth').innerHTML = E.steps.slice(0, E.nSteps).map((t, s) => `<option value="${s}">month ${s + 1} · ${dateStr(t).slice(0, 7)}</option>`).join('');
    }
    tryGrid();
    tryPicks();
  }
  function tryGrid() {
    const E = S.E, q = $('tryQ').value.trim().toLowerCase();
    let ids = TRY.popular;
    if (q.length >= 2) { ids = []; const T = E.D.titles; for (let i = 0; i < E.ni && ids.length < 48; i++) { const n = itemTitle(i).name.toLowerCase(); if (n.includes(q) || T[i].toLowerCase().includes(q)) ids.push(i); } }
    $('tryGrid').innerHTML = ids.length ? ids.map((i) => posterCard(i, TRY.picks.includes(i) ? 'sel' : '', `data-pick="${i}"`)).join('') : '<p class="note">No film with that title in MovieLens-1M.</p>';
    $('tryGrid').querySelectorAll('[data-pick]').forEach((el) => el.onclick = () => { const i = +el.dataset.pick; const k = TRY.picks.indexOf(i); if (k >= 0) TRY.picks.splice(k, 1); else TRY.picks.push(i); el.classList.toggle('sel', k < 0); tryPicks(); });
  }
  function tryPicks() {
    $('tryPicks').innerHTML = TRY.picks.length ? TRY.picks.map((i) => `<span data-un="${i}" title="remove">${itemTitle(i).name} ✕</span>`).join('') : '<span class="empty">nothing yet — click posters on the left</span>';
    $('tryPicks').querySelectorAll('[data-un]').forEach((el) => el.onclick = () => { TRY.picks = TRY.picks.filter((x) => x !== +el.dataset.un); tryGrid(); tryPicks(); });
    $('tryGo').disabled = TRY.picks.length < 3;
    $('tryInfo').textContent = TRY.picks.length < 3 ? ` ${3 - TRY.picks.length} more to go` : '';
  }
  function tryRun() {
    const E = S.E, s = +$('tryMonth').value, picks = TRY.picks.slice();
    const t0 = performance.now();
    const v = E.guestVector(picks), mask = new Set(picks), h = picks.filter((i) => E.head[i]).length / picks.length;
    const mf = E.recommendGuest('MF', v, s, 0, mask, h).slice(0, 10), ours = E.recommendGuest('Ours', v, s, 1, mask, h).slice(0, 10);
    const ms = performance.now() - t0;
    TRY.lists = { MF: mf, Ours: ours }; TRY.order = Math.random() < 0.5 ? ['MF', 'Ours'] : ['Ours', 'MF']; TRY.want = new Set(); TRY.revealed = false;
    TRY.meta = { ms, h, month: $('tryMonth').selectedOptions[0].textContent };
    tryDraw();
    $('tryOut').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
  function tryDraw() {
    const E = S.E, L = TRY.lists; if (!L) { $('tryOut').innerHTML = ''; return; }
    const name = { MF: 'MF (frozen model)', Ours: 'Ours (same model + this month\'s popularity, ρ = 1)' };
    const count = (e) => L[e].filter((i) => TRY.want.has(e + ':' + i)).length;
    const rows = TRY.order.map((e, k) => {
      const lbl = TRY.revealed ? `<span class="${e === 'Ours' ? 'c-ours' : 'c-mf'}">List ${'AB'[k]} = ${name[e]}</span>` : `List ${'AB'[k]}`;
      const pop = L[e].filter((i) => E.head[i]).length;
      const chips = `<span class="chip hit">you'd watch <b>${count(e)}</b></span>` + (TRY.revealed ? `<span class="chip">popular items <b>${pop}/${L[e].length}</b></span>` : '');
      return `<div class="tryrow"><div class="rowhead"><h3>${lbl}</h3>${chips}</div><div class="cards">${L[e].map((i) => posterCard(i, TRY.want.has(e + ':' + i) ? 'want' : '', `data-want="${e}:${i}"`)).join('')}</div></div>`;
    }).join('');
    let verdict = '';
    if (TRY.revealed) {
      const a = count('Ours'), b = count('MF');
      verdict = `<p class="verdict">${a > b ? `You picked more from <b class="c-ours">ours</b> (${a} vs ${b}).` : a < b ? `You picked more from <b class="c-mf">MF</b> (${b} vs ${a}). Fair: ours is tuned for what people go on to watch on the platform that month, not only for taste.` : `A tie (${a} vs ${b}).`}</p>`;
    }
    $('tryOut').innerHTML = `<div class="box"><div class="kicker">3 · Click every film you would actually watch (${TRY.meta.month})</div>
      <p class="note">Both lists were computed just now in your browser from your ${TRY.picks.length} picks (${TRY.meta.ms.toFixed(0)} ms, including folding you into the model). The order is random.</p>
      ${rows}${verdict}<div class="reveal">${TRY.revealed ? '<button class="tbtn" id="tryAgain">Pick again</button>' : '<button class="btn" id="tryReveal">Reveal which list is ours</button>'}</div></div>`;
    $('tryOut').querySelectorAll('[data-want]').forEach((el) => el.onclick = () => { const k = el.dataset.want; if (TRY.want.has(k)) TRY.want.delete(k); else TRY.want.add(k); tryDraw(); });
    if ($('tryReveal')) $('tryReveal').onclick = () => { TRY.revealed = true; tryDraw(); };
    if ($('tryAgain')) $('tryAgain').onclick = () => { TRY.lists = null; tryDraw(); window.scrollTo({ top: 0, behavior: 'smooth' }); };
  }

  // ---------------- wiring ----------------
  function show(v) {
    document.querySelectorAll('.tab').forEach((t) => t.classList.toggle('active', t.dataset.view === v));
    document.querySelectorAll('.view').forEach((x) => x.classList.toggle('active', x.id === 'view-' + v));
    if (v === 'operator') { renderOperator(); if (!$('costKpis').innerHTML) measureCost(); }
    if (v === 'why') renderWhy();
    if (v === 'try') renderTry();
    window.scrollTo({ top: 0 });
  }
  document.querySelectorAll('.tab').forEach((t) => t.onclick = () => show(t.dataset.view));
  document.querySelectorAll('[data-go]').forEach((b) => b.onclick = () => show(b.dataset.go));
  document.querySelectorAll('#dsSeg button').forEach((b) => b.onclick = () => { if (b.dataset.ds !== S.ds) { stop(); useDataset(b.dataset.ds); } });
  document.querySelectorAll('#beforeSeg button').forEach((b) => b.onclick = () => { S.before = b.dataset.e; document.querySelectorAll('#beforeSeg button').forEach((x) => x.classList.toggle('on', x === b)); renderPlatform(); });
  document.querySelectorAll('#splitSeg button').forEach((b) => b.onclick = () => { document.querySelectorAll('#splitSeg button').forEach((x) => x.classList.toggle('on', x === b)); drawH2(); });
  document.querySelectorAll('#bbSeg button').forEach((b) => b.onclick = () => { S.bb = b.dataset.b; document.querySelectorAll('#bbSeg button').forEach((x) => x.classList.toggle('on', x === b)); renderOperator(); });
  $('userSel').onchange = (e) => { S.u = +e.target.value; renderPlatform(); };
  $('randUser').onclick = () => { S.u = Math.floor(Math.random() * S.E.nu); $('userSel').value = S.u; renderPlatform(); };
  $('rhoP').oninput = (e) => { S.rhoP = +e.target.value; renderPlatform(); };
  $('rhoO').oninput = (e) => { S.rhoO = +e.target.value; renderOperator(); };
  $('prevM').onclick = () => { if (S.step > 0) { S.step--; renderPlatform(); } };
  $('nextM').onclick = () => { if (S.step < S.E.nSteps - 1) { S.step++; renderPlatform(); } };
  $('resetM').onclick = () => { stop(); S.step = 0; renderPlatform(); };
  function stop() { if (S.timer) { clearInterval(S.timer); S.timer = null; $('playM').textContent = 'Auto ▶▶'; } }
  $('playM').onclick = () => {
    if (S.timer) return stop();
    $('playM').textContent = 'Pause ❚❚';
    S.timer = setInterval(() => { if (S.step >= S.E.nSteps - 1) return stop(); S.step++; renderPlatform(); }, 2600);
  };
  $('tmSlider').oninput = renderTM;
  $('measureBtn').onclick = measureCost;
  $('tryQ').oninput = () => tryGrid();
  $('tryGo').onclick = tryRun;
  useDataset('ml1m');
})();
