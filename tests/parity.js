// Checks the in-browser engine against the Python reference numbers exported with the data.
// usage: node tests/parity.js ml1m   (needs data/<name>.js)
const fs = require('fs'), path = require('path');
globalThis.window = globalThis;
const name = process.argv[2] || 'ml1m';
eval(fs.readFileSync(path.join(__dirname, '..', 'data', name + '.js'), 'utf8'));
const Engine = require('../js/engine.js');
const D = window.WPM[name], E = new Engine(D);
let worst = 0; const rows = [];
const cmp = (label, js, py) => { const d = Math.abs(js - py); worst = Math.max(worst, d); rows.push([label, js.toFixed(5), py.toFixed(5), d.toExponential(1)]); };
const t0 = Date.now();
for (const [eng, rho, key] of [['MF', 0, 'MF'], ['DDC', 0, 'DDC'], ['Ours', 0, 'Ours|rho=0'], ['Ours', 0.5, 'Ours|rho=0.5'], ['Ours', 1, 'Ours|rho=1.0'], ['CalMF', 1, 'CalMF|rho=1.0']]) {
  const r = E.evaluateFull(eng, rho), p = D.ref[key];
  cmp(key + ' NDCG', r.ndcg, p['NDCG@20']); cmp(key + ' TailR', r.tailRecall, p['TailRecall@20']); cmp(key + ' Head', r.headShare, p['HeadRatio@20']);
}
const steps = name === 'ml1m' ? [0, 3, 7] : [0, 5];
for (const s of steps) for (const [eng, rho, key] of [['MF', 0, 'MF'], ['DDC', 0, 'DDC'], ['Ours', 0, 'Ours|rho=0'], ['Ours', 1, 'Ours|rho=1']]) {
  const r = E.evaluateStep(eng, s, rho), p = D.replay[key][s];
  rows.push([`step ${s} ${key} hits/tail/active`, `${r.hits}/${r.tail_hits}/${r.active}`, `${p.hits}/${p.tail_hits}/${p.active}`, r.hits === p.hits && r.tail_hits === p.tail_hits ? 'same' : 'DIFF']);
}
console.table(rows); console.log('max metric diff', worst.toExponential(2), 'seconds', (Date.now() - t0) / 1000);
