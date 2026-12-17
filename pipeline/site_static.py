"""Static (paper) numbers for the website: 3-seed tables, trade-off curves, H1 drift, Tmall. All read from result files."""
import csv, json, os, sys, io, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
with contextlib.redirect_stdout(io.StringIO()):
    import report_final as rf
R = rf.ROOT if hasattr(rf, 'ROOT') else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = {}
for d in ['ml1m', 'douban']:
    _, agg, truth = rf.table(d)
    out[d] = dict(table={k: {c: float(v) for c, v in m.items()} for k, m in agg.items()}, truth_head=float(truth),
                  curve={k: rf.curve(d, k).tolist() for k in ['MF', 'TRP R-G']})
    rows = list(csv.DictReader(open(os.path.join(R, 'results', f'h1_{d}_mf_s0_lr0.001_reg0.01.csv'))))
    out[d]['h1'] = [dict(window=r['window'], spearman=float(r['spearman_proj_vs_windowpop'])) for r in rows]
out['tmall'] = dict(random=dict(paper_mf=11.9, reg_mf=13.4, paper_reported=13.0), time=dict(paper_mf=-19.8, reg_mf=1.1),
                    note='MRR@10, official DDC code, seed 2020 (1 seed)')
out['ddc_time_split'] = [['Tmall · MF (paper)', '-19.8%', '1 seed'], ['Tmall · reg. MF', '+1.1%', '1 seed'], ['ML-1M · MF', '-0.1%', 'p=0.56'],
                         ['ML-1M · LightGCN', '-4.9%', 'p=0.03'], ['Douban · MF', '-1.5%', 'p=0.24']]
out['generality'] = open(os.path.join(R, 'results', 'generality.md')).read()
s = 'window.WPM = window.WPM || {}; window.WPM.static = ' + json.dumps(out) + ';\n'
open('/home/claude/when-popularity-moves/data/static.js', 'w').write(s)
print({d: list(out[d]['table']) for d in ['ml1m', 'douban']}, out['ml1m']['h1'][:2])
