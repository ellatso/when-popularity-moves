# When Popularity Moves — ReelNow demo

**Live demo:** https://ellatso.github.io/when-popularity-moves/

Final project of **Group 1**, NYCU Big Data Analytics Techniques and Applications (Fall 2026).

> Static popularity debiasing (DDC, KDD 2026) breaks when popularity drifts over time.
> We show why, and fix it with a two-step pipeline: **anchor** the score to current popularity, then **calibrate** each user's list to their own popular/niche mix.

## What the demo is

ReelNow is a fictional streaming platform. The recommendation engine runs **in the browser** from the trained models — nothing is pre-recorded:

| Tab | What you can do |
|---|---|
| ① Platform | Pick a user, compare MF or DDC (trained once, frozen) with ours, press **Next month** and watch which engine keeps recommending what the user actually watches. Live scoreboard over all test users. |
| ② Why others fail | Popularity time machine (top films per month), H1 drift chart, DDC random vs. time split (H2), the mechanism. |
| ③ Operator | Niche-exposure knob ρ and backbone switch (MF ↔ LightGCN), recomputed live over all test users; measured latency and update cost. |
| ④ Results | Paper protocol results (3 seeds), generality, limitations, team. |

Run offline: `python -m http.server` in this folder, then open http://localhost:8000.

## Correctness

`js/engine.js` is a re-implementation of the Python experiment code (`pipeline/`). `node tests/parity.js ml1m` (and `douban`) compares it with the Python reference numbers exported with the data: NDCG / tail recall / popular share agree to < 1e-14 and the monthly hit counts are identical.

## Method in one line

`s(u,i,t) = e_u·e_i + λ σ p_i(t)`, with `p_i(t) = log(1+n_i^recent(t)) / std_j log(1+n_j^recent(t))` and `σ` the standard deviation of all backbone scores (λ tuned on validation only); then keep `round(20·[1 − ρ(1 − h_u)])` popular items (from a popular-only pool) and fill the rest with niche items (`h_u` = user's past popular share).

## Data and licences

MovieLens-1M (GroupLens), Douban-Movie, Tmall (as released with DDC). This repository ships **only derived data** (trained embeddings, interaction counts, titles) for the demo — not the raw rating files. Douban uses a fixed random sample of 1,500 test users so the page stays fast. ReelNow is fictional.

## Layout

```
index.html, css/, js/app.js        UI
js/engine.js                       recommendation engine (MF, DDC, ours) + metrics
data/*.js                          exported models and counts (pipeline/site_export.py), paper numbers (site_static.py)
pipeline/                          Python experiment code used to train, evaluate and export
tests/parity.js                    JS vs. Python check
slides/Project_1.pdf               final slides
```
