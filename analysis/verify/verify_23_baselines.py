# -*- coding: utf-8 -*-
"""Stage 23  Baselines for two claims of the transfer section (facts S23.loco_null, S23.height_shift; class C).

(a) S23.loco_null    The leave-one-city-out model of stage 8 predicts the city omission of trees >= 8 m and >= 12 m. Baseline: predict
    each city by the unweighted mean of the observed rates of the other cities. Mean absolute error of both, and the number of
    cities in which the model is closer than the baseline. Reads the per-city values of fact S8.loco (run after stage 8).
(b) S23.height_shift Local height correction with 200 random detected trees of the target city (stage 7 uses a linear fit of
    inventory height on CHM v2 height). Baseline: subtract only the mean difference of the same 200 trees. Same data frame,
    same seed and number of draws as stage 7, so the linear result reproduces S7.correction. Also the 200-tree binomial
    half-width that the local detection estimate of stage 8 has to be compared with."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vlib import *

SEED = 20261020
log('stage 23  baselines')
F8 = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'outputs', 'facts', 'verify_08_transfer.json')))['facts']['S8.loco']
P8 = F8.get('value', F8)['per_city']
out = {}
for key in ('ge8', 'ge12'):
    cs = [c for c in P8 if P8[c].get(f'obs_{key}') is not None and P8[c].get(f'pred_{key}') is not None]
    obs = np.array([P8[c][f'obs_{key}'] for c in cs]); pred = np.array([P8[c][f'pred_{key}'] for c in cs])
    null = np.array([(obs.sum() - o) / (len(obs) - 1) for o in obs])
    out[key] = dict(n_cities=len(cs), mae_model=float(np.abs(pred - obs).mean()), mae_null=float(np.abs(null - obs).mean()),
                    n_model_closer=int((np.abs(pred - obs) < np.abs(null - obs)).sum()), max_err_model=float(np.abs(pred - obs).max()), max_err_null=float(np.abs(null - obs).max()),
                    sd_obs=float(obs.std(ddof=1)), se200_median=float(np.median(np.sqrt(obs * (1 - obs) / 200))), half95_200_median=float(np.median(1.96 * np.sqrt(obs * (1 - obs) / 200))))
    log(f"{key}: LOCO MAE {out[key]['mae_model']:.3f}, mean of the other cities {out[key]['mae_null']:.3f}, model closer in {out[key]['n_model_closer']}/{len(cs)}; 200-tree 95% half-width {out[key]['half95_200_median']:.3f}")
fact('S23.loco_null', out, 'city omission of trees >= 8 m and >= 12 m: mean absolute error of the leave-one-city-out model of stage 8 and of the mean of the other cities; '
     'se200 / half95_200 = binomial standard error and 95% half-width of a 200-tree sample at the observed city rates (median over cities)', 'fact S8.loco', 'C',
     note='inherits the fixed-seed subsampling of stage 8')

parts = []
for c in CITIES:
    if META[c][2] != 'm': continue
    T = load(c)
    if len(T) < 5000: continue
    if len(T) > 120000: T = T.sample(120000, random_state=0)
    parts.append(T[['city', 'v2', 'height_m']])
D = pd.concat(parts, ignore_index=True); d = D[D.v2 >= 2].copy()
rng = np.random.default_rng(SEED); res = {}
for c in sorted(d.city.unique()):
    t = d[d.city == c]; raw = t.v2.values - t.height_m.values
    lin_b, lin_r, sh_b, sh_r = [], [], [], []
    for k in range(40):
        idx = rng.choice(len(t), 200, replace=False); mk = np.zeros(len(t), bool); mk[idx] = True
        bb = np.polyfit(t.v2.values[mk], t.height_m.values[mk], 1); e = np.polyval(bb, t.v2.values[~mk]) - t.height_m.values[~mk]
        s = raw[~mk] - raw[mk].mean()
        lin_b.append(e.mean()); lin_r.append(np.sqrt((e ** 2).mean())); sh_b.append(s.mean()); sh_r.append(np.sqrt((s ** 2).mean()))
    res[c] = dict(n=int(len(t)), rmse_raw=float(np.sqrt((raw ** 2).mean())), bias_raw=float(raw.mean()), sd_raw=float(raw.std()),
                  rmse_shift200=float(np.mean(sh_r)), absbias_shift200=float(np.mean(np.abs(sh_b))), rmse_linear200=float(np.mean(lin_r)), absbias_linear200=float(np.mean(np.abs(lin_b))))
R = pd.DataFrame(res).T
summ = dict(n_cities=int(len(R)), mean_rmse=dict(raw=float(R.rmse_raw.mean()), shift200=float(R.rmse_shift200.mean()), linear200=float(R.rmse_linear200.mean())),
            mean_abs_bias=dict(raw=float(R.bias_raw.abs().mean()), shift200=float(R.absbias_shift200.mean()), linear200=float(R.absbias_linear200.mean())),
            n_linear_better=int((R.rmse_linear200 < R.rmse_shift200).sum()),
            share_of_gain_from_shift=float((R.rmse_raw.mean() - R.rmse_shift200.mean()) / (R.rmse_raw.mean() - R.rmse_linear200.mean())), seed=SEED, draws=40)
log(f"height correction RMSE raw {summ['mean_rmse']['raw']:.2f}, mean shift {summ['mean_rmse']['shift200']:.2f}, linear {summ['mean_rmse']['linear200']:.2f}; linear better in {summ['n_linear_better']}/{len(R)}; share of gain from the shift {summ['share_of_gain_from_shift']:.2f}")
fact('S23.height_shift', dict(per_city=res, summary=summ),
     'local height correction of detected trees with 200 random trees (40 draws, evaluated on the remaining trees): subtracting the mean difference only (shift200) against the linear fit of stage 7 (linear200)',
     'canyon tables (same frame, seed and draws as stage 7)', 'C')
save()
