"""NEW: station-level trend = Sen's slope on the deseasonalised series + Mann-Kendall test (Kendall tau vs time).
Each well is compared only with itself, so trends are not distorted by which wells happened to report each month.
Limitation: no correction for serial autocorrelation (p-values may be optimistic); treat 'significant' as indicative."""
import numpy as np, pandas as pd
from scipy import stats


def station_trends(spm, min_obs=12, min_years=3, p_lim=0.05):
    rows = []
    t = np.asarray(spm.columns.year + (spm.columns.month - 1) / 12, dtype=float)
    mon = np.asarray(spm.columns.month)
    V = spm.values
    for i, sid in enumerate(spm.index):
        ok = ~np.isnan(V[i])
        n = int(ok.sum())
        if n < min_obs: continue
        x, y, mo = t[ok], V[i][ok], mon[ok]
        if x.max() - x.min() < min_years: continue
        anom = y - pd.Series(y).groupby(mo).transform("mean").values      # remove the station's own seasonal pattern
        if np.allclose(anom, anom[0]): continue
        sl, ic, lo, hi = stats.theilslopes(anom, x, 0.90)
        tau, p = stats.kendalltau(x, anom)
        rows.append((sid, n, round(x.max() - x.min(), 2), sl, lo, hi, tau, p))
    d = pd.DataFrame(rows, columns=["station", "n_obs", "span_years", "sen_slope_m_per_yr", "slope_lo90", "slope_hi90", "mk_tau", "mk_p"]).set_index("station")
    d["mk_significant"] = d.mk_p <= p_lim
    d["station_trend"] = np.select([~d.mk_significant, d.sen_slope_m_per_yr > 0], ["No significant trend", "Falling (deepening)"], "Rising (recovering)")
    return d


def unit_trends(stt, meta):
    cols = ["trend_sen_m_per_yr", "n_trend_stations", "share_sig_falling", "share_sig_rising"]
    if stt is None or stt.empty:
        return pd.DataFrame(columns=cols, index=pd.MultiIndex.from_tuples([], names=list(meta.columns)))
    d = stt.join(meta, how="inner")
    g = d.groupby(list(meta.columns)).agg(trend_sen_m_per_yr=("sen_slope_m_per_yr", "median"), n_trend_stations=("sen_slope_m_per_yr", "size"),
                                          share_sig_falling=("station_trend", lambda s: round((s == "Falling (deepening)").mean(), 2)),
                                          share_sig_rising=("station_trend", lambda s: round((s == "Rising (recovering)").mean(), 2)))
    return g
