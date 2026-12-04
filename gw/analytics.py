"""CELL 3: data-quality audit, independent recalculation, confidence, 1-3 month outlook, weighted risk score, back-test, hotspots.
Logic unchanged from the Colab cell except: FIX hotspot 'already_deep' row mismatch, FIX guard when no coordinates,
FIX rainfall-season table uses the corrected IMD loader, FIX audit uses the same date rule and state keys as the main load."""
import re, calendar
import numpy as np, pandas as pd
from scipy import stats
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.neighbors import BallTree
from . import config as C
from .common import note, num, nz, lbl, pick, date_parser, read_head, enc_of, TODAY

KEYS = ["state", "district", "unit"]; BAND = C.YOY_BAND_M
lin = lambda x, lo, hi: np.clip((x - lo) / (hi - lo), 0, 1) * 100
sev_order = {"CRITICAL": 0, "RED": 1, "AMBER": 2, "GREEN": 3, "UNASSESSED": 4}


def run(ctx, book):
    tm, spm, meta, meta0, L, K, st, U = (ctx[k] for k in ("tm", "spm", "meta", "meta0", "L", "K", "st", "U"))
    yoy, mom, ytd, trend, GEO, cm, detect = (ctx[k] for k in ("yoy", "mom", "ytd", "trend", "GEO", "cm", "detect"))
    R, RS, EX, gsat, coords = ctx.get("R"), ctx.get("RS"), ctx.get("EX"), ctx.get("g_sat"), ctx["coords"]
    if isinstance(gsat, pd.DataFrame) and len(gsat):   # FIX: same unit name at tehsil and block level -> one row per state/district/unit
        gsat = gsat.groupby(KEYS, as_index=False).first()
    WEIGHTS, CONF, CLASS_T = C.WEIGHTS, C.CONF, C.CLASS_T
    START_YEAR, MIN_VAL, MAX_VAL, MIN_MONTH_FRAC = C.START_YEAR, C.MIN_VAL, C.MAX_VAL, C.MIN_MONTH_FRAC

    # ===================================== A. DATA-QUALITY AUDIT =====================================
    def raw_rows():
        parts = []
        rs = ctx.get("run_state")
        for s_, p, keep_, pre_, sts_ in ctx["gw_paths"]:
            if rs and rs not in sts_: continue                       # per-state run: only files holding this state
            if rs: keep_ = {nz(rs)}
            cols = read_head(p); m = detect(cols)
            ks = [k for k in ("date", "station", "value", "state", "district", "tehsil", "block", "lat", "lon") if m.get(k)]; rn = {m[k]: k for k in ks}
            synth = None if m.get("station") else pick(cols, [r"site.?name", r"^village", r"grampanchayat", r"location"])
            extra = [c for c in cols if re.search(r"estimat|remark|flag|quality|\bqc\b|source|status|method|type|agency", c, re.I) and c not in rn and c != synth]
            d = pd.read_csv(p, usecols=list(rn) + extra + ([synth] if synth else []), encoding=enc_of(p), low_memory=False).rename(columns=rn); d["file_state"] = s_
            if "station" not in d:   # same well-ID rule as the main load for files without an ID column
                nm = d[synth].astype(str).str.strip().str.upper().str.replace(r"\s+", "_", regex=True) if synth else ""
                d["station"] = "XY" + num(d["lat"]).round(4).astype(str) + "_" + num(d["lon"]).round(4).astype(str) + ("_" + nm if synth else "")
                d = d[~d.station.str.startswith("XYnan")]
            d["station"] = pre_ + d["station"].astype(str).str.strip()
            d["state"] = d["state"].fillna("").astype(str).str.strip().str.title() if "state" in d else ""
            d["state"] = d["state"].where(d["state"] != "", (s_ or "Unknown").title())
            if keep_: d = d[d["state"].map(nz).isin(keep_)]
            d["date_p"] = date_parser(d["date"].head(200_000))(d["date"]); parts.append(d)
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    def dq_audit():
        d = raw_rows()
        if d.empty: return None
        d["val"] = pd.to_numeric(d["value"], errors="coerce")
        d = d[(d.date_p >= pd.Timestamp(START_YEAR, 1, 1)) | d.date_p.isna()].copy()
        for c in GEO: d[c] = d[c].fillna("").astype(str).str.strip().str.title() if c in d else ""
        for c in GEO: d[c] = d[c].where(~d[c].str.lower().isin(C.GEO_BLANKS), "")   # FIX: '-' is not a tehsil name
        d["state"] = d.state.where(d.state != "", d.file_state.str.title())
        d["skey"] = d.state + "|" + d.station
        f = pd.DataFrame(index=d.index)
        f["bad_date"] = d.date_p.isna(); f["future_dated"] = d.date_p > pd.Timestamp.now()
        f["missing_value"] = d["value"].isna(); f["non_numeric"] = d["value"].notna() & d.val.isna()
        f["negative"] = d.val < 0; f["out_of_range"] = (d.val < MIN_VAL) | (d.val > MAX_VAL)
        k = d.duplicated(["skey", "date_p"], keep=False); f["duplicate_station_date"] = k
        cf = d[k].groupby(["skey", "date_p"]).val.transform("nunique") > 1
        f["duplicate_conflicting"] = False; f.loc[cf.index[cf], "duplicate_conflicting"] = True
        excl = f.bad_date | f.future_dated | f.missing_value | f.non_numeric | f.out_of_range
        valid = d[~excl].copy(); valid["month"] = valid.date_p.dt.to_period("M").dt.to_timestamp()
        smm = valid.groupby(["skey", "month"]).val.mean().reset_index().sort_values(["skey", "month"])
        smm["dv"] = smm.groupby("skey").val.diff(); smm["gap"] = smm.groupby("skey").month.diff().dt.days
        mad = smm.groupby("skey").dv.transform(lambda s: (s - s.median()).abs().median())
        smm["z"] = (smm.dv - smm.groupby("skey").dv.transform("median")).abs() / (1.4826 * mad.clip(lower=.3))
        smm["jump"] = (smm.dv.abs() > C.JUMP_M) & (smm.z > C.JUMP_Z) & (smm.gap <= 62)
        same = smm.groupby("skey").val.diff().eq(0)
        smm["flat"] = same.groupby(smm.skey).transform(lambda s: s.groupby((~s).cumsum()).cumsum()) >= C.FLAT_RUN - 1
        stn = d.groupby("skey").agg(rows=("val", "size"), n_coords=("lat", lambda s: s.nunique()) if "lat" in d else ("val", "size"),
                                    n_units=("tehsil", lambda s: s.nunique()))
        if "lat" in d:
            la, lo = num(d.lat), num(d.lon); bad_xy = ~(la.between(6, 38) & lo.between(68, 98))
            stn["outside_india_box"] = bad_xy.groupby(d.skey).any()
            dd = d.assign(la=la.round(5), lo=lo.round(5)).dropna(subset=["la"]).drop_duplicates("skey")
            dup_xy = dd.groupby(["la", "lo"]).skey.transform("nunique").set_axis(dd.skey.values)
            stn["shares_coords_with_other_id"] = (dup_xy > 1).reindex(stn.index, fill_value=False) if len(dup_xy) else False
        stn["jump_months"] = smm.groupby("skey").jump.sum(); stn["flat_months"] = smm.groupby("skey").flat.sum()
        stn = stn.fillna(0); stn["multi_coords"] = stn.n_coords > 1; stn["multi_unit"] = stn.n_units > 1
        n = len(d); tr = {"bad_date": "excluded (cannot be placed in time)", "future_dated": "excluded (impossible)", "missing_value": "excluded (no reading)",
                          "non_numeric": "excluded (not a number)", "negative": "excluded (outside valid range)", "out_of_range": f"excluded (outside {MIN_VAL}-{MAX_VAL} m)",
                          "duplicate_station_date": "kept; averaged within station-month", "duplicate_conflicting": "kept; averaged - review source"}
        rows = [[k_, int(f[k_].sum()), round(100 * f[k_].mean(), 3), tr[k_]] for k_ in tr]
        rows += [["sudden_jump (station-month)", int(smm.jump.sum()), round(100 * smm.jump.mean(), 3), f"kept, flagged (|change| > {C.JUMP_M} m and robust z > {C.JUMP_Z})"],
                 [f"flatline (>= {C.FLAT_RUN} identical months)", int(smm.flat.sum()), round(100 * smm.flat.mean(), 3), "kept, flagged (possible estimated/processed values)"],
                 ["stations with >1 coordinate pair", int(stn.multi_coords.sum()), round(100 * stn.multi_coords.mean(), 3), "flag only"],
                 ["stations mapped to >1 tehsil name", int(stn.multi_unit.sum()), round(100 * stn.multi_unit.mean(), 3), "flag only"]]
        if "outside_india_box" in stn: rows += [["stations outside India bounding box", int(stn.outside_india_box.sum()), round(100 * stn.outside_india_box.mean(), 3), "flag only"],
                                               ["stations sharing identical coordinates with another ID", int(stn.shares_coords_with_other_id.sum()), round(100 * stn.shares_coords_with_other_id.mean(), 3), "flag only"]]
        summ = pd.DataFrame(rows, columns=["Check", "Count", "Percent", "Treatment"]); summ.loc[len(summ)] = ["TOTAL raw rows audited (>= start year)", n, 100.0, ""]
        vv = valid.val; summ.loc[len(summ)] = ["unit plausibility: reading distribution (metres)", "", "", f"median {vv.median():.1f}; 5th-95th pct {vv.quantile(.05):.1f}-{vv.quantile(.95):.1f}; max {vv.max():.1f}. Source unit assumed metres below ground level: confirm against portal metadata."]
        summ.loc[len(summ)] = ["taluk mapping", "", "", "Taken from the source file's own tehsil/block/district attributes; NOT validated against boundary polygons."]
        extra = [c for c in d.columns if c not in ("date", "station", "value", "state", "district", "tehsil", "block", "lat", "lon", "file_state", "date_p", "val", "skey")]
        for c in extra[:6]: summ.loc[len(summ)] = [f"provenance column '{c}' values", int(d[c].nunique()), "", "; ".join(f"{a}={b}" for a, b in d[c].astype(str).value_counts().head(6).items())]
        if not extra: summ.loc[len(summ)] = ["provenance (observed vs estimated)", "", "", "No remark/quality/type column in the source file: cannot confirm observed vs estimated. Flatline flag is only a proxy."]
        unit_map = valid.drop_duplicates("skey").set_index("skey")[GEO]; unit_map["unit"] = unit_map.tehsil.where(unit_map.tehsil != "", unit_map.block.where(unit_map.block != "", unit_map.district))
        unit_map = unit_map[unit_map.unit != ""]
        fl_share = smm.assign(fl=smm.jump | smm.flat).merge(unit_map[KEYS].reset_index(), on="skey").groupby(KEYS).fl.mean().rename("dq_flag_share")
        mask = (stn.jump_months > 0) | (stn.flat_months > 0) | stn.multi_coords | stn.multi_unit
        for c in ("outside_india_box", "shares_coords_with_other_id"):
            if c in stn: mask = mask | stn[c].astype(bool)
        sf = stn[mask].reset_index().head(5000)
        return dict(summary=summ, stations=sf, valid=valid, unit_map=unit_map, share=fl_share)

    def coverage_tables():
        c = pd.DataFrame({"stations_reporting": spm.notna().sum(), "paired_with_prior_year": (spm.notna() & spm.shift(12, axis=1).notna()).sum()})
        c["paired_rate_pct"] = (100 * c.paired_with_prior_year / c.stations_reporting.replace(0, np.nan)).round(1); c = c.rename_axis("month").reset_index(); c["month"] = c.month.map(lbl)
        ys = pd.DataFrame({"year": sorted(set(spm.columns.year))}); present = {y: set(spm.index[spm[[x for x in spm.columns if x.year == y]].notna().any(axis=1)]) for y in ys.year}
        ys["stations_ever_reporting"] = ys.year.map(lambda y: len(present[y])); ys["avg_monthly_reporting"] = ys.year.map(lambda y: round(spm[[x for x in spm.columns if x.year == y]].notna().sum().mean(), 1))
        ys["added_vs_prior_year"] = ys.year.map(lambda y: len(present[y] - present.get(y - 1, set())) if y - 1 in present else ""); ys["dropped_vs_prior_year"] = ys.year.map(lambda y: len(present[y - 1] - present[y]) if y - 1 in present else "")
        return c, ys

    def ytd_paired():
        if not cm: return pd.DataFrame({"note": ["latest month is January: no YTD window"]})
        okn = max(1, int(np.ceil(cm * MIN_MONTH_FRAC))); ym = {}
        for y in range(START_YEAR, L.year + 1):
            b = spm[[c for c in spm.columns if c.year == y and c.month <= cm]]
            if b.shape[1]: ym[y] = b.mean(axis=1).where(b.notna().sum(axis=1) >= okn)
        out = None
        for y in range(START_YEAR + 1, L.year + 1):
            if y not in ym or y - 1 not in ym: continue
            d = pd.DataFrame({"a": ym[y], "b": ym[y - 1]}).dropna().join(meta[KEYS]); d["ch"] = d.a - d.b
            g_ = d.groupby(KEYS).agg(**{f"YTD_{y}_vs_{y - 1}_m": ("ch", "median"), f"wells_{y}": ("ch", "count")})
            out = g_ if out is None else out.join(g_, how="outer")
        return out.reset_index() if out is not None else pd.DataFrame({"note": ["not enough years"]})

    def reproduce(A):
        v = A["valid"]; um = A["unit_map"]; out = []
        nk = set(ctx.get("nested", pd.Series(dtype=object)).index)
        if nk: v = v[~v.skey.isin(nk)]; um = um[~um.index.isin(nk)]
        pv = v.pivot_table(index="skey", columns="month", values="val", aggfunc="mean")
        pv = pv.reindex(columns=pd.date_range(pv.columns.min(), pv.columns.max(), freq="MS"))
        umap = um[KEYS]; um_m = pv.stack().rename("v").reset_index().rename(columns={"level_1": "month"}).merge(umap.reset_index(), on="skey")
        ref = um_m.groupby(KEYS + ["month"]).v.median().rename("ref").reset_index()
        cmp_ = tm.merge(ref, on=KEYS + ["month"], how="outer", indicator=True)
        both = cmp_[cmp_._merge == "both"]; d_ = (both.depth_med_m - both.ref).abs()
        out.append(["Unit-month median depth", len(both), float(d_.max()) if len(both) else np.nan, int((d_ > 1e-6).sum()), int((cmp_._merge != "both").sum()),
                    "PASS" if len(both) and (d_ <= 1e-6).all() and (cmp_._merge == "both").all() else "REVIEW"])
        cur, prv = pv.get(L), pv.get(L - pd.DateOffset(years=1))
        pr = pd.DataFrame({"c": cur, "p": prv}).dropna().join(umap).assign(ch=lambda x: x.c - x.p).groupby(KEYS).ch.agg(["median", "count"])
        mine = yoy[yoy.month == lbl(L)].set_index(KEYS)[["change_m", "n_pairs"]]; mine = mine[~mine.index.duplicated()]; j = mine.join(pr, how="outer")
        dd = (j.change_m - j["median"]).abs(); out.append(["Paired YoY at latest month", int(dd.notna().sum()), float(dd.max()) if dd.notna().any() else np.nan, int((dd > 1e-6).sum()), int(j.change_m.isna().sum() + j["median"].isna().sum()),
                                                            "PASS" if dd.notna().any() and (dd.dropna() <= 1e-6).all() and (j.n_pairs == j["count"]).all() else "REVIEW"])
        rg = np.select([pr["median"] < -BAND, pr["median"] > BAND], ["Green", "Red"], "Amber"); sk_ = st.set_index(KEYS).rag_yoy; rr = pd.Series(rg, index=pr.index).to_frame("rag").join(sk_[~sk_.index.duplicated()], how="inner")
        out.append(["YoY RAG classification", len(rr), np.nan, int((rr.rag != rr.rag_yoy).sum()), 0, "PASS" if (rr.rag == rr.rag_yoy).all() else "REVIEW"])
        bad, nchk, mx = 0, 0, 0.0
        for y in range(START_YEAR, L.year + 1):
            cs = [c for c in pv.columns if c.year == y and c.month <= cm]
            if not cs: continue
            b = pv[cs]; ok = b.notna().sum(axis=1) >= max(1, int(np.ceil(cm * MIN_MONTH_FRAC)))
            r_ = b.mean(axis=1).where(ok).dropna().to_frame("m").join(umap).groupby(KEYS).m.median(); col = f"YTD_{y}_mean_m"
            if col in ytd: yy_ = ytd.set_index(KEYS)[col]; jj = yy_[~yy_.index.duplicated()].to_frame("mine").join(r_, how="inner").dropna(); dj = (jj.mine - jj.m).abs(); nchk += len(jj); bad += int((dj > 1e-6).sum()); mx = max(mx, float(dj.max()) if len(dj) else 0)
        out.append(["YTD mean (each year, same window)", nchk, mx, bad, 0, "PASS" if nchk and bad == 0 else ("n/a (January)" if not cm else "REVIEW")])
        ref2 = ref.assign(moy=ref.month.dt.month); ref2["anom"] = ref2.ref - ref2.groupby(KEYS + ["moy"]).ref.transform("mean")
        sl = {k: (stats.linregress(g.month.dt.year + (g.month.dt.month - 1) / 12, g.anom).slope if len(g) >= 24 else np.nan) for k, g in ref2.groupby(KEYS)}
        tr_ = trend.reset_index().drop(columns="unit_level").set_index(KEYS).iloc[:, 0] if len(trend) else pd.Series(dtype=float)
        tr_ = tr_[~tr_.index.duplicated()]
        jt = pd.DataFrame({"mine": tr_, "ref": pd.Series(sl, dtype=float)}).dropna(); dt_ = (jt.mine - jt.ref).abs()
        out.append(["Unit-median OLS trend (original method)", len(jt), float(dt_.max()) if len(dt_) else np.nan, int((dt_ > 1e-6).sum()), 0, "PASS" if len(jt) and (dt_ <= 1e-6).all() else "REVIEW"])
        un = (pv.get(L).dropna().to_frame("c").join(umap).groupby(KEYS).c.median() - pv.get(L - pd.DateOffset(years=1)).dropna().to_frame("p").join(umap).groupby(KEYS).p.median()).rename("unpaired")
        mj = pr["median"].rename("paired").to_frame().join(un, how="inner").dropna(); rg2 = lambda s: np.select([s < -BAND, s > BAND], ["Green", "Red"], "Amber")
        chg = int((rg2(mj.paired) != rg2(mj.unpaired)).sum())
        out.append(["METHOD CHECK: unpaired (different wells) vs paired YoY - taluks whose RAG would change", len(mj), float((mj.paired - mj.unpaired).abs().max()) if len(mj) else np.nan, chg, 0,
                    "PAIRED METHOD REQUIRED" if chg else "No difference in this data"])
        return pd.DataFrame(out, columns=["Check", "Items compared", "Max abs difference", "Mismatches", "Missing on one side", "Status"])

    # ===================================== B. CONFIDENCE, PERCENTILE, MoM ANOMALY =====================================
    UN = meta[K].drop_duplicates(KEYS).reset_index(drop=True)
    piv = tm.pivot_table(index=KEYS, columns="month", values="depth_med_m")
    months_avail = len(pd.date_range(pd.Timestamp(START_YEAR, 1, 1), L, freq="MS"))

    def pctl(depth, T, adjusted=False):
        cols = [c for c in piv.columns if c.month == T.month and c.year < T.year]
        if len(cols) < C.MIN_HIST_PCTL: return pd.Series(np.nan, index=depth.index)
        H = piv[cols].reindex(depth.index); n = H.notna().sum(axis=1)
        p = (H.le(depth, axis=0).sum(axis=1) / n * 100).where(n >= C.MIN_HIST_PCTL)
        if adjusted: p = p.where((depth - H.median(axis=1)) > BAND, np.minimum(p, 50))
        return p

    def sdelta(o, h):
        ds = []
        for y in range(START_YEAR, o.year):
            a = pd.Timestamp(y, o.month, 1); b = a + pd.DateOffset(months=h)
            if a in spm.columns and b in spm.columns:
                dd = (spm[b] - spm[a]).dropna().rename("v").to_frame().join(meta[KEYS]); ds.append(dd.groupby(KEYS).v.median())
        if len(ds) < 2: return None
        D = pd.concat(ds, axis=1); n = D.notna().sum(axis=1)
        return pd.DataFrame({"sd": D.median(axis=1), "lo": D.quantile(.25, axis=1), "hi": D.quantile(.75, axis=1), "ny": n}).loc[n >= 2]

    def yoy_hat(o, h):
        sd = sdelta(o, h); T12 = o + pd.DateOffset(months=h) - pd.DateOffset(years=1)
        if sd is None or o not in spm.columns or T12 not in spm.columns: return None
        df = pd.DataFrame({"cur": spm[o], "ly": spm[T12]}).dropna().join(meta[KEYS]).join(sd, on=KEYS).dropna(subset=["sd"])
        if df.empty: return None
        for nm, c in (("yh", "sd"), ("yl", "lo"), ("yu", "hi")): df[nm] = df.cur + df[c] - df.ly
        df["dh"] = df.cur + df.sd
        return df.groupby(KEYS).agg(yoy_hat=("yh", "median"), yoy_lo=("yl", "median"), yoy_hi=("yu", "median"), depth_hat=("dh", "median"), n_pairs=("yh", "count"), n_years=("ny", "max"))

    def actual_yoy(T):
        T12 = T - pd.DateOffset(years=1)
        if T not in spm.columns or T12 not in spm.columns: return None
        df = (spm[T] - spm[T12]).dropna().rename("v").to_frame().join(meta[KEYS]); return df.groupby(KEYS).v.agg(yoy_act="median", n_act="count")

    def backtest():
        rows = []
        for o in [c for c in spm.columns if c.year >= START_YEAR + 2]:
            for h in (1, 2, 3):
                T = o + pd.DateOffset(months=h)
                if T > L: continue
                yh, ac = yoy_hat(o, h), actual_yoy(T)
                if yh is None or ac is None: continue
                ps = actual_yoy(o); j = yh.join(ac, how="inner"); j = j[(j.n_pairs >= C.MIN_PAIRS) & (j.n_act >= C.MIN_PAIRS)]
                if ps is not None: j = j.join(ps.yoy_act.rename("persist"), how="left")
                else: j["persist"] = np.nan
                j["origin"], j["h"] = o, h; rows.append(j.reset_index())
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

    def metr(df, pc, thr=BAND):
        p, a = df[pc] > thr, df.yoy_act > BAND; tp, fp, fn, tn = int((p & a).sum()), int((p & ~a).sum()), int((~p & a).sum()), int((~p & ~a).sum()); n = len(df)
        dv = lambda x, y: round(x / y, 3) if y else np.nan
        return dict(n=n, base_rate=round(a.mean(), 3) if n else np.nan, accuracy=dv(tp + tn, n), precision=dv(tp, tp + fp), recall=dv(tp, tp + fn), false_alarm_rate=dv(fp, fp + tn),
                    miss_rate=dv(fn, tp + fn), F1=dv(2 * tp, 2 * tp + fp + fn), MAE_m=round((df[pc] - df.yoy_act).abs().mean(), 3) if n else np.nan,
                    RMSE_m=round(float(np.sqrt(((df[pc] - df.yoy_act) ** 2).mean())), 3) if n else np.nan, TP=tp, FP=fp, FN=fn, TN=tn)

    # ===================================== MAIN COMPUTATION =====================================
    A = None; calc = None
    try: A = dq_audit()
    except Exception as ex: note(f"[dq_audit] SKIPPED: {str(ex)[:200]}")
    if A is not None:
        try: calc = reproduce(A)
        except Exception as ex: note(f"[reproduce] SKIPPED: {str(ex)[:200]}")
    cov_m, cov_y = coverage_tables(); YP = ytd_paired()

    base = UN.set_index(KEYS)
    st_k = st.drop(columns=["unit_level"], errors="ignore").set_index(KEYS)
    yL = yoy[yoy.month == lbl(L)].set_index(KEYS)[["change_m", "n_pairs"]]
    mL = mom[mom.month == lbl(L)].set_index(KEYS)[["change_m"]].rename(columns={"change_m": "mom_m"})
    dd_ = lambda x: x[~x.index.duplicated()]          # same unit name at tehsil and block level: keep one row
    st_k, yL, mL = dd_(st_k), dd_(yL), dd_(mL)
    hist_months = tm.groupby(KEYS).month.nunique().rename("months_with_data")
    T0 = base.join(st_k[["latest_depth_m", "n_stations", "trend_m_per_yr", "level_class", "trend_class", "indicator"]]).join(yL.rename(columns={"change_m": "yoy_m"})).join(mL).join(hist_months)
    T0["coverage_hist"] = (T0.months_with_data / months_avail).round(2)
    if A is not None: T0 = T0.join(A["share"])
    T0["dq_flag_share"] = T0.get("dq_flag_share", pd.Series(0.0, index=T0.index)).fillna(0)
    nst, npair, cvg = T0.n_stations.fillna(0), T0.n_pairs.fillna(0), T0.coverage_hist.fillna(0)
    T0["dq_confidence"] = np.select([nst == 0, (nst >= CONF["high_st"]) & (npair >= CONF["high_pairs"]) & (cvg >= CONF["high_cov"]) & (T0.dq_flag_share <= CONF["max_flag_share"]),
                                     (nst >= CONF["med_st"]) & (npair >= CONF["med_pairs"]) & (cvg >= CONF["med_cov"])], ["No data", "High", "Medium"], "Low")
    T0["depth_percentile"] = pctl(T0.latest_depth_m, L); T0["depth_percentile_adj"] = pctl(T0.latest_depth_m, L, adjusted=True)
    hm = [pd.Timestamp(y, L.month, 1) for y in range(START_YEAR, L.year)]
    hl = [(piv[a] - piv[a - pd.DateOffset(months=1)]) for a in hm if a in piv.columns and (a - pd.DateOffset(months=1)) in piv.columns]
    T0["seasonal_mom_median_m"] = pd.concat(hl, axis=1).median(axis=1) if hl else np.nan
    T0["mom_anomaly_m"] = T0.mom_m - T0.seasonal_mom_median_m
    T0["mom_signal"] = np.select([T0.mom_anomaly_m > 1, T0.mom_anomaly_m < -1, T0.mom_anomaly_m.notna()], ["Rapid deterioration (abnormal)", "Sudden recovery (abnormal)", "Within seasonal norm"], "n/a")

    def rain_dev():
        if isinstance(gsat, pd.DataFrame) and "rain_dev_pct" in gsat:
            return gsat.set_index(KEYS).rain_dev_pct, "CHIRPS 90-day (satellite)"
        if R is not None and R.dev_pct.notna().any():
            ok = R[R.dev_pct.notna()]; ref = ok[ok.month <= L].month.max() if (ok.month <= L).any() else ok.month.max()
            if abs((ref.year - L.year) * 12 + ref.month - L.month) > C.RAIN_MAX_GAP_MONTHS:
                return pd.Series(np.nan, index=base.index), f"unavailable (rain month {lbl(ref)} does not match groundwater month {lbl(L)})"
            w3 = ok[(ok.month <= ref) & (ok.month > ref - pd.DateOffset(months=3))].groupby(["sk", "dk"]).agg(a=("actual_mm", "sum"), n=("normal_mm", "sum"), k=("month", "nunique"))
            r = (100 * (w3.a - w3.n) / w3.n.where(w3.n >= 3 * C.RAIN_MIN_NORMAL_MM)).where(w3.k >= 2)   # dry season: not scored
            return UN.assign(sk=UN.state.map(nz), dk=UN.district.map(nz)).join(r.rename("dev"), on=["sk", "dk"]).set_index(KEYS).dev, f"IMD district cumulative, 3 months to {lbl(ref)}"
        return pd.Series(np.nan, index=base.index), "unavailable (no fresh rainfall)"
    RAIN, rain_src = rain_dev(); T0["rain_dev_pct"] = RAIN; T0["rain_source"] = rain_src
    if isinstance(gsat, pd.DataFrame) and "ndmi_vs_base" in gsat:
        gg = gsat.set_index(KEYS); T0["ndmi_vs_base"] = gg.ndmi_vs_base; T0["ndvi_vs_base_pct"] = gg.ndvi_vs_base_pct; T0["n_agri_stations"] = gg.n_agri_stations
    else: T0["ndmi_vs_base"], T0["ndvi_vs_base_pct"], T0["n_agri_stations"] = np.nan, np.nan, 0
    T0["satellite_status"] = np.where(T0.ndmi_vs_base.isna(), "unavailable", np.where(T0.ndmi_vs_base >= -.03, "Normal", np.where(T0.ndmi_vs_base >= -.08, "Moderate stress", "Stress")))
    T0["extraction_stage_pct"], T0["cgwb_category"], T0["extraction_level"] = np.nan, "unavailable", ""
    if EX is not None:
        uj = UN.assign(sk=UN.state.map(nz), dk=UN.district.map(nz), uk=UN.unit.map(nz))
        if (EX.level == "unit").all(): m_ = uj.merge(EX.drop_duplicates(["sk", "dk", "uk"])[["sk", "dk", "uk", "stage_pct", "cgwb_category"]], on=["sk", "dk", "uk"], how="left"); lvl = "assessment unit"
        else: m_ = uj.merge(EX.drop_duplicates(["sk", "dk"])[["sk", "dk", "stage_pct", "cgwb_category"]], on=["sk", "dk"], how="left"); lvl = "district"
        m_ = m_.set_index(KEYS); T0["extraction_stage_pct"], T0["cgwb_category"] = m_.stage_pct, m_.cgwb_category.fillna("unavailable"); T0["extraction_level"] = np.where(m_.stage_pct.notna(), lvl, "")
    T0["reservoir_context"], T0["reservoir_score"] = "no reservoir data", np.nan
    if RS is not None and {"district", "reservoir_rag"} <= set(RS.columns):
        wr = RS.assign(dk=RS.district.map(nz), rk=RS.reservoir_rag.map({"Red": 0, "Amber": 1, "Green": 2, "No baseline": 3})).sort_values("rk").groupby("dk").first()
        T0["reservoir_context"] = (UN.assign(dk=UN.district.map(nz)).join(wr.reservoir_rag, on="dk").set_index(KEYS).reservoir_rag.fillna("none in district").astype(str) + " (district context; relevance NOT verified)")
        if C.RES_RELEVANCE:
            rel = {nz(k_): v_ for k_, v_ in C.RES_RELEVANCE.items()}

            def rs(dist):
                names = rel.get(nz(dist))
                if not names or "name" not in RS: return np.nan
                x = RS[RS["name"].isin(names)]
                return x.reservoir_rag.map({"Red": 100, "Amber": 50, "Green": 0}).max() if len(x) else np.nan
            T0["reservoir_score"] = [rs(d_) for d_ in T0.index.get_level_values("district")]

    def components(h):
        S = pd.DataFrame(index=T0.index)
        if h == 0: dep, yy, ps = T0.latest_depth_m, T0.yoy_m, T0.depth_percentile_adj
        else:
            f = yoy_hat(L, h); T = L + pd.DateOffset(months=h)
            if f is None: dep = yy = pd.Series(np.nan, index=T0.index)
            else: dep, yy = f.depth_hat.reindex(T0.index), f.yoy_hat.reindex(T0.index)
            ps = pctl(dep.dropna(), T, adjusted=True).reindex(T0.index) if f is not None else pd.Series(np.nan, index=T0.index)
        S["gw_current"] = pd.concat([ps, lin(dep, *C.DEPTH_SCALE)], axis=1).mean(axis=1, skipna=True)
        S["yoy"] = lin(yy, -BAND, 2.0); S["trend"] = lin(T0.trend_m_per_yr, 0, 1.5); S["mom"] = lin(T0.mom_anomaly_m, 0, 1.0)
        S["rain"] = lin(-T0.rain_dev_pct, 19, 60); S["reservoir"] = T0.reservoir_score
        S["extraction"] = T0.cgwb_category.map({"Safe": 0, "Semi-critical": 33, "Critical": 67, "Over-exploited": 100}); S["satellite"] = lin(-T0.ndmi_vs_base, .03, .08)
        return S[list(WEIGHTS)].astype(float), yy

    GROUPS = {"groundwater": ["gw_current", "yoy", "trend", "mom"], "rainfall": ["rain"], "reservoir": ["reservoir"], "extraction": ["extraction"], "satellite": ["satellite"]}

    def composite(S):
        w = pd.Series(WEIGHTS); av = S.notna(); wa = (av * w).sum(axis=1)
        score = ((S.fillna(0) * w).sum(axis=1) / wa.replace(0, np.nan)); cov = wa / w.sum()
        sev = sum((S[c].max(axis=1) >= C.SEVERE_GROUP_SCORE).astype(int) for c in GROUPS.values()); return score, cov, sev

    def conf_final(cov):
        c = T0.dq_confidence.copy(); c = c.mask((cov < .5) & c.isin(["High", "Medium"]), "Low"); return c.mask((cov < .75) & (c == "High"), "Medium")

    def classify(score, cov, sev, conf, persist):
        c = pd.Series(np.select([score.isna(), (score >= CLASS_T["critical"]) & (sev >= C.CRIT_GROUPS) & (cov >= .6), (score >= CLASS_T["red"]) | persist, score >= CLASS_T["amber"]],
                                ["UNASSESSED", "CRITICAL", "RED", "AMBER"], "GREEN"), index=score.index)
        cap = c.isin(["RED", "CRITICAL"]) & (conf.isin(["Low", "No data"]) | (cov < C.MIN_COV_RED))
        return c.mask(cap, "AMBER"), cap

    RES = {}
    for h in (0, 1, 2, 3):
        S, yy = components(h); sc, cv, sv = composite(S); cf = conf_final(cv)
        pers = ((yy > C.PERSIST_YOY) & (T0.trend_m_per_yr > C.PERSIST_TREND)).fillna(False); cl, cap = classify(sc, cv, sv, cf, pers)
        RES[h] = dict(S=S, score=sc, cov=cv, sev=sv, conf=cf, cls=cl, cap=cap, pers=pers, yy=yy)
    Tt = RES[0]["S"]
    corr = Tt.corr(); pairs_hi = [(a, b, round(corr.loc[a, b], 2)) for i, a in enumerate(corr.columns) for b in corr.columns[i + 1:] if pd.notna(corr.loc[a, b]) and abs(corr.loc[a, b]) >= .7]

    BT = backtest(); bt_sum = pd.DataFrame(); bt_dist = pd.DataFrame(); bt_cal = pd.DataFrame()
    if len(BT):
        rows = []
        for h in (1, 2, 3, "all"):
            d_ = BT if h == "all" else BT[BT.h == h]
            rows.append(dict(model="seasonal-change forecast", horizon=h, **metr(d_, "yoy_hat")))
            dp = d_.dropna(subset=["persist"]); rows.append(dict(model="persistence baseline (latest YoY carried forward)", horizon=h, **metr(dp, "persist")))
        bt_sum = pd.DataFrame(rows)
        bt_dist = pd.DataFrame([dict(district=k_, **metr(g_, "yoy_hat")) for k_, g_ in BT.groupby("district")]).sort_values("n", ascending=False)
        bt_cal = pd.DataFrame([dict(alert_threshold_m=t_, **metr(BT, "yoy_hat", t_)) for t_ in (-.25, 0, .25, .5, .75, 1.0)])
        nall = len(BT); ba = bt_sum[(bt_sum.horizon == "all")].set_index("model")
        s_f1, p_f1 = ba.loc["seasonal-change forecast", "F1"], ba.loc["persistence baseline (latest YoY carried forward)", "F1"]
        bt_msg = (f"{nall} unit-forecasts evaluated (outcome = observed same-well YoY deterioration > +{BAND} m). " +
                  ("SUFFICIENT sample." if nall >= C.BT_MIN_N else f"INSUFFICIENT sample (< {C.BT_MIN_N}): predictive accuracy cannot yet be established. ") +
                  f"Seasonal-change forecast F1={s_f1} vs persistence baseline F1={p_f1}. GROUNDWATER component only; the composite risk score is NOT validated.")
    else: bt_msg = "No back-test possible: insufficient history (need >= 2 earlier years and paired wells). Predictive accuracy cannot be established."
    note("Back-test: " + bt_msg)

    # ===================================== E. OUTPUT TABLES =====================================
    R_ = T0.reset_index(); out = R_[["state", "district", "unit", "unit_level"]].copy()
    out["latest_depth_m"], out["stations_reporting"], out["paired_stations"] = R_.latest_depth_m, R_.n_stations, R_.n_pairs
    out["depth_percentile_vs_history"], out["mom_change_m"], out["mom_signal"], out["yoy_change_m"], out["trend_m_per_yr"] = R_.depth_percentile, R_.mom_m, R_.mom_signal, R_.yoy_m, R_.trend_m_per_yr
    out["rainfall_deviation_pct"], out["rainfall_source"] = R_.rain_dev_pct, R_.rain_source
    out["reservoir_status"], out["extraction_stage_pct"], out["cgwb_category"] = R_.reservoir_context, R_.extraction_stage_pct, R_.cgwb_category
    out["satellite_moisture"], out["data_confidence"] = R_.satellite_status, RES[3]["conf"].reset_index(drop=True)
    out["current_groundwater_status"] = RES[0]["cls"].reset_index(drop=True)
    for h, nm in ((1, "next_1m"), (2, "next_2m"), (3, "next_3m")):
        out[f"risk_{nm}"], out[f"score_{nm}"] = RES[h]["cls"].reset_index(drop=True), RES[h]["score"].round(1).reset_index(drop=True)
        out[f"target_{nm}"] = lbl(L + pd.DateOffset(months=h)) + (" (past: estimate)" if L + pd.DateOffset(months=h) < TODAY.replace(day=1) else "")
    out["score_now"] = RES[0]["score"].round(1).reset_index(drop=True)
    out["evidence_coverage_pct"] = (100 * RES[3]["cov"]).round(0).reset_index(drop=True); out["independent_groups_severe"] = RES[3]["sev"].reset_index(drop=True)
    out["capped_for_low_evidence"] = RES[3]["cap"].reset_index(drop=True); out["persistent_deterioration"] = RES[3]["pers"].reset_index(drop=True)
    lab = {"gw_current": "depth percentile", "yoy": "YoY deterioration", "trend": "5-yr trend", "mom": "abnormal MoM", "rain": "rainfall deficit", "reservoir": "reservoir stress", "extraction": "high extraction stage", "satellite": "crop moisture stress"}
    wsum = (RES[3]["S"].notna() * pd.Series(WEIGHTS)).sum(axis=1).replace(0, np.nan); contrib = (RES[3]["S"].fillna(0) * pd.Series(WEIGHTS)).div(wsum, axis=0)
    top2 = contrib.apply(lambda r: "; ".join(f"{lab[c]} ({r[c]:.0f} pts)" for c in r.sort_values(ascending=False).index[:2] if r[c] >= 1), axis=1)
    out["main_reasons"] = top2.reset_index(drop=True).replace("", "no stress signal")
    _d = out.score_next_3m - out.score_now; _c0, _c3 = out.current_groundwater_status.map(sev_order), out.risk_next_3m.map(sev_order)
    out["worsening_likelihood"] = np.select([out.score_next_3m.isna(), (_c3 < _c0) | (_d >= 5), (_c3 > _c0) | (_d <= -5)], ["not assessable", "Likely to worsen", "Likely to ease"], "Broadly unchanged")
    out["supply_shortage_evidence"] = "NOT ASSESSED (no municipal supply/demand data)"
    worst = out[["risk_next_1m", "risk_next_2m", "risk_next_3m", "current_groundwater_status"]].apply(lambda r: min(r, key=lambda x: sev_order.get(x, 9)), axis=1)
    out["monitoring_action"] = np.select([worst == "CRITICAL", worst == "RED", worst == "AMBER", out.data_confidence.isin(["Low", "No data"])],
                                         ["Field-verify wells within a week; seek telemetric (DWLR) data; issue cropping/irrigation advisory with state agriculture & water agencies",
                                          "Field-verify key wells; add to weekly watch; review irrigation scheduling and crop choice with district agriculture office",
                                          "Monthly monitoring; check next data release; avoid expanding water-intensive area", "Insufficient evidence: add monitoring wells / verify before any decision"], "Routine monthly monitoring")
    out["validation_status"] = "Composite risk score NOT back-tested (groundwater component only)"
    out["_k"] = out.risk_next_3m.map(sev_order); out["_s"] = out.score_next_3m.fillna(-1)
    out = out.sort_values(["_k", "_s"], ascending=[True, False]).drop(columns=["_k", "_s"]).reset_index(drop=True); out.insert(0, "rank", np.arange(1, len(out) + 1))

    hi = out[(out.risk_next_3m.isin(["RED", "CRITICAL"])) & out.data_confidence.isin(["High", "Medium"])].head(20).assign(list="HIGH-RISK (top 20 max)")
    med = out[(out.risk_next_3m == "AMBER") & out.data_confidence.isin(["High", "Medium"])].head(20).assign(list="MEDIUM-RISK")
    low = out[(out.data_confidence.isin(["Low", "No data"])) & (out.score_next_3m >= CLASS_T["amber"])].head(20).assign(list="LOW-CONFIDENCE (needs verification)")
    lists = pd.concat([hi, med, low])[["list", "rank", "district", "unit", "risk_next_1m", "risk_next_2m", "risk_next_3m", "data_confidence", "evidence_coverage_pct", "main_reasons", "monitoring_action"]]

    hs = out[["rank", "state", "district", "unit", "latest_depth_m", "depth_percentile_vs_history", "yoy_change_m", "trend_m_per_yr", "rainfall_deviation_pct", "risk_next_3m", "data_confidence"]].copy()
    good_rain, deficit = hs.rainfall_deviation_pct >= 0, hs.rainfall_deviation_pct <= -20
    hs["rapidly_deteriorating"] = (hs.yoy_change_m > 1) & (hs.trend_m_per_yr > .5)
    padj = hs.join(T0.depth_percentile_adj, on=KEYS).depth_percentile_adj        # FIX: joined on state/district/unit (was row-number aligned)
    hs["already_deep"] = (padj.fillna(0) >= 80) | (hs.latest_depth_m > 15)
    hs["recovering"] = (hs.trend_m_per_yr < -.25) & (hs.yoy_change_m < -BAND)
    hs["good_rain_but_not_recovering"] = good_rain & (hs.yoy_change_m > BAND)
    hs["improving_despite_rain_deficit"] = deficit & (hs.yoy_change_m < -BAND)
    if len(coords):                                                               # FIX: guard when no coordinates exist
        ucoord = coords[coords.key.isin(meta0.index)][["key", "lat", "lon"]].join(meta0[KEYS], on="key").groupby(KEYS)[["lat", "lon"]].mean()
        hs = hs.join(ucoord, on=KEYS)
    else: hs["lat"], hs["lon"] = np.nan, np.nan
    hs["cluster_id"] = np.nan; cl_rows = []
    sel = hs[hs.risk_next_3m.isin(["RED", "CRITICAL"]) & hs.lat.notna()]
    if len(sel) >= C.CLUSTER_MIN:
        tree = BallTree(np.radians(sel[["lat", "lon"]].values), metric="haversine"); nb = tree.query_radius(np.radians(sel[["lat", "lon"]].values), r=C.CLUSTER_KM / 6371.0)
        ri = np.concatenate([[i] * len(x) for i, x in enumerate(nb)]); ci = np.concatenate(nb); nc, lab_ = connected_components(coo_matrix((np.ones(len(ri)), (ri, ci)), shape=(len(sel),) * 2), directed=False)
        sel = sel.assign(c=lab_); sz = sel.c.value_counts(); keep = sz[sz >= C.CLUSTER_MIN].index
        for n_, c_ in enumerate(keep, 1):
            g_ = sel[sel.c == c_]; hs.loc[g_.index, "cluster_id"] = n_
            cl_rows.append(dict(cluster_id=n_, taluks=len(g_), districts=", ".join(sorted(g_.district.unique())), taluk_list=", ".join(g_.unit.head(25)), mean_lat=round(g_.lat.mean(), 3), mean_lon=round(g_.lon.mean(), 3)))
    clusters = pd.DataFrame(cl_rows, columns=["cluster_id", "taluks", "districts", "taluk_list", "mean_lat", "mean_lon"])
    dist_sum = out.groupby(["state", "district"]).agg(taluks=("unit", "size"), red_or_critical_3m=("risk_next_3m", lambda s: s.isin(["RED", "CRITICAL"]).sum()), amber_3m=("risk_next_3m", lambda s: (s == "AMBER").sum()),
                                                      median_yoy_m=("yoy_change_m", "median")).reset_index(); dist_sum["share_red_or_critical_pct"] = (100 * dist_sum.red_or_critical_3m / dist_sum.taluks).round(0)
    dist_sum["multi_taluk_stress"] = dist_sum.red_or_critical_3m >= 2

    wt = pd.DataFrame({"indicator": list(WEIGHTS), "proposed_weight_pct": [round(100 * v, 1) for v in WEIGHTS.values()], "taluks_with_data_pct": [round(100 * Tt[c].notna().mean(), 1) for c in WEIGHTS],
                       "note": ["", "", "", "", T0.rain_source.iloc[0] if len(T0) else "", "scored only if GW_RES_RELEVANCE supplied", "CGWB category Safe 0 / Semi 33 / Critical 67 / Over-exploited 100", "NDMI only"]})
    corr_df = corr.round(2).reset_index().rename(columns={"index": "component"}); corr_df["correlated_pairs_|r|>=0.7"] = ["; ".join(f"{a}-{b} ({r})" for a, b, r in pairs_hi)] + [""] * (len(corr_df) - 1)

    def rain_seasons():
        d = ctx.get("rain_daily")
        if d is None or len(d) == 0: return pd.DataFrame({"note": ["IMD district rainfall not loaded: seasonal rainfall, rainy days and dry spells unavailable"]})
        d = d.dropna(subset=["date"]).copy(); d["year"], d["mon"] = d.date.dt.year, d.date.dt.month
        d["season"] = np.select([d.mon.between(6, 9), d.mon.between(10, 12)], ["SW monsoon (Jun-Sep)", "NE monsoon (Oct-Dec)"], "other")
        d = d[d.season != "other"].sort_values(["state", "district", "date"]); d["rainy"] = d.actual >= 2.5

        def dry(g): s = (~g.rainy).astype(int); return int((s.groupby((s == 0).cumsum()).cumsum()).max()) if len(s) else 0
        g = d.groupby(["state", "district", "year", "season"])
        o = g.agg(actual_mm=("actual", "sum"), normal_mm=("normal", "sum"), rainy_days=("rainy", "sum"), days_with_data=("date", "nunique")).reset_index()
        o["max_consecutive_dry_days"] = [dry(x) for _, x in g]; o["deviation_pct"] = np.where(o.normal_mm > 0, (o.actual_mm - o.normal_mm) / o.normal_mm * 100, np.nan)
        o["note"] = np.where(o.days_with_data < 80, "incomplete season", ""); return o.round(1)
    RSN = rain_seasons()

    biz = pd.DataFrame([
        ["CRITICAL / RED (confidence High-Medium)", "Pumping-dependent irrigated crops face higher risk of reduced irrigated area, delayed sowing or crop switching; borewell deepening costs rise.", "Hypothesis: near-term demand for tractors/implements could soften in water-intensive crop belts if farm cash flows weaken.", "Hypothesis: demand for water-saving and mechanisation-related equipment and for rental/custom-hiring models.", "Tractor registrations/sales by taluk, crop-area statistics, borewell-failure reports, farm-credit data"],
        ["AMBER", "Early signals; effect depends on the coming rainfall.", "Hypothesis: dealers may see delayed purchase decisions; watch financing and inventory.", "Hypothesis: pre-season engagement and finance offers where stress is easing.", "Dealer enquiries, rainfall outcome, reservoir releases"],
        ["GREEN / recovering", "Adequate or improving groundwater supports irrigation and normal cropping.", "Hypothesis: stable or improving demand.", "Hypothesis: priority areas for expansion, subject to market data.", "Sales trend, crop calendar, MSP/price signals"],
        ["LOW CONFIDENCE / NO DATA", "Cannot be assessed from the available wells.", "No inference.", "Add monitoring or use field intelligence before acting.", "More wells, DWLR data, local reports"],
        ["ALL", "Groundwater stress is NOT water scarcity and NOT confirmed shortage; no crop-area or tractor-sales data is used, so no quantified business impact is claimed.", "All statements above are qualitative hypotheses.", "Validate with internal sales and registration data before decisions.", ""]],
        columns=["Warning category", "Agriculture / irrigation implication", "Tractor-industry RISK (hypothesis)", "Tractor-industry OPPORTUNITY (hypothesis)", "Data needed to validate"])

    defs = pd.DataFrame([
        ("Distinctions", "Groundwater stress", "Groundwater is deeper/worsening than expected for the season (observed in monitoring wells).", "current_groundwater_status, yoy, trend"),
        ("Distinctions", "Likelihood of worsening", "Projected stress at 1-3 months after the latest observed month.", "risk_next_1m/2m/3m, worsening_likelihood"),
        ("Distinctions", "Water scarcity / supply shortage", "NOT assessed: needs supply, demand and tanker data that this system does not have.", "supply_shortage_evidence"),
        ("Distinctions", "Level vs storage", "All groundwater numbers are water LEVEL (m below ground). Storage change needs aquifer specific yield and area; extraction/recharge are only from CGWB assessments.", ""),
        ("Forecast", "Starting point", f"Latest genuinely observed month = {lbl(L)}. Horizons h=1,2,3 are L+h months; targets already in the past are flagged as estimates.", ""),
        ("Forecast", "Groundwater projection", "Depth(L+h) = depth(L) + median change normally seen between those months in EARLIER years. Range = 25th-75th percentile.", "Back-tested (sheet 29)"),
        ("Trend", "Station trend (NEW)", f"Per well: Sen's slope of the deseasonalised series + Mann-Kendall test (p <= {C.TREND_P}); needs >= {C.MIN_TREND_OBS} readings over >= {C.MIN_TREND_YEARS} years. Tehsil trend = median of its wells' slopes.", "Sheet 13_Station_Trends"),
        ("Score", "Component scores 0-100", f"gw_current = mean of (seasonal percentile, capped at 50 unless depth exceeds the historical median by > {BAND} m) and (absolute depth {C.DEPTH_SCALE[0]}-{C.DEPTH_SCALE[1]} m); yoy -{BAND}..+2.0 m; trend 0..1.5 m/yr; mom anomaly 0..1.0 m; rain deficit 19..60 %; extraction = CGWB category; satellite = NDMI 0.03..0.08 below baseline.", "Provisional"),
        ("Score", "Weights", "Proposed weights: " + ", ".join(f"{k} {int(v * 100)}%" for k, v in WEIGHTS.items()) + ". Not scientifically established.", "Sheet 32"),
        ("Score", "Unavailable indicators", "Never assumed normal. Score = sum(weight x score) / sum(weights available).", ""),
        ("Class", "GREEN / AMBER / RED / CRITICAL", f"< {CLASS_T['amber']} GREEN; {CLASS_T['amber']}-{CLASS_T['red']} AMBER; {CLASS_T['red']}-{CLASS_T['critical']} RED; CRITICAL needs >= {CLASS_T['critical']}, >= {C.CRIT_GROUPS} severe groups and evidence >= 60%. Persistence: YoY > +{C.PERSIST_YOY} m AND trend > +{C.PERSIST_TREND} m/yr is at least RED.", "Provisional; thresholds NOT validated"),
        ("Class", "Evidence cap", f"RED/CRITICAL capped at AMBER when confidence is Low/No data or evidence coverage < {int(C.MIN_COV_RED * 100)}%.", "capped_for_low_evidence"),
        ("Back-test", "Outcome and metrics", f"Outcome = observed same-well YoY deterioration > +{BAND} m at the target month. Prediction uses only data up to the origin month (time-based, no leakage). Accuracy, precision, recall, F1, MAE, RMSE vs persistence baseline.", "Sheets 29-31"),
        ("Back-test", "What is NOT validated", "Only the groundwater-forecast component is back-tested; the composite risk score is UNVALIDATED.", ""),
        ("Audit", "Data-quality flags", "Bad/future dates, missing/non-numeric/out-of-range values are excluded and COUNTED; duplicates, jumps, flat-lines, coordinate problems are flagged and kept.", "Sheets 21-23"),
        ("Audit", "Independent recalculation", "Monthly levels, YoY, RAG, YTD and trend are recomputed from raw rows by separate code and compared.", "Sheet 24"),
        ("Reservoir", "Relevance", "A reservoir is scored only if GW_RES_RELEVANCE lists it for a district; otherwise district context only.", ""),
        ("Satellite", "Limits", "Cropland pixels within 1.5 km of wells; low NDVI/NDMI can be fallow land; corroborates, never replaces groundwater data.", "")],
        columns=["Topic", "Item", "Definition", "Note"])

    tk = lambda d: d.rename(columns={"unit": "taluk"})
    ST3 = pd.DataFrame([("Back-test sample", bt_msg)], columns=["model", "note"])
    book.put("0e_Definitions_Analytics", defs)
    if A is not None: book.put("21_DQ_Summary", A["summary"]); book.put("22_DQ_Station_Flags", A["stations"])
    book.put("23_Coverage_Time", cov_m); book.put("23b_Coverage_Year", cov_y); book.put("3.4_YTD_Same_Wells", tk(YP))
    if calc is not None: book.put("24_Calc_Validation", calc)
    book.put("20_Ranked_Taluks", tk(out), colour=["current_groundwater_status", "risk_next_1m", "risk_next_2m", "risk_next_3m"])
    book.put("25_Management_Lists", tk(lists), colour=["risk_next_3m"])
    book.put("26_Hotspots", tk(hs.assign(lat=hs.lat.round(3), lon=hs.lon.round(3))))
    book.put("27_Clusters", clusters if len(clusters) else pd.DataFrame({"note": [f"No cluster of >= {C.CLUSTER_MIN} RED/CRITICAL taluks within {C.CLUSTER_KM} km"]}))
    book.put("27b_District_Summary", dist_sum)
    book.put("28_Rain_Seasons", RSN)
    book.put("29_BackTest_Summary", pd.concat([ST3, bt_sum], ignore_index=True) if len(bt_sum) else ST3)
    if len(bt_dist): book.put("30_BackTest_By_District", bt_dist)
    if len(bt_cal): book.put("31_BackTest_Threshold_Calibration", bt_cal)
    book.put("32_Weights_Correlation", wt); book.put("32b_Component_Correlation", corr_df)
    book.put("33_Agri_Tractor_Implications", biz)
    if calc is not None: note("Calculation check:\n" + calc[["Check", "Mismatches", "Status"]].to_string(index=False))
    note(f"Risk next 3m: {out.risk_next_3m.value_counts().to_dict()}")

    # forecast table with explicit labels (actual vs predicted kept separate)
    fc = []
    for h in (1, 2, 3):
        f = yoy_hat(L, h)
        if f is None: continue
        f = f.reset_index(); f["target_month"] = lbl(L + pd.DateOffset(months=h)); f["horizon_months"] = h
        f["value_type"] = "MODEL PREDICTION (seasonal-change), not a measurement"
        f["usable"] = np.where((f.n_pairs >= C.MIN_PAIRS) & (f.n_years >= 2), "yes", "Insufficient data")
        fc.append(f)
    FC = pd.concat(fc, ignore_index=True) if fc else pd.DataFrame({"note": ["Insufficient data for any forecast"]})
    book.put("14_Forecast_1_3m", tk(FC))
    note("6- and 12-month forecasts: NOT produced (no back-tested model at those horizons) -> 'Insufficient data'")
    ctx.update(out_rank=out, T0=T0, hs=hs, FC=FC, bt_msg=bt_msg, bt_sum=bt_sum, calc=calc)
    return ctx
