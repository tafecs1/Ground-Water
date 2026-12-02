"""CELL 2: fallback tiers + early-warning engine (logic unchanged from the Colab add-on v2).
T1 India-WRIS DWLR | T2 NWDP state telemetry | T3 latest manual | T4 seasonal baseline (ESTIMATE) | T5 rainfall model (ESTIMATE)."""
import re
import numpy as np, pandas as pd
from scipy import stats
from sklearn.neighbors import BallTree
from . import config as C
from .common import (note, register, dl, pick, num, lbl, nz, find, read_head, validate_mapping, date_parser, TODAY,
                     ckan_search_all, enc_of, gw_kind, title_states, is_national, resource_years, resource_matches_state, STATE_ALIASES)

KEYS = ["state", "district", "unit"]
BAND = C.YOY_BAND_M
NUMC = ["yoy_m", "low_yoy", "high_yoy", "depth_m", "n_pairs"]


# ------------------------------- PURE LOGIC (tested in tests/test_logic.py and before every run) -------------------------------
def rag_of(s, band=BAND):
    s = pd.Series(s)
    return pd.Series(np.select([s.isna(), s < -band, s > band], ["No data", "Green", "Red"], "Amber"), index=s.index)


def _mlag(pm, d): return (pm.year - d.dt.year) * 12 + pm.month - d.dt.month


def reason_tel(df, today, fresh_days, min_pairs):
    age = (today - df.obs_date).dt.days
    r = np.select([df.yoy_m.isna(), age > fresh_days, df.n_pairs < min_pairs],
                  ["no yoy pairs", ("stale " + age.astype("Int64").astype(str) + "d (limit " + str(fresh_days) + "d)").values, f"n_pairs<{min_pairs}"], "")
    return pd.Series(r, index=df.index)


def reason_manual(df, pm, max_lag, min_pairs):
    lag = _mlag(pm, df.obs_date)
    r = np.select([df.yoy_m.isna(), lag > max_lag, df.n_pairs < min_pairs],
                  ["no yoy pairs", ("lag " + lag.astype("Int64").astype(str) + " months (limit " + str(max_lag) + ")").values, f"n_pairs<{min_pairs}"], "")
    return pd.Series(r, index=df.index)


def empty_tier(): return pd.DataFrame(columns=KEYS + NUMC + ["obs_date", "signal_month", "source", "reject"])


def resolve(units, tiers, band=BAND):
    """tiers: ordered (name, class, df, note). First tier whose row has yoy and reject=='' wins. Never invents values."""
    U_ = units[KEYS].drop_duplicates().reset_index(drop=True)
    for c in NUMC: U_[c] = np.nan
    U_["obs_date"] = pd.NaT; U_["signal_month"] = ""; U_["source"] = ""
    U_["gw_class"], U_["gw_tier"], U_["gw_tier_name"] = "UNAVAILABLE", 0, ""
    trace = pd.Series("", index=U_.index); done = pd.Series(False, index=U_.index)
    for i, (name, cls, df, note_) in enumerate(tiers, start=1):
        if df is None or len(df) == 0:
            why = pd.Series(note_ or "no data", index=U_.index); take = pd.Series(False, index=U_.index)
        else:
            df = df.sort_values("n_pairs", ascending=False).drop_duplicates(KEYS)
            m = U_[KEYS].merge(df, on=KEYS, how="left"); rej = m["reject"].fillna("")
            has = m.yoy_m.notna(); take = has & (rej == "") & ~done
            for c in NUMC + ["obs_date", "signal_month", "source"]: U_.loc[take, c] = m.loc[take, c]
            why = pd.Series(np.where(~has, "no data for unit", np.where(rej != "", rej, "no yoy")), index=U_.index)
        U_.loc[take, ["gw_class", "gw_tier", "gw_tier_name"]] = [cls, i, name]
        step = np.where(take, f"T{i} {name}: USED", f"T{i} {name}: " + why.astype(str))
        trace = trace + pd.Series(np.where(done, "", step + "; "), index=U_.index)
        done = done | take
    U_["gw_trace"] = trace
    for c in NUMC: U_[c] = pd.to_numeric(U_[c], errors="coerce")
    raw = rag_of(U_.yoy_m, band); lo, hi = rag_of(U_.low_yoy, band), rag_of(U_.high_yoy, band); est = U_.gw_class == "ESTIMATED"
    U_["gw_rag_raw"] = raw
    U_["red_capped"] = est & (raw == "Red")                               # PROTECTION: an estimate can never be Red
    U_["gw_rag"] = np.where(U_.red_capped, "Amber", raw)
    U_["gw_certainty"] = np.select([U_.gw_class == "OBSERVED", est & (lo == hi)], ["Observed", "Higher (range inside one band)"],
                                   np.where(est, "Lower (range crosses a band)", "n/a"))
    return U_


def warning_engine(B, sup_cols, max_lag_ok):
    """RED needs >=2 OBSERVED/official Red flags, or Critical indicator on FRESH manual data. Estimates never count as Red."""
    sup = [c for c in sup_cols if c in B]
    Rr = (B[sup] == "Red").sum(axis=1) + ((B.gw_class == "OBSERVED") & (B.gw_rag == "Red")).astype(int)
    Aa = (B[sup] == "Amber").sum(axis=1) + (B.gw_rag == "Amber").astype(int)
    crit = (B.indicator == "Critical") & bool(max_lag_ok)
    seen = (Rr + Aa > 0) | B[sup + ["gw_rag"]].isin(["Green"]).any(axis=1)
    w = np.select([~seen, (Rr >= 2) | crit, (Rr == 1) | (Aa >= 2)], ["NO DATA", "RED - Act now", "AMBER - Watch"], "GREEN - Normal")
    w = np.where((w == "GREEN - Normal") & (B.gw_class == "UNAVAILABLE"), "UNVERIFIED - no groundwater evidence", w)
    return pd.Series(w, index=B.index), Rr, Aa


def fit_models(train, min_train=30, max_p=0.10, min_r2=0.05):
    """Per-state OLS: observed YoY depth change ~ rainfall deviation %. Usable only if enough pairs, slope<0, p<=max_p, R2>=min_r2."""
    out = []
    for s, g in train.dropna(subset=["dev", "yoy"]).groupby("state"):
        n = len(g)
        if n < min_train or g.dev.nunique() < 3:
            out.append(dict(state=s, n=n, slope=np.nan, intercept=np.nan, r2=np.nan, p=np.nan, sd=np.nan, dmin=g.dev.min(), dmax=g.dev.max(), valid=False, reason=f"n={n} < {min_train} or no rainfall spread")); continue
        lr = stats.linregress(g.dev, g.yoy); sd = float(np.sqrt(((g.yoy - (lr.intercept + lr.slope * g.dev)) ** 2).sum() / (n - 2)))
        why = "" if (lr.slope < 0 and lr.pvalue <= max_p and lr.rvalue ** 2 >= min_r2) else \
            ("slope >= 0 (more rain -> deeper: physically unsupported)" if lr.slope >= 0 else f"weak fit (p={lr.pvalue:.2f}, R2={lr.rvalue ** 2:.2f})")
        out.append(dict(state=s, n=n, slope=lr.slope, intercept=lr.intercept, r2=lr.rvalue ** 2, p=lr.pvalue, sd=sd, dmin=g.dev.min(), dmax=g.dev.max(), valid=why == "", reason=why))
    return pd.DataFrame(out, columns=["state", "n", "slope", "intercept", "r2", "p", "sd", "dmin", "dmax", "valid", "reason"])


def selftest():
    t_ = pd.Timestamp("2026-11-07"); p_ = pd.Timestamp("2026-10-01"); res = []; ck = lambda n, c: res.append((n, "PASS" if c else "FAIL"))
    un = pd.DataFrame({"state": "S", "district": "D", "unit": list("ABCDEFG")})

    def mk(rows):
        d = pd.DataFrame(rows, columns=["unit", "yoy_m", "obs_date", "n_pairs"]); d["state"], d["district"] = "S", "D"; d["obs_date"] = pd.to_datetime(d.obs_date)
        d["depth_m"], d["low_yoy"], d["high_yoy"], d["signal_month"], d["source"] = 10.0, np.nan, np.nan, "x", "t"; return d
    a = mk([("A", .9, "2026-11-05", 3), ("B", .2, "2026-07-10", 4), ("G", .8, "2026-11-05", 1)]); a["reject"] = reason_tel(a, t_, 60, 2)
    b = mk([("B", -.7, "2026-11-01", 2)]); b["reject"] = reason_tel(b, t_, 60, 2)
    c = mk([("C", .1, "2026-09-30", 5), ("D", .9, "2026-05-31", 5), ("G", .9, "2026-09-30", 1)]); c["reject"] = reason_manual(c, p_, 2, 2)
    e = mk([("D", 1.2, "2026-05-31", 4), ("E", .3, "2026-09-30", 4)]); e["low_yoy"], e["high_yoy"], e["reject"] = [.2, .1], [2., .4], ["lag", ""]
    f = mk([("D", .8, "2026-11-05", 120)]); f["low_yoy"], f["high_yoy"], f["reject"] = .6, 1., ""
    r = resolve(un, [("T1", "OBSERVED", a, ""), ("T2", "OBSERVED", b, ""), ("T3", "OBSERVED", c, ""), ("T4", "ESTIMATED", e, ""), ("T5", "ESTIMATED", f, "")]).set_index("unit")
    ck("priority T1>T2>T3>T4>T5", [r.loc[u, "gw_tier"] for u in "ABCEDF"] == [1, 2, 3, 4, 5, 0])
    ck("unavailable has no value", r.loc["F", "gw_class"] == "UNAVAILABLE" and pd.isna(r.loc["F", "yoy_m"]))
    ck("1-pair evidence rejected", r.loc["G", "gw_class"] == "UNAVAILABLE")
    ck("estimate Red capped to Amber", r.loc["D", "gw_rag_raw"] == "Red" and r.loc["D", "gw_rag"] == "Amber" and r.loc["D", "red_capped"])
    ck("observed Red kept", r.loc["A", "gw_rag"] == "Red")
    B = r.reset_index(); B["indicator"] = "Good"; B["extraction_rag"] = "Green"
    w, _, _ = warning_engine(B, ["extraction_rag"], True)
    ck("no RED from estimate-only Red", w[B.unit == "D"].iloc[0] != "RED - Act now")
    ck("UNVERIFIED when GW unavailable", w[B.unit == "F"].iloc[0].startswith("UNVERIFIED"))
    g = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=200).astype(str), "station": list("ABCDEFGHIJ") * 20, "value": np.linspace(3, 25, 200),
                      "lat": np.linspace(10, 20, 200), "lon": np.linspace(75, 85, 200), "type": "Water Level"})
    ck("validation accepts good mapping", validate_mapping(g, 0, 300, "data_value")[0])
    ck("validation rejects msl column", not validate_mapping(g, 0, 300, "elevation_msl")[0])
    ck("validation rejects swapped lat/lon", not validate_mapping(g.rename(columns={"lat": "lon", "lon": "lat"}), 0, 300, "data_value")[0])
    ck("rag band edges", list(rag_of([-.5, -.51, .5, .51], .5)) == ["Amber", "Green", "Amber", "Red"])
    bad = [n for n, s_ in res if s_ == "FAIL"]
    if bad: raise AssertionError(f"SELF-TEST FAILED: {bad}")
    return pd.DataFrame(res, columns=["Logic self-test (fixtures, not data)", "Result"])


# ------------------------------- RUN -------------------------------
def run(ctx, book):
    tm, yoy, L, K, meta, meta0 = ctx["tm"], ctx["yoy"], ctx["L"], ctx["K"], ctx["meta"], ctx["meta0"]
    coords, U, U2, R, RS = ctx["coords"], ctx["U"], ctx.get("U2"), ctx.get("R"), ctx.get("RS")
    EE_OK, PAL = ctx.get("EE_OK", False), book.PAL
    PM = TODAY.replace(day=1) - pd.DateOffset(months=1)
    PAL.update({"RED - Act now": (.96, .7, .69), "AMBER - Watch": (1, .9, .6), "GREEN - Normal": (.72, .88, .80),
                "UNVERIFIED - no groundwater evidence": (.85, .85, .85), "NO DATA": (.85, .85, .85),
                "OBSERVED": (.80, .88, .96), "ESTIMATED": (1, .95, .8), "UNAVAILABLE": (.85, .85, .85)})
    ST = selftest(); note(f"Self-test: {len(ST)}/{len(ST)} passed")
    SLOG, COV, UNM = [], [], []
    state = {"MOD": pd.DataFrame()}

    def slog(tier, source, resource, url, rows, last_obs, status, reason=""):
        lo = pd.to_datetime(last_obs, errors="coerce")
        SLOG.append(dict(tier=tier, source=source, resource=resource, url=str(url)[:200], retrieved_at=str(pd.Timestamp.now().round("s")), rows_used=rows,
                         last_observation=str(lo.date()) if pd.notna(lo) else "", days_old=int((TODAY - lo).days) if pd.notna(lo) else "", status=status, reason=reason))
        note(f"[T{tier}] {source}: {status} {reason}")

    def mcoords():
        return coords[coords.key.isin(meta0.index)].drop_duplicates("key")

    # ---------------- TELEMETRY (T1 / T2) ----------------
    def tel_signal(path, label, tier, resource, url):
        cols = [c.lower().strip() for c in read_head(path)]
        m = {"date": pick(cols, [r"^date$", r"date", r"time"]), "station": pick(cols, [r"station.?code", r"station.*id", r"^station"], r"name|type|status"),
             "value": pick(cols, [r"data.?value", r"depth", r"water.?level", r"^value"], r"well|lat|lon"), "type": pick(cols, [r"data.?type.?desc", r"data.?type"]),
             "lat": pick(cols, [r"^lat"], r"long"), "lon": pick(cols, [r"^lon", r"^lng"]),
             "g_state": pick(cols, [r"^state$", r"^state.?name$"]), "g_dist": pick(cols, [r"^district$", r"^district.?name$"]),
             "g_teh": pick(cols, [r"^tehsil$", r"taluk", r"^block$", r"mandal"], r"code")}
        miss = [k for k in ("date", "station", "value", "lat", "lon") if not m[k]]
        geo = [k for k in ("g_state", "g_dist", "g_teh") if m[k]]
        if miss: slog(tier, label, resource, url, 0, None, "REJECTED", f"cannot map columns {miss}; file has {cols[:25]}"); return None
        use = {v for v in m.values() if v}; rn = {v: k for k, v in m.items() if v}
        rd = lambda **kw: pd.read_csv(path, usecols=lambda c: c.lower().strip() in use, encoding=enc_of(path), low_memory=False, **kw)
        smp = rd(nrows=200_000); smp.columns = [c.lower().strip() for c in smp.columns]
        tparse = date_parser(smp[m["date"]])
        sv = smp.rename(columns=rn); sv["date"] = tparse(sv["date"]); vv = num(sv["value"])
        flip = bool(vv.notna().any() and vv.median() < 0 and (vv <= 0).mean() > .8)   # FIX: some recorders report depth as a negative number
        if flip: sv["value"] = -vv; note(f"{label}: values are negative depths (below ground) -> sign reversed to m bgl")
        ok, iss = validate_mapping(sv, C.MIN_VAL, C.MAX_VAL, m["value"])
        if not ok: slog(tier, label, resource, url, 0, None, "REJECTED", "column validation failed: " + "; ".join(iss)); return None
        parts = []; nrows = 0
        gagg = {k: (k, "first") for k in geo}
        for ch in rd(chunksize=1_000_000):
            ch.columns = [c.lower().strip() for c in ch.columns]; ch = ch.rename(columns=rn)
            ch["date"] = tparse(ch["date"]); ch = ch[ch.date >= TODAY - pd.Timedelta(days=430)]
            if "type" in ch:
                t = ch.type.astype(str); ch = ch[t.str.contains(r"level|depth", case=False) & ~t.str.contains("discharge", case=False)]
            ch["value"], ch["lat"], ch["lon"] = (-num(ch.value) if flip else num(ch.value)), num(ch.lat), num(ch.lon)
            ch = ch[ch.value.between(C.MIN_VAL, C.MAX_VAL)]
            if ch.empty: continue
            nrows += len(ch); ch["station"], ch["date"] = ch.station.astype(str), ch.date.dt.normalize()
            parts.append(ch.groupby(["station", "date"], as_index=False).agg(v=("value", "mean"), lat=("lat", "first"), lon=("lon", "first"), **gagg))
        if not parts: slog(tier, label, resource, url, 0, None, "STALE", "no valid readings in the last 430 days"); return None
        d = pd.concat(parts).groupby(["station", "date"], as_index=False).agg(v=("v", "mean"), lat=("lat", "first"), lon=("lon", "first"), **gagg)
        last = d.date.max(); fresh = (TODAY - last).days <= C.FRESH_TEL_DAYS
        mc = mcoords()
        if mc.empty: slog(tier, label, resource, url, nrows, last, "REJECTED", "no manual-well coordinates to assign tehsils"); return None
        tree = BallTree(np.radians(mc[["lat", "lon"]].values), metric="haversine")
        ts = d.drop_duplicates("station")[["station", "lat", "lon"] + geo].dropna(subset=["lat", "lon"])
        dist, idx = tree.query(np.radians(ts[["lat", "lon"]].values), k=1); ts["km"], ts["mkey"] = dist[:, 0] * 6371.0, mc.key.values[idx[:, 0]]
        near = ts[ts.km <= C.TEL_MAX_KM].join(meta0[K], on="mkey").dropna(subset=["unit"]).assign(how="nearest manual well")
        okw = near
        if len(geo) == 3:   # NEW: the telemetry file's own state/district/tehsil, when it matches a unit that has manual wells
            uk = meta0[K].drop_duplicates(["state", "district", "unit"])
            lk = {(nz(a), nz(b), nz(c)): (a, b, c, e) for a, b, c, e in uk.itertuples(index=False)}
            hit = [lk.get((nz(a), nz(b), nz(c))) for a, b, c in zip(ts.g_state, ts.g_dist, ts.g_teh)]
            byname = ts[[h is not None for h in hit]].copy()
            if len(byname):
                byname[K] = pd.DataFrame([h for h in hit if h is not None], index=byname.index, columns=K)
                okw = pd.concat([byname.assign(how="tehsil name in file"), near[~near.station.isin(byname.station)]], ignore_index=True)
        COV.append(dict(tier=tier, source=label, wells_with_data=len(ts), matched_to_unit=len(okw), unmatched=len(ts) - len(okw), pct_matched=round(100 * len(okw) / max(len(ts), 1), 1)))
        UNM.append(ts[~ts.station.isin(okw.station)].assign(tier=tier, source=label)[["tier", "source", "station", "lat", "lon", "km"]])
        d = d.merge(okw[["station"] + K], on="station"); d["month"] = d.date.dt.to_period("M").dt.to_timestamp()
        smt = d.groupby(["station", "month"] + K).agg(v=("v", "mean"), days=("date", "nunique")).reset_index()
        full = smt[smt.days >= C.TEL_MIN_DAYS]
        if full.empty and smt.days.median() <= 2:   # NEW: monthly telemetry product (one value per month) is accepted as is
            full = smt; note(f"{label}: monthly telemetry values (one per month) used as monthly readings")
        cn = full.groupby("month").station.nunique()
        if cn.empty: slog(tier, label, resource, url, nrows, last, "INSUFFICIENT", f"no month with >= {C.TEL_MIN_DAYS} days of readings"); return None
        Tm = cn[cn >= .5 * cn.max()].index.max()
        cur = full[full.month == Tm].set_index("station"); prev = full[full.month == Tm - pd.DateOffset(years=1)].set_index("station")
        pr = cur[["v"] + K].join(prev[["v"]], rsuffix="_prev", how="inner"); pr["chg"] = pr.v - pr.v_prev
        if pr.empty: slog(tier, label, resource, url, nrows, last, "INSUFFICIENT", f"no same-well pairs for {lbl(Tm)} vs a year earlier (telemetry history too short)"); return None
        g = pr.groupby(K).agg(depth_m=("v", "median"), yoy_m=("chg", "median"), n_pairs=("chg", "count")).reset_index()
        g = g.merge(d.groupby(K).date.max().rename("obs_date").reset_index(), on=K)
        g["low_yoy"], g["high_yoy"], g["signal_month"], g["source"] = np.nan, np.nan, lbl(Tm), label
        g["reject"] = reason_tel(g, TODAY, C.FRESH_TEL_DAYS, C.MIN_PAIRS)
        slog(tier, label, resource, url, nrows, last, "FRESH" if fresh else "STALE", f"{len(okw)}/{len(ts)} wells matched; signal month {lbl(Tm)}; {int((g.reject == '').sum())} units pass")
        register(label, url, "FRESH" if fresh else "STALE", path, rows=nrows)
        return g

    def tel_candidates(nwdp_host):
        if not nwdp_host:   # T1: India-WRIS mirrors on other CKAN portals
            best = {}
            for b, t, x in find("ground water level telemetric DWLR", [r"telemetr|dwlr", r"ground ?water"]):
                if b == C.NWDP or gw_kind(t) != "telemetry": continue
                if (b, t) not in best or (x.get("last_modified") or "") > (best[(b, t)][2].get("last_modified") or ""): best[(b, t)] = (b, t, x)
            return list(best.values())[:C.MAX_TEL_FILES]
        if C.OFFLINE: return []
        want = None if C.STATES == ["ALL"] else [STATE_ALIASES.get(s_.lower(), s_.lower()) for s_ in C.STATES]
        out = []
        for p in ckan_search_all("ground water level"):     # FIX: full catalogue, groundwater-LEVEL telemetry only
            t = p["title"]
            if gw_kind(t) != "telemetry": continue
            nat, sts = is_national(t), title_states(t)
            if want and not nat and not (set(sts) & set(want)): continue
            for x in p.get("resources", []):
                if (x.get("format") or "").upper() != "CSV": continue
                nm = f"{x.get('name', '')} {x.get('url', '')}"; yr = resource_years(nm)
                if yr and yr[1] < TODAY.year - 1: continue          # telemetry is only used for the last ~14 months
                if nat and want and not resource_matches_state(nm, want): continue
                out.append((C.NWDP, t, x))
        res_rank = lambda t: 0 if "monthly" in t.lower() else 1 if "daily" in t.lower() else 2 if "six" in t.lower() else 3   # smaller files first
        out = sorted(out, key=lambda z: (not any(w in z[1].lower() for w in (want or [])), res_rank(z[1]),
                                         -(resource_years(z[2].get("name", "")) or (0, 0))[1]))
        note(f"Telemetry groundwater-level files found: {len(out)}; using up to {C.MAX_TEL_FILES}: {[t[:60] for _, t, _ in out[:C.MAX_TEL_FILES]]}")
        return out[:C.MAX_TEL_FILES]

    def run_tier(tier, name, loader):
        try: return loader()
        except Exception as ex: slog(tier, name, "", "", 0, None, "ERROR", str(ex)[:250]); return None

    def t1():
        if C.INDIAWRIS_URL: return [tel_signal(dl([C.INDIAWRIS_URL], "tel_iw.csv", "India-WRIS DWLR"), "India-WRIS DWLR (user link)", 1, "user link", C.INDIAWRIS_URL)]
        c = tel_candidates(False)
        if not c: slog(1, "India-WRIS DWLR", "", "", 0, None, "NOT FOUND", "no India-WRIS-derived telemetric CSV discovered; set GW_INDIAWRIS_URL"); return []
        return [tel_signal(dl([f"{b}/en/datastore/dump/{x['id']}?bom=True", x.get("url")], f"tel1_{x['id'][:8]}.csv", t), f"India-WRIS mirror: {t[:50]}", 1, x.get("name", ""), x.get("url")) for b, t, x in c]

    def t2():
        c = tel_candidates(True)
        if not c: slog(2, "NWDP state telemetry", "", "", 0, None, "NOT FOUND", "no state-specific telemetric dataset discovered on NWDP"); return []
        return [tel_signal(dl([x.get("url"), f"{b}/en/datastore/dump/{x['id']}?bom=True"], f"tel2_{x['id'][:8]}.csv", t), f"NWDP: {t[:55]} | {x.get('name', '')[:40]}", 2, x.get("name", ""), x.get("url")) for b, t, x in c]

    def collect(tier, f):
        r = run_tier(tier, f"T{tier}", f) or []; r = [g for g in r if g is not None]
        return (pd.concat(r, ignore_index=True) if r else empty_tier()), ""

    T1, n1 = collect(1, t1); T2, n2 = collect(2, t2)
    if len(T1) == 0: n1 = "no usable India-WRIS telemetry source (see Source Log)"
    if len(T2) == 0: n2 = "no usable NWDP state telemetry (see Source Log)"

    def tier3():
        y = yoy[yoy.month == lbl(L)]
        df = y[KEYS + ["current_m", "change_m", "n_pairs"]].rename(columns={"current_m": "depth_m", "change_m": "yoy_m"})
        df["low_yoy"], df["high_yoy"], df["obs_date"] = np.nan, np.nan, L + pd.offsets.MonthEnd(0)
        df["signal_month"], df["source"] = lbl(L), "NWDP manual monthly"
        df["reject"] = reason_manual(df, PM, C.MAX_MANUAL_LAG, C.MIN_PAIRS)
        slog(3, "NWDP manual monthly (observed)", "", C.NWDP, len(df), L + pd.offsets.MonthEnd(0), "FRESH" if (PM.year - L.year) * 12 + PM.month - L.month <= C.MAX_MANUAL_LAG else "STALE",
             f"observed through {lbl(L)}; {int((df.reject == '').sum())}/{len(df)} units pass")
        return df
    T3 = run_tier(3, "manual", tier3); T3 = empty_tier() if T3 is None else T3

    def tier4():
        k = (PM.year - L.year) * 12 + PM.month - L.month
        if k <= 0: slog(4, "Seasonal baseline", "", "", 0, None, "NOT NEEDED", "observed data already reaches the previous month"); return empty_tier()
        piv = tm.pivot_table(index=K, columns="month", values="depth_med_m"); ds = []
        for y in range(C.START_YEAR, L.year):
            a = pd.Timestamp(y, L.month, 1); b = a + pd.DateOffset(months=k)
            if a in piv.columns and b in piv.columns: ds.append(piv[b] - piv[a])
        if len(ds) < C.NOWCAST_MIN_YEARS: slog(4, "Seasonal baseline", "", "", 0, None, "INSUFFICIENT", f"only {len(ds)} earlier year(s) with both months; need {C.NOWCAST_MIN_YEARS}"); return empty_tier()
        D = pd.concat(ds, axis=1); py = PM - pd.DateOffset(years=1)
        ly = piv[py] if py in piv.columns else pd.Series(np.nan, index=piv.index)
        e = pd.DataFrame({"last": piv[L], "med": D.median(axis=1), "q25": D.quantile(.25, axis=1), "q75": D.quantile(.75, axis=1), "n_pairs": D.notna().sum(axis=1), "ly": ly}).dropna(subset=["last"])
        e["depth_m"] = e["last"] + e.med; e["yoy_m"] = e.depth_m - e.ly
        e["low_yoy"], e["high_yoy"] = e["last"] + e.q25 - e.ly, e["last"] + e.q75 - e.ly
        e["obs_date"], e["signal_month"], e["source"] = L + pd.offsets.MonthEnd(0), lbl(PM), "Seasonal baseline (last observed + median seasonal change)"
        e["reject"] = np.select([k > C.MAX_NOWCAST_LAG, e.n_pairs < C.NOWCAST_MIN_YEARS, e.yoy_m.isna()],
                                [f"lag {k} months > nowcast limit {C.MAX_NOWCAST_LAG}", f"n_years<{C.NOWCAST_MIN_YEARS}", "no same-month-last-year observation"], "")
        slog(4, "Seasonal baseline (ESTIMATE)", "", "", len(e), L + pd.offsets.MonthEnd(0), "USABLE", f"{int((e.reject == '').sum())}/{len(e)} units pass for {lbl(PM)}")
        return e.reset_index()[KEYS + NUMC + ["obs_date", "signal_month", "source", "reject"]]
    T4 = run_tier(4, "seasonal", tier4); T4 = empty_tier() if T4 is None else T4

    def tier5():
        if not EE_OK: slog(5, "Rainfall model", "", "", 0, None, "UNAVAILABLE", "Earth Engine not initialised"); return empty_tier()
        mc = mcoords()
        if mc.empty: slog(5, "Rainfall model", "", "", 0, None, "UNAVAILABLE", "no well coordinates"); return empty_tier()
        import ee
        if C.T5_MAX_STATIONS: mc = mc.sample(min(C.T5_MAX_STATIONS, len(mc)), random_state=0)
        ch = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").select("precipitation")
        last = pd.Timestamp(ee.Date(ch.aggregate_max("system:time_start")).format("YYYY-MM-dd").getInfo()); pm_end = PM + pd.offsets.MonthEnd(0)
        if last < pm_end - pd.Timedelta(days=5): slog(5, "Rainfall model", "CHIRPS", "", 0, last, "INCOMPLETE", f"CHIRPS ends {last.date()} before end of {lbl(PM)}"); return empty_tier()
        mth, yrs = PM.month, list(range(C.START_YEAR, PM.year + 1))

        def win(y): e_ = ee.Date.fromYMD(y, mth, 1).advance(1, "month"); return ch.filterDate(e_.advance(-C.RAIN_DAYS, "day"), e_).sum()
        img = ee.Image.cat([win(y).rename(f"r{y}") for y in yrs] + [ee.ImageCollection([win(y) for y in range(1991, 2021)]).mean().rename("norm")])
        rows = []
        for i in range(0, len(mc), 1000):
            b = mc.iloc[i:i + 1000]
            fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.lon, r.lat]), {"key": r.key}) for r in b.itertuples()])
            rows += [f["properties"] for f in img.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=5566).getInfo()["features"]]
        rr = pd.DataFrame(rows).set_index("key")
        for y in yrs: rr[f"d{y}"] = np.where(rr["norm"] > 1, (rr[f"r{y}"] - rr["norm"]) / rr["norm"] * 100, np.nan)
        rh = rr.join(meta0[KEYS]).groupby(KEYS)[[f"d{y}" for y in yrs]].median()
        pv = tm.pivot_table(index=KEYS, columns="month", values="depth_med_m"); tr = []
        for y in range(C.START_YEAR + 1, PM.year):
            a, b = pd.Timestamp(y, mth, 1), pd.Timestamp(y - 1, mth, 1)
            if a in pv.columns and b in pv.columns: tr.append(pd.DataFrame({"yoy": pv[a] - pv[b], "dev": rh[f"d{y}"]}).dropna().reset_index()[["state", "yoy", "dev"]])
        if not tr: slog(5, "Rainfall model", "CHIRPS", "", 0, last, "INSUFFICIENT", "no historical year pairs to train"); return empty_tier()
        MOD = state["MOD"] = fit_models(pd.concat(tr), C.MIN_TRAIN)
        py = pd.Timestamp(PM.year - 1, mth, 1)
        if py not in pv.columns: slog(5, "Rainfall model", "CHIRPS", "", 0, last, "INSUFFICIENT", "no same-month-last-year observations"); return empty_tier()
        u = pd.DataFrame({"dev": rh[f"d{PM.year}"], "ly": pv[py]}).dropna().reset_index().merge(MOD, on="state", how="left")
        u["yoy_m"] = u.intercept + u.slope * u.dev; u["low_yoy"], u["high_yoy"] = u.yoy_m - 1.645 * u.sd, u.yoy_m + 1.645 * u.sd
        u["depth_m"], u["n_pairs"] = u.ly + u.yoy_m, u.n
        u["reject"] = np.select([~u.valid.fillna(False).astype(bool), (u.dev < u.dmin - 10) | (u.dev > u.dmax + 10)],
                                ["state model invalid: " + u.reason.fillna("no model for state").astype(str), "rainfall outside training range (no extrapolation)"], "")
        u["obs_date"], u["signal_month"], u["source"] = last, lbl(PM), "CHIRPS rainfall model (state-fitted, 90% interval)"
        slog(5, "Rainfall model (ESTIMATE)", "CHIRPS", "", len(u), last, "USABLE", f"{int((u.reject == '').sum())}/{len(u)} units pass; {int(MOD.valid.sum())}/{len(MOD)} state models valid")
        return u[KEYS + NUMC + ["obs_date", "signal_month", "source", "reject"]]
    T5 = run_tier(5, "rainfall model", tier5); T5 = empty_tier() if T5 is None else T5

    # ---------------- RESOLVE + WARNING ENGINE ----------------
    tiers = [("India-WRIS DWLR", "OBSERVED", T1, n1), ("NWDP state telemetry", "OBSERVED", T2, n2), ("Manual latest", "OBSERVED", T3, "no manual data"),
             ("Seasonal baseline", "ESTIMATED", T4, "estimate not available (see Source Log)"), ("Rainfall model", "ESTIMATED", T5, "model not available (see Source Log)")]
    UN = meta[K].drop_duplicates(KEYS)
    G = resolve(UN, tiers).rename(columns={c: "gw_" + c for c in NUMC + ["obs_date", "signal_month", "source"]})
    B0 = (U2 if U2 is not None else U).drop(columns=["sk", "dk", "uk", "unit_level", "red_flags", "amber_flags"], errors="ignore")
    B = UN.merge(G, on=KEYS, how="left").merge(B0, on=KEYS, how="left")
    SUP = ["rain_rag", "reservoir_rag", "extraction_rag", "recharge_rag", "veg_rag", "moisture_rag", "chirps_rag"]
    man_ok = (PM.year - L.year) * 12 + PM.month - L.month <= C.MAX_MANUAL_LAG
    B["warning"], B["red_flags"], B["amber_flags"] = warning_engine(B, SUP, man_ok)
    dr = pd.Series("", index=B.index)
    for c in [x for x in SUP if x in B]: dr = dr + pd.Series(np.where(B[c] == "Red", c.replace("_rag", "") + "; ", ""), index=B.index)
    B["red_drivers"] = dr + np.where((B.gw_class == "OBSERVED") & (B.gw_rag == "Red"), "groundwater; ", "")
    B["warning_note"] = np.select([B.red_capped.fillna(False).astype(bool), B.gw_class == "UNAVAILABLE", B.gw_class == "ESTIMATED"],
                                  ["Estimate-only Red capped to Amber (not a Red trigger)", "Groundwater signal unavailable: do not read GREEN as safe", "Groundwater signal is an ESTIMATE"], "")
    B["agri_advice"] = B.warning.map({"RED - Act now": "Prioritise water-saving crops / lower water-intensive area; stagger irrigation; plan recharge works; verify with local water agency",
                                      "AMBER - Watch": "Monitor monthly; avoid expanding water-intensive area; keep irrigation contingency",
                                      "GREEN - Normal": "Normal planning; keep monthly monitoring", "UNVERIFIED - no groundwater evidence": "No groundwater evidence: field check / ask local agency before planning",
                                      "NO DATA": "Insufficient data: use district-level signals / field check"})
    B["warning_date"], B["observed_through"] = str(TODAY.date()), lbl(L)
    B = B.sort_values(["warning", "red_flags", "amber_flags"], key=lambda s: s.map({"RED - Act now": 0, "AMBER - Watch": 1, "UNVERIFIED - no groundwater evidence": 2, "GREEN - Normal": 3, "NO DATA": 4}) if s.name == "warning" else -s, ignore_index=True)

    # ---------------- COVERAGE + TEST REPORT + DEFINITIONS ----------------
    units_cov = B.groupby("state").agg(units=("unit", "size"), observed=("gw_class", lambda s: (s == "OBSERVED").sum()), estimated=("gw_class", lambda s: (s == "ESTIMATED").sum()),
                                       unavailable=("gw_class", lambda s: (s == "UNAVAILABLE").sum()), red=("warning", lambda s: (s == "RED - Act now").sum()),
                                       amber=("warning", lambda s: (s == "AMBER - Watch").sum())).reset_index()
    for c in ("observed", "estimated", "unavailable"): units_cov[f"pct_{c}"] = (100 * units_cov[c] / units_cov.units).round(1)
    units_cov.loc[len(units_cov)] = ["ALL (units seen)"] + [units_cov[c].sum() for c in ("units", "observed", "estimated", "unavailable", "red", "amber")] + \
        [round(100 * units_cov[c].sum() / max(units_cov.units.sum(), 1), 1) for c in ("observed", "estimated", "unavailable")]
    no_coord = len(meta0) - len(mcoords())
    covw = pd.DataFrame(COV) if COV else pd.DataFrame([dict(tier="-", source="no telemetry source matched", wells_with_data=0, matched_to_unit=0, unmatched=0, pct_matched=0)])
    covw.loc[len(covw)] = ["-", "Manual wells without usable coordinates", len(meta0), len(meta0) - no_coord, no_coord, round(100 * (len(meta0) - no_coord) / max(len(meta0), 1), 1)]
    unm = pd.concat(UNM, ignore_index=True).head(5000) if UNM else pd.DataFrame(columns=["tier", "source", "station", "lat", "lon", "km"])
    tr_ = []
    for i, (nm, cls, df, nt) in enumerate(tiers, 1):
        nd, nu = (len(df) if df is not None else 0), int((G.gw_tier == i).sum()); sl = [s for s in SLOG if s["tier"] == i]
        rej = df.reject.astype(str)[df.reject.astype(str).ne("") & df.reject.notna()].str.replace(r"\d+", "N", regex=True).value_counts().head(3).to_dict() if nd else {}
        why = "; ".join(f"{s['source']}: {s['status']} - {s['reason']}" for s in sl) or nt
        tr_.append([f"T{i}", nm, cls, "ACTIVATED" if nu else "NOT ACTIVATED", nd, nu, str(rej), why])
    tr_.append(["-", "UNAVAILABLE (no tier met sufficiency)", "UNAVAILABLE", "", "", int((G.gw_class == "UNAVAILABLE").sum()), "", "groundwater signal not manufactured"])
    testrep = pd.DataFrame(tr_, columns=["Tier", "Name", "Class", "Status", "Units with data", "Units resolved by tier", "Top rejection reasons", "Why (source log)"])
    DEFS = [("Fallback order", "T1 India-WRIS DWLR", "Newest telemetric (recorder) data from India-WRIS. Used for a unit only if it has a reading within the freshness limit and enough wells with same-well year-on-year pairs.", f"<= {C.FRESH_TEL_DAYS} days old; >= {C.MIN_PAIRS} wells"),
            ("Fallback order", "T2 NWDP state telemetry", "Newer state-specific telemetric datasets on the National Water Data Portal. Same sufficiency rules as T1.", "Used only where T1 has no sufficient evidence for that unit"),
            ("Fallback order", "T3 Manual latest", "Latest manual monthly measurements (observed, but published with a lag).", f"Lag to previous month <= {C.MAX_MANUAL_LAG} months; >= {C.MIN_PAIRS} wells"),
            ("Fallback order", "T4 Seasonal baseline (ESTIMATE)", "Last observed depth + median change normally seen between those same months in earlier years. Range = 25th-75th percentile.", f"Needs >= {C.NOWCAST_MIN_YEARS} earlier years; <= {C.MAX_NOWCAST_LAG} months after last observation"),
            ("Fallback order", "T5 Rainfall model (ESTIMATE)", "Per-state regression of observed year-on-year depth change on 90-day rainfall deviation (CHIRPS), then applied to this year's rainfall. Range = 90% prediction interval.", f"State model needs >= {C.MIN_TRAIN} pairs, negative slope, p<=0.10, R2>=0.05; no extrapolation"),
            ("Fallback order", "UNAVAILABLE", "If no tier has sufficient evidence the groundwater signal is left unavailable. No value is manufactured.", ""),
            ("Classes", "OBSERVED", "Measured values (tiers 1-3).", "Can trigger Red"), ("Classes", "ESTIMATED", "Model values (tiers 4-5) with uncertainty range.", "Capped at Amber"),
            ("Classes", "UNAVAILABLE", "No sufficient evidence.", "Warning cannot be GREEN: shown as UNVERIFIED"),
            ("Warning", "RED - Act now", "At least 2 observed/official Red flags, or Critical indicator on fresh manual data. Estimates never count as Red.", ""),
            ("Warning", "AMBER - Watch", "One observed Red, or two or more Amber flags (estimates may count as Amber).", ""),
            ("Warning", "UNVERIFIED", "Other signals look normal but there is no groundwater evidence.", ""),
            ("Validation", "Telemetry columns", "Auto-detected columns are checked before use; a failing source is rejected and logged.", "Sheet 15_Source_Log"),
            ("Coverage", "Unmatched wells", "Telemetry wells farther than the matching distance from any manual well cannot be assigned to a tehsil and are listed.", f"{C.TEL_MAX_KM} km"),
            ("Coverage", "Units seen", "Coverage counts only units that have at least one monitoring well in the data.", ""),
            ("Self-test", "Logic self-test", "Before every run the decision logic is tested on small in-memory fixtures; the run stops if any test fails.", "Sheet 18b")]
    defs3 = pd.DataFrame(DEFS, columns=["Topic", "Item", "Definition (plain language)", "Threshold / note"])

    def cr(n, d, f, p):
        d = pd.to_datetime(d, errors="coerce"); ok = pd.notna(d); return [n, str(d.date()) if ok else "not loaded", int((TODAY - d).days) if ok else "", f, p]
    sl_t = lambda i: max([pd.to_datetime(s["last_observation"], errors="coerce") for s in SLOG if s["tier"] == i and s["last_observation"]] or [pd.NaT])
    cur_ = [cr("Groundwater manual monthly (OBSERVED)", L + pd.offsets.MonthEnd(0), "Monthly, lagged", "NWDP"), cr("DWLR telemetry - India-WRIS (T1)", sl_t(1), "6-hourly", "India-WRIS"),
            cr("DWLR telemetry - NWDP state (T2)", sl_t(2), "6-hourly", "NWDP"), cr("Rainfall - CHIRPS", sl_t(5), "Daily", "UCSB via Earth Engine"),
            cr("Rainfall - IMD district", R.month.max() + pd.offsets.MonthEnd(0) if R is not None else None, "Daily/monthly", "IMD"),
            cr("Reservoir", RS.date.max() if (RS is not None and "date" in RS) else None, "Daily/weekly", "CWC")]
    currency = pd.DataFrame(cur_, columns=["Source", "Latest data date", "Days behind today", "Frequency", "Provider"])
    currency["Freshness"] = currency["Days behind today"].map(lambda x: "" if x == "" else "FRESH" if x <= 45 else "LAGGED" if x <= 100 else "STALE")

    SUPc = [c for c in SUP if c in B]
    book.put("0d_Definitions_Fallback", defs3); book.put("11_Data_Currency", currency)
    book.put("12_Early_Warning", B, colour=["warning", "gw_rag", "gw_class"] + SUPc + ["indicator"])
    book.put("15_Source_Log", pd.DataFrame(SLOG) if SLOG else pd.DataFrame({"note": ["no sources attempted"]}))
    book.put("16_Coverage_Wells", covw); book.put("16b_Coverage_Units", units_cov); book.put("17_Unmatched_Wells", unm)
    book.put("18_Fallback_Test_Report", testrep); book.put("18b_Logic_SelfTest", ST)
    if len(state["MOD"]): book.put("19_T5_Rain_Model", state["MOD"])
    note("Fallback tiers:\n" + testrep[["Tier", "Name", "Status", "Units resolved by tier"]].to_string(index=False))
    ctx.update(B_warn=B, G_tiers=G)
    return ctx
