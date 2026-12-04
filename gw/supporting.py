"""CELL 1 section B: rainfall, reservoir, extraction + the integrated tehsil table.
FIX rainfall: maps 'state, district, date, daily actual, daily normal, daily departure per, daily category'.
FIX reservoir: explicit column roles; works with water LEVEL only (no storage/capacity needed)."""
import os, re
import numpy as np, pandas as pd
from . import config as C
from .common import note, register, fetch, pick, nz, num, nump, lbl, date_parser, read_head, match_districts, INDIA_STATES

CAT_ORDER = {"Red": 0, "Amber": 1, "Green": 2, "No baseline": 3}


# ------------------------------------------ RAINFALL ------------------------------------------
def rain_map(cols):
    m = {"state": pick(cols, [r"^state.?name$", r"^state$", r"state"], r"code|id$"),
         "district": pick(cols, [r"^district.?name$", r"^district$", r"district"], r"code|id$"),
         "date": pick(cols, [r"^date$", r"date", r"time"]),
         "actual": pick(cols, [r"daily.?actual", r"^actual", r"actual"], r"cum|departure|normal|category"),
         "normal": pick(cols, [r"daily.?normal", r"^normal", r"normal"], r"cum|departure|actual|category"),
         "departure": pick(cols, [r"departure", r"dep.?per", r"deviation"], r"cum"),
         "category": pick(cols, [r"category", r"^cat"], r"cum")}
    m.update(C.RAIN_COLMAP); return m


def rain(ctx):
    paths = fetch("daily rainfall district", [r"rainfall", r"district"], C.RAIN_URL, "rain", prefer=None if C.STATES == ["ALL"] else C.STATES)
    if not paths: return None
    keep = None if C.STATES == ["ALL"] else {nz(s) for s in C.STATES}
    daily = []
    for p in paths:
        cols = read_head(p); m = rain_map(cols); note(f"rainfall columns: {cols}\n  mapped: {m}")
        need = [k for k in ("state", "district", "date", "actual", "normal") if not m.get(k)]
        if need:
            register("IMD district rainfall", p, "SCHEMA ERROR", p, detail=f"cannot map {need}; columns {cols}"); note(f"[rain] cannot map {need} in {cols}"); continue
        rn = {m[k]: k for k in m if m[k]}; to_date = None
        for ch in pd.read_csv(p, usecols=list(rn), chunksize=500_000, encoding="utf-8-sig", low_memory=False):
            ch = ch.rename(columns=rn)
            if to_date is None: to_date = date_parser(ch["date"])
            ch["date"] = to_date(ch["date"]); ch = ch[ch.date.dt.year >= C.START_YEAR - 1].copy()
            ch["state"], ch["district"] = ch.state.astype(str).str.strip().str.title(), ch.district.astype(str).str.strip().str.title()
            if keep: ch = ch[ch.state.map(nz).isin(keep)]
            if ch.empty: continue
            ch["actual"], ch["normal"] = nump(ch.actual), nump(ch.normal)
            daily.append(ch[["state", "district", "date", "actual", "normal"] + [c for c in ("departure", "category") if c in ch]])
        register("IMD district rainfall (daily)", p, "LOADED", p, rows=sum(len(x) for x in daily), detail=f"mapping {m}")
    if not daily: return None
    D = pd.concat(daily, ignore_index=True).drop_duplicates(["state", "district", "date"])
    D["month"] = D.date.dt.to_period("M").dt.to_timestamp()
    both = D.actual.notna() & D.normal.notna()               # FIX: normal summed only on days that have an actual value
    g = D[both].groupby(["state", "district", "month"])
    r = g.agg(actual_mm=("actual", "sum"), normal_mm=("normal", "sum"), days=("date", "nunique")).reset_index()
    r["days_in_month"] = r.month.dt.days_in_month
    r["day_coverage"] = (r.days / r.days_in_month).round(2)
    r["dev_pct"] = np.where((r.normal_mm >= C.RAIN_MIN_NORMAL_MM) & (r.day_coverage >= C.RAIN_MIN_DAY_COVER), (r.actual_mm - r.normal_mm) / r.normal_mm * 100, np.nan)
    r["imd_rag"] = np.select([r.dev_pct.isna(), r.dev_pct >= -19, r.dev_pct >= -59], ["No data", "Green", "Amber"], "Red")
    r["imd_category"] = pd.cut(r.dev_pct, [-np.inf, -99.5, -60, -20, 19.5, 59.5, np.inf],
                               labels=["No rain", "Large deficient", "Deficient", "Normal", "Excess", "Large excess"], right=False).astype(str).replace("nan", "No data")
    r.loc[r.normal_mm < C.RAIN_MIN_NORMAL_MM, "imd_category"] = f"Dry month (normal < {C.RAIN_MIN_NORMAL_MM} mm): not scored"
    r = r.rename(columns={"state": "state_name", "district": "district_name"})
    r["sk"], r["dk"], r["month_lbl"] = r.state_name.map(nz), r.district_name.map(nz), r.month.map(lbl)
    st = ctx["sm"][["state", "district"]].drop_duplicates() if "sm" in ctx else ctx.get("st")
    if st is not None:   # NEW: Dharampuri->Dharmapuri, Tuticorin->Thoothukudi, Nilgiri->Nilgiris ...
        mp, log = match_districts(set(zip(r.sk, r.dk)), set(zip(st.state.map(nz), st.district.map(nz))))
        r["dk"] = [mp.get(k, k[1]) for k in zip(r.sk, r.dk)]
        if log: note(f"Rainfall district names matched: {', '.join(log)}"); register("Rainfall district name matching", "", "MATCHED", detail="; ".join(log))
    note("Rainfall data up to: " + lbl(r.month.max()) + f" | districts: {r[['sk', 'dk']].drop_duplicates().shape[0]}")
    ctx["rain_daily"] = D
    return r


# ------------------------------------------ RESERVOIR ------------------------------------------
def res_map(cols):
    lv_ex = r"frl|full|mddl|max|min|dead|normal|last|avg|average|design|crest|mwl|elev.*crest|percent|%"
    m = {"date": pick(cols, [r"^date$", r"date", r"time"]),
         "name": pick(cols, [r"reservoir.?name", r"project.?name", r"dam.?name", r"station.?name", r"^name$", r"^reservoir$", r"^project$", r"^dam$", r"^station$"],
                      r"level|storage|capacity|code|\bid\b|type|frl|area|elev|percent|%|volume"),
         "code": pick(cols, [r"station.?code", r"reservoir.?code", r"^code$"], r"state|district|lgd"),
         "state": pick(cols, [r"^state"], r"code"), "district": pick(cols, [r"district"], r"code"),
         "level": pick(cols, [r"current.*level", r"present.*level", r"reservoir.?level", r"water.?level", r"^level", r"level"], lv_ex),
         "frl": pick(cols, [r"\bfrl\b", r"full.?reservoir.?level"]),
         "storage": pick(cols, [r"live.*storage", r"current.*storage", r"present.*storage", r"storage"], r"capacity|frl|last|normal|avg|average|deviation|percent|%"),
         "capacity": pick(cols, [r"live.*capacity", r"capacity"], r"last|normal|avg|percent|%")}
    m.update(C.RES_COLMAP); return m


def reservoir(ctx):
    mine = [s.lower() for s in C.STATES]
    other = [s for s in INDIA_STATES if s not in mine]
    excl = (["discharge", "scada"] if C.STATES == ["ALL"] else other + ["discharge", "scada"])   # national datasets kept, filtered by state
    paths = fetch("reservoir level storage", [r"reservoir", r"storage|level"], C.RESERVOIR_URL, "res", exclude=excl, multi=True)
    outs = []
    for p in paths:
        cols = read_head(p); m = res_map(cols); note(f"reservoir columns: {cols}\n  mapped: {m}")
        if not m["date"] or not (m["name"] or m["code"]):
            register("Reservoir (CWC/India-WRIS)", p, "SCHEMA ERROR", p, detail=f"no date or reservoir name column; columns {cols}"); continue
        mode = "storage" if (m["storage"] and m["capacity"]) else "level" if m["level"] else "storage_only" if m["storage"] else ""
        if not mode:
            register("Reservoir (CWC/India-WRIS)", p, "SCHEMA ERROR", p, detail=f"neither storage+capacity nor level column; columns {cols}"); continue
        ks = [k for k in m if m[k]]
        d = pd.read_csv(p, usecols=list({m[k] for k in ks}), encoding="utf-8-sig", low_memory=False)
        d = pd.DataFrame({k: d[m[k]] for k in ks})
        if "name" not in d: d["name"] = d["code"].astype(str)
        if "state" in d and C.STATES != ["ALL"]:
            d = d[d["state"].astype(str).map(nz).isin({nz(s) for s in C.STATES})]
            if d.empty: register("Reservoir (CWC/India-WRIS)", p, "NO ROWS FOR STATE", p); continue
        d["name"] = d["name"].astype(str).str.strip()
        d["date"] = date_parser(d["date"])(d["date"])
        for k in ("level", "frl", "storage", "capacity"):
            if k in d: d[k] = nump(d[k])
        d = d[d.date.dt.year >= C.START_YEAR - 5].dropna(subset=["date"])
        if d.empty:
            register("Reservoir (CWC/India-WRIS)", p, "NO RECENT ROWS", p, detail=f"no dated rows since {C.START_YEAR - 5}"); continue
        D = d.date.max(); d["doy"] = d.date.dt.dayofyear
        if mode == "storage":
            d = d[d.capacity > 0].dropna(subset=["storage"]); d["pct"] = d.storage / d.capacity * 100
            base = d[(d.date.dt.year < D.year) & ((d.doy - D.dayofyear).abs() <= 3)].groupby("name").pct.median().rename("median_pct_same_period")
            cur = d[d.date >= D - pd.Timedelta(days=7)].sort_values("date").groupby("name").tail(1).set_index("name")
            o = cur[[c for c in ("state", "district", "date", "storage", "capacity", "pct") if c in cur]].join(base).reset_index()
            o["reservoir_rag"] = np.select([o.pct < 20, o.median_pct_same_period.isna(), o.pct < C.RES_MATERIAL * o.median_pct_same_period], ["Red", "No baseline", "Amber"], "Green")
        else:   # NEW: level-only (or storage-only) route: current value vs the same time of year in earlier years, per reservoir
            if mode == "storage_only": d["level"] = d["storage"]     # same percentile method, value = storage (mcm)
            d = d.dropna(subset=["level"])
            cur = d[d.date >= D - pd.Timedelta(days=7)].sort_values("date").groupby("name").tail(1).set_index("name")
            hist = d[(d.date.dt.year < D.year) & ((d.doy - D.dayofyear).abs() <= 7)]
            hy = hist.assign(y=hist.date.dt.year).groupby(["name", "y"])["level"].median().reset_index()
            st_ = hy.groupby("name")["level"].agg(median_level_same_period="median", years_of_history="count")
            o = cur[[c for c in ("state", "district", "date", "level", "frl") if c in cur]].join(st_).reset_index()
            o["level_vs_median_m"] = o["level"] - o["median_level_same_period"]
            o["level_percentile_same_period"] = [
                (100 * (hy[hy["name"] == n_]["level"] <= lv).mean()) if (hy["name"] == n_).any() else np.nan for n_, lv in zip(o["name"], o["level"])]
            if "frl" in o: o["pct_of_frl"] = np.where(o["frl"] > 0, o["level"] / o["frl"] * 100, np.nan)
            o["reservoir_rag"] = np.select([o.years_of_history.fillna(0) < 3, o.level_percentile_same_period < 10, o.level_percentile_same_period < 33],
                                           ["No baseline", "Red", "Amber"], "Green")
        o["reservoir_mode"] = mode; o["value_type"] = {"level": "water level (m)", "storage_only": "live storage (mcm)", "storage": "% of live capacity"}[mode]; o["source_file"] = os.path.basename(p)
        register("Reservoir (CWC/India-WRIS)", p, f"LOADED ({mode} mode)", p, rows=len(d), detail=f"mapping {m}; data up to {D.date()}")
        note(f"Reservoir data up to: {D.date()} ({mode} mode, {len(o)} reservoirs)"); outs.append(o)
    if not outs: return None
    o = pd.concat(outs, ignore_index=True)
    st = ctx["sm"][["state", "district"]].drop_duplicates() if "sm" in ctx else ctx.get("st")
    if st is not None and "district" in o:
        disp = dict(zip(st.district.map(nz), st.district))
        sk = o.state.map(nz) if "state" in o else pd.Series([nz(C.STATES[0])] * len(o))
        mp, log = match_districts(set(zip(sk, o.district.map(nz))), set(zip(st.state.map(nz), st.district.map(nz))))
        o["district_source"] = o.district
        o["district"] = [disp.get(mp.get((a, nz(b)), nz(b)), b) for a, b in zip(sk, o.district)]
        if log: note(f"Reservoir district names matched: {', '.join(log)}")
    return o


# ------------------------------------------ EXTRACTION ------------------------------------------
def extraction(ctx):
    paths = fetch("stage of ground water extraction block taluk", [r"extraction|stage|dynamic"], C.EXTRACTION_URL, "ext")
    if not paths: return None
    e = pd.read_csv(paths[0], encoding="utf-8-sig", low_memory=False); e.columns = [c.lower().strip() for c in e.columns]; cols = list(e.columns)
    m = {"state": pick(cols, [r"^state"], r"code"), "district": pick(cols, [r"district"], r"code"),
         "unit": pick(cols, [r"assessment.?unit", r"taluk|tehsil|block|mandal|firka"], r"code|number|total|\bno\b"),
         "recharge": pick(cols, [r"total.*recharge", r"annual.*recharge", r"recharge"]), "extractable": pick(cols, [r"extractable"]),
         "extraction": pick(cols, [r"total.*extraction", r"annual.*extraction", r"draft"], r"stage"), "stage": pick(cols, [r"stage"]),
         "year": pick(cols, [r"^year", r"assessment.?year"])}
    note(f"extraction mapped: {m}")
    if not (m["state"] and m["district"] and (m["stage"] or (m["extractable"] and m["extraction"]))):
        register("CGWB extraction stage", paths[0], "SCHEMA ERROR", paths[0], detail=f"columns {cols}"); raise ValueError(f"Cannot map extraction columns: {cols}")
    if m["year"]:   # FIX: sort "2023-24" style years by their first 4 digits, not as text
        yk = e[m["year"]].astype(str).str.extract(r"(\d{4})")[0].astype(float); e = e[yk == yk.max()]
    o = pd.DataFrame({"state": e[m["state"]], "district": e[m["district"]], "unit": e[m["unit"]] if m["unit"] else ""})
    for k in ("recharge", "extractable", "extraction"): o[k + "_raw"] = nump(e[m[k]]) if m[k] else np.nan
    o["stage_pct"] = nump(e[m["stage"]]) if m["stage"] else o.extraction_raw / o.extractable_raw * 100
    # FIX: CGWB bands are Safe <=70, Semi-critical >70-90, Critical >90-100, Over-exploited >100
    o["cgwb_category"] = np.select([o.stage_pct.isna(), o.stage_pct <= 70, o.stage_pct <= 90, o.stage_pct <= 100], ["No data", "Safe", "Semi-critical", "Critical"], "Over-exploited")
    o["extraction_rag"] = np.select([o.stage_pct.isna(), o.stage_pct <= 70, o.stage_pct <= 100], ["No data", "Green", "Amber"], "Red")
    ratio = o.extraction_raw / o.recharge_raw
    o["recharge_rag"] = np.select([ratio.isna(), ratio < 0.9, ratio <= 1], ["No data", "Green", "Amber"], "Red")
    o["sk"], o["dk"], o["uk"] = o.state.map(nz), o.district.map(nz), o.unit.map(nz)
    o["level"] = "unit" if m["unit"] else "district"
    register("CGWB Dynamic Ground Water Resource (extraction stage)", paths[0], "LOADED", paths[0], rows=len(o), detail=f"mapping {m}")
    return o


def safe(f, ctx):
    try: return f(ctx)
    except Exception as ex:
        note(f"[{f.__name__}] SKIPPED: {str(ex)[:300]}"); register(f.__name__, "", "ERROR", detail=ex); return None


def run(ctx, book):
    load_support(ctx, book); return merge_support(ctx, book)


def load_support(ctx, book):
    """Rainfall / reservoir / extraction are loaded ONCE (all states) and written as their own tabs."""
    R, RS, EX = safe(rain, ctx), safe(reservoir, ctx), safe(extraction, ctx)
    if R is not None:
        book.put("6_Rain_District_Month", R[["state_name", "district_name", "month_lbl", "actual_mm", "normal_mm", "days", "day_coverage", "dev_pct", "imd_category", "imd_rag"]], colour=["imd_rag"])
        note(f"Rainfall months available: {lbl(R.month.min())} to {lbl(R.month.max())}")
    if RS is not None: book.put("7_Reservoir_Latest", RS, colour=["reservoir_rag"])
    if EX is not None: book.put("8_Extraction_Recharge", EX.drop(columns=["sk", "dk", "uk"]), colour=["extraction_rag", "recharge_rag", "cgwb_category"])
    note("Water supply/demand NOT included (no open all-India govt tehsil-level source)")
    ctx.update(R=R, RS=RS, EX=EX)
    return ctx


def merge_support(ctx, book):
    R, RS, EX = ctx.get("R"), ctx.get("RS"), ctx.get("EX")
    st, L = ctx["st"], ctx["L"]
    U = st.copy(); U["sk"], U["dk"], U["uk"] = U.state.map(nz), U.district.map(nz), U.unit.map(nz)
    if R is not None:
        rmax = R.month.max()
        ok = R[R.dev_pct.notna()]
        ref = ok[ok.month <= L].month.max() if (ok.month <= L).any() else ok.month.max()
        gap = abs((ref.year - L.year) * 12 + ref.month - L.month) if pd.notna(ref) else 999
        if gap > C.RAIN_MAX_GAP_MONTHS:   # FIX: never score Nov-2026 rain against Jan-2024 groundwater
            note(f"Rainfall NOT used: latest usable rain month {lbl(ref) if pd.notna(ref) else '-'} is {gap} months from the groundwater month {lbl(L)}")
            ok = ok.iloc[0:0]
        elif ref > L: note(f"Rainfall month {lbl(ref)} is {gap} month(s) after the groundwater month {lbl(L)} (labelled)")
        rl = ok[ok.month <= ref].sort_values("month").groupby(["sk", "dk"]).tail(1)[["sk", "dk", "month_lbl", "dev_pct", "imd_rag"]] \
            .rename(columns={"month_lbl": "rain_month", "dev_pct": "rain_dev_pct", "imd_rag": "rain_rag"})
        if rmax < L - pd.DateOffset(months=2): rl["rain_rag"] = "Stale"; note(f"Rainfall stale (to {lbl(rmax)}): rain_rag='Stale', excluded from flag counts")
        U = U.merge(rl, on=["sk", "dk"], how="left"); note(f"Rain district match: {U.rain_month.notna().mean():.0%} of units")
        miss = U[U.rain_month.isna()][["state", "district"]].drop_duplicates()
        if len(miss): note(f"Districts without rainfall match ({len(miss)}): {miss.district.head(15).tolist()}")
    if RS is not None:
        if {"district"} <= set(RS.columns) and RS.district.notna().any():
            on = ["sk", "dk"] if ("state" in RS and RS.state.notna().any()) else ["dk"]
            w_ = RS.assign(sk=RS.state.map(nz) if "state" in RS else "", dk=RS.district.map(nz), rk=RS.reservoir_rag.map(CAT_ORDER))
            w_ = w_.sort_values("rk").groupby(on).head(1)[on + ["reservoir_rag"]]
            U = U.merge(w_, on=on, how="left"); note(f"Reservoir district match: {U.reservoir_rag.notna().mean():.0%} of units")
        else: note("Reservoir file has no district column: sheet 7 written, not merged to tehsils")
    if EX is not None:
        on = ["sk", "dk", "uk"] if (EX.level == "unit").all() else ["sk", "dk"]
        U = U.merge(EX.drop_duplicates(on)[on + ["stage_pct", "cgwb_category", "extraction_rag", "recharge_rag"]], on=on, how="left")
        note(f"Extraction match: {U.stage_pct.notna().mean():.0%} of units at {on}")
    fl = [c for c in ["rag_yoy", "rain_rag", "reservoir_rag", "extraction_rag", "recharge_rag"] if c in U]
    U["red_flags"], U["amber_flags"] = (U[fl] == "Red").sum(axis=1), (U[fl] == "Amber").sum(axis=1)
    book.put("5_Integrated_Status", U.drop(columns=["sk", "dk", "uk"]).sort_values(["red_flags", "amber_flags"], ascending=False), colour=fl + ["indicator"])
    ctx.update(U=U, fl=fl)
    return ctx
