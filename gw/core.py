"""CELL 1 (MAIN) - groundwater load + tehsil tables. Logic is the Colab notebook's, with fixes marked FIX / NEW."""
import calendar, re
import numpy as np, pandas as pd, requests
from . import config as C
from .common import (note, register, dl, pick, nz, num, lbl, date_parser, validate_mapping, read_head, H, TODAY,
                     ckan_search_all, enc_of, gw_kind, title_states, is_national, resource_years, resource_matches_state, STATE_ALIASES)
from .trends import station_trends, unit_trends

GEO = ["state", "district", "tehsil", "block"]
K = ["state", "district", "unit", "unit_level"]
ATTR = {  # NEW: station attributes kept for the registry (only if the file has them)
    "station_name": ([r"station.?name", r"well.?name", r"site.?name", r"^name$"], r"code|\bid\b"),
    "agency": ([r"agency", r"organi[sz]ation"], r"code"),
    "village": ([r"village", r"^location$", r"^place$"], r"code|lat|lon"),
    "well_type": ([r"well.?type", r"type.?of.?well", r"site.?type"], r"code"),
    "well_use": ([r"well.?use", r"^use$", r"purpose"], r"code"),
    "well_depth": ([r"well.?depth", r"depth.?of.?well", r"total.?depth"], r"code"),
    "aquifer_type": ([r"aquifer.?type", r"type.?of.?aquifer"], r"code"),
    "major_aquifer": ([r"major.?aquifer", r"principal.?aquifer", r"^aquifer$"], r"code|type"),
    "unit_of_measure": ([r"^unit$", r"unit.?of.?measure", r"^uom$"], r"code")}


# ------------------------------------ A1. SOURCES ------------------------------------
def sources():
    """NEW: finds EVERY manual groundwater-level dataset on NWDP (state departments + the national CGWB dataset),
    keeps files whose years reach the start year, and for a state run keeps only that state's files/rows."""
    if C.GW_FILES:
        return [dict(label=s, state=s, national=False, urls=[u]) for s, u in C.GW_FILES.items()]
    items = []
    want = None if C.STATES == ["ALL"] else [STATE_ALIASES.get(s.lower(), s.lower()) for s in C.STATES]
    if not C.OFFLINE:
        try:
            pk = {}
            for q in ("ground water level", "ground water manual"):
                for p in ckan_search_all(q): pk[p["id"]] = p
            for p in pk.values():
                t = p["title"]
                if gw_kind(t) != "manual": continue
                nat, sts = is_national(t), title_states(t)
                if not nat and not sts: note(f"Groundwater dataset with unknown state skipped: {t}"); continue
                if want and not nat and not (set(sts) & set(want)): continue
                for x in p.get("resources", []):
                    if (x.get("format") or "").upper() != "CSV": continue
                    nm = f"{x.get('name', '')} {x.get('url', '')}"
                    yr = resource_years(nm)
                    if yr and yr[1] < C.START_YEAR: continue          # older-period files are not needed for 2021+ analysis
                    if nat and want and not resource_matches_state(nm, want): continue
                    items.append(dict(label=f"{t} | {x.get('name', '')}"[:160], state=("" if nat else sts[0].title()), national=nat,
                                      urls=[x.get("url"), f"{C.NWDP}/en/datastore/dump/{x['id']}?bom=True"], years=yr))
            note(f"NWDP manual groundwater files selected: {len(items)} from {len({i['label'].split(' | ')[0] for i in items})} dataset(s)")
            for it in items: register("Groundwater file selected", it["urls"][0], "SELECTED", detail=it["label"])
        except Exception as e:
            note(f"NWDP CKAN API failed: {str(e)[:150]}"); register("NWDP CKAN search", f"{C.NWDP}/api/3/action/package_search", "FAILED", detail=e)
    if not items and want == ["tamil nadu"]: items = [dict(label="Tamil Nadu (fallback link)", state="Tamil Nadu", national=False, urls=[C.TN_FALLBACK])]
    if not items: raise RuntimeError("No NWDP groundwater dataset found for GW_STATES (check spelling, or set GW_FILES)")
    return items


def detect(cols):
    m = {"date": pick(cols, [r"time ?stamp", r"^date$", r"acquisition", r"date", r"time"], r"retriev|upload|created|modif|updat"),
         "station": pick(cols, [r"station.*(code|id)", r"(code|id).*station", r"well.?(code|id|no)\b", r"^station", r"well"], r"name|lat|lon|type|status|depth|use"),
         # FIX: wider exclusion so "Depth of Well"/"Total Depth" can never be read as water level
         "value": pick(cols, [r"depth", r"water.?level", r"gwl", r"^level", r"data.?value", r"^value"],
                       r"well.?depth|depth.?of.?well|total.?depth|bore|casing|lat|lon|unit|type|aquifer|code|flag|remark"),
         "state": pick(cols, [r"^state"], r"code"), "district": pick(cols, [r"^district"], r"code"),
         "tehsil": pick(cols, [r"tehsil", r"taluk", r"mandal", r"sub.?dist"], r"code"),
         "block": pick(cols, [r"block"], r"code"), "lat": pick(cols, [r"^lat"], r"long"), "lon": pick(cols, [r"^lon", r"^lng", r"^lo?g?itude"])}   # 'Logitude' (Kerala)
    m.update(C.COLMAP); return m


def load(path, st, keep=None, prefix=""):
    """Returns monthly station means (>= START_YEAR) + full-history station statistics + station attributes."""
    cols = read_head(path); m = detect(cols)
    mapped = {k: v for k, v in m.items() if v}; note(f"{st} columns: {cols}\n  mapped: {mapped}")
    synth = None
    if not m.get("station") and m.get("lat") and m.get("lon"):   # NEW: files without a well ID (Rajasthan monthly, West Bengal)
        synth = pick(cols, [r"site.?name", r"^village", r"grampanchayat", r"location"]); note(f"{st}: no well-ID column -> ID built from coordinates" + (f" + '{synth}'" if synth else ""))
    miss = [k for k in ("date", "value") if not m.get(k)] + ([] if (m.get("station") or (m.get("lat") and m.get("lon"))) else ["station"])
    if miss: raise ValueError(f"cannot map {miss}; set GW_COLMAP. Columns: {cols}")
    attrs = {k: pick(cols, p, e) for k, (p, e) in ATTR.items()}
    if synth: attrs.setdefault("station_name", synth)
    attrs = {k: v for k, v in attrs.items() if v and v not in mapped.values()}
    ks = [k for k in ("date", "station", "value") + tuple(GEO) + ("lat", "lon") if m.get(k)]
    rn = {m[k]: k for k in ks}; rn.update({v: k for k, v in attrs.items()}); use = list(rn)

    def mk_station(df):
        if "station" in df: return df
        nm = df["station_name"].astype(str).str.strip().str.upper().str.replace(r"\s+", "_", regex=True) if "station_name" in df else ""
        return df.assign(station="XY" + pd.to_numeric(df["lat"], errors="coerce").round(4).astype(str) + "_" + pd.to_numeric(df["lon"], errors="coerce").round(4).astype(str) + ("_" + nm if synth else ""))
    smp = mk_station(pd.read_csv(path, usecols=use, nrows=200_000, encoding=enc_of(path), low_memory=False).rename(columns=rn))
    to_date = date_parser(smp["date"])
    if C.VALIDATE_MAPPING:
        ok, iss = validate_mapping(smp.assign(date=to_date(smp["date"])), C.MIN_VAL, C.MAX_VAL, m["value"], require_xy="lat" in smp)
        if not ok and iss == ["value column is empty"]: raise ValueError("NO READINGS YET (file published without values; will load automatically once filled)")
        if not ok: raise ValueError("column validation failed: " + "; ".join(iss) + " -> fix with GW_COLMAP")
    parts, raw, last, at = [], [], [], []
    now = pd.Timestamp.now()
    for ch in pd.read_csv(path, usecols=use, chunksize=500_000, encoding=enc_of(path), low_memory=False):
        ch = mk_station(ch.rename(columns=rn))
        ch["station"] = ch["station"].astype(str).str.strip(); ch = ch[~ch.station.isin(["", "nan", "None"]) & ~ch.station.str.startswith("XYnan")].copy()
        if prefix: ch["station"] = prefix + ch["station"]              # NEW: CGWB codes kept apart from state-department codes
        ch["date"] = to_date(ch["date"]); vraw = ch["value"]; ch["value"] = pd.to_numeric(vraw, errors="coerce")
        for c in GEO: ch[c] = ch[c].fillna("").astype(str).str.strip().str.title() if c in ch else ""
        for c in GEO: ch[c] = ch[c].where(~ch[c].str.lower().isin(C.GEO_BLANKS), "")   # FIX: '-' is not a tehsil name
        ch["state"] = ch.state.where(ch.state != "", st.title() or "Unknown")   # FIX: blank state -> file's state (stable station keys)
        if keep: ch = ch[ch.state.map(nz).isin(keep)]
        if ch.empty: continue
        ch["valid"] = ch.date.notna() & (ch.date <= now) & ch.value.between(C.MIN_VAL, C.MAX_VAL)
        ch["neg"] = ch.value < C.MIN_VAL
        ch["oor"] = ch.value.notna() & ~ch.value.between(C.MIN_VAL, C.MAX_VAL)
        ch["fut"] = ch.date > now
        raw.append(ch.groupby(["state", "station"]).agg(rows_raw=("valid", "size"), rows_valid=("valid", "sum"), rows_negative=("neg", "sum"),
                                                        rows_out_of_range=("oor", "sum"), rows_future=("fut", "sum"), rows_bad_date=("date", lambda s: s.isna().sum())))
        v = ch[ch.valid]
        if len(v):
            last.append(v.sort_values("date").groupby(["state", "station"]).agg(first_obs=("date", "min"), last_obs=("date", "max"), last_value=("value", "last"), n_obs=("value", "size")))
        acols = ["state", "station"] + [c for c in GEO[1:] if c in ch] + [c for c in ("lat", "lon") if c in ch] + [c for c in attrs if c in ch]
        at.append(ch[acols].drop_duplicates())
        a = v[v.date.dt.year >= C.START_YEAR].copy()
        if a.empty: continue
        a["month"] = a.date.dt.to_period("M").dt.to_timestamp()
        parts.append(a.groupby(["station", "month"] + GEO, as_index=False).value.mean())
    if not raw: raise ValueError(f"no rows for the selected state(s) in this file")
    raw = pd.concat(raw).groupby(level=[0, 1]).sum()
    if last:
        L_ = pd.concat(last).reset_index().sort_values("last_obs")
        lo = L_.groupby(["state", "station"]).agg(first_obs=("first_obs", "min"), last_obs=("last_obs", "max"), last_value=("last_value", "last"), n_obs=("n_obs", "sum"))
        raw = raw.join(lo)
    raw = raw.reset_index(); raw["file_state"] = st
    attr = pd.concat(at, ignore_index=True).drop_duplicates(); attr["file_state"] = st
    if not parts: raise ValueError(f"No valid rows >= {C.START_YEAR} for {st}; check mapped columns/units")
    out = pd.concat(parts)
    note(f"{st} data range: {out.month.min().date()} -> {out.month.max().date()} | stations in file: {len(raw)}")
    register(f"Groundwater manual monthly - {st}", path, "LOADED", path, rows=int(raw.rows_raw.sum()), detail=f"mapping {mapped}; attributes {attrs}")
    return out, raw, attr


def date_range_of(path):
    cols = read_head(path); m = detect(cols)
    if not m.get("date"): return pd.NaT, pd.NaT, 0
    mn, mx, n, parse = pd.NaT, pd.NaT, 0, None
    for ch in pd.read_csv(path, usecols=[m["date"]], chunksize=1_000_000, encoding=enc_of(path), low_memory=False):
        if parse is None: parse = date_parser(ch[m["date"]])
        d = parse(ch[m["date"]]); d = d[d <= pd.Timestamp.now()]; n += len(ch)
        if d.notna().any(): mn = d.min() if pd.isna(mn) else min(mn, d.min()); mx = d.max() if pd.isna(mx) else max(mx, d.max())
    return mn, mx, n


def newest_source(s_, urls):
    """NEW: download each candidate (resource file and datastore dump) and keep the one whose data reaches furthest."""
    best = None
    for j, u in enumerate(urls):
        try: p = dl([u], f"gw_{nz(s_)}_{j}.csv", f"Groundwater manual monthly - {s_} (candidate {j})")
        except Exception as e: note(f"{s_} candidate {j} failed: {str(e)[:120]}"); continue
        try: mn, mx, n = date_range_of(p)
        except Exception as e: note(f"{s_} candidate {j} unreadable: {str(e)[:120]}"); continue
        kind = "datastore dump" if "/datastore/dump/" in u else "resource file"
        note(f"{s_} candidate {j} ({kind}): {n:,} rows, dates {mn.date() if pd.notna(mn) else '-'} to {mx.date() if pd.notna(mx) else '-'}")
        register(f"Groundwater candidate - {s_}", u, "CHECKED", p, rows=n, detail=f"{kind}; dates {mn} to {mx}")
        if pd.notna(mx) and (best is None or mx > best[1] or (mx == best[1] and n > best[2])): best = (p, mx, n, u)
    if best is None: raise RuntimeError(f"no usable groundwater file for {s_}")
    note(f"{s_}: using {best[3][:110]} (data to {best[1].date()})")
    return best[0]


_SUFFIX = re.compile(r"([\s_\-.]+(deep|middle|mid|shallow|pz|piezo(meter)?|[dms]|i{1,3}|\d{1,2}))+$", re.I)


def nested_piezometers(att, sm, keys):
    """NEW: CGWB 'nested piezometers' (e.g. Sundran S / M / D) measure DIFFERENT aquifer depths at ONE point.
    Deep/middle ones read 60-90 m and are not the water table, and '_1' duplicates double-count a well.
    Rule: same state, same coordinates (4 dp) and same code after removing a D/M/S/deep/_1 suffix -> keep the
    shallowest (water-table) piezometer for tehsil values; the others stay in the registry, flagged."""
    a = att[att.key.isin(keys)].copy()
    if a.empty or "lat" not in a: return pd.Series(dtype=object)
    a["lat"], a["lon"] = num(a["lat"]), num(a["lon"])
    a = a.dropna(subset=["lat", "lon"]).drop_duplicates("key")
    a["base"] = a.station.astype(str).str.replace(_SUFFIX, "", regex=True).str.strip().str.upper()
    a["has_sfx"] = a.base != a.station.astype(str).str.strip().str.upper()
    a["pt"] = a["lat"].round(4).astype(str) + "," + a["lon"].round(4).astype(str)
    a["med"] = a.key.map(sm.groupby("station").value.median())
    out = {}
    for _, g in a.groupby(["state", "pt", "base"]):
        if len(g) < 2 or not g.has_sfx.any() or g.med.isna().all(): continue
        keep = g.med.idxmin()
        for i, r_ in g.iterrows():
            if i != keep: out[r_.key] = f"deeper piezometer / duplicate code at the same point as {g.loc[keep, 'station']} (median {r_.med:.1f} m vs {g.loc[keep, 'med']:.1f} m): not used in tehsil water-table values"
    return pd.Series(out, dtype=object)


# ------------------------------------ RUN ------------------------------------
def run(ctx):
    load_all(ctx); return build(ctx)


def load_all(ctx):
    """Downloads + loads every selected file ONCE (all states)."""
    SRC = sources()
    keep = None if C.STATES == ["ALL"] else {nz(STATE_ALIASES.get(s.lower(), s)) for s in C.STATES}
    P, RAW, ATT, PATHS = [], [], [], []
    for i, it in enumerate(SRC):
        lab, s_ = it["label"], it["state"]
        try:
            p_ = dl([u for u in it["urls"] if u], f"gw_{i:03d}_{nz(lab)[:40]}.csv", f"Groundwater manual - {lab}")
            pre = "CGWB-" if it.get("national") else ""
            o, r, a = load(p_, s_, keep=keep if it.get("national") else None, prefix=pre)
            P.append(o); RAW.append(r); ATT.append(a); PATHS.append((s_ or "Unknown", p_, keep if it.get("national") else None, pre, set(r.state.unique())))
        except Exception as e:
            note(f"GW file SKIPPED {lab}: {str(e)[:300]}"); register(f"Groundwater manual - {lab}", it["urls"][0], "SKIPPED", detail=e)
    if not P: raise RuntimeError("No groundwater file loaded (see source register / log)")
    sm = pd.concat(P, ignore_index=True)
    sm["station"] = sm.state + "|" + sm.station
    raw = pd.concat(RAW, ignore_index=True)
    for c in ("first_obs", "last_obs", "last_value"):
        if c not in raw: raw[c] = pd.NaT if c != "last_value" else np.nan
    cnt = [c for c in ("rows_raw", "rows_valid", "rows_negative", "rows_out_of_range", "rows_future", "rows_bad_date", "n_obs") if c in raw]
    raw = raw.sort_values("last_obs").groupby(["state", "station"]).agg(**{c: (c, "sum") for c in cnt}, first_obs=("first_obs", "min"), last_obs=("last_obs", "max"),
                                                                        last_value=("last_value", "last"), file_state=("file_state", "first")).reset_index()
    raw["key"] = raw.state + "|" + raw.station
    note(f"Groundwater files loaded: {len(P)} | states in data: {sorted(sm.state.unique())}")
    att = pd.concat(ATT, ignore_index=True); att["key"] = att.state + "|" + att.station
    ctx.update(sm=sm, raw=raw, att=att, SRC=SRC, gw_paths=PATHS)
    return ctx


def build(ctx):
    """Tables for the stations in ctx (one state, or everything)."""
    sm, raw, att, SRC, PATHS = ctx["sm"], ctx["raw"], ctx["att"], ctx["SRC"], ctx["gw_paths"]

    # ------------- A2. GEOGRAPHIC UNIT: tehsil -> else block -> else district --------
    meta0 = sm.drop_duplicates("station").set_index("station")[GEO].copy()
    meta0["unit"] = meta0.tehsil.where(meta0.tehsil != "", meta0.block.where(meta0.block != "", meta0.district))
    meta0["unit_level"] = np.where(meta0.tehsil != "", "tehsil", np.where(meta0.block != "", "block", "district"))
    note(f"Stations with data >= {C.START_YEAR}: {len(meta0)} | by unit level: {meta0.unit_level.value_counts().to_dict()}")
    meta = meta0[K][meta0.unit != ""]
    if len(meta) < len(meta0): note(f"{len(meta0) - len(meta)} stations have no tehsil/block/district name: kept in the registry, excluded from unit tables")
    nested = nested_piezometers(att, sm, meta.index)
    if len(nested):
        meta = meta.drop(index=nested.index, errors="ignore")
        note(f"{len(nested)} deeper nested piezometers / duplicate codes excluded from tehsil water-table values (kept in registry, column excluded_from_tehsil_value)")
    ctx["nested"] = nested
    spm = sm[sm.station.isin(meta.index)].groupby(["station", "month"]).value.mean().unstack("month")
    spm = spm.reindex(columns=pd.date_range(spm.columns.min(), spm.columns.max(), freq="MS")); spm.columns.name = "month"
    spm_all = sm.groupby(["station", "month"]).value.mean().unstack("month")        # NEW: incl. unassigned stations (registry)
    spm_all = spm_all.reindex(columns=spm.columns)

    # --------- A3. LATEST USABLE MONTH L ---------
    cnt = spm.notna().sum()
    L = cnt[cnt >= C.LATEST_MIN_FRAC * cnt.rolling(12, min_periods=3).median().shift(1)].index.max()
    note(f"Latest usable month: {lbl(L)} | stations reporting: {int(cnt[L])}")

    def tmed(s):
        return s.dropna().rename("v").to_frame().join(meta).groupby(K).v.agg(median="median", count="count")

    def paired(lag, n):
        out = []
        for i in range(n - 1, -1, -1):
            m = L - pd.DateOffset(months=i); p = m - pd.DateOffset(months=lag)
            if m not in spm.columns or p not in spm.columns: continue
            d = pd.DataFrame({"cur": spm[m], "prev": spm[p]}).dropna()
            if d.empty: continue
            d["chg"] = d.cur - d.prev
            g = d.join(meta).groupby(K).agg(current_m=("cur", "median"), previous_m=("prev", "median"), change_m=("chg", "median"), n_pairs=("chg", "count")).reset_index()
            g.insert(len(K), "month", lbl(m)); out.append(g)
        return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=K + ["month", "current_m", "previous_m", "change_m", "n_pairs"])

    # ---------------------------- A4. 3.1 MONTH x YEAR ------------------------
    long = spm.stack().rename("v").reset_index().join(meta, on="station")
    tm = long.groupby(K + ["month"]).v.agg(depth_med_m="median", depth_min_m="min", depth_max_m="max", n_stations="count").reset_index()
    tm["year"], tm["mon"] = tm.month.dt.year, tm.month.dt.month
    w = tm.pivot_table(index=K + ["mon"], columns="year", values="depth_med_m").reset_index()
    w.insert(len(K), "month", w.pop("mon").map(lambda i: calendar.month_abbr[i])); w.columns = [str(c) for c in w.columns]

    # ------------------------- A5. 3.2 MoM and monthly YoY (+ RAG) --------------------------------
    mom = paired(1, C.MOM_MONTHS)
    mom["pct_change"] = np.where(mom.previous_m > 0, mom.change_m / mom.previous_m * 100, np.nan)
    mom["interpretation"] = np.select([mom.change_m > 0.05, mom.change_m < -0.05], ["Deeper", "Shallower"], "No change")
    yoy = paired(12, 12)
    yoy["rag_yoy"] = np.select([yoy.change_m < -C.YOY_BAND_M, yoy.change_m > C.YOY_BAND_M], ["Green", "Red"], "Amber")

    # ----------------- A6. 3.3 YTD (FIX: January no longer stops the run) --------
    Lp = L - pd.DateOffset(months=1); cm = Lp.month
    if Lp.year == L.year:
        parts = []
        for y_ in range(C.START_YEAR, L.year + 1):
            blk = spm[[c for c in spm.columns if c.year == y_ and c.month <= cm]]
            ok = blk.notna().sum(axis=1) >= max(1, int(np.ceil(cm * C.MIN_MONTH_FRAC)))
            parts.append(tmed(blk.mean(axis=1).where(ok)).rename(columns={"median": f"YTD_{y_}_mean_m", "count": f"n_{y_}"}))
            cut = pd.Timestamp(y_, cm, 1)
            if cut in spm.columns: parts.append(tmed(spm[cut]).rename(columns={"median": f"{cut:%b}_{y_}_reading_m"})[[f"{cut:%b}_{y_}_reading_m"]])
        ytd = pd.concat(parts, axis=1).reset_index()
    else:
        cm = 0; ytd = pd.DataFrame({"note": [f"Latest month is {lbl(L)} (January): no completed year-to-date window yet"]})
        note("YTD skipped: latest month is January")

    # -------- A7. STATUS ---
    mm = tm.copy(); mm["moy"] = mm.month.dt.month
    mm["anom"] = mm.depth_med_m - mm.groupby(K + ["moy"]).depth_med_m.transform("mean")

    def slope(g):
        if len(g) < 24: return np.nan
        return np.polyfit((g.month.dt.year + (g.month.dt.month - 1) / 12).values, g.anom.values, 1)[0]
    trend = pd.Series({k: slope(g) for k, g in mm.groupby(K)}, name="trend_m_per_yr", dtype=float)
    trend.index = pd.MultiIndex.from_tuples(trend.index, names=K) if len(trend) else pd.MultiIndex.from_tuples([], names=K)
    # NEW: per-station Sen's slope + Mann-Kendall (same wells, no composition bias); unit = median of station slopes
    stt = station_trends(spm, C.MIN_TREND_OBS, C.MIN_TREND_YEARS, C.TREND_P)
    utr = unit_trends(stt, meta)
    lat = tmed(spm[L]).rename(columns={"median": "latest_depth_m", "count": "n_stations"})
    yl = yoy[yoy.month == lbl(L)].set_index(K)[["previous_m", "change_m", "n_pairs", "rag_yoy"]].rename(columns={"previous_m": "same_month_last_year_m", "change_m": "yoy_change_m"})
    st = lat.join(yl).join(trend.rename("trend_unitmedian_m_per_yr")).join(utr).reset_index(); st["rag_yoy"] = st.rag_yoy.fillna("No data")
    st["trend_m_per_yr"] = st.trend_sen_m_per_yr.where(st.trend_sen_m_per_yr.notna(), st.trend_unitmedian_m_per_yr)
    st["trend_method"] = np.where(st.trend_sen_m_per_yr.notna(), "station Sen slope (median)", np.where(st.trend_m_per_yr.notna(), "unit median OLS (fallback)", ""))

    def level_class(x):
        if pd.isna(x): return "No data"
        return "Waterlogged/very shallow" if x < 2 else "Shallow" if x < 8 else "Moderate" if x < 15 else "Deep" if x < 30 else "Very deep"

    def trend_class(v):
        if pd.isna(v): return "Insufficient data"
        return "Rising" if v < -0.25 else "Stable" if v <= 0.25 else "Falling" if v <= 1 else "Falling fast"

    def overall(dp, v):
        if pd.isna(dp): return "No data"
        v = 0 if pd.isna(v) else v
        if dp > 30 or (dp > 15 and v > 1): return "Critical"
        if dp > 15 or v > 1: return "Low"
        if v > 0.25: return "Watch"
        return "Good" if dp <= 8 else "Stable"
    st["level_class"] = st.latest_depth_m.map(level_class); st["trend_class"] = st.trend_m_per_yr.map(trend_class)
    st["indicator"] = [overall(a, b) for a, b in zip(st.latest_depth_m, st.trend_m_per_yr)]
    st.insert(len(K), "latest_month", lbl(L))
    st = st.sort_values(by=["rag_yoy", "latest_depth_m"], key=lambda s: s.map({"Red": 0, "Amber": 1, "Green": 2, "No data": 3}) if s.name == "rag_yoy" else -s, ignore_index=True)

    sta = meta.copy(); sta["months_reported"] = spm.notna().sum(axis=1)
    sta["last_reading_month"] = spm.notna().loc[:, ::-1].idxmax(axis=1).where(sta.months_reported > 0).map(lambda t: lbl(t) if pd.notna(t) else "")
    sta["last_depth_m"] = spm.ffill(axis=1).iloc[:, -1]
    sta = sta.rename_axis("station").reset_index()

    ctx.update(meta0=meta0, meta=meta, spm=spm, spm_all=spm_all, L=L, tm=tm, w=w, mom=mom, yoy=yoy, ytd=ytd, cm=cm,
               trend=trend, st=st, sta=sta, stt=stt, K=K, GEO=GEO, detect=detect)
    return ctx
