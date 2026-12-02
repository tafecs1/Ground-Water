"""NEW: dashboard-feed tabs (Looker Studio), actual-vs-estimated-vs-predicted report, Excel workbook, GeoJSON, charts,
data-transformation documentation and the dataset source register."""
import os, json, re
import numpy as np, pandas as pd
from . import config as C
from .common import note, nz, lbl, SOURCES, LOG, TODAY


def geo_key(df, unit="unit"):
    return df.state.map(nz) + "|" + df.district.map(nz) + "|" + df[unit].map(nz)


def dashboard_tabs(ctx, book):
    st, reg = ctx["st"], ctx["registry"]
    d1 = st[["state", "district", "unit", "unit_level", "latest_month", "latest_depth_m", "n_stations", "same_month_last_year_m", "yoy_change_m", "n_pairs",
             "rag_yoy", "trend_m_per_yr", "trend_method", "n_trend_stations", "share_sig_falling", "trend_class", "level_class", "indicator"]].copy()
    W = ctx.get("B_warn")
    if W is not None:
        d1 = d1.merge(W[["state", "district", "unit", "warning", "gw_class", "gw_tier_name", "gw_rag", "gw_signal_month", "red_flags", "amber_flags", "red_drivers"] +
                        [c for c in ("rain_rag", "rain_dev_pct", "reservoir_rag", "cgwb_category", "veg_rag", "moisture_rag", "chirps_rag") if c in W]],
                      on=["state", "district", "unit"], how="left")
    O = ctx.get("out_rank")
    if O is not None:
        d1 = d1.merge(O[["state", "district", "unit", "rank", "current_groundwater_status", "score_now", "risk_next_1m", "risk_next_2m", "risk_next_3m", "score_next_3m",
                         "data_confidence", "evidence_coverage_pct", "main_reasons", "worsening_likelihood", "monitoring_action"]], on=["state", "district", "unit"], how="left")
    cu = ctx["cov_unit"].rename(columns={"stations": "registry_stations"})
    d1 = d1.merge(cu[["state", "district", "unit", "registry_stations", "class_A", "class_A2", "class_B", "class_C", "pct_current_A", "needs_field_verification"]],
                  on=["state", "district", "unit"], how="left")
    xy = reg.dropna(subset=["latitude"]).groupby(["state", "district", "unit"])[["latitude", "longitude"]].mean().round(4).reset_index()
    d1 = d1.merge(xy, on=["state", "district", "unit"], how="left")
    d1.insert(0, "geo_key", geo_key(d1)); d1["state_key"], d1["district_key"] = d1.state.map(nz), d1.district.map(nz)
    lm = pd.to_datetime(d1.latest_month, format="%b %Y", errors="coerce")
    d1["data_age_months"] = (TODAY.year - lm.dt.year) * 12 + (TODAY.month - lm.dt.month)
    d1["data_currency"] = np.select([d1.data_age_months <= 3, d1.data_age_months <= 12], ["CURRENT (<=3 months old)", "LAGGED (4-12 months old)"],
                                    "STALE (>12 months old: history only, not current status)")
    d1["run_date"] = str(TODAY.date())
    d2 = ctx["tm"].copy(); d2.insert(0, "geo_key", geo_key(d2)); d2["month"] = d2.month.dt.strftime("%Y-%m-%d")
    d2 = d2[["geo_key", "state", "district", "unit", "month", "depth_med_m", "n_stations"]]   # compact: fits all-India in the Sheet
    d3 = reg[["key", "state", "district", "unit", "station_code", "station_name", "latitude", "longitude", "reporting_frequency", "class_code", "missing_data_class",
              "latest_actual_obs_date", "latest_actual_value_m_bgl", "data_completeness_pct", "activity_status", "needs_field_verification", "field_verification_reason"]].copy()
    d3.insert(0, "geo_key", geo_key(d3))
    stt = ctx.get("stt")
    if stt is not None and len(stt): d3 = d3.merge(stt[["sen_slope_m_per_yr", "mk_p", "station_trend"]], left_on="key", right_index=True, how="left")
    book.put("D1_Tehsil_Latest", d1, colour=["rag_yoy", "indicator", "warning", "risk_next_3m", "current_groundwater_status"])
    book.put("D2_Tehsil_Month", d2)
    book.put("D3_Stations", d3)
    book.put("D4_District_Coverage", ctx["cov_district"])
    return d1, d3


def actual_vs_estimated(ctx, book):
    st = ctx["st"]
    t = st[["state", "district", "unit", "latest_month", "latest_depth_m", "n_stations"]].rename(columns={"latest_depth_m": "ACTUAL_latest_depth_m", "n_stations": "actual_stations", "latest_month": "actual_month"})
    t["actual_type"] = "OBSERVED (median of measured wells)"
    G = ctx.get("G_tiers")
    if G is not None:
        e = G[G.gw_class == "ESTIMATED"][["state", "district", "unit", "gw_depth_m", "gw_low_yoy", "gw_high_yoy", "gw_signal_month", "gw_tier_name"]].rename(
            columns={"gw_depth_m": "ESTIMATE_depth_m", "gw_signal_month": "estimate_month", "gw_tier_name": "estimate_method"})
        t = t.merge(e, on=["state", "district", "unit"], how="outer")
    FC = ctx.get("FC")
    if FC is not None and "depth_hat" in FC:
        for h in (1, 2, 3):
            f = FC[FC.horizon_months == h].rename(columns={"taluk": "unit"}) if "taluk" in FC else FC[FC.horizon_months == h]
            t = t.merge(f[["state", "district", "unit", "depth_hat", "target_month", "usable"]].rename(
                columns={"depth_hat": f"PREDICTED_{h}m_depth_m", "target_month": f"predicted_{h}m_month", "usable": f"predicted_{h}m_usable"}), on=["state", "district", "unit"], how="left")
    t["rule"] = "ACTUAL, ESTIMATE and PREDICTED are separate columns and are never mixed; blank = not available"
    for h in (6, 12): t[f"PREDICTED_{h}m"] = "Insufficient data (no validated model at this horizon)"
    book.put("19b_Actual_vs_Estimate_vs_Prediction", t)


def readme(ctx, book):
    L = ctx["L"]; cs = ctx["cov_summary"]
    rows = [("Purpose", "India groundwater watch at tehsil level (screening, not an official declaration)"),
            ("Run date", str(TODAY.date())), ("States", ", ".join(sorted(ctx["st"].state.unique()))), ("Groundwater files used", len(ctx["SRC"])),
            ("Groundwater source", "National Water Data Portal (NWIC, Ministry of Jal Shakti) 'Ground Water Level Manual Monthly'"),
            ("Groundwater period", f"{C.START_YEAR} to {lbl(ctx['spm'].columns.max())}"),
            ("Latest usable month", ctx.get("L_label") or lbl(L)),
            ("Units", "Depth to water in m below ground level (higher = deeper = worse); rainfall mm; reservoir % / m"),
            ("Stations (registry)", int(cs.Stations.iloc[0])), ("Stations with a current actual reading", int(cs.Stations.iloc[4])),
            ("Not included", "Water supply / demand (no open all-India government tehsil-level source)"),
            ("Rules", "Missing data is never filled with zero; old readings never shown as current; estimates and predictions in separate columns"),
            ("Where to read the rules", "0a_Definitions, 0d_Definitions_Fallback, 0e_Definitions_Analytics, 98_Transformations, 99_Source_Register, 9_Run_Log"),
            ("Dashboard tabs", "D1_Tehsil_Latest (one row per tehsil), D2_Tehsil_Month (time series), D3_Stations (map), D4_District_Coverage")]
    book.put("README", pd.DataFrame(rows, columns=["Item", "Detail"]))
    DEFS = [
        ("1 Basic terms", "m bgl", "Metres below ground level = depth to the water table. Bigger number = deeper water = worse.", "Unit: metres"),
        ("1 Basic terms", "Unit", "Area rated: tehsil; if no tehsil then block; if no block then district (column unit_level).", ""),
        ("1 Basic terms", "Median", "Middle value, so one faulty well cannot distort a tehsil.", ""),
        ("1 Basic terms", "MoM / YoY", "Change vs last month / same month last year, each well compared with ITSELF. Positive = deeper = worse.", ""),
        ("1 Basic terms", "YTD", "January to the previous completed month, same window every year. Depth is averaged, never summed.", ""),
        ("2 Groundwater logic", "Clean the data", "Readings from the start year; depths outside 0-300 m excluded (counted in 21_DQ_Summary); duplicates averaged per station-month. Nothing is estimated or filled in.", f"Year >= {C.START_YEAR}"),
        ("2 Groundwater logic", "Latest usable month", "Latest month in which enough stations reported.", f">= {C.LATEST_MIN_FRAC:.0%} of usual count; now {lbl(L)}"),
        ("2 Groundwater logic", "YoY colour", "Green = shallower than last year; Amber = within band; Red = deeper.", f"+/-{C.YOY_BAND_M} m"),
        ("2 Groundwater logic", "Trend (m per year)", "Median of the tehsil's wells' Sen slopes (deseasonalised); falls back to the old unit-median line fit where no well qualifies (column trend_method).", "Rising < -0.25; Stable to +0.25; Falling to +1; Falling fast > +1"),
        ("2 Groundwater logic", "Indicator", "Critical: depth > 30 m, or > 15 m with trend > +1 m/yr. Low: depth > 15 m or trend > +1. Watch: trend > +0.25. Good: depth <= 8 m. Stable: else.", "Own heuristic, not a CGWB category"),
        ("3 Coverage", "Missing-data classes", "A current | A2 not scheduled this month (seasonal well, up to date) | B delayed | C historical only | D no usable data | E verified inactive (official list only) | F duplicate/invalid.", "Sheets 40-44"),
        ("3 Coverage", "Reporting frequency", "Each well's schedule is learned from its own history (calendar months it reported in >= 2 years). Missing readings are counted only against that schedule.", ""),
        ("4 Other indicators", "Rainfall deviation", "(actual - normal) / normal x 100, monthly, district. A month needs >= 80% of days with data. Normal is summed only on days with an actual value.", "IMD: Normal -19..+19%, Deficient -20..-59%, Large deficient <= -60%"),
        ("4 Other indicators", "Reservoir", "Storage mode: % of live capacity vs same-period median. Level mode: current level percentile vs the same time of year in earlier years (needs >= 3 years).", "Level: Red < 10th pct, Amber < 33rd"),
        ("4 Other indicators", "Extraction stage", "Annual extraction / extractable resource x 100 (latest CGWB assessment).", "Safe <= 70; Semi-critical 70-90; Critical 90-100; Over-exploited > 100"),
        ("5 Satellite", "NDVI / NDMI", "Sentinel-2 cropland pixels (ESA WorldCover class 40) within 1.5 km of wells, window ending at the latest groundwater month.", ""),
        ("6 Limits", "Level is not storage", "Water-level change is not storage change, extraction or recharge; those need aquifer properties.", ""),
        ("6 Limits", "Not covered", "Water supply and demand.", "")]
    book.put("0a_Definitions", pd.DataFrame(DEFS, columns=["Section", "Term / rule", "Definition (plain language)", "Threshold / value"]))


TRANSFORMS = [
    ("1 Download", "Raw CSVs downloaded unchanged to data/raw (cached up to GW_CACHE_DAYS days). HTML error pages rejected."),
    ("2 Column mapping", "Columns auto-detected (or forced by GW_COLMAP), then validated: dates parse, values numeric and plausible depths, lat/lon in India, station repeats over time."),
    ("3 Dates", "Day-first vs month-first decided once per file from a sample, then applied to every row."),
    ("4 Validity", f"Row valid if date parses, is not in the future, and value is within {C.MIN_VAL}-{C.MAX_VAL} m. Invalid rows are counted per station (registry rows_* columns), never silently dropped from the record."),
    ("5 Station key", "state|station_code. Blank state in the file is filled with the dataset's state."),
    ("6 Monthly series", f"Valid readings from {C.START_YEAR} averaged per station per calendar month (repeated readings in a month are kept as an average, not deleted)."),
    ("7 Units", "Tehsil, else block, else district from the file's own attributes. Not validated against boundary polygons."),
    ("8 Aggregation", "Unit value = median of its stations. Changes are computed per station first (same well), then the median taken."),
    ("9 Trend", "Station Sen slope on deseasonalised series + Mann-Kendall p-value; unit trend = median of station slopes."),
    ("10 Estimates", "Seasonal-baseline and rainfall-model values are labelled ESTIMATED, kept in separate columns, can never trigger Red."),
    ("11 Forecast", "1-3 month seasonal-change forecast (labelled MODEL PREDICTION), back-tested with time-based splits vs a persistence baseline. 6/12-month: Insufficient data."),
    ("12 Outputs", "out/tabs/*.csv (every sheet tab), out/observations_station_month.csv.gz, out/station_registry.csv, out/*.geojson, out/Groundwater_Workbook.xlsx, out/charts/*.png, out/reports/*.md")]


def files(ctx, book):
    os.makedirs(C.OUT_DIR, exist_ok=True)
    book.put("98_Transformations", pd.DataFrame(TRANSFORMS, columns=["Step", "What happens"]))
    book.put("99_Source_Register", pd.DataFrame(SOURCES) if SOURCES else pd.DataFrame({"note": ["no sources"]}))
    book.put("9_Run_Log", pd.DataFrame({"Run log": LOG}))
    sm = ctx["sm"].rename(columns={"value": "ACTUAL_value_m_bgl"}); sm["value_type"] = "OBSERVED (monthly mean of measured readings)"
    sm.to_csv(os.path.join(C.OUT_DIR, "observations_station_month.csv.gz"), index=False, compression="gzip")
    ctx["registry"].to_csv(os.path.join(C.OUT_DIR, "station_registry.csv"), index=False)
    # GeoJSON
    def gj(df, lat, lon, props, path):
        feats = []
        for r in df.dropna(subset=[lat, lon]).itertuples(index=False):
            d = r._asdict()
            feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [float(d[lon]), float(d[lat])]},
                          "properties": {p: (None if pd.isna(d[p]) else (d[p].item() if hasattr(d[p], "item") else str(d[p]) if not isinstance(d[p], (int, float, str, bool)) else d[p])) for p in props if p in d}})
        with open(path, "w") as f: json.dump({"type": "FeatureCollection", "features": feats}, f)
    reg = ctx["registry"]
    gj(reg, "latitude", "longitude", ["key", "state", "district", "unit", "station_code", "station_name", "class_code", "reporting_frequency", "latest_actual_obs_date", "latest_actual_value_m_bgl"],
       os.path.join(C.OUT_DIR, "stations.geojson"))
    d1 = book.tabs.get("D1_Tehsil_Latest", (None,))[0]
    if d1 is not None:
        gj(d1, "latitude", "longitude", [c for c in d1.columns if c not in ("latitude", "longitude")], os.path.join(C.OUT_DIR, "tehsil_risk_points.geojson"))
    # Excel workbook (one worksheet per tab; very large tabs are left to CSV)
    try:
        xp = os.path.join(C.OUT_DIR, "Groundwater_Workbook.xlsx"); used = set()
        with pd.ExcelWriter(xp, engine="openpyxl") as xw:
            for name, (df, _) in book.tabs.items():
                if len(df) > 1_000_000: continue
                sn = re.sub(r"[\[\]\*\?/\\:]", "_", name)[:31]
                while sn in used: sn = sn[:29] + str(len(used) % 100)
                used.add(sn); df.to_excel(xw, sheet_name=sn, index=False)
    except Exception as e: note(f"Excel workbook skipped: {e}")
    charts(ctx)


def charts(ctx):
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except Exception as e: note(f"charts skipped: {e}"); return
    cd = os.path.join(C.OUT_DIR, "charts"); os.makedirs(cd, exist_ok=True)
    spm, meta = ctx["spm"], ctx["meta"]
    share = spm.notna().join(meta[["district"]]).groupby("district").mean() * 100
    share = share.loc[share.mean(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(max(8, share.shape[1] * .18), max(4, share.shape[0] * .22)))
    im = ax.imshow(share.values, aspect="auto", cmap="viridis", vmin=0, vmax=100)
    ax.set_yticks(range(len(share))); ax.set_yticklabels(share.index, fontsize=7)
    xt = list(range(0, share.shape[1], 3)); ax.set_xticks(xt); ax.set_xticklabels([share.columns[i].strftime("%b %y") for i in xt], rotation=90, fontsize=7)
    ax.set_title("Share of stations reporting (%) by district and month - missing-data heatmap"); fig.colorbar(im, ax=ax, shrink=.6)
    fig.tight_layout(); fig.savefig(os.path.join(cd, "missing_data_heatmap.png"), dpi=130); plt.close(fig)
    O = ctx.get("out_rank")
    if O is not None:
        order = ["CRITICAL", "RED", "AMBER", "GREEN", "UNASSESSED"]; cols = ["#a33", "#e06666", "#f1c232", "#6aa84f", "#999"]
        t = O.groupby(["district", "risk_next_3m"]).size().unstack(fill_value=0).reindex(columns=order, fill_value=0)
        t = t.loc[t[["CRITICAL", "RED"]].sum(axis=1).sort_values().index]
        fig, ax = plt.subplots(figsize=(9, max(4, len(t) * .25)))
        left = np.zeros(len(t))
        for c, col in zip(order, cols):
            ax.barh(t.index, t[c], left=left, color=col, label=c); left += t[c].values
        ax.set_xlabel("Tehsils"); ax.set_title("Groundwater risk (next 3 months, provisional) by district"); ax.legend(fontsize=7)
        ax.tick_params(axis="y", labelsize=7); fig.tight_layout(); fig.savefig(os.path.join(cd, "risk_by_district.png"), dpi=130); plt.close(fig)
    reg = ctx["registry"]
    c = reg.class_code.value_counts().reindex(["A", "A2", "B", "C", "D", "E", "F"], fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 3.5)); ax.bar(c.index, c.values, color="#4a7bb7")
    for i, v in enumerate(c.values): ax.text(i, v, str(v), ha="center", va="bottom", fontsize=8)
    ax.set_title("Station registry by missing-data class"); fig.tight_layout(); fig.savefig(os.path.join(cd, "registry_classes.png"), dpi=130); plt.close(fig)
