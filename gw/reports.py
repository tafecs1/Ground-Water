"""NEW: location intelligence + management reports built from the saved outputs (no re-download needed).
    python -m gw.reports --district "Coimbatore"
    python -m gw.reports --district "Coimbatore" --tehsil "Pollachi"
    python -m gw.reports --station "TN123456"
Every statement is labelled OBSERVED, ESTIMATE or FORECAST; missing information is listed, never guessed."""
import os, re, argparse
import numpy as np, pandas as pd
from . import config as C


def _load(out_dir=None):
    d = out_dir or C.OUT_DIR; t = os.path.join(d, "tabs")
    rd = lambda n: pd.read_csv(os.path.join(t, f"{n}.csv"), low_memory=False) if os.path.exists(os.path.join(t, f"{n}.csv")) else None
    return dict(d1=rd("D1_Tehsil_Latest"), d2=rd("D2_Tehsil_Month"), reg=pd.read_csv(os.path.join(d, "station_registry.csv"), dtype={"station_code": str}, low_memory=False),
                fc=rd("14_Forecast_1_3m"), bt=rd("29_BackTest_Summary"), rain=rd("6_Rain_District_Month"), st_trend=rd("13_Station_Trends"))


def _f(x, unit="", nd=2):
    return "not available" if x is None or (isinstance(x, float) and np.isnan(x)) or (isinstance(x, str) and not x) else (f"{x:.{nd}f}{unit}" if isinstance(x, (int, float, np.floating)) else f"{x}{unit}")


def _m(s, n): return s.astype(str).str.strip().str.lower() == str(n).strip().lower()


def _body(title, rows, reg, D, location_rows):
    """rows: D1 rows (one per tehsil) for this location; reg: registry rows."""
    L_ = rows.latest_month.iloc[0] if len(rows) else "n/a"
    nst = len(reg); cur = int((reg.class_code == "A").sum()); upd = int(reg.class_code.isin(["A", "A2"]).sum())
    med = lambda c: rows[c].median() if c in rows and rows[c].notna().any() else np.nan
    yoy, tr, dep = med("yoy_change_m"), med("trend_m_per_yr"), med("latest_depth_m")
    direction = "not assessable" if np.isnan(yoy) else ("deeper (declining)" if yoy > C.YOY_BAND_M else "shallower (improving)" if yoy < -C.YOY_BAND_M else "about the same")
    trend_txt = "Insufficient data" if np.isnan(tr) else ("falling (water table deepening)" if tr > .25 else "rising (recovering)" if tr < -.25 else "stable")
    rr = rows.get("rain_dev_pct", pd.Series(dtype=float)).median() if "rain_dev_pct" in rows else np.nan
    risk = rows.risk_next_3m.value_counts().to_dict() if "risk_next_3m" in rows else {}
    miss = []
    if cur < nst: miss.append(f"{nst - cur} of {nst} stations have no actual reading in {L_} ({int((reg.class_code == 'A2').sum())} of them are simply not scheduled that month).")
    if np.isnan(rr): miss.append("No matched rainfall deviation for this location.")
    if "cgwb_category" not in rows or rows.cgwb_category.isna().all(): miss.append("No CGWB extraction-stage category matched.")
    miss.append("No water supply/demand data (not available as an open government source).")
    fv = reg[reg.needs_field_verification]
    out = [f"# {title}", f"_Run outputs as of latest usable groundwater month **{L_}**. OBSERVED = measured; ESTIMATE = model fill; FORECAST = projection._", "",
           "## What is happening here?",
           f"- OBSERVED: median depth to water **{_f(dep, ' m bgl')}** in {L_} across {cur} reporting station(s) (of {nst} in the registry; {upd} up to date with their schedule).",
           f"- OBSERVED: compared with the same month last year the water table is **{direction}** (median same-well change {_f(yoy, ' m')}).",
           f"- OBSERVED trend: **{trend_txt}** ({_f(tr, ' m/yr')}, median of station Sen slopes).",
           f"- Rainfall (OBSERVED, district): deviation from normal {_f(rr, ' %', 0)}." if not np.isnan(rr) else "- Rainfall: not available for this location.",
           "", "## What is the statistical risk?",
           f"- Provisional risk class for the next 3 months (FORECAST/score, thresholds not yet validated): {risk or 'not assessed'}.",
           f"- Data confidence: {rows.data_confidence.value_counts().to_dict() if 'data_confidence' in rows else 'n/a'}.",
           "", "## Location table", location_rows, "", "## What information is missing?"] + [f"- {m}" for m in miss] + [
           "", "## What should the field team monitor?",
           f"- {len(fv)} station(s) need field verification: " + ("; ".join(f"{r.station_code} ({r.field_verification_reason})" for r in fv.head(15).itertuples()) or "none") + ("" if len(fv) <= 15 else " ..."),
           "- Check the next manual data release; prioritise wells in class B/C and tehsils with RED/CRITICAL risk.",
           "", "## What interventions could management consider?",
           "- Where risk is RED/CRITICAL with Medium/High confidence: field-verify, seek DWLR telemetry, review irrigation scheduling and water-intensive crop area with district agriculture/water offices.",
           "- Where data confidence is Low: add or restore monitoring before taking decisions.",
           "", "_This report does not claim water shortage: groundwater level is not supply. All thresholds are provisional._"]
    return "\n".join(out)


def _table(rows):
    cols = [c for c in ["unit", "latest_depth_m", "n_stations", "yoy_change_m", "rag_yoy", "trend_m_per_yr", "trend_class", "warning", "risk_next_3m", "data_confidence", "main_reasons"] if c in rows]
    if not len(rows): return "_no tehsil rows_"
    r = rows[cols].round(2).fillna("")
    return "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n" + "\n".join("| " + " | ".join(str(v) for v in row) + " |" for row in r.values.tolist())


def generate_district_report(district_name, D=None):
    D = D or _load(); rows = D["d1"][_m(D["d1"].district, district_name)]; reg = D["reg"][_m(D["reg"].district, district_name)]
    if not len(rows) and not len(reg): return f"# {district_name}\n\nInsufficient data: district not found in this run."
    return _body(f"District report: {district_name}", rows, reg, D, _table(rows))


def generate_tehsil_report(district_name, tehsil_name, D=None):
    D = D or _load(); d1 = D["d1"]
    rows = d1[_m(d1.district, district_name) & _m(d1.unit, tehsil_name)]
    reg = D["reg"][_m(D["reg"].district, district_name) & _m(D["reg"].unit, tehsil_name)]
    if not len(rows) and not len(reg): return f"# {tehsil_name}, {district_name}\n\nInsufficient data: tehsil not found in this run."
    txt = _body(f"Tehsil report: {tehsil_name} ({district_name})", rows, reg, D, _table(rows))
    fc = D.get("fc")
    if fc is not None and "taluk" in fc:
        f = fc[_m(fc.district, district_name) & _m(fc.taluk, tehsil_name)]
        if len(f):
            txt += "\n\n## FORECAST (model prediction, not a measurement)\n" + "\n".join(
                f"- {r.target_month}: depth {_f(r.depth_hat, ' m')} (YoY {_f(r.yoy_lo, '')} to {_f(r.yoy_hi, ' m')}, 25-75% range) - usable: {r.usable}" for r in f.itertuples())
    return txt


def generate_station_report(station_code, D=None):
    D = D or _load(); r = D["reg"][D["reg"].station_code.astype(str).str.strip() == str(station_code).strip()]
    if not len(r): return f"# Station {station_code}\n\nInsufficient data: station not in registry."
    x = r.iloc[0]
    lines = [f"# Station report: {x.station_code} {x.get('station_name', '')}", f"- Location: {x.state} > {x.district} > {x.unit} ({_f(x.latitude, '', 4)}, {_f(x.longitude, '', 4)}; coordinates {x.coordinate_status})",
             f"- OBSERVED latest actual reading: **{_f(x.latest_actual_value_m_bgl, ' m bgl')}** on {x.latest_actual_obs_date} (this is the last measurement, not necessarily current)",
             f"- First reading: {x.first_obs_date}; readings on record: {_f(x.n_obs, '', 0)}; schedule: {x.reporting_frequency} (months {x.expected_months})",
             f"- Completeness against its own schedule since {C.START_YEAR}: {_f(x.data_completeness_pct, ' %', 1)} ({_f(x.missing_expected_readings, '', 0)} scheduled readings missing)",
             f"- Status: **{x.missing_data_class}**; {x.activity_status}",
             f"- Field verification: {x.field_verification_reason if x.needs_field_verification else 'not flagged'}"]
    stt = D.get("st_trend")
    if stt is not None and "station" in stt:
        t = stt[stt.station == x.key]
        if len(t): t = t.iloc[0]; lines.append(f"- OBSERVED trend: {t.station_trend} (Sen slope {_f(t.sen_slope_m_per_yr, ' m/yr', 3)}, Mann-Kendall p={_f(t.mk_p, '', 3)})")
        else: lines.append("- Trend: Insufficient data (needs >= 12 readings over >= 3 years)")
    return "\n".join(lines)


def write_all(D=None):
    D = D or _load(); od = os.path.join(C.OUT_DIR, "reports"); os.makedirs(od, exist_ok=True)
    for d in sorted(D["d1"].district.dropna().unique()):
        with open(os.path.join(od, f"district_{re.sub(r'[^A-Za-z0-9]+', '_', d)}.md"), "w") as f: f.write(generate_district_report(d, D))
    return od


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--district"); ap.add_argument("--tehsil"); ap.add_argument("--station"); ap.add_argument("--out", default=None)
    a = ap.parse_args(); D = _load(a.out)
    if a.station: print(generate_station_report(a.station, D))
    elif a.district and a.tehsil: print(generate_tehsil_report(a.district, a.tehsil, D))
    elif a.district: print(generate_district_report(a.district, D))
    else: print("Wrote", write_all(D))
