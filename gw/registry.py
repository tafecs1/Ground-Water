"""NEW: master station registry, reporting-frequency profile, missing-data classes A-F, coverage reports, field-verification list.
Rules: missing is never zero, old readings are never shown as current, inactive (E) only from an official list."""
import os
import numpy as np, pandas as pd
from . import config as C
from .common import note, lbl, num

CLASS_TXT = {"A": "A - Current observation available", "A2": "A2 - Not scheduled in latest month (seasonal well, up to date)",
             "B": "B - Reporting delayed", "C": "C - Historical observations available, current missing",
             "D": "D - No usable historical observations", "E": "E - Inactive/discontinued (verified, official list)",
             "F": "F - Duplicate or invalid station record"}


def _first(s):
    s = s[s.astype(str).str.strip().ne("") & s.notna()]
    return s.iloc[0] if len(s) else ""


def _hav_km(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def frequency_profile(spm_all, L):
    """Expected calendar months = months a station reported in >= 2 different years (its own schedule)."""
    cols = spm_all.columns; obs = spm_all.notna()
    rows = []
    for sid, r in obs.iterrows():
        mo = cols[r.values]
        if len(mo) == 0:
            rows.append((sid, 0, "", "No data since start year", np.nan, 0, 0, 0, False, 0, pd.NaT)); continue
        yrs_by_m = pd.Series(mo.year, index=mo.month).groupby(level=0).nunique()
        exp = sorted(yrs_by_m[yrs_by_m >= 2].index) if (mo.year.nunique() >= 2) else sorted(set(mo.month))
        if not exp: exp = sorted(set(mo.month))
        freq = "Monthly" if len(exp) >= 10 else "Seasonal / quarterly" if len(exp) >= 3 else "Irregular / sparse"
        rng = pd.date_range(max(mo.min(), cols.min()), L, freq="MS")
        due = rng[rng.month.isin(exp)]
        got = set(mo[mo <= L])
        n_due = len(due); n_got = sum(1 for d in due if d in got)
        last = mo.max()
        missed_since_last = int(sum(1 for d in due if d > last))
        gaps = np.diff(np.sort(np.asarray(mo.year * 12 + mo.month)))
        rows.append((sid, len(mo), ",".join(str(m) for m in exp), freq, float(np.median(gaps)) if len(gaps) else np.nan,
                     n_due, n_got, max(n_due - n_got, 0), L.month in exp, missed_since_last, last))
    return pd.DataFrame(rows, columns=["key", "months_with_data_since_start", "expected_months", "reporting_frequency", "median_gap_months",
                                       "expected_readings", "expected_readings_received", "missing_expected_readings", "due_in_latest_month",
                                       "due_readings_missed_since_last", "last_obs_month_since_start"]).set_index("key")


def build(ctx):
    raw, att, meta0, spm_all, L = ctx["raw"], ctx["att"], ctx["meta0"], ctx["spm_all"], ctx["L"]
    # ---- attributes per station key
    a = att.copy()
    for c in ("lat", "lon"):
        a[c] = num(a[c]) if c in a else np.nan
    agg = {c: (c, _first) for c in a.columns if c not in ("key", "state", "station", "lat", "lon", "file_state")}
    A = a.groupby("key").agg(**agg) if agg else pd.DataFrame(index=a.key.unique())
    xy = a.dropna(subset=["lat", "lon"])
    xy = xy[xy.lat.between(*C.INDIA_BOX["lat"]) & xy.lon.between(*C.INDIA_BOX["lon"])]
    g = xy.groupby("key")
    A["latitude"], A["longitude"] = g.lat.median(), g.lon.median()
    A["n_coordinate_pairs"] = g.apply(lambda d: d[["lat", "lon"]].round(4).drop_duplicates().shape[0]) if len(xy) else 0
    A["coord_spread_km"] = (_hav_km(g.lat.min(), g.lon.min(), g.lat.max(), g.lon.max())).round(2) if len(xy) else np.nan
    if "station_name" in a: A["n_station_names"] = a[a.station_name.astype(str).str.strip().ne("")].groupby("key").station_name.apply(lambda s: s.astype(str).str.upper().str.strip().nunique())
    if "district" in a: A["n_district_names"] = a[a.district.astype(str).ne("")].groupby("key").district.nunique()
    any_xy = a.groupby("key").apply(lambda d: d.lat.notna().any())
    A["coordinate_status"] = np.where(A.latitude.notna(), "Valid", np.where(any_xy.reindex(A.index).fillna(False), "Outside India / invalid", "Missing"))
    r5 = A.dropna(subset=["latitude"])[["latitude", "longitude"]].round(5).astype(str).agg(",".join, axis=1)
    A["shares_coords_with_other_station"] = r5.map(r5.value_counts()).reindex(A.index).fillna(0).astype(int) > 1

    R = raw.set_index("key").join(A, how="left")
    # ---- unit (same rule as analysis tables)
    R = R.join(meta0[["unit", "unit_level"]], how="left")
    for c in ("district", "tehsil", "block"):
        if c not in R: R[c] = ""
        R[c] = R[c].fillna("").astype(str)
    R["unit"] = R.unit.fillna(R.tehsil.where(R.tehsil != "", R.block.where(R.block != "", R.district)))
    R["unit_level"] = R.unit_level.fillna(pd.Series(np.where(R.tehsil != "", "tehsil", np.where(R.block != "", "block", np.where(R.district != "", "district", "none"))), index=R.index))
    R["unit"] = R.unit.replace("", "Unassigned (no admin name in source)")
    # ---- frequency + classes
    F = frequency_profile(spm_all, L)
    R = R.join(F, how="left")
    R["has_obs_in_latest_month"] = (R.last_obs_month_since_start >= L).astype(bool)
    R["months_since_last_obs"] = ((L.year - R.last_obs.dt.year) * 12 + (L.month - R.last_obs.dt.month))
    inactive = set()
    if os.path.exists(C.VERIFIED_INACTIVE_FILE):
        v = pd.read_csv(C.VERIFIED_INACTIVE_FILE, dtype=str)
        if {"state", "station_code"} <= set(v.columns): inactive = set(v.state.str.title() + "|" + v.station_code.str.strip())
        note(f"Verified-inactive list loaded: {len(inactive)} stations")
    dup = (R.coord_spread_km.fillna(0) > C.DUP_SPREAD_KM) | (R.get("n_district_names", pd.Series(0, index=R.index)).fillna(0) > 1)
    nobs = R.n_obs.fillna(0)
    cls = np.select([dup, R.index.isin(inactive), nobs == 0, R.has_obs_in_latest_month,
                     (~R.due_in_latest_month.astype("boolean").fillna(False).astype(bool)) & (R.due_readings_missed_since_last.fillna(0) == 0) & R.last_obs_month_since_start.notna(),
                     R.months_since_last_obs.fillna(999) <= C.DELAY_MONTHS],
                    ["F", "E", "D", "A", "A2", "B"], "C")
    R["class_code"] = cls; R["missing_data_class"] = R.class_code.map(CLASS_TXT)
    R["reporting_delayed"] = R.class_code == "B"
    R["activity_status"] = np.select([R.class_code == "E", R.months_since_last_obs.fillna(999) <= 12],
                                     ["Inactive (verified)", "Active (reported in last 12 months)"], "No report in last 12 months (status NOT verified)")
    R["data_completeness_pct"] = (100 * R.expected_readings_received / R.expected_readings.replace(0, np.nan)).round(1)
    why = pd.Series("", index=R.index)
    for cond, t in [(R.class_code == "F", "conflicting duplicate record"), (R.class_code == "C", "no reading for > 12 months"),
                    ((R.class_code == "B") & (R.due_readings_missed_since_last >= 2), "missed >= 2 scheduled readings"),
                    (R.coordinate_status != "Valid", "coordinates missing/invalid"), (R.shares_coords_with_other_station, "same coordinates as another station code"),
                    (R.get("n_station_names", pd.Series(0, index=R.index)).fillna(0) > 1, "several station names for one code"),
                    (R.rows_out_of_range.fillna(0) + R.rows_negative.fillna(0) > 0, "readings outside 0-300 m")]:
        why = why + np.where(cond, t + "; ", "")
    R["field_verification_reason"] = why.str.rstrip("; ")
    nest = ctx.get("nested", pd.Series(dtype=object))
    R["excluded_from_tehsil_value"] = R.index.map(lambda k: nest.get(k, "")) if len(nest) else ""
    R["needs_field_verification"] = R.field_verification_reason != ""
    R["latest_actual_value_m_bgl"] = R.last_value
    R["latest_actual_obs_date"] = R.last_obs.dt.date
    R["first_obs_date"] = R.first_obs.dt.date
    R["latest_usable_month"] = lbl(L)
    R = R.reset_index().rename(columns={"index": "key", "station": "station_code"})
    order = ["key", "state", "district", "tehsil", "block", "unit", "unit_level", "station_code", "station_name", "village", "agency", "latitude", "longitude",
             "coordinate_status", "well_type", "well_use", "well_depth", "aquifer_type", "major_aquifer", "unit_of_measure",
             "first_obs_date", "latest_actual_obs_date", "latest_actual_value_m_bgl", "n_obs", "months_with_data_since_start", "reporting_frequency",
             "expected_months", "expected_readings", "expected_readings_received", "missing_expected_readings", "data_completeness_pct",
             "due_in_latest_month", "months_since_last_obs", "class_code", "missing_data_class", "reporting_delayed", "activity_status",
             "needs_field_verification", "field_verification_reason", "excluded_from_tehsil_value", "n_coordinate_pairs", "coord_spread_km", "n_station_names",
             "shares_coords_with_other_station", "rows_raw", "rows_valid", "rows_negative", "rows_out_of_range", "rows_future", "rows_bad_date", "latest_usable_month", "file_state"]
    R = R[[c for c in order if c in R.columns]]

    ctx.update(registry=R, **summarize(R, lbl(L)))
    c = R.class_code.value_counts(); note("Registry: " + "; ".join(f"{k_}={int(c.get(k_, 0))}" for k_ in CLASS_TXT) + f" (total {len(R)})")
    return ctx


def summarize(R, Llbl):
    """Coverage summary, district/tehsil coverage and field list from a registry (one state or all India)."""
    n = len(R); c = R.class_code.value_counts()
    valid = ((R.coordinate_status == "Valid") & (R.n_obs.fillna(0) > 0) & (R.class_code != "F")).sum()
    summ = pd.DataFrame([
        ("Total identified stations (registry)", n), ("Valid stations (valid coordinates, >=1 valid reading, not duplicate)", int(valid)),
        ("Stations with historical observations (any year)", int((R.n_obs.fillna(0) > 0).sum())),
        (f"Stations with observations since {C.START_YEAR}", int((R.months_with_data_since_start.fillna(0) > 0).sum())),
        (f"A  - actual observation in latest usable month ({Llbl}) or later", int(c.get("A", 0))),
        ("A2 - not scheduled in latest month, up to date (seasonal wells)", int(c.get("A2", 0))),
        ("B  - reporting delayed (missed a scheduled reading, last <= 12 months)", int(c.get("B", 0))),
        ("C  - historical only (no reading for > 12 months)", int(c.get("C", 0))),
        ("D  - no usable observations", int(c.get("D", 0))),
        ("E  - verified inactive (official list only)", int(c.get("E", 0))),
        ("F  - duplicate or invalid record", int(c.get("F", 0))),
        ("Stations needing field verification", int(R.needs_field_verification.sum())),
        ("Monthly-schedule wells", int((R.reporting_frequency == "Monthly").sum())),
        ("Seasonal/quarterly-schedule wells", int((R.reporting_frequency == "Seasonal / quarterly").sum()))], columns=["Measure", "Stations"])
    summ["Note"] = ""
    summ.loc[summ.Measure.str.startswith("A  -"), "Note"] = "Only these stations have a genuine current reading. Nothing is filled in."
    summ.loc[summ.Measure.str.startswith("A2"), "Note"] = "Absent in the latest month by schedule, not by failure (judged from each well's own history)."
    summ.loc[summ.Measure.str.startswith("E"), "Note"] = f"Only from {C.VERIFIED_INACTIVE_FILE} (state, station_code). Missing data alone never marks a well inactive."

    def by(keys):
        t = R.pivot_table(index=keys, columns="class_code", values="key", aggfunc="count", fill_value=0)
        for k_ in CLASS_TXT:
            if k_ not in t: t[k_] = 0
        t = t[list(CLASS_TXT)]; t.columns = [f"class_{k_}" for k_ in t.columns]
        t.insert(0, "stations", t.sum(axis=1))
        t["pct_current_A"] = (100 * t.class_A / t.stations).round(1)
        t["pct_up_to_date_A_A2"] = (100 * (t.class_A + t.class_A2) / t.stations).round(1)
        t["needs_field_verification"] = R.groupby(keys).needs_field_verification.sum()
        return t.reset_index()
    return dict(cov_summary=summ, cov_district=by(["state", "district"]), cov_unit=by(["state", "district", "unit"]),
               field_list=R[R.needs_field_verification][["key", "state", "district", "unit", "station_code", "station_name", "latitude", "longitude",
                                                         "missing_data_class", "latest_actual_obs_date", "field_verification_reason"]],
               coords=R[R.coordinate_status == "Valid"][["key", "latitude", "longitude"]].rename(columns={"latitude": "lat", "longitude": "lon"}))
