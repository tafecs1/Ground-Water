"""Run: pytest -q   (offline; uses synthetic fixtures only)"""
import os, sys, json, subprocess
import numpy as np, pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def test_fallback_selftest():
    from gw.fallback import selftest
    assert (selftest()["Result"] == "PASS").all()


def test_rain_columns_from_user_file():
    from gw.supporting import rain_map
    m = rain_map(["state", "district", "date", "daily actual", "daily normal", "daily departure per", "daily category"])
    assert (m["state"], m["district"], m["date"], m["actual"], m["normal"]) == ("state", "district", "date", "daily actual", "daily normal")
    m2 = rain_map(["Date", "State_Name", "District_Name", "Actual", "Normal"])
    assert m2["actual"] == "Actual" and m2["district"] == "District_Name"


def test_reservoir_level_only_mapping():
    from gw.supporting import res_map
    m = res_map(["Date", "Reservoir Name", "State", "District", "Reservoir Level (m)", "FRL (m)"])
    assert m["name"] == "Reservoir Name" and m["level"] == "Reservoir Level (m)" and m["frl"] == "FRL (m)" and m["storage"] is None
    m = res_map(["date", "reservoir_name", "live_storage_bcm", "live_capacity_frl_bcm", "current_level_m"])
    assert m["storage"] == "live_storage_bcm" and m["capacity"] == "live_capacity_frl_bcm" and m["level"] == "current_level_m"


def test_value_never_well_depth():
    from gw.core import detect
    m = detect(["Station Code", "Depth of Well", "Total Depth", "Data Acquisition Time", "Water Level (m bgl)", "Latitude", "Longitude"])
    assert m["value"] == "Water Level (m bgl)" and m["date"] == "Data Acquisition Time"


def test_day_first_dates():
    from gw.common import date_parser
    s = pd.Series(["03-01-2025", "25-01-2025", "14-02-2025", "05-03-2025"])
    d = date_parser(s)(s)
    assert list(d.dt.month) == [1, 1, 2, 3]


def test_mixed_date_formats_in_one_file():
    from gw.common import date_parser
    s = pd.Series(["15-01-2026 10:00"] * 50 + ["2026-07-03T10:00:00", "2026-11-20T09:30:00"])
    d = date_parser(s)(s)
    assert d.notna().all() and d.iloc[-1].month == 11 and d.iloc[0].month == 1


def test_reservoir_station_column():
    from gw.supporting import res_map
    m = res_map(["_id", "SlNo", "Station", "Agency", "State LGD Code", "State", "District LGD Code", "District", "Data Acquisition Time", "Manual Daily Reservoir water level (m)"])
    assert m["name"] == "Station" and m["level"] == "Manual Daily Reservoir water level (m)" and m["code"] is None


def test_district_spelling_match():
    from gw.common import match_districts
    gw = {("tamilnadu", d) for d in ["dharmapuri", "thoothukudi", "nilgiris", "theni", "kancheepuram", "viluppuram", "chennai"]}
    rn = {("tamilnadu", d) for d in ["dharampuri", "tuticorin", "nilgiri", "teni", "kanchipuram", "villupuram", "chennai"]}
    mp, _ = match_districts(rn, gw)
    assert {v for v in mp.values()} == {d for _, d in gw}


def test_newest_source_picks_latest(tmp_path, monkeypatch):
    from gw import config as C
    monkeypatch.setattr(C, "DATA_DIR", str(tmp_path / "raw"))
    from gw.core import newest_source
    base = pd.DataFrame({"Station Code": ["A"] * 3, "Data Acquisition Time": ["2026-04-01", "2026-05-01", "2026-06-01"], "Ground Water Level": [3, 4, 5]})
    old, new = tmp_path / "old.csv", tmp_path / "new.csv"
    base.to_csv(old, index=False)
    pd.concat([base, base.assign(**{"Data Acquisition Time": "2026-10-01"}).head(1)]).to_csv(new, index=False)
    p = newest_source("Tamil Nadu", [str(old), str(new)])
    assert pd.read_csv(p)["Data Acquisition Time"].max() == "2026-10-01"


def test_quarterly_well_not_counted_missing():
    from gw.registry import frequency_profile
    cols = pd.date_range("2021-01-01", "2026-09-01", freq="MS")
    q = pd.Series(np.where(cols.month.isin([1, 5, 8, 11]), 10.0, np.nan), index=cols)
    f = frequency_profile(pd.DataFrame([q.values], index=["S|Q"], columns=cols), pd.Timestamp("2026-09-01")).loc["S|Q"]
    assert f.reporting_frequency == "Seasonal / quarterly" and not f.due_in_latest_month and f.missing_expected_readings == 0


def test_sheet_values_json_safe():
    from gw.sheets import to_values
    df = pd.DataFrame({"a": [np.int64(1), np.nan], "b": [np.inf, 2.5], "c": [pd.Timestamp("2026-09-01"), pd.NaT], "d": [True, False]})
    json.dumps(to_values(df))


class _WS:
    def __init__(self, t, i): self.title, self.id, self.data = t, i, []
    def clear(self): self.data = []
    def resize(self, rows=None, cols=None): pass
    def update(self, values=None, range_name=None, value_input_option=None): json.dumps(values); self.data += values


class _SH:
    def __init__(self): self.ws = {"Sheet1": _WS("Sheet1", 0)}
    def worksheets(self): return list(self.ws.values())
    def fetch_sheet_metadata(self, params=None): return {"sheets": [{"properties": {"sheetId": w.id, "title": t}, "conditionalFormats": [1, 2]} for t, w in self.ws.items()]}
    def add_worksheet(self, title, rows, cols): self.ws[title] = _WS(title, len(self.ws)); return self.ws[title]
    def batch_update(self, body): json.dumps(body)
    def del_worksheet(self, w): self.ws.pop(w.title)


class _GC:
    def __init__(self): self.sh = _SH()
    def open_by_key(self, k): return self.sh


def test_book_flush_to_fake_sheet(tmp_path, monkeypatch):
    from gw import config as C
    monkeypatch.setattr(C, "OUT_DIR", str(tmp_path))
    from gw.sheets import Book
    gc = _GC(); b = Book(gc, "fake-id")
    b.put("README", pd.DataFrame({"x": [1, 2]})); b.put("1_Status", pd.DataFrame({"rag": ["Red", "Green"], "v": [1.234, np.nan]}), colour=["rag"])
    b.flush(); b.flush()   # second run rewrites, never duplicates
    assert set(gc.sh.ws) == {"README", "1_Status"} and len(gc.sh.ws["1_Status"].data) == 3


def test_sheet_cell_budget(tmp_path, monkeypatch):
    from gw import config as C
    monkeypatch.setattr(C, "OUT_DIR", str(tmp_path)); monkeypatch.setattr(C, "SHEET_CELL_BUDGET", 100)
    from gw.sheets import Book
    gc = _GC(); b = Book(gc, "x")
    b.put("README", pd.DataFrame({"x": range(10)})); b.put("BIG", pd.DataFrame({"a": range(500), "b": range(500)}))
    b.flush()
    assert "README" in gc.sh.ws and "BIG" not in gc.sh.ws


def test_catalogue_discovery(monkeypatch, tmp_path):
    from gw import config as C, core
    from gw.common import gw_kind
    assert gw_kind("Ground Water Level (Manual - Quarterly), Central Ground Water Board") == "manual"
    assert gw_kind("Ground Water Manual Monthly Kerala") == "manual"
    assert gw_kind("Ground Water Level (Telemetry - Six Hourly), Tamil Nadu Surface Water and Ground Water Departments") == "telemetry"
    for t in ("Atmospheric Pressure (Telemetry - Hourly), Tamil Nadu Surface Water Ground Water Department", "Ground Water Quality (Manual - Physical Parameters), Central Ground Water Board (CGWB)",
              "River Water Level (Telemetry - Hourly), Andhra Pradesh Ground Water Department", "Rainfall (Telemetry - Hourly), Andhra Pradesh Ground Water Department"):
        assert gw_kind(t) is None, t
    R = lambda n: {"format": "CSV", "name": n, "url": f"https://x/{n}", "id": n}
    pk = [{"id": "1", "title": "Ground Water Level Manual Monthly Tamil Nadu", "resources": [R("gwl_man_tn_1970_2026.csv")]},
          {"id": "2", "title": "Ground Water Level (Manual - Quarterly), Central Ground Water Board",
           "resources": [R("GWL_Manual_Quarterly_CGWB_TN_2021_2026.csv"), R("GWL_Manual_Quarterly_CGWB_TN_1991_2020.csv"), R("GWL_Manual_Quarterly_CGWB_KL_2021_2026.csv")]},
          {"id": "3", "title": "Ground Water Level (Manual - Quarterly), Tamil Nadu SW GW Department", "resources": [R("tn_q_2021_2026.csv")]},
          {"id": "4", "title": "Ground Water Level (Manual - Monthly), Maharashtra Ground Water Department", "resources": [R("mh_2021_2026.csv")]},
          {"id": "5", "title": "Ground Water Quality (Manual - Chemical Parameters), Central Ground Water Board (CGWB)", "resources": [R("q.csv")]}]
    monkeypatch.setattr(core, "ckan_search_all", lambda q: pk)
    monkeypatch.setattr(C, "OFFLINE", False); monkeypatch.setattr(C, "GW_FILES", {}); monkeypatch.setattr(C, "STATES", ["Tamil Nadu"])
    names = sorted(i["label"].split(" | ")[1] for i in core.sources())
    assert names == ["GWL_Manual_Quarterly_CGWB_TN_2021_2026.csv", "gwl_man_tn_1970_2026.csv", "tn_q_2021_2026.csv"]
    monkeypatch.setattr(C, "STATES", ["ALL"])
    assert len(core.sources()) == 5      # TN x2, CGWB TN + KL (2021+), Maharashtra


def test_national_file_state_filter_and_prefix(tmp_path, monkeypatch):
    from gw import config as C
    monkeypatch.setattr(C, "START_YEAR", 2021)
    from gw.core import load
    rows = []
    for st, la in (("TAMIL NADU", 11.0), ("KERALA", 10.0)):
        for k in range(30):
            for m in pd.date_range("2021-01-01", "2026-08-01", freq="QS"):
                rows.append({"Station Code": f"S{k}", "State": st, "District": "D", "Tehsil": "T", "Latitude": la + k / 100, "Longitude": 77,
                             "Data Acquisition Time": m.strftime("%Y-%m-%d"), "Ground Water Level": 5 + k / 10})
    p = tmp_path / "cgwb.csv"; pd.DataFrame(rows).to_csv(p, index=False)
    o, r, a = load(str(p), "", keep={"tamilnadu"}, prefix="CGWB-")
    assert set(o.state) == {"Tamil Nadu"} and o.station.str.startswith("CGWB-").all() and len(r) == 30


def test_ambiguous_day_first_and_snapshot_validation():
    from gw.common import date_parser, validate_mapping
    s = pd.Series(["01/08/2026", "01/05/2026", "01/11/2025"]); d = date_parser(s)(s)
    assert list(d.dt.month) == [8, 5, 11]
    snap = pd.DataFrame({"date": ["2026-05-01"] * 300, "station": [f"W{i}" for i in range(300)], "value": [""] * 30 + ["5.2"] * 270,
                         "lat": [np.nan] * 300, "lon": [np.nan] * 300})
    ok, iss = validate_mapping(snap, 0, 300, "Groundwater Level Quarterly Manual (meter)")
    assert ok, iss


def test_two_states_each_with_own_latest_month(tmp_path):
    subprocess.run([sys.executable, os.path.join(ROOT, "tests", "make_fixtures.py")], check=True)
    fx = os.path.join(ROOT, "tests", "fixtures")
    env = dict(os.environ, GW_OFFLINE="1", GW_LOCAL_ONLY="1", GW_TODAY="2026-11-30", GW_USE_SATELLITE="0", GW_STATES="ALL",
               GW_DATA_DIR=str(tmp_path / "raw"), GW_OUT_DIR=str(tmp_path / "out"), GW_FILES=f"Tamil Nadu={fx}/gw_tn.csv;Kerala={fx}/gw_kl.csv",
               GW_RAIN_URL=f"{fx}/rain.csv", GW_RESERVOIR_URL=f"{fx}/reservoir_level.csv", GW_EXTRACTION_URL=f"{fx}/extraction.csv")
    r = subprocess.run([sys.executable, "run.py"], cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    d1 = pd.read_csv(tmp_path / "out" / "tabs" / "D1_Tehsil_Latest.csv")
    assert d1.groupby("state").latest_month.first().to_dict() == {"Kerala": "Aug 2026", "Tamil Nadu": "Sep 2026"}
    assert d1.risk_next_3m.notna().all()


def test_end_to_end_offline(tmp_path):
    subprocess.run([sys.executable, os.path.join(ROOT, "tests", "make_fixtures.py")], check=True)
    fx = os.path.join(ROOT, "tests", "fixtures")
    env = dict(os.environ, GW_OFFLINE="1", GW_LOCAL_ONLY="1", GW_TODAY="2026-11-30", GW_USE_SATELLITE="0",
               GW_DATA_DIR=str(tmp_path / "raw"), GW_OUT_DIR=str(tmp_path / "out"), GW_FILES=f"Tamil Nadu={fx}/gw_tn.csv",
               GW_RAIN_URL=f"{fx}/rain.csv", GW_RESERVOIR_URL=f"{fx}/reservoir_level.csv", GW_EXTRACTION_URL=f"{fx}/extraction.csv")
    r = subprocess.run([sys.executable, "run.py"], cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    out = tmp_path / "out"
    reg = pd.read_csv(out / "station_registry.csv")
    nest = reg.set_index("station_code").excluded_from_tehsil_value.fillna("")
    assert nest["NEST S"] == "" and nest["NEST M"] != "" and nest["NEST D"] != ""
    st = pd.read_csv(out / "tabs" / "1_Status_Latest.csv")
    assert not (st.unit.astype(str).str.strip() == "-").any()                       # '-' is not a tehsil
    assert st[st.unit == "Alpha-T1"].latest_depth_m.iloc[0] < 40                     # deep piezometers not in the water-table median
    reg = reg[~reg.station_code.astype(str).str.match(r"NEST|DASH")]
    assert len(reg) == 120 and pd.to_datetime(reg.latest_actual_obs_date).max() >= pd.Timestamp("2026-09-01") and set(reg.class_code) <= {"A", "A2", "B", "C", "D", "E", "F"}
    assert (reg.class_code == "E").sum() == 0                     # never inferred from missing data
    calc = pd.read_csv(out / "tabs" / "24_Calc_Validation.csv")
    assert (calc.Status.iloc[:5] == "PASS").all()
    for f in ("D1_Tehsil_Latest", "6_Rain_District_Month", "7_Reservoir_Latest", "20_Ranked_Taluks", "19b_Actual_vs_Estimate_vs_Prediction"):
        assert (out / "tabs" / f"{f}.csv").exists(), f
    assert (out / "Groundwater_Workbook.xlsx").exists() and (out / "stations.geojson").exists()
