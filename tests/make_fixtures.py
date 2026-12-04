"""Builds SYNTHETIC test files (clearly fake) so the whole pipeline can be tested offline: python tests/make_fixtures.py
These files are for testing code paths only and are never used as data."""
import os, numpy as np, pandas as pd

rng = np.random.default_rng(7)
D = os.path.join(os.path.dirname(__file__), "fixtures"); os.makedirs(D, exist_ok=True)
districts = {"Alpha": (11.0, 77.0), "Beta": (12.0, 78.5), "Gamma": (10.0, 78.0), "Delta": (13.0, 79.8)}
rows = []; sid = 0
months = pd.date_range("2014-01-01", "2026-10-01", freq="MS")
for d, (la, lo) in districts.items():
    for t in range(3):
        teh = f"{d}-T{t + 1}"
        for k in range(10):
            sid += 1; code = f"W{sid:05d}"
            kind = rng.choice(["monthly", "quarterly", "stopped"], p=[.6, .32, .08])
            base, tr = rng.uniform(3, 25), rng.normal(0.3 if d in ("Alpha", "Gamma") else -0.1, .3)
            lat, lon = la + rng.normal(0, .15), lo + rng.normal(0, .15)
            if sid % 40 == 0: lat = lon = np.nan                      # missing coordinates
            for m in months:
                if kind == "quarterly" and m.month not in (1, 5, 8, 11): continue
                if kind == "stopped" and m >= pd.Timestamp("2023-06-01"): continue
                if m == pd.Timestamp("2026-10-01") and rng.random() > .2: continue   # October only partly reported -> L = Sep 2026
                if rng.random() < .05: continue                       # random gaps
                yrs = (m - pd.Timestamp("2014-01-01")).days / 365.25
                v = base + tr * yrs + 2.5 * np.sin(2 * np.pi * (m.month - 5) / 12) + rng.normal(0, .4)
                if sid % 55 == 0: v = 999                                 # impossible values (station with no valid data)
                rows.append(dict(**{"Station Code": code, "Station Name": f"Well {sid}", "State": "Tamil Nadu", "District": d, "Tehsil": teh, "Block": "",
                                    "Village": f"V{sid}", "Latitude": lat, "Longitude": lon, "Agency": "CGWB" if kind == "quarterly" else "State GWD",
                                    "Well Type": "Dug well", "Well Use": "Monitoring", "Well Depth": 40, "Aquifer Type": "Unconfined", "Major Aquifer": "Granite",
                                    "Data Acquisition Time": (m + pd.Timedelta(days=int(rng.integers(0, 25)))).strftime("%d-%m-%Y 10:00" if m < pd.Timestamp("2026-07-01") else "%Y-%m-%dT10:00:00"),
                                    "Data Value": round(max(v, 0.1), 2), "Unit": "m"}))
# nested piezometer (same point, S/M/D) and a placeholder tehsil '-'
for sfx, base in (("S", 6.0), ("M", 62.0), ("D", 84.0)):
    for m in months[months >= pd.Timestamp("2021-01-01")]:
        if m == pd.Timestamp("2026-10-01"): continue
        rows.append({"Station Code": f"NEST {sfx}", "Station Name": f"Nest {sfx}", "State": "Tamil Nadu", "District": "Alpha", "Tehsil": "Alpha-T1", "Block": "",
                     "Village": "N", "Latitude": 11.1234, "Longitude": 77.1234, "Agency": "CGWB", "Well Type": "Piezometer", "Well Use": "Monitoring",
                     "Well Depth": 100, "Aquifer Type": "Confined", "Major Aquifer": "Granite", "Data Acquisition Time": m.strftime("%d-%m-%Y 10:00"),
                     "Data Value": base + np.sin(m.month), "Unit": "m"})
for k in range(3):
    for m in months[months >= pd.Timestamp("2021-01-01")]:
        if m == pd.Timestamp("2026-10-01"): continue
        rows.append({"Station Code": f"DASH{k}", "Station Name": f"Dash {k}", "State": "Tamil Nadu", "District": "Delta", "Tehsil": "-", "Block": "",
                     "Village": "X", "Latitude": 13.0 + k / 50, "Longitude": 79.8, "Agency": "State GWD", "Well Type": "Dug well", "Well Use": "Monitoring",
                     "Well Depth": 30, "Aquifer Type": "Unconfined", "Major Aquifer": "Alluvium", "Data Acquisition Time": m.strftime("%d-%m-%Y 10:00"),
                     "Data Value": 7 + k, "Unit": "m"})
gw = pd.DataFrame(rows)
dup = gw[gw["Station Code"] == "W00003"].copy(); dup["Latitude"] += .2; dup["Station Name"] = "Other well"; gw = pd.concat([gw, dup.head(10)])   # conflicting duplicate code
gw.to_csv(os.path.join(D, "gw_tn.csv"), index=False)

# second state: different schema, no well-ID column, latin-1 encoding, 'Logitude', newline in header, data only to Aug 2026
kr = []
for k in range(40):
    la, lo = 9.5 + k * .03, 76.5 + k * .02
    for m in pd.date_range("2019-01-01", "2026-08-01", freq="MS"):
        if rng.random() < .07: continue
        kr.append({"State": "Kerala", "District": ["Ernakulam", "Thrissur"][k % 2], "Block": f"B{k % 4}", "Site Name": f"Site {k} Caf\u00e9",
                   "Latitude": la if m.year >= 2021 or k % 3 else np.nan, "Logitude": lo if m.year >= 2021 or k % 3 else np.nan,
                   "Date of Monitoring": m.strftime("%d/%m/%Y"), "Ground Water \nLevel": round(6 + k / 10 + 2 * np.sin(m.month), 2)})
pd.DataFrame(kr).to_csv(os.path.join(D, "gw_kl.csv"), index=False, encoding="latin-1")

days = pd.date_range("2020-01-01", "2026-10-31")
r = []
for d in list(districts) + ["Ernakulam", "Thrissur"]:
    norm = 3 + 6 * np.clip(np.sin(2 * np.pi * (days.dayofyear - 150) / 365), 0, None)
    act = np.where(rng.random(len(days)) < .35, rng.gamma(1.2, norm * 2), 0) * (0.6 if d == "Alpha" else 1.0)
    for dd, a, n in zip(days, act, norm):
        dep = (a - n) / n * 100 if n > 0 else np.nan
        r.append({"state": "KERALA" if d in ("Ernakulam", "Thrissur") else "TAMIL NADU", "district": d.upper(), "date": dd.strftime("%Y-%m-%d"), "daily actual": round(a, 1), "daily normal": round(n, 1),
                  "daily departure per": round(dep, 0), "daily category": "x"})
pd.DataFrame(r).to_csv(os.path.join(D, "rain.csv"), index=False)

rs = []
for i, d in enumerate(districts):
    for dd in pd.date_range("2016-01-01", "2026-11-25", freq="D"):
        lv = 300 + 8 * np.sin(2 * np.pi * (dd.dayofyear - 300) / 365) - (3 if d == "Beta" and dd.year == 2026 else 0) + rng.normal(0, .3)
        rs.append({"Date": dd.strftime("%d/%m/%Y"), "Station": f"Res {d}", "State": "Tamil Nadu" if i < 3 else "Kerala", "District": d, "Reservoir Level (m)": round(lv, 2), "FRL (m)": 310})
pd.DataFrame(rs).to_csv(os.path.join(D, "reservoir_level.csv"), index=False)

ex = []
for yr in ("2022-23", "2023-24"):
    for d in districts:
        for t in range(3):
            st = rng.uniform(40, 130)
            ex.append({"State": "Tamil Nadu", "District": d, "Assessment Unit": f"{d}-T{t + 1}", "Total Annual Ground Water Recharge": 100, "Annual Extractable Ground Water Resource": 90,
                       "Total Ground Water Extraction": round(st * .9, 1), "Stage of Ground Water Extraction (%)": round(st, 1), "Year": yr})
pd.DataFrame(ex).to_csv(os.path.join(D, "extraction.csv"), index=False)
print("fixtures written to", D, "| groundwater rows:", len(gw))
