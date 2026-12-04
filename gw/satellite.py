"""CELL 1 section C: Sentinel-2 NDVI/NDMI on cropland around wells + CHIRPS 90-day rainfall (Earth Engine).
FIX: the satellite windows end at the latest groundwater month (GW_SAT_ANCHOR=groundwater_month), so all layers describe the same time."""
import os, time, datetime as dt
import numpy as np, pandas as pd
from . import config as C
from .common import note, register


def run(ctx, book):
    import ee
    coords, meta0, K, U, fl, L = ctx["coords"], ctx["meta0"], ctx["K"], ctx["U"], ctx["fl"], ctx["L"]
    sc = coords[coords.key.isin(meta0.index)].drop_duplicates("key")
    if sc.empty: raise RuntimeError("No stations with valid coordinates; satellite skipped")
    # NEW: a few wells per tehsil are enough (the tehsil value is a median); keeps big states inside the time limit
    sc = sc.join(meta0[["state", "district", "unit"]], on="key").sample(frac=1, random_state=0)
    sc = sc.groupby(["state", "district", "unit"]).head(C.SAT_MAX_PER_UNIT)
    cap = C.MAX_STATIONS or C.SAT_MAX_PER_STATE
    if len(sc) > cap: sc = sc.sample(cap, random_state=0)
    sc = sc[["key", "lat", "lon"]]
    note(f"Satellite: stations with valid coordinates: {len(sc)}")
    anchor = (L + pd.offsets.MonthEnd(0)).date() if C.SAT_ANCHOR == "groundwater_month" else C.TODAY
    END = ee.Date(anchor.isoformat()).advance(1, "day")

    def smask(im):
        s = im.select("SCL"); ok = s.neq(1).And(s.neq(3)).And(s.neq(8)).And(s.neq(9)).And(s.neq(10)).And(s.neq(11))
        im = im.updateMask(ok)
        return im.normalizedDifference(["B8", "B4"]).rename("ndvi").addBands(im.normalizedDifference(["B8", "B11"]).rename("ndmi"))

    def comp(k):
        e = END.advance(-k, "year"); s = e.advance(-C.WIN_DAYS, "day")
        return ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterDate(s, e).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 70)).map(smask).median()
    now, ly = comp(0), comp(1)
    nb = max(1, min(3, anchor.year - max(C.START_YEAR, 2019)))  # baseline: up to 3 earlier years (lighter for Earth Engine)
    base = ee.ImageCollection([comp(k) for k in range(1, nb + 1)]).mean()
    crop = ee.ImageCollection("ESA/WorldCover/v200").first().eq(40)
    sat = (now.rename(["ndvi_now", "ndmi_now"]).addBands(ly.rename(["ndvi_ly", "ndmi_ly"])).addBands(base.rename(["ndvi_base", "ndmi_base"]))
           .updateMask(crop).addBands(crop.rename("crop_frac")))

    chirps = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").select("precipitation")
    last = ee.Date(chirps.aggregate_max("system:time_start")); ld = last.format("YYYY-MM-dd").getInfo()
    cend = min(pd.Timestamp(ld), pd.Timestamp(anchor)); lm_, ld_ = cend.month, cend.day

    def yr(y):
        e = ee.Date.fromYMD(y, lm_, min(ld_, 28) if lm_ == 2 else ld_).advance(1, "day")
        return chirps.filterDate(e.advance(-C.RAIN_DAYS, "day"), e).sum()
    rimg = yr(cend.year).rename("rain_now_mm").addBands(ee.ImageCollection([yr(y) for y in range(1991, 2021)]).mean().rename("rain_norm_mm"))
    win = f"S2 {C.WIN_DAYS}d to {anchor}; CHIRPS {C.RAIN_DAYS}d to {cend.date()} (CHIRPS latest {ld})"
    note("Satellite windows: " + win)
    register("Sentinel-2 SR harmonized (ESA Copernicus) via Earth Engine", "COPERNICUS/S2_SR_HARMONIZED", "USED", detail=win)
    register("CHIRPS daily (UCSB CHG) via Earth Engine", "UCSB-CHG/CHIRPS/DAILY", "USED", detail=f"latest day {ld}")
    register("ESA WorldCover v200 (cropland class 40)", "ESA/WorldCover/v200", "USED")

    def run_batch(df, img, scale, buf):
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.lon, r.lat]), {"key": r.key}) for r in df.itertuples()])
        if buf: fc = fc.map(lambda f: f.buffer(buf))
        out = img.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=scale, tileScale=8).getInfo()["features"]
        return pd.DataFrame([f["properties"] for f in out])

    CK = os.path.join(C.DATA_DIR, f"sat_partial_{anchor}_{''.join(ch for ch in str(ctx.get('run_state', 'all')) if ch.isalnum())}.pkl")
    done = pd.read_pickle(CK) if os.path.exists(CK) else pd.DataFrame(columns=["key"])
    sparts = [done] if len(done) else []; todo = sc[~sc.key.isin(done.key)]
    for i in range(0, len(todo), C.BATCH):
        b = todo.iloc[i:i + C.BATCH]
        for att in range(3):
            try: sparts.append(run_batch(b, sat, 30, C.BUFFER_M).merge(run_batch(b, rimg, 5566, 0), on="key", how="outer")); break
            except Exception as e:
                print("batch retry", att, str(e)[:120], flush=True); time.sleep(10)
                if "timed out" in str(e).lower() and len(b) > 30: b = b.iloc[: len(b) // 2]   # smaller batch after a timeout
        else: note(f"Satellite batch starting {i} failed 3x: skipped")
        if sparts and (i // C.BATCH) % 5 == 0: pd.concat(sparts, ignore_index=True).to_pickle(CK)
    if not sparts: raise RuntimeError("No satellite results returned")
    SAT = pd.concat(sparts, ignore_index=True).drop_duplicates("key"); SAT.to_pickle(CK)
    VC = ["ndvi_now", "ndmi_now", "ndvi_ly", "ndmi_ly", "ndvi_base", "ndmi_base", "crop_frac", "rain_now_mm", "rain_norm_mm"]
    for v in VC:
        if v not in SAT: SAT[v] = np.nan
    SS = SAT.set_index("key").join(meta0[K])
    g = SS.groupby(K).agg(**{v: (v, "median") for v in VC}, n_agri_stations=("ndvi_now", "count"), n_stations_sampled=("crop_frac", "size")).reset_index()
    g["ndvi_yoy"] = g.ndvi_now - g.ndvi_ly
    g["ndvi_vs_base_pct"] = np.where(g.ndvi_base > 0.05, (g.ndvi_now - g.ndvi_base) / g.ndvi_base * 100, np.nan)
    g["ndmi_vs_base"] = g.ndmi_now - g.ndmi_base
    g["rain_dev_pct"] = np.where(g.rain_norm_mm >= 3 * C.RAIN_MIN_NORMAL_MM, (g.rain_now_mm - g.rain_norm_mm) / g.rain_norm_mm * 100, np.nan)
    g["veg_rag"] = np.select([g.ndvi_vs_base_pct.isna(), g.ndvi_vs_base_pct >= -10, g.ndvi_vs_base_pct >= -25], ["No data", "Green", "Amber"], "Red")
    g["moisture_rag"] = np.select([g.ndmi_vs_base.isna(), g.ndmi_vs_base >= -0.03, g.ndmi_vs_base >= -0.08], ["No data", "Green", "Amber"], "Red")
    g["chirps_rag"] = np.select([g.rain_dev_pct.isna(), g.rain_dev_pct >= -19, g.rain_dev_pct >= -59], ["No data", "Green", "Amber"], "Red")
    g["sat_window"] = win
    U2 = U.merge(g.drop(columns=["unit_level"]).rename(columns={"rain_dev_pct": "chirps_dev_pct"}), on=["state", "district", "unit"], how="left")
    fl2 = fl + [x for x in ("veg_rag", "moisture_rag", "chirps_rag") if x in U2]
    U2["red_flags"], U2["amber_flags"] = (U2[fl2] == "Red").sum(axis=1), (U2[fl2] == "Amber").sum(axis=1)
    book.put("10_Satellite_Unit", g, colour=["veg_rag", "moisture_rag", "chirps_rag"])
    book.put("5b_Integrated_With_Satellite", U2.drop(columns=["sk", "dk", "uk"]).sort_values(["red_flags", "amber_flags"], ascending=False), colour=fl2 + ["indicator"])
    ctx.update(g_sat=g, U2=U2)
    return ctx
