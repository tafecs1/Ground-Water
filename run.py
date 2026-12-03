"""Entry point (GitHub Actions or local):  python run.py
Order follows the brief: 1 validate/load groundwater -> 2 registry & coverage -> 3 rainfall/reservoir/extraction
-> 4 satellite -> 5 fallback/early warning -> 6 analytics/risk/back-test -> 7 dashboard tabs, files, reports -> 8 Google Sheet.
All-India runs are processed STATE BY STATE (each state has its own latest usable month), then merged."""
import sys, time, traceback
import numpy as np, pandas as pd
from gw import config as C
from gw.common import note, register, lbl, LOG
from gw.sheets import Book
from gw import auth, core, registry, supporting, exports, reports

ORDER = ["README", "D1_Tehsil_Latest", "D2_Tehsil_Month", "D4_District_Coverage", "0a_Definitions",
         "40_Coverage_Summary", "40b_Coverage_By_State", "42_Coverage_District", "43_Coverage_Tehsil",
         "20_Ranked_Taluks", "12_Early_Warning", "25_Management_Lists", "26_Hotspots", "27b_District_Summary", "1_Status_Latest",
         "14_Forecast_1_3m", "19b_Actual_vs_Estimate_vs_Prediction", "29_BackTest_Summary", "24_Calc_Validation", "99_Source_Register",
         "D3_Stations", "44_Field_Verification", "3.1_Month_x_Year", "3.2_MoM", "3.3_YTD", "4_YoY_Monthly", "13_Station_Trends", "9_Run_Log"]
SHEET_SKIP = {"Stations", "41_Station_Registry"}   # duplicates of D3_Stations; full versions are in the CSV / Excel artifact
STATIC = lambda n: n.startswith("0") or n in ("18b_Logic_SelfTest", "33_Agri_Tractor_Implications")
SEV = {"CRITICAL": 0, "RED": 1, "AMBER": 2, "GREEN": 3, "UNASSESSED": 4}


T0 = time.time()


def process(ctx, book):
    """Everything after loading, for the stations in ctx."""
    core.build(ctx)
    registry.build(ctx)
    book.put("40_Coverage_Summary", ctx["cov_summary"]); book.put("41_Station_Registry", ctx["registry"], colour=["class_code"])
    book.put("42_Coverage_District", ctx["cov_district"]); book.put("43_Coverage_Tehsil", ctx["cov_unit"]); book.put("44_Field_Verification", ctx["field_list"])
    book.put("1_Status_Latest", ctx["st"], colour=["rag_yoy", "indicator"]); book.put("3.1_Month_x_Year", ctx["w"]); book.put("3.2_MoM", ctx["mom"])
    book.put("3.3_YTD", ctx["ytd"]); book.put("4_YoY_Monthly", ctx["yoy"], colour=["rag_yoy"]); book.put("Stations", ctx["sta"])
    book.put("13_Station_Trends", ctx["stt"].reset_index())
    supporting.merge_support(ctx, book)
    mins = (time.time() - T0) / 60
    age = (C.TODAY.year - ctx["L"].year) * 12 + C.TODAY.month - ctx["L"].month
    sat_ok = ctx["EE_OK"]
    if sat_ok and age > C.SAT_MAX_AGE_MONTHS:
        note(f"Satellite skipped for this state: groundwater data is {age} months old (> {C.SAT_MAX_AGE_MONTHS}); a satellite picture of that old month adds little"); sat_ok = False
    if sat_ok and mins > C.TIME_BUDGET_MIN * 0.6:
        note(f"Satellite skipped: {mins:.0f} min used of the {C.TIME_BUDGET_MIN}-min budget"); sat_ok = False
    if sat_ok:
        try:
            from gw import satellite; satellite.run(ctx, book)
        except Exception as ex: note(f"[satellite] SKIPPED: {str(ex)[:300]}"); register("Satellite module", "", "ERROR", detail=ex)
    if C.RUN_FALLBACK and (time.time() - T0) / 60 > C.TIME_BUDGET_MIN * 0.8:
        note("Telemetry/fallback tiers skipped for this state: time budget nearly used"); C.MAX_TEL_FILES = 0
    if C.RUN_FALLBACK:
        try:
            from gw import fallback; fallback.run(ctx, book)
        except AssertionError: raise
        except Exception as ex: note(f"[fallback] FAILED: {str(ex)[:300]}"); traceback.print_exc()
    if C.RUN_ANALYTICS:
        try:
            from gw import analytics; analytics.run(ctx, book)
        except Exception as ex: note(f"[analytics] FAILED: {str(ex)[:300]}"); traceback.print_exc()
    return ctx


def by_state(ctx, book):
    """NEW: one pass per state, then tabs and tables are merged (states keep their own latest month)."""
    sm, raw, att = ctx["sm"], ctx["raw"], ctx["att"]
    states = sorted(sm.state.unique()); saved = (C.STATES, C.MAX_TEL_FILES)
    C.MAX_TEL_FILES = C.MAX_TEL_FILES_PER_STATE
    subs, parts = [], []
    for i, s in enumerate(states):
        t1 = time.time(); note(f"===== State {i + 1}/{len(states)}: {s} =====")
        C.STATES = [s]
        cs = {k: v for k, v in ctx.items() if k not in ("sm", "raw", "att")}
        cs.update(sm=sm[sm.state == s], raw=raw[raw.state == s], att=att[att.state == s], run_state=s)
        sb = Book(None, "", write_csv=False)
        try:
            process(cs, sb); subs.append((s, sb)); parts.append(cs)
            note(f"State {s} done in {time.time() - t1:.0f}s | latest month {lbl(cs['L'])}")
        except Exception as ex:
            note(f"State {s} SKIPPED: {str(ex)[:250]}"); traceback.print_exc()
    C.STATES, C.MAX_TEL_FILES = saved
    if not parts: raise RuntimeError("no state could be processed")
    # ---- merge tabs
    names = []
    for _, sb in subs:
        for n in sb.tabs:
            if n not in names: names.append(n)
    for n in names:
        if STATIC(n):
            df, col = next(sb.tabs[n] for _, sb in subs if n in sb.tabs); book.put(n, df, colour=col); continue
        dfs, col = [], []
        for s, sb in subs:
            if n not in sb.tabs: continue
            df, col = sb.tabs[n]
            if "state" not in df.columns: df = df.assign(run_state=s)[["run_state"] + list(df.columns)]
            dfs.append(df)
        book.put(n, pd.concat(dfs, ignore_index=True), colour=col)
    # ---- merged context for dashboard tabs / files
    m = dict(ctx)
    for k in ("st", "tm", "registry", "out_rank", "B_warn", "G_tiers", "FC", "sta", "yoy", "mom", "meta", "meta0"):
        v = [p[k] for p in parts if isinstance(p.get(k), pd.DataFrame)]
        if v: m[k] = pd.concat(v)
    m["stt"] = pd.concat([p["stt"] for p in parts])
    m["spm"] = pd.concat([p["spm"] for p in parts])
    Ls = {p["run_state"]: p["L"] for p in parts}
    m["L"] = max(Ls.values()); m["L_label"] = "varies by state (column latest_month); " + ", ".join(f"{k}: {lbl(v)}" for k, v in sorted(Ls.items()))
    m.update(registry.summarize(m["registry"], "own month per state"))
    if "out_rank" in m:     # one national ranking
        o = m["out_rank"].assign(_k=lambda d: d.risk_next_3m.map(SEV), _s=lambda d: d.score_next_3m.fillna(-1))
        o = o.sort_values(["_k", "_s"], ascending=[True, False]).drop(columns=["_k", "_s"]).reset_index(drop=True); o["rank"] = np.arange(1, len(o) + 1)
        m["out_rank"] = o; book.put("20_Ranked_Taluks", o.rename(columns={"unit": "taluk"}), colour=["current_groundwater_status", "risk_next_1m", "risk_next_2m", "risk_next_3m"])
    book.put("40_Coverage_Summary", m["cov_summary"]); book.put("42_Coverage_District", m["cov_district"]); book.put("43_Coverage_Tehsil", m["cov_unit"])
    book.put("44_Field_Verification", m["field_list"])
    cbs = m["registry"].pivot_table(index="state", columns="class_code", values="key", aggfunc="count", fill_value=0)
    cbs.insert(0, "stations", cbs.sum(axis=1)); cbs["latest_usable_month"] = [lbl(Ls[s]) if s in Ls else "" for s in cbs.index]
    book.put("40b_Coverage_By_State", cbs.reset_index())
    return m


def main():
    t0 = time.time(); ctx = {}
    note(f"Run start | states={C.STATES} | start year={C.START_YEAR} | today={C.TODAY} | offline={C.OFFLINE} | local_only={C.LOCAL_ONLY}")
    info = None if C.OFFLINE else auth.service_account_info()
    gc = None
    if not C.LOCAL_ONLY:
        if not info or not C.SHEET_ID: raise SystemExit("Missing GCP_SA_KEY or GW_SHEET_ID secret (or set GW_LOCAL_ONLY=1 to write files only)")
        gc = auth.sheets_client(info)
        gc.open_by_key(C.SHEET_ID)    # fail fast if the sheet is not shared with the service account
    ctx["EE_OK"] = auth.init_ee(info) if (C.USE_SATELLITE and info) else False
    book = Book(gc, C.SHEET_ID)

    core.load_all(ctx)                         # 1. every groundwater file, once
    supporting.load_support(ctx, book)         # 3. rainfall / reservoir / extraction, once
    multi = ctx["sm"].state.nunique() > 1 and C.PER_STATE
    ctx = by_state(ctx, book) if multi else process(ctx, book)
    exports.readme(ctx, book); exports.dashboard_tabs(ctx, book); exports.actual_vs_estimated(ctx, book)
    note(f"Processing finished in {time.time() - t0:.0f}s")
    exports.files(ctx, book)
    try: note(f"District reports written to {reports.write_all()}")
    except Exception as ex: note(f"[reports] skipped: {ex}")
    book.put("9_Run_Log", pd.DataFrame({"Run log": LOG}))
    for n in SHEET_SKIP: book.sheet_skip.add(n)
    book.flush(order=ORDER)                    # 8. Google Sheet (written last)
    note(f"DONE in {time.time() - t0:.0f}s | coverage: " + "; ".join(f"{r.Measure.split(' (')[0]}={r.Stations}" for r in ctx["cov_summary"].head(10).itertuples()))


if __name__ == "__main__":
    try: main()
    except SystemExit: raise
    except Exception:
        traceback.print_exc(); sys.exit(1)
